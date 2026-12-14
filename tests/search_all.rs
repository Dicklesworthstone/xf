//! Cross-account search must preserve identities even when message and room IDs coincide.
use assert_cmd::cargo::cargo_bin_cmd;
use serde_json::Value;
use std::path::Path;
use tempfile::tempdir;
use xf::Storage;
use xf::model::{Account, ArchiveInfo, DirectMessage, DmConversation};

fn fixture(path: &Path, name: &str, first_day: u32) {
    let mut storage = Storage::open(path).unwrap();
    if name == "two" {
        storage.store_archive_info(&ArchiveInfo {
            account_id: format!("id-{name}"), username: name.into(), display_name: None,
            archive_size_bytes: 1024, generation_date: chrono::Utc::now(), is_partial: false,
        }).unwrap();
    } else {
    storage
        .store_account(&Account {
            account_id: format!("id-{name}"),
            username: name.into(),
            display_name: None,
            email: None,
            created_at: None,
            created_via: None,
        })
        .unwrap();
    }
    let messages = [("1", "signal"), ("2", "signal"), ("3", "private context")]
        .into_iter()
        .enumerate()
        .map(|(i, (id, text))| DirectMessage {
            id: id.into(),
            conversation_id: "shared-room".into(),
            sender_id: "sender".into(),
            recipient_id: format!("{name}-recipient"),
            text: format!("{name} {text}"),
            created_at: format!(
                "2025-01-{:02}T12:00:00Z",
                first_day + u32::try_from(i).unwrap() * 2
            )
            .parse()
            .unwrap(),
            urls: vec![],
            media_urls: vec![],
            media_paths: Default::default(),
        })
        .collect();
    storage
        .store_dm_conversations(&[DmConversation {
            conversation_id: "shared-room".into(),
            messages,
        }])
        .unwrap();
    xf::generate_embeddings(&storage, false).unwrap();
}

#[test]
fn global_page_orders_subsecond_hits_from_independently_ranked_sources() {
    let dir = tempdir().unwrap();
    let source = |name: &str, timestamp: &str, indexed: bool| {
        let db = dir.path().join(format!("{name}.db"));
        let index = dir.path().join(format!("{name}-index"));
        let mut storage = Storage::open(&db).unwrap();
        let room = DmConversation {
            conversation_id: "shared".into(),
            messages: vec![DirectMessage {
                id: "same-id".into(),
                conversation_id: "shared".into(),
                sender_id: "sender".into(),
                recipient_id: "recipient".into(),
                text: format!("signal {name}"),
                created_at: timestamp.parse().unwrap(),
                urls: vec![],
                media_urls: vec![],
                media_paths: Default::default(),
            }],
        };
        storage.store_dm_conversations(std::slice::from_ref(&room)).unwrap();
        if indexed {
            let engine = xf::search::SearchEngine::open(&index).unwrap();
            let mut writer = engine.writer(50_000_000).unwrap();
            engine.index_dms(&mut writer, &[room]).unwrap();
            engine.commit_for_storage(&mut writer, &storage).unwrap();
        }
        (db, index)
    };
    let latest = source("latest", "2025-01-01T12:00:00.900Z", true);
    let middle = source("middle", "2025-01-01T12:00:00.500Z", false);
    let first = source("first", "2025-01-01T12:00:00.100Z", true);
    for (sort, offset, expected, timestamp) in [
        ("date", "0", "signal first", "2025-01-01T12:00:00.100Z"),
        ("date", "1", "signal middle", "2025-01-01T12:00:00.500Z"),
        ("date-desc", "0", "signal latest", "2025-01-01T12:00:00.900Z"),
        ("engagement", "0", "signal latest", "2025-01-01T12:00:00.900Z"),
    ] {
        let mut command = cargo_bin_cmd!("xf");
        command.env("XDG_CONFIG_HOME", dir.path()).args([
            "search-all", "signal", "--mode", "lexical", "--types", "dm",
            "--sort", sort, "--offset", offset, "--limit", "1", "--format", "json",
        ]);
        for (db, index) in [&latest, &middle, &first] {
            command.arg("--source").arg(db).arg(index);
        }
        let output = command.assert().success();
        let rows: Vec<Value> = serde_json::from_slice(&output.get_output().stdout).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["text"], expected);
        assert_eq!(rows[0]["created_at"], timestamp);
    }
}

#[test]
fn searches_independent_archives_and_paginates_before_context_hydration() {
    let dir = tempdir().unwrap();
    let one = dir.path().join("one.db");
    let two = dir.path().join("two.db");
    fixture(&one, "one", 1);
    fixture(&two, "two", 2);
    let query = |flags: &[&str]| -> Vec<Value> {
        let output = cargo_bin_cmd!("xf")
            .env("XDG_CONFIG_HOME", dir.path())
            .args(["search-all", "signal", "--source"])
            .arg(&one)
            .arg(dir.path().join("i1"))
            .arg("--source")
            .arg(&two)
            .arg(dir.path().join("i2"))
            .args(["--format", "json", "--no-daemon", "--types", "dm"])
            .args(flags)
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        serde_json::from_slice(&output).unwrap()
    };
    let ids = |rows: &[Value]| -> Vec<(String, String)> {
        rows.iter()
            .map(|row| {
                (
                    row["source"]["account_id"].as_str().unwrap().into(),
                    row["id"].as_str().unwrap().into(),
                )
            })
            .collect()
    };
    let rows = query(&[
        "--mode", "lexical", "--sort", "date", "--offset", "1", "--limit", "2",
    ]);
    assert_eq!(
        ids(&rows),
        vec![("id-two".into(), "1".into()), ("id-one".into(), "2".into())]
    );
    let lexical = query(&["--mode", "lexical"]);
    assert_eq!(lexical.len(), 4);
    assert_ne!(lexical[0]["source"], lexical[1]["source"]);
    let semantic = query(&["--mode", "semantic", "--limit", "2"]);
    assert_eq!(semantic.len(), 2);
    assert_ne!(semantic[0]["source"], semantic[1]["source"]);
    // An archive without DMs contributes zero hits, even without vectors.
    let sparse = dir.path().join("sparse.db");
    let sparse_index = dir.path().join("sparse-index");
    let mut sparse_storage = Storage::open(&sparse).unwrap();
    let mixed = || query(&[
        "--mode", "semantic", "--limit", "2", "--source",
        sparse.to_str().unwrap(), sparse_index.to_str().unwrap(),
    ]);
    assert_eq!(ids(&mixed()), ids(&semantic));
    sparse_storage.store_likes(&[xf::model::Like {
        tweet_id: "only-like".into(), full_text: Some("signal".into()), expanded_url: None,
    }]).unwrap();
    assert_eq!(ids(&mixed()), ids(&semantic));
    assert!(!sparse_index.exists());
    let transcripts = query(&[
        "--mode",
        "lexical",
        "--context",
        "--sort",
        "date",
        "--offset",
        "1",
        "--limit",
        "2",
    ]);
    assert_eq!(transcripts.len(), 2);
    for (room, (who, id)) in transcripts.iter().zip([("two", "1"), ("one", "2")]) {
        assert_eq!(room["source"]["username"], who);
        let messages = room["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert!(
            messages
                .iter()
                .all(|m| m["text"].as_str().unwrap().starts_with(who))
        );
        let matched: Vec<_> = messages.iter().filter(|m| m["is_match"] == true).collect();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0]["id"], id);
    }
    // Room and message IDs coincide across accounts; participant membership is
    // resolved independently in each source before the global page is selected.
    for mode in ["lexical", "semantic", "hybrid", "two-tier"] {
        let member = query(&[
            "--mode", mode, "--participant", "one-recipient", "--sender", "sender",
            "--conversation", "shared-room", "--limit", "1",
        ]);
        assert_eq!(member.len(), 1, "{mode}");
        assert_eq!(member[0]["source"]["account_id"], "id-one", "{mode}");
    }
    let projected = query(&["--mode", "lexical", "--fields", "id", "--limit", "1"]);
    assert!(projected[0].get("text").is_none());
    assert!(projected[0]["source"]["database"].is_string());

    // Each relative boundary must resolve once for the entire global page,
    // even if source queries finish on opposite sides of a date boundary.
    let dated = cargo_bin_cmd!("xf")
        .env("XDG_CONFIG_HOME", dir.path())
        .args(["--verbose", "search-all", "signal", "--mode", "lexical", "--format", "json", "--source"])
        .arg(&one).arg(dir.path().join("i1"))
        .arg("--source").arg(&two).arg(dir.path().join("i2"))
        .args(["--since", "last year", "--until", "today"])
        .assert().success();
    let diagnostics = String::from_utf8_lossy(&dated.get_output().stderr);
    assert_eq!(diagnostics.matches("Parsed --since 'last year'").count(), 1);
    assert_eq!(diagnostics.matches("Parsed --until 'today'").count(), 1);

    let missing = dir.path().join("missing.db");
    for second in [&one, &missing] {
        let result = cargo_bin_cmd!("xf")
            .args([
                "search-all",
                "signal",
                "--mode",
                "lexical",
                "--format",
                "json",
                "--source",
            ])
            .arg(&one)
            .arg(dir.path().join("i1"))
            .arg("--source")
            .arg(second)
            .arg(dir.path().join("i2"))
            .assert()
            .failure()
            .get_output()
            .stdout
            .clone();
        assert!(result.is_empty());
    }
    assert!(!missing.exists());
}

#[test]
fn grok_context_expands_only_the_selected_hits_in_their_own_archives() {
    use xf::embedder::Embedder;
    use xf::model::GrokMessage;

    let dir = tempdir().unwrap();
    let source = |account: &str| {
        let db = dir.path().join(format!("{account}.db"));
        let index = dir.path().join(format!("{account}-index"));
        let mut store = Storage::open(&db).unwrap();
        let messages: Vec<_> = [
            ("chat_shared", "user", "needle", "2026-01-01T00:00:00.100Z"),
            ("chat_shared", "bot", "surrounding reply", "2026-01-01T00:00:00.101Z"),
            ("chat_shared", "user", "needle again", "2026-01-02T00:00:00Z"),
            ("elsewhere", "bot", "private", "2026-01-03T00:00:00Z"),
        ].into_iter().map(|(chat, sender, text, time)| GrokMessage {
            chat_id: chat.into(),
            message: format!("{account} {text}"),
            sender: sender.into(),
            created_at: time.parse().unwrap(),
            grok_mode: Some("fun".into()),
        }).collect();
        store.store_grok_messages(&messages).unwrap();
        let vector = xf::hash_embedder::HashEmbedder::default().embed("needle").unwrap();
        let vectors: Vec<_> = messages.iter().map(|message| {
            (message.search_document_id(), "grok".into(), vector.clone(), None)
        }).collect();
        for slot in ["default", "fast", "quality"] {
            store.store_embeddings_batch_with_model(&vectors, slot).unwrap();
            store.set_embedding_model(slot, "hash-fnv1a-384").unwrap();
        }
        store.set_primary_embedding_model_id("default").unwrap();
        if account == "one" {
            let engine = xf::SearchEngine::open(&index).unwrap();
            let mut writer = engine.writer(50_000_000).unwrap();
            engine.index_grok_messages(&mut writer, &messages).unwrap();
            engine.commit_for_storage(&mut writer, &store).unwrap();
        }
        (db, index)
    };
    let one = source("one");
    let two = source("two");
    for federated in [false, true] {
        let mut cmd = cargo_bin_cmd!("xf");
        cmd.env("XDG_CONFIG_HOME", dir.path());
        let account = if federated {
            cmd.args(["search-all", "needle", "--source"]).arg(&one.0).arg(&one.1)
                .arg("--source").arg(&two.0).arg(&two.1).args(["--offset", "1"]);
            "two"
        } else {
            cmd.arg("--db").arg(&one.0).arg("--index").arg(&one.1).args(["search", "needle"]);
            "one"
        };
        let result = cmd.args(["--types", "grok", "--context", "--mode", "lexical",
            "--sort", "date", "--limit", "1", "--format", "json"]).assert().success();
        let chats: Vec<Value> = serde_json::from_slice(&result.get_output().stdout).unwrap();
        assert_eq!(chats.len(), 1);
        assert_eq!(chats[0]["chat_id"], "chat_shared");
        if federated {
            assert_eq!(chats[0]["source"]["database"].as_str(), two.0.canonicalize().unwrap().to_str());
        }
        let messages = chats[0]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        for (row, (body, matched)) in messages.iter().zip([
            ("needle", true), ("surrounding reply", false), ("needle again", false)
        ]) {
            assert_eq!(row["message"], format!("{account} {body}"));
            assert_eq!(row["is_match"], matched);
            assert_eq!(row["grok_mode"], "fun");
        }
        assert_eq!(messages[0]["created_at"], "2026-01-01T00:00:00.100Z");
    }

    // A source with other Grok chats needs no vectors for this exact empty scope.
    let unrelated_db = dir.path().join("unrelated.db");
    let unrelated_index = dir.path().join("unrelated-index");
    Storage::open(&unrelated_db).unwrap().store_grok_messages(&[GrokMessage {
        chat_id: "other-chat".into(), message: "needle".into(), sender: "user".into(),
        created_at: "2026-01-01T00:00:00.100Z".parse().unwrap(), grok_mode: None,
    }]).unwrap();
    for mode in ["lexical", "semantic", "hybrid", "two-tier"] {
        let result = cargo_bin_cmd!("xf")
            .env("XDG_CONFIG_HOME", dir.path())
            .args(["search-all", "needle", "--source"]).arg(&one.0).arg(&one.1)
            .arg("--source").arg(&two.0).arg(&two.1)
            .arg("--source").arg(&unrelated_db).arg(&unrelated_index)
            .args(["--types", "grok", "--conversation", "chat_shared", "--sender", "user",
                "--mode", mode, "--no-daemon", "--sort", "date", "--offset", "1",
                "--limit", "1", "--format", "json"])
            .assert().success();
        let rows: Vec<Value> = serde_json::from_slice(&result.get_output().stdout).unwrap();
        assert_eq!(rows.len(), 1, "{mode}");
        assert_eq!(rows[0]["metadata"]["chat_id"], "chat_shared", "{mode}");
        assert_eq!(rows[0]["metadata"]["sender"], "user", "{mode}");
        assert_eq!(rows[0]["text"], "two needle", "{mode}");
        assert_eq!(rows[0]["source"]["database"].as_str(), two.0.canonicalize().unwrap().to_str());
    }
    assert!(!unrelated_index.exists());
}

#[test]
fn tweet_context_expands_archived_branches_after_paging_with_account_isolation() {
    use xf::model::Tweet;

    let dir = tempdir().unwrap();
    let source = |name: &str, indexed: bool| {
        let db = dir.path().join(format!("{name}.db"));
        let index = dir.path().join(format!("{name}.idx"));
        let mut storage = Storage::open(&db).unwrap();
        let rows: Vec<Tweet> = [
            ("11", "outside", "needle first"),
            ("12", "outside", "other branch"),
            ("13", "12", "needle latest"),
            ("21", "", "irrelevant thread"),
        ].into_iter().enumerate().map(|(n, (id, parent, body))| Tweet {
            id: id.into(), full_text: format!("{name} {body}"),
            referenced_tweets: Vec::new(),
            created_at: format!("2025-02-0{}T12:00:00Z", n + 1).parse().unwrap(),
            in_reply_to_status_id: (!parent.is_empty()).then(|| parent.to_owned()),
            source: None, favorite_count: 0, retweet_count: 0, lang: None,
            in_reply_to_user_id: None, in_reply_to_screen_name: None, is_retweet: false,
            hashtags: vec![], user_mentions: vec![], urls: vec![], media: vec![],
        }).collect();
        storage.store_tweets(&rows).unwrap();
        if indexed {
            let engine = xf::SearchEngine::open(&index).unwrap();
            let mut writer = engine.writer(50_000_000).unwrap();
            engine.index_tweets(&mut writer, &rows).unwrap();
            engine.commit_for_storage(&mut writer, &storage).unwrap();
        }
        (db, index)
    };
    let one = source("one", true);
    let two = source("two", false);
    for (federated, offset, limit, expected) in [
        (false, "0", "2", vec![("one", vec![true, false, true])]),
        (true, "1", "2", vec![("two", vec![true, false, false]), ("one", vec![false, false, true])]),
    ] {
        let mut cmd = cargo_bin_cmd!("xf");
        cmd.env("XDG_CONFIG_HOME", dir.path());
        if federated {
            cmd.args(["search-all", "needle", "--source"]).arg(&one.0).arg(&one.1)
                .arg("--source").arg(&two.0).arg(&two.1);
        } else {
            cmd.arg("--db").arg(&one.0).arg("--index").arg(&one.1).args(["search", "needle"]);
        }
        let result = cmd.args(["--types", "tweet", "--context", "--mode", "lexical", "--sort", "date",
            "--offset", offset, "--limit", limit, "--format", "json"]).assert().success();
        let threads: Vec<Value> = serde_json::from_slice(&result.get_output().stdout).unwrap();
        assert_eq!(threads.len(), expected.len());
        for (thread, (account, flags)) in threads.iter().zip(expected) {
            assert_eq!(thread["thread_id"], "outside");
            let messages = thread["messages"].as_array().unwrap();
            assert_eq!(messages.len(), 3);
            for ((message, id), matched) in messages.iter().zip(["11", "12", "13"]).zip(flags) {
                assert_eq!(message["id"], id);
                assert!(message["tweet"]["full_text"].as_str().unwrap().starts_with(account));
                assert_eq!(message["is_match"], matched);
            }
        }
    }
}
