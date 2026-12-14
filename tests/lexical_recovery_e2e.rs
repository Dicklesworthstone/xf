//! Recover the lexical index using retained `SQLite` data without an archive export.

use anyhow::{Context, Result};
use assert_cmd::Command;
use assert_cmd::cargo::cargo_bin_cmd;
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use xf::embedder::Embedder;
use xf::hash_embedder::HashEmbedder;
use xf::model::{ArchiveInfo, Bookmark, DirectMessage, DmConversation, GrokMessage, Like, Tweet};
use xf::{SearchEngine, SearchResult, Storage};

fn sample_tweet(id: &str, text: &str) -> Tweet {
    Tweet {
        id: id.into(),
        referenced_tweets: Vec::new(),
        created_at: "2025-01-01T00:00:00Z".parse().unwrap(),
        full_text: text.into(),
        source: None,
        favorite_count: 0,
        retweet_count: 0,
        lang: None,
        in_reply_to_status_id: None,
        in_reply_to_user_id: None,
        in_reply_to_screen_name: None,
        is_retweet: false,
        hashtags: Vec::new(),
        user_mentions: Vec::new(),
        urls: Vec::new(),
        media: Vec::new(),
    }
}

fn stored_archive(path: &Path, account_id: &str, tweet: &Tweet) -> Result<Storage> {
    let mut storage = Storage::open(path)?;
    storage.store_archive_info(&ArchiveInfo {
        account_id: account_id.into(),
        username: format!("user-{account_id}"),
        display_name: None,
        archive_size_bytes: 0,
        generation_date: tweet.created_at,
        is_partial: false,
    })?;
    storage.store_tweets(std::slice::from_ref(tweet))?;
    Ok(storage)
}

fn publish_tweets(storage: &mut Storage, path: &Path) -> Result<()> {
    let engine = SearchEngine::open(path)?;
    let mut writer = engine.writer(15_000_000)?;
    storage.with_archive_transaction(|storage| {
        engine.index_tweets(&mut writer, &storage.get_all_tweets(None)?)?;
        engine.commit_for_storage(&mut writer, storage)
    })
}

fn doctor_command(db: &Path, index: &Path) -> Command {
    let mut command = cargo_bin_cmd!("xf");
    command
        .env("XDG_CONFIG_HOME", db.with_extension("config"))
        .env("XF_DAEMON", "0")
        .env_remove("XF_MODEL")
        .env_remove("XF_DIMS")
        .arg("--db")
        .arg(db)
        .arg("--index")
        .arg(index)
        .args(["--quiet", "--format", "json", "doctor"]);
    command
}

fn doctor_report(db: &Path, index: &Path, fix: bool) -> Result<(std::process::Output, Value)> {
    let mut command = doctor_command(db, index);
    if fix {
        command.arg("--fix");
    }
    let output = command.output()?;
    let report = serde_json::from_slice(&output.stdout).with_context(|| {
        format!(
            "Invalid doctor JSON: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })?;
    Ok((output, report))
}

fn check<'a>(report: &'a Value, name: &str) -> &'a Value {
    report["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|check| check["name"] == name)
        .unwrap_or_else(|| panic!("Missing {name} check in {report}"))
}

fn result_keys(results: Vec<SearchResult>) -> BTreeSet<(String, String, String)> {
    results
        .into_iter()
        .map(|result| (result.result_type.to_string(), result.id, result.text))
        .collect()
}

fn fallback_command(db: &Path, index: &Path) -> Command {
    let mut command = cargo_bin_cmd!("xf");
    command
        .env("XDG_CONFIG_HOME", db.with_extension("config"))
        .env("XF_DAEMON", "0")
        .env_remove("XF_MODEL")
        .env_remove("XF_DIMS")
        .arg("--db")
        .arg(db)
        .arg("--index")
        .arg(index)
        .args(["--quiet", "--format", "json"]);
    command
}

#[test]
fn sqlite_fallback_keeps_cli_query_semantics_when_index_is_missing_or_stale() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let db = temp.path().join("archive.db");
    let index = temp.path().join("index");
    let mut storage = stored_archive(
        &db,
        "account-a",
        &sample_tweet("punctuated", "state-of-the-art archive search"),
    )?;
    storage.store_tweets(&[
        sample_tweet("rust", "rust async runtime"),
        sample_tweet("python", "python async runtime"),
        sample_tweet("both", "rust python comparison"),
    ])?;
    storage.store_likes(&[Like {
        tweet_id: "liked".into(),
        full_text: Some("python examples".into()),
        expanded_url: None,
    }])?;

    for stale in [false, true] {
        if stale {
            publish_tweets(&mut storage, &index)?;
            storage.store_tweets(&[sample_tweet("rust", "rust async runtime updated")])?;
            assert!(!SearchEngine::open(&index)?.is_current_for_storage(&storage)?);
        }
        for (query, expected) in [
            ("state-of-the-art", vec!["punctuated"]),
            ("rust python", vec!["both", "liked", "python", "rust"]),
            ("rust AND python", vec!["both"]),
            ("text:rus*", vec!["both", "rust"]),
            ("rust NOT python", vec!["rust"]),
            ("rust AND NOT python", vec![]),
            ("rust OR (-python)", vec!["both", "rust"]),
            ("\"async runtime\"", vec!["python", "rust"]),
            ("type:tweet AND text:python", vec!["both", "python"]),
        ] {
            let output = fallback_command(&db, &index)
                .args(["search", query, "--mode", "lexical", "--limit", "20"])
                .output()?;
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let results: Vec<SearchResult> = serde_json::from_slice(&output.stdout)?;
            let ids: BTreeSet<_> = results.iter().map(|hit| hit.id.as_str()).collect();
            assert_eq!(
                ids,
                expected.into_iter().collect::<BTreeSet<_>>(),
                "stale={stale}, {query}"
            );
        }
        for query in ["unknown:rust", "rust OR", "text:ru*st", "rust AND \"\""] {
            let output = fallback_command(&db, &index)
                .args(["search", query, "--mode", "lexical"])
                .output()?;
            assert!(!output.status.success(), "{query}");
            assert!(
                output.stdout.is_empty(),
                "Failed search must not publish results"
            );
            let error = String::from_utf8_lossy(&output.stderr);
            assert!(error.contains("query"), "{error}");
        }
    }
    Ok(())
}

#[test]
fn explicit_hybrid_queries_preserve_lexical_membership_with_both_backends() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let db = temp.path().join("archive.db");
    let index = temp.path().join("index");
    let missing = temp.path().join("missing-index");
    let mut storage = Storage::open(&db)?;
    let tweets = [
        sample_tweet("shared", "python async reference"),
        sample_tweet("excluded", "python snake reference"),
        sample_tweet("lexical", "python async examples"),
    ];
    let likes = [Like {
        tweet_id: "shared".into(),
        full_text: Some("python snake samples".into()),
        expanded_url: None,
    }];
    storage.store_tweets(&tweets)?;
    storage.store_likes(&likes)?;
    let engine = SearchEngine::open(&index)?;
    let mut writer = engine.writer(15_000_000)?;
    engine.index_tweets(&mut writer, &tweets)?;
    engine.index_likes(&mut writer, &likes)?;
    engine.commit_for_storage(&mut writer, &storage)?;
    drop(writer);

    // The excluded documents are the strongest vector hits. One shares the
    // eligible tweet's ID, and a second eligible tweet has no embedding.
    let embedder = HashEmbedder::default();
    let vector = embedder.embed_query("python NOT snake")?;
    let opposite: Vec<_> = vector.iter().map(|v| -v).collect();
    for slot in ["default", "fast", "quality"] {
        storage.store_embedding_with_model("shared", "tweet", &opposite, None, slot)?;
        storage.store_embedding_with_model("shared", "like", &vector, None, slot)?;
        storage.store_embedding_with_model("excluded", "tweet", &vector, None, slot)?;
        storage.set_embedding_model(slot, embedder.model_name())?;
    }
    storage.set_primary_embedding_model_id("default")?;

    for path in [&index, &missing] {
        for mode in [
            &["--mode", "hybrid"][..],
            &["--mode", "two-tier"],
            &["--fast-only"],
            &["--quality-only"],
        ] {
            let search = |query: &str, extra: &[&str]| -> Result<Vec<SearchResult>> {
                let output = fallback_command(&db, path)
                    .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "30000")
                    .args(["search", query, "--no-daemon"])
                    .args(mode)
                    .args(extra)
                    .output()?;
                assert!(
                    output.status.success(),
                    "{mode:?} {query}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                Ok(serde_json::from_slice(&output.stdout)?)
            };
            for query in [
                "python NOT snake",
                r#""python async""#,
                "type:tweet AND asyn*",
            ] {
                let rows = search(query, &[])?;
                assert_eq!(rows.len(), 2, "{mode:?} {query} {path:?}");
                assert!(
                    rows.iter()
                        .all(|r| r.result_type == xf::SearchResultType::Tweet)
                );
                assert_eq!(
                    rows.iter().map(|r| r.id.as_str()).collect::<BTreeSet<_>>(),
                    BTreeSet::from(["shared", "lexical"])
                );
            }
            assert!(search("python NOT snake", &["--offset", "2"])?.is_empty());
            assert!(search("async AND snake", &[])?.is_empty());
            assert_eq!(search("ordinary unseen prompt", &[])?.len(), 3);
        }
    }
    Ok(())
}

#[test]
fn sqlite_fallback_shell_uses_the_same_boolean_and_punctuation_queries() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let db = temp.path().join("archive.db");
    let index = temp.path().join("missing-index");
    let mut storage = stored_archive(
        &db,
        "account-a",
        &sample_tweet("punctuated", "state-of-the-art archive search"),
    )?;
    storage.store_tweets(&[
        sample_tweet("python", "python reference"),
        sample_tweet("unrelated", "rust reference"),
    ])?;
    let output = fallback_command(&db, &index)
        .args(["shell", "--no-history", "--page-size", "1"])
        .write_stdin("mode lexical\nsearch state-of-the-art OR python\nexport jsonl\nquit\n")
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout)?;
    let exported: BTreeSet<_> = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<SearchResult>(line).ok())
        .map(|result| result.id)
        .collect();
    assert_eq!(
        exported,
        BTreeSet::from(["punctuated".into(), "python".into()]),
        "{stdout}"
    );
    Ok(())
}

#[test]
fn doctor_rebuilds_a_missing_index_from_all_retained_document_types() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let db = temp.path().join("archive.db");
    let index = temp.path().join("missing-index");
    let tweet = sample_tweet("tweet", "retainedtweet");
    let mut storage = stored_archive(&db, "account-a", &tweet)?;
    storage.store_likes(&[Like {
        tweet_id: "liked".into(),
        full_text: Some("retainedlike".into()),
        expanded_url: None,
    }])?;
    storage.store_dm_conversations(&[DmConversation {
        conversation_id: "a-b".into(),
        // One conversation spans multiple recovery batches.
        messages: (0..513)
            .map(|i| DirectMessage {
                id: format!("message-{i}"),
                conversation_id: "a-b".into(),
                sender_id: "a".into(),
                recipient_id: "b".into(),
                text: format!("retaineddm message {i}"),
                created_at: tweet.created_at,
                urls: Vec::new(),
                media_urls: Vec::new(),
                media_paths: Default::default(),
            })
            .collect(),
    }])?;
    storage.store_grok_messages(&[GrokMessage {
        chat_id: "chat".into(),
        message: "retainedgrok".into(),
        sender: "user".into(),
        created_at: tweet.created_at,
        grok_mode: None,
    }])?;
    storage.store_bookmarks(&[Bookmark {
        tweet_id: "saved".into(),
        full_text: Some("retainedbookmark".into()),
    }])?;
    // Old archives can have SQL NULL instead of the serialized empty arrays.
    storage.connection().execute_batch(
        "UPDATE tweets SET hashtags_json = NULL, mentions_json = NULL, urls_json = NULL, media_json = NULL;
         UPDATE direct_messages SET urls_json = NULL, media_urls_json = NULL;",
    )?;
    let exported = fallback_command(&db, &index)
        .args(["export", "all", "--limit", "1"])
        .output()?;
    assert!(
        exported.status.success(),
        "{}",
        String::from_utf8_lossy(&exported.stderr)
    );
    let archive: Value = serde_json::from_slice(&exported.stdout)?;
    assert_eq!(archive["tweets"][0]["id"], "tweet");
    for field in ["hashtags", "user_mentions", "urls", "media"] {
        assert_eq!(archive["tweets"][0][field], serde_json::json!([]));
    }
    for field in ["urls", "media_urls"] {
        assert_eq!(archive["dms"][0][field], serde_json::json!([]));
    }

    let generation = storage.lexical_generation()?;
    let expected = result_keys(storage.search_fts("", None, 600)?);
    assert_eq!(expected.len(), 517);

    // A read-only diagnosis must not create the missing index.
    let (output, report) = doctor_report(&db, &index, false)?;
    assert!(output.status.success(), "{report}");
    assert_eq!(check(&report, "Index Directory")["status"], "warning");
    assert!(!index.exists());

    let (output, report) = doctor_report(&db, &index, true)?;
    assert!(output.status.success(), "{report}");
    assert_eq!(check(&report, "Auto-fix (Lexical index)")["status"], "pass");
    assert_eq!(check(&report, "Source Consistency")["status"], "pass");
    let engine = SearchEngine::open(&index)?;
    assert_eq!(engine.doc_count(), 517);
    assert_eq!(engine.account_id()?.as_deref(), Some("account-a"));
    assert!(engine.is_current_for_storage(&storage)?);
    assert_eq!(result_keys(engine.search("", None, 600)?), expected);
    assert_eq!(storage.lexical_generation()?, generation);

    // Repeating the repair leaves an already-current commit untouched.
    let metadata = fs::read(index.join("meta.json"))?;
    let (output, report) = doctor_report(&db, &index, true)?;
    assert!(output.status.success(), "{report}");
    assert_eq!(check(&report, "Source Consistency")["status"], "pass");
    assert_eq!(fs::read(index.join("meta.json"))?, metadata);
    assert!(
        !report["checks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| { item["name"] == "Auto-fix (Lexical index)" })
    );
    Ok(())
}

#[test]
fn doctor_detects_and_repairs_same_count_stale_source_generation() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let db = temp.path().join("archive.db");
    let index = temp.path().join("index");
    let original = sample_tweet("tweet", "oldbodymarker");
    let mut storage = stored_archive(&db, "account-a", &original)?;
    publish_tweets(&mut storage, &index)?;
    let revised = Tweet {
        full_text: "newbodymarker".into(),
        favorite_count: 42,
        ..original
    };
    storage.store_tweets(std::slice::from_ref(&revised))?;
    let engine = SearchEngine::open(&index)?;
    assert_eq!(engine.doc_count(), 1);
    assert_eq!(storage.indexable_document_count()?, 1);
    assert!(!engine.is_current_for_storage(&storage)?);

    let (output, report) = doctor_report(&db, &index, false)?;
    assert!(output.status.success(), "{report}");
    assert_eq!(check(&report, "Document Count")["status"], "pass");
    assert_eq!(check(&report, "Source Consistency")["status"], "warning");
    assert!(
        check(&report, "Source Consistency")["suggestion"]
            .as_str()
            .unwrap()
            .contains("doctor --fix")
    );
    assert_eq!(engine.search("oldbodymarker", None, 10)?.len(), 1);

    let (output, report) = doctor_report(&db, &index, true)?;
    assert!(output.status.success(), "{report}");
    assert_eq!(check(&report, "Auto-fix (Lexical index)")["status"], "pass");
    assert_eq!(check(&report, "Source Consistency")["status"], "pass");
    engine.reload()?;
    assert!(engine.is_current_for_storage(&storage)?);
    assert_eq!(
        engine.search("newbodymarker", None, 10)?[0].text,
        revised.full_text
    );
    assert!(engine.search("oldbodymarker", None, 10)?.is_empty());
    Ok(())
}

#[test]
fn doctor_repairs_wrong_document_count_even_with_current_source_generation() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let db = temp.path().join("archive.db");
    let index = temp.path().join("index");
    let tweet = sample_tweet("tweet", "retainedbody");
    let mut storage = stored_archive(&db, "account-a", &tweet)?;
    let engine = SearchEngine::open(&index)?;
    let mut writer = engine.writer(15_000_000)?;
    storage.with_archive_transaction(|storage| engine.commit_for_storage(&mut writer, storage))?;
    drop(writer);
    assert!(engine.is_current_for_storage(&storage)?);
    assert_eq!(engine.doc_count(), 0);

    let (output, report) = doctor_report(&db, &index, true)?;
    assert!(output.status.success(), "{report}");
    assert_eq!(check(&report, "Auto-fix (Lexical index)")["status"], "pass");
    engine.reload()?;
    assert_eq!(engine.doc_count(), 1);
    assert_eq!(engine.search("retainedbody", None, 10)?[0].id, "tweet");
    Ok(())
}

#[test]
fn doctor_refuses_a_different_accounts_index_without_overwriting_its_caches() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let db = temp.path().join("archive-a.db");
    let other_db = temp.path().join("archive-b.db");
    let index = temp.path().join("foreign-index");
    let storage = stored_archive(&db, "account-a", &sample_tweet("a", "source-a"))?;
    let embedder = HashEmbedder::default();
    storage.store_embedding("a", "tweet", &embedder.embed("source-a")?, None)?;
    storage.set_embedding_model("default", embedder.model_name())?;
    let mut other = stored_archive(&other_db, "account-b", &sample_tweet("b", "source-b"))?;
    publish_tweets(&mut other, &index)?;
    let vector_marker = b"foreign-vector-cache";
    fs::write(index.join("vector.idx"), vector_marker)?;
    let metadata = fs::read(index.join("meta.json"))?;
    let generation = storage.lexical_generation()?;

    for fix in [false, true] {
        let (output, report) = doctor_report(&db, &index, fix)?;
        assert!(!output.status.success(), "{report}");
        assert_eq!(check(&report, "Source Consistency")["status"], "error");
        if fix {
            assert_eq!(
                check(&report, "Auto-fix (Lexical index)")["status"],
                "error"
            );
            assert!(
                !report["checks"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|item| { item["message"] == "No structural issues detected" })
            );
        }
        assert_eq!(fs::read(index.join("meta.json"))?, metadata);
        assert_eq!(fs::read(index.join("vector.idx"))?, vector_marker);
        assert_eq!(storage.lexical_generation()?, generation);
        let engine = SearchEngine::open(&index)?;
        assert_eq!(engine.account_id()?.as_deref(), Some("account-b"));
        assert!(engine.is_current_for_storage(&other)?);
        assert_eq!(engine.search("", None, 10)?[0].id, "b");
    }
    Ok(())
}
