//! Integration tests for xf.
//!
//! These tests verify end-to-end functionality including:
//! - Archive parsing and indexing
//! - Search across different data types
//! - CLI command execution

use chrono::Utc;
use std::path::PathBuf;
use tempfile::TempDir;
use xf::{model::*, parser::ArchiveParser, search::SearchEngine, storage::Storage};

/// Create a test archive directory structure
fn create_test_archive(dir: &TempDir) -> PathBuf {
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();

    // Create tweets.js
    let tweets_content = r#"window.YTD.tweets.part0 = [
        {
            "tweet": {
                "id_str": "1234567890",
                "created_at": "Wed Jan 08 12:00:00 +0000 2025",
                "full_text": "Hello world! This is my first test tweet about Rust programming.",
                "source": "<a href=\"https://x.com\">X Web App</a>",
                "favorite_count": "42",
                "retweet_count": "7",
                "lang": "en",
                "entities": {
                    "hashtags": [{"text": "rust"}, {"text": "programming"}],
                    "user_mentions": [],
                    "urls": []
                }
            }
        },
        {
            "tweet": {
                "id_str": "1234567891",
                "created_at": "Thu Jan 09 14:30:00 +0000 2025",
                "full_text": "Learning about Tantivy search engine. It's incredibly fast!",
                "source": "<a href=\"https://x.com\">X Web App</a>",
                "favorite_count": "100",
                "retweet_count": "25",
                "lang": "en",
                "entities": {
                    "hashtags": [{"text": "search"}, {"text": "tantivy"}],
                    "user_mentions": [],
                    "urls": []
                }
            }
        }
    ]"#;
    std::fs::write(data_dir.join("tweets.js"), tweets_content).unwrap();

    // Create like.js
    let likes_content = r#"window.YTD.like.part0 = [
        {
            "like": {
                "tweetId": "9876543210",
                "fullText": "Great article about database optimization techniques",
                "expandedUrl": "https://example.com/article"
            }
        }
    ]"#;
    std::fs::write(data_dir.join("like.js"), likes_content).unwrap();

    // Create follower.js
    let followers_content = r#"window.YTD.follower.part0 = [
        {"follower": {"accountId": "111", "userLink": "https://x.com/user111"}},
        {"follower": {"accountId": "222", "userLink": "https://x.com/user222"}}
    ]"#;
    std::fs::write(data_dir.join("follower.js"), followers_content).unwrap();

    // Create following.js
    let following_content = r#"window.YTD.following.part0 = [
        {"following": {"accountId": "333", "userLink": "https://x.com/user333"}}
    ]"#;
    std::fs::write(data_dir.join("following.js"), following_content).unwrap();

    dir.path().to_path_buf()
}

#[test]
fn test_full_indexing_pipeline() {
    let temp_dir = TempDir::new().unwrap();
    let archive_path = create_test_archive(&temp_dir);

    // Parse archive
    let parser = ArchiveParser::new(&archive_path);

    // Parse tweets
    let tweets = parser.parse_tweets().unwrap();
    assert_eq!(tweets.len(), 2);
    assert_eq!(tweets[0].id, "1234567890");
    assert!(tweets[0].full_text.contains("Rust programming"));

    // Parse likes
    let likes = parser.parse_likes().unwrap();
    assert_eq!(likes.len(), 1);
    assert!(likes[0].full_text.as_ref().unwrap().contains("database"));

    // Parse followers
    let followers = parser.parse_followers().unwrap();
    assert_eq!(followers.len(), 2);

    // Parse following
    let following = parser.parse_following().unwrap();
    assert_eq!(following.len(), 1);
}

#[test]
fn circle_only_archive_passes_doctor_and_indexes_a_numbered_part() -> anyhow::Result<()> {
    use xf::doctor::{CheckStatus, validate_archive};

    let dir = TempDir::new()?;
    let data = dir.path().join("data");
    std::fs::create_dir(&data)?;
    std::fs::write(
        data.join("twitter-circle-tweet-part3.js"),
        r#"window.YTD.twitter_circle_tweet.part3 = [{"tweet":{
            "id":"9007199254740993","created_at":"Fri Jan 09 15:12:21 +0000 2026",
            "full_text":"Only the Circle collection contains phosphorescence."
        }}]"#,
    )?;
    let checks = validate_archive(dir.path())?;
    assert!(checks.iter().all(|check| check.status != CheckStatus::Error));

    let tweets = ArchiveParser::new(dir.path()).parse_tweets()?;
    let mut storage = Storage::open_memory()?;
    storage.store_tweets(&tweets)?;
    let fts = storage.search_tweets("phosphorescence", 10)?;
    assert_eq!(fts.len(), 1);
    assert_eq!(fts[0].id, "9007199254740993");

    let search = SearchEngine::open_memory()?;
    let mut writer = search.writer(15_000_000)?;
    search.index_tweets(&mut writer, &tweets)?;
    writer.commit()?;
    search.reload()?;
    let lexical = search.search("phosphorescence", None, 10)?;
    assert_eq!(lexical.len(), 1);
    assert_eq!(lexical[0].id, fts[0].id);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn attachment_descriptions_are_searchable_without_changing_archived_bodies() -> anyhow::Result<()> {
    use std::path::Path;
    use std::process::Command;

    let dir = TempDir::new()?;
    let data = dir.path().join("archive/data");
    std::fs::create_dir_all(&data)?;
    std::fs::write(
        data.join("manifest.js"),
        r#"window.YTD.manifest = {"userInfo":{"accountId":"1","userName":"test"}};"#,
    )?;
    let body = "Photograph from our visit.";
    let id = "9007199254740993";
    let write_archive = |description: &str| -> anyhow::Result<()> {
        let tweets = serde_json::json!([
            {"tweet": {
                "id_str": id,
                "created_at": "Fri Jan 09 15:12:21 +0000 2026",
                "full_text": body,
                "extended_entities": {"media": [{
                    "id_str": "9007199254740995",
                    "type": "photo",
                    "media_url_https": "https://pbs.twimg.com/media/archived.jpg",
                    "ext_alt_text": description
                }]}
            }},
            {"tweet": {
                "id_str": "9007199254740992",
                "created_at": "Fri Jan 09 15:12:20 +0000 2026",
                "full_text": "Coffee and pastries at the bakery."
            }}
        ]);
        std::fs::write(
            data.join("tweets.js"),
            format!("window.YTD.tweets.part0 = {tweets};"),
        )?;
        Ok(())
    };
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let missing_index = dir.path().join("missing-index");
    let command = |index_path: &Path| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_xf"));
        cmd.env("XDG_CONFIG_HOME", dir.path().join("config"))
            .env("XF_DAEMON", "0")
            .env_remove("XF_MODEL")
            .env_remove("XF_DIMS")
            .arg("--db")
            .arg(&db)
            .arg("--index")
            .arg(index_path)
            .args(["--format", "json", "--quiet"]);
        cmd
    };
    let index_archive = |embeddings: bool| -> anyhow::Result<()> {
        let mut cmd = command(&index);
        cmd.arg("index").arg(dir.path().join("archive"));
        if embeddings {
            cmd.args([
                "--sync-embeddings",
                "--model",
                "hash",
                "--dimensions",
                "128",
            ]);
        } else {
            cmd.arg("--no-embeddings");
        }
        let result = cmd.output()?;
        anyhow::ensure!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        Ok(())
    };
    let search =
        |index_path: &Path, query: &str, mode: &str| -> anyhow::Result<Vec<serde_json::Value>> {
            let result = command(index_path)
                .args([
                    "search",
                    query,
                    "--mode",
                    mode,
                    "--types",
                    "tweet",
                    "--limit",
                    "1",
                    "--no-daemon",
                ])
                .output()?;
            anyhow::ensure!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            Ok(serde_json::from_slice(&result.stdout)?)
        };

    let original_alt = "A bioluminescent axolotl swimming under ultraviolet light.";
    write_archive(original_alt)?;
    index_archive(true)?;
    for path in [&index, &missing_index] {
        for mode in ["lexical", "semantic", "hybrid"] {
            let hits = search(path, "axolotl", mode)?;
            assert_eq!(hits.len(), 1, "{mode} at {}", path.display());
            assert_eq!(hits[0]["id"], id);
            let text = hits[0]["text"].as_str().unwrap();
            assert!(text.contains(body) && text.contains(original_alt));
            assert_eq!(hits[0]["metadata"]["media"][0]["alt_text"], original_alt);
        }
    }
    let exported = command(&index).args(["export", "tweets"]).output()?;
    anyhow::ensure!(exported.status.success());
    let tweets: Vec<Tweet> = serde_json::from_slice(&exported.stdout)?;
    let original = tweets.iter().find(|tweet| tweet.id == id).unwrap();
    assert_eq!(original.full_text, body);
    assert_eq!(original.media[0].alt_text.as_deref(), Some(original_alt));

    let updated_alt = "A violet orchid growing on a mossy branch.";
    write_archive(updated_alt)?;
    index_archive(false)?;
    let storage = Storage::open_existing(&db)?;
    assert!(storage.get_embedding(id, "tweet")?.is_none());
    assert_eq!(storage.get_tweet(id)?.unwrap().full_text, body);
    drop(storage);
    for path in [&index, &missing_index] {
        assert!(search(path, "axolotl", "lexical")?.is_empty());
        let hits = search(path, "orchid", "lexical")?;
        assert_eq!(hits[0]["id"], id);
        assert!(hits[0]["text"].as_str().unwrap().contains(updated_alt));
    }
    index_archive(true)?;
    for path in [&index, &missing_index] {
        let hits = search(path, "orchid", "semantic")?;
        assert_eq!(hits[0]["id"], id);
        assert!(hits[0]["text"].as_str().unwrap().contains(updated_alt));
    }
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn long_form_note_tail_reaches_lexical_and_chunked_vector_search() -> anyhow::Result<()> {
    use xf::canonicalize::canonicalize_for_embedding;
    use xf::embedder::{Embedder, dot_product};
    use xf::hash_embedder::HashEmbedder;
    use xf::vector::InMemoryVectorIndex;

    let dir = TempDir::new()?;
    let data = dir.path().join("data");
    std::fs::create_dir(&data)?;
    let prefix = "Archive research & results from https://example.org/report";
    let preview = "Archive research &amp; results from https://t.co/archive…";
    let destination = "https://observatory.example/heliospectrograph";
    let full_text = format!(
        "{prefix}. {} Final discovery: orbital telescope spectroscopy 🔭 https://t.co/note-tail",
        "Background discussion of Rust archive preservation. ".repeat(150)
    );
    let posts = serde_json::json!([{"tweet":{
        "id_str":"9007199254740993123", "created_at":"Fri Jan 09 15:12:21 +0000 2026",
        "full_text":preview, "favorite_count":"42", "retweet_count":"7",
        "entities":{"urls":[{"url":"https://t.co/archive","expanded_url":"https://example.org/report"}]},
        "in_reply_to_status_id_str":"9007199254740993000"
    }}]);
    let notes = serde_json::json!([{"noteTweet":{
        "noteTweetId":"a-separate-note-identity", "createdAt":"2026-01-09T15:12:21.123Z",
        "core":{"text":full_text,"urls":[
            {"shortUrl":"https://t.co/note-tail","expandedUrl":destination}
        ]}
    }}]);
    std::fs::write(
        data.join("tweets.js"),
        format!("window.YTD.tweets.part0 = {posts};"),
    )?;
    std::fs::write(
        data.join("note-tweet-part1.js"),
        format!("window.YTD.note_tweet.part1 = {notes};"),
    )?;
    let tweets = ArchiveParser::new(dir.path()).parse_tweets()?;
    assert_eq!(tweets.len(), 1);
    assert_eq!(tweets[0].full_text, full_text);
    assert!(tweets[0].urls.iter().any(|url| {
        url.url == "https://t.co/note-tail" && url.expanded_url.as_deref() == Some(destination)
    }));

    let mut storage = Storage::open_memory()?;
    storage.store_tweets(&tweets)?;
    let stored = storage.get_tweet("9007199254740993123")?.unwrap();
    assert_eq!(stored.full_text, full_text);
    assert_eq!(stored.favorite_count, 42);
    assert_eq!(
        stored.in_reply_to_status_id.as_deref(),
        Some("9007199254740993000")
    );
    for term in ["spectroscopy", "heliospectrograph"] {
        let fts_hits = storage.search_tweets(term, 10)?;
        assert_eq!(fts_hits.len(), 1);
        assert_eq!(fts_hits[0].id, stored.id);
    }

    let search = SearchEngine::open_memory()?;
    let mut writer = search.writer(15_000_000)?;
    search.index_tweets(&mut writer, &tweets)?;
    writer.commit()?;
    search.reload()?;
    for term in ["spectroscopy", "heliospectrograph"] {
        let lexical_hits = search.search(term, None, 10)?;
        assert_eq!(lexical_hits.len(), 1);
        assert_eq!(lexical_hits[0].id, stored.id);
        assert_eq!(lexical_hits[0].text, stored.searchable_text().as_ref());
    }
    // Search enrichment must not rewrite the archived body in record exports.
    let exported = serde_json::to_value(&stored)?;
    assert_eq!(exported["full_text"], full_text);
    assert!(!stored.full_text.contains(destination));

    xf::generate_embeddings_with_config(
        &storage,
        &xf::EmbeddingConfig {
            show_progress: false,
            model: Some("hash-fnv1a-384".to_owned()),
            ..xf::EmbeddingConfig::default()
        },
    )?;
    xf::generate_embeddings_with_config(
        &storage,
        &xf::EmbeddingConfig {
            show_progress: false,
            two_tier: true,
            fast_model: Some("hash".into()),
            quality_model: Some("hash".into()),
            ..xf::EmbeddingConfig::default()
        },
    )?;
    let embedder = HashEmbedder::default();
    let query = embedder.embed("orbital telescope spectroscopy")?;
    let old_vector = embedder.embed(&canonicalize_for_embedding(preview))?;
    for slot in ["default", "fast", "quality"] {
        assert!(
            storage.embedding_count_for_model(slot)? > 1,
            "the restored body must produce multiple chunks in {slot}"
        );
        let end: i64 = storage.connection().query_row(
            "SELECT max(chunk_end) FROM embeddings
             WHERE doc_id = ?1 AND doc_type = 'tweet' AND model_id = ?2",
            rusqlite::params![stored.id, slot],
            |row| row.get(0),
        )?;
        // The appended destination lies beyond the original body. The actual
        // stored manifest must cover it in every embedding slot.
        assert_eq!(usize::try_from(end)?, stored.searchable_text().len());
        assert!(usize::try_from(end)? > stored.full_text.len());
        let vectors = InMemoryVectorIndex::load_from_storage_for_model(&storage, slot)?;
        let hits = vectors.search_top_k(&query, 10, Some(&["tweet"]));
        assert_eq!(
            hits.len(),
            1,
            "chunks must still resolve to one original status in {slot}"
        );
        assert_eq!(hits[0].doc_id, stored.id);
        // The hash model measures lexical overlap. Tail coverage must improve
        // on indexing only the preview, without any model download.
        assert!(hits[0].score > dot_product(&query, &old_vector));
    }
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn archived_quote_and_retweet_tails_reach_every_retrieval_path() -> anyhow::Result<()> {
    use xf::canonicalize::canonicalize_for_embedding;
    use xf::embedder::{Embedder, dot_product};
    use xf::hash_embedder::HashEmbedder;
    use xf::search::DocLookup;
    use xf::vector::InMemoryVectorIndex;

    let dir = TempDir::new()?;
    let data = dir.path().join("data");
    std::fs::create_dir(&data)?;
    let cases = [
        (
            "9007199254740993123",
            "quoted_status",
            "9007199254740993001",
            "My archived commentary https://t.co/quote",
            "quasar violet ephemeris",
            "ephemeris",
            "https://observatory.example/quotearchivepath",
            "A spectroheliograph mounted beside the observatory.",
            "spectroheliograph",
        ),
        (
            "9007199254740993124",
            "retweeted_status",
            "9007199254740993002",
            "RT @researcher: An archived report…",
            "coral lagoon bioluminescence",
            "bioluminescence",
            "https://marine.example/retweetarchivepath",
            "A reef illuminated by noctilucent organisms.",
            "noctilucent",
        ),
    ];
    let mut posts = serde_json::Value::Array(Vec::new());
    for (id, key, reference_id, body, query, _, destination, description, _) in cases {
        let mut record = serde_json::json!({"tweet":{
            "id_str":id, "created_at":"Fri Jan 09 15:12:21 +0000 2026",
            "full_text":body, "favorite_count":"42", "retweet_count":"7"
        }});
        record["tweet"][key] = serde_json::json!({
            "id_str":reference_id, "created_at":"Thu Jan 08 15:12:21 +0000 2026",
            "full_text":format!("{}{}", "Archived research background with repeatable observations. ".repeat(150), format!("{query}. ").repeat(12)),
            "user":{"id_str":"9007199254740993000", "screen_name":"researcher", "name":"Archived Researcher"},
            "entities":{"urls":[{"url":"https://t.co/research", "expanded_url":destination}]},
            "extended_entities":{"media":[{
                "id_str":format!("{reference_id}-photo"), "type":"photo",
                "media_url_https":"https://example.org/research.jpg", "ext_alt_text":description
            }]}
        });
        posts.as_array_mut().unwrap().push(record);
    }
    let write_posts = |posts: &serde_json::Value| -> anyhow::Result<()> {
        std::fs::write(
            data.join("tweets.js"),
            format!("window.YTD.tweets.part0 = {posts};"),
        )?;
        Ok(())
    };
    write_posts(&posts)?;
    let parsed = ArchiveParser::new(dir.path()).parse_tweet_archive()?;
    assert_eq!(parsed.tweets.len(), 2);
    let mut storage = Storage::open_memory()?;
    let tweets = storage.store_changed_tweet_archive(parsed)?;
    assert_eq!(tweets.len(), 2);
    assert_eq!(storage.indexable_document_count()?, 2);
    let search = SearchEngine::open_memory()?;
    let mut writer = search.writer(15_000_000)?;
    search.index_tweets(&mut writer, &tweets)?;
    search.commit_for_storage(&mut writer, &storage)?;
    assert_eq!(search.doc_count(), 2);

    for (id, key, reference_id, body, _, term, destination, _, description_term) in cases {
        let stored = storage.get_tweet(id)?.unwrap();
        assert_eq!(stored.full_text, body);
        assert_eq!(stored.favorite_count, 42);
        assert_eq!(stored.retweet_count, 7);
        assert_eq!(stored.is_retweet, key == "retweeted_status");
        assert_eq!(stored.referenced_tweets.len(), 1);
        assert_eq!(stored.referenced_tweets[0].id, reference_id);
        assert_eq!(
            stored.referenced_tweets[0]
                .author.as_ref().unwrap().screen_name.as_deref(),
            Some("researcher")
        );
        assert!(storage.get_tweet(reference_id)?.is_none());
        let exported = serde_json::to_value(&stored)?;
        assert_eq!(exported["id"], id);
        assert_eq!(exported["full_text"], body);
        assert!(exported["referenced_tweets"][0]["full_text"].as_str().unwrap().contains(term));
        let lookup = [DocLookup::with_type(id, "tweet")];
        let hydrated = storage.get_search_results_by_ids(&lookup)?;
        let hydrated = hydrated[0].as_ref().unwrap();
        for query in [term, destination.rsplit('/').next().unwrap(), description_term] {
            let raw = storage.search_tweets(query, 10)?;
            assert_eq!(raw.len(), 1, "raw FTS: {query}");
            assert_eq!(raw[0].id, id);
            assert_eq!(raw[0].full_text, body);
            for hits in [storage.search_fts(query, None, 10)?, search.search(query, None, 10)?] {
                assert_eq!(hits.len(), 1, "{query}");
                assert_eq!(hits[0].id, id);
                assert_eq!(hits[0].text, stored.searchable_text().as_ref());
                assert_eq!(hits[0].text, hydrated.text);
                assert_eq!(hits[0].metadata["referenced_tweets"], exported["referenced_tweets"]);
                assert_eq!(hits[0].metadata["referenced_tweets"], hydrated.metadata["referenced_tweets"]);
            }
        }
    }

    let generate_all = |storage: &Storage| -> anyhow::Result<()> {
        xf::generate_embeddings_with_config(storage, &xf::EmbeddingConfig {
            show_progress: false, model: Some("hash-fnv1a-384".into()),
            ..xf::EmbeddingConfig::default()
        })?;
        xf::generate_embeddings_with_config(storage, &xf::EmbeddingConfig {
            show_progress: false, two_tier: true,
            fast_model: Some("hash".into()), quality_model: Some("hash".into()),
            ..xf::EmbeddingConfig::default()
        })?;
        Ok(())
    };
    generate_all(&storage)?;
    let embedder = HashEmbedder::default();
    let source_generation = storage.lexical_generation()?;
    let mut generations = Vec::new();
    for slot in ["default", "fast", "quality"] {
        generations.push((slot, storage.get_embedding_generation(slot)?));
        let vectors = InMemoryVectorIndex::load_from_storage_for_model(&storage, slot)?;
        for (id, _, _, body, query, _, _, _, _) in cases {
            let stored = storage.get_tweet(id)?.unwrap();
            let (count, end): (i64, i64) = storage.connection().query_row(
                "SELECT count(*), max(chunk_end) FROM embeddings
                 WHERE doc_id = ?1 AND doc_type = 'tweet' AND model_id = ?2",
                rusqlite::params![id, slot],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            assert!(count > 1, "referenced body must be chunked in {slot}");
            assert_eq!(usize::try_from(end)?, stored.searchable_text().len());
            let query = embedder.embed(query)?;
            let hits = vectors.search_top_k(&query, 10, Some(&["tweet"]));
            assert_eq!(hits.len(), 2, "chunks collapse to the two outer statuses");
            assert_eq!(hits[0].doc_id, id, "nested-only tail must rank its outer status in {slot}");
            let original = embedder.embed(&canonicalize_for_embedding(body))?;
            assert!(hits[0].score > dot_product(&query, &original));
        }
    }

    // A sparse export is the same revision: keep nested evidence and avoid
    // invalidating either the lexical index or any completed embedding slot.
    let mut sparse = posts.clone();
    for record in sparse.as_array_mut().unwrap() {
        let tweet = record["tweet"].as_object_mut().unwrap();
        tweet.remove("quoted_status");
        tweet.remove("retweeted_status");
    }
    write_posts(&sparse)?;
    assert!(storage.store_changed_tweet_archive(
        ArchiveParser::new(dir.path()).parse_tweet_archive()?
    )?.is_empty());
    generate_all(&storage)?;
    assert_eq!(storage.lexical_generation()?, source_generation);
    for (slot, generation) in &generations {
        assert_eq!(&storage.get_embedding_generation(slot)?, generation);
    }
    assert_eq!(storage.search_tweets("ephemeris", 10)?.len(), 1);
    assert_eq!(storage.search_tweets("bioluminescence", 10)?.len(), 1);

    // A supplied new body for the same reference is authoritative. Old tail
    // terms and vectors must disappear even though the outer body is unchanged.
    let replacement = "replacement magnetar astrometry";
    posts[0]["tweet"]["quoted_status"]["full_text"] = serde_json::json!(replacement);
    write_posts(&posts)?;
    let changed = storage.store_changed_tweet_archive(
        ArchiveParser::new(dir.path()).parse_tweet_archive()?
    )?;
    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0].id, cases[0].0);
    assert_eq!(changed[0].full_text, cases[0].3);
    search.index_tweets(&mut writer, &changed)?;
    search.commit_for_storage(&mut writer, &storage)?;
    assert!(storage.search_tweets("ephemeris", 10)?.is_empty());
    assert!(search.search("ephemeris", None, 10)?.is_empty());
    assert_eq!(storage.search_tweets("magnetar", 10)?[0].id, cases[0].0);
    assert_eq!(search.search("magnetar", None, 10)?[0].id, cases[0].0);
    for (slot, generation) in generations {
        let stale: i64 = storage.connection().query_row(
            "SELECT count(*) FROM embeddings WHERE doc_id = ?1 AND doc_type = 'tweet' AND model_id = ?2",
            rusqlite::params![cases[0].0, slot], |row| row.get(0),
        )?;
        assert_eq!(stale, 0, "changed reference invalidates its vectors in {slot}");
        assert_ne!(storage.get_embedding_generation(slot)?, generation);
    }
    generate_all(&storage)?;
    let query = embedder.embed(replacement)?;
    for slot in ["default", "fast", "quality"] {
        let vectors = InMemoryVectorIndex::load_from_storage_for_model(&storage, slot)?;
        let hits = vectors.search_top_k(&query, 10, Some(&["tweet"]));
        assert_eq!(hits[0].doc_id, cases[0].0);
    }
    assert_eq!(storage.indexable_document_count()?, 2);
    assert_eq!(search.doc_count(), 2);
    Ok(())
}

#[test]
fn viewer_retweet_changes_preserve_note_bodies_reply_targets_and_media() -> anyhow::Result<()> {
    let id = "9007199254740993123";
    let preview = "An archived astronomy report…";
    let body = "An archived astronomy report with a discovery about kilonova spectroscopy.";
    for viewer_retweeted in [false, true] {
        let complete = TempDir::new()?;
        let partial = TempDir::new()?;
        let complete_data = complete.path().join("data");
        let partial_data = partial.path().join("data");
        let post = |retweeted| serde_json::json!({"tweet":{
            "id_str":id, "created_at":"Fri Jan 09 15:12:21 +0000 2026",
            "full_text":preview, "retweeted":retweeted
        }});
        let mut original = post(viewer_retweeted);
        original["tweet"]["in_reply_to_status_id_str"] = serde_json::json!("parent");
        original["tweet"]["in_reply_to_user_id_str"] = serde_json::json!("parent-user");
        original["tweet"]["in_reply_to_screen_name"] = serde_json::json!("astronomer");
        original["tweet"]["extended_entities"] = serde_json::json!({"media":[{
            "id_str":"attachment", "type":"photo",
            "media_url_https":"https://example.org/photo.jpg",
            "ext_alt_text":"An axolotl next to a telescope."
        }]});
        for (data, record) in [
            (&complete_data, original),
            (&partial_data, post(!viewer_retweeted)),
        ] {
            std::fs::create_dir(data)?;
            std::fs::write(data.join("tweets.js"), format!(
                "window.YTD.tweets.part0 = {};", serde_json::json!([record])
            ))?;
        }
        std::fs::write(complete_data.join("note-tweet.js"), format!(
            "window.YTD.note_tweet.part0 = {};", serde_json::json!([{"noteTweet":{
                "noteTweetId":"separate-note", "createdAt":"2026-01-09T15:12:21.123Z",
                "core":{"text":body}
            }}])
        ))?;

        let mut original = ArchiveParser::new(complete.path()).parse_tweet_archive()?;
        assert_eq!(original.tweets[0].full_text, body);
        assert!(!original.tweets[0].is_retweet);
        let mut storage = Storage::open_memory()?;
        storage.store_tweet_archive(&mut original)?;
        let search = SearchEngine::open_memory()?;
        let mut writer = search.writer(15_000_000)?;
        search.index_tweets(&mut writer, &original.tweets)?;
        writer.commit()?;

        let mut sparse = ArchiveParser::new(partial.path()).parse_tweet_archive()?;
        assert_eq!(sparse.tweets[0].full_text, preview);
        assert!(!sparse.tweets[0].is_retweet);
        assert!(sparse.tweets[0].media.is_empty());
        storage.store_tweet_archive(&mut sparse)?;
        assert_eq!(sparse.tweets[0].full_text, body);
        assert_eq!(
            serde_json::to_value(&sparse.tweets[0].media)?,
            serde_json::to_value(&original.tweets[0].media)?
        );
        search.index_tweets(&mut writer, &sparse.tweets)?;
        writer.commit()?;
        search.reload()?;

        let stored = storage.get_tweet(id)?.unwrap();
        assert!(!stored.is_retweet);
        assert_eq!(stored.full_text, body);
        assert_eq!(stored.in_reply_to_status_id.as_deref(), Some("parent"));
        assert_eq!(stored.in_reply_to_user_id.as_deref(), Some("parent-user"));
        assert_eq!(stored.in_reply_to_screen_name.as_deref(), Some("astronomer"));
        assert_eq!(storage.get_tweet_replies("parent")?[0].id, id);
        for query in ["spectroscopy", "axolotl"] {
            let fts = storage.search_tweets(query, 10)?;
            assert_eq!(fts.len(), 1, "{query}, viewer_retweeted={viewer_retweeted}");
            assert_eq!(fts[0].id, id);
            let hits = search.search(query, None, 10)?;
            assert_eq!(hits.len(), 1, "{query}, viewer_retweeted={viewer_retweeted}");
            assert_eq!(hits[0].id, id);
            assert!(hits[0].text.contains(body));
        }
    }
    Ok(())
}

#[test]
fn corrected_retweet_identity_recovers_metadata_from_historical_imports() -> anyhow::Result<()> {
    for viewer_retweeted in [false, true] {
        let dir = TempDir::new()?;
        let data = dir.path().join("data");
        std::fs::create_dir(&data)?;
        std::fs::write(data.join("tweets.js"), format!(
            "window.YTD.tweets.part0 = {};", serde_json::json!([{"tweet":{
                "id_str":"original", "created_at":"Fri Jan 09 15:12:21 +0000 2026",
                "full_text":"An original report about orbital spectroscopy.",
                "retweeted":viewer_retweeted
            }}])
        ))?;
        let mut sparse = ArchiveParser::new(dir.path()).parse_tweet_archive()?;
        assert!(!sparse.tweets[0].is_retweet);
        assert!(sparse.tweets[0].in_reply_to_status_id.is_none());
        assert!(sparse.tweets[0].media.is_empty());

        // Simulate a row saved by an older parser before this corrected import.
        let mut historical = sparse.tweets[0].clone();
        historical.is_retweet = true;
        historical.in_reply_to_status_id = Some("parent".into());
        historical.in_reply_to_user_id = Some("parent-user".into());
        historical.in_reply_to_screen_name = Some("astronomer".into());
        historical.media.push(TweetMedia {
            id: "attachment".into(),
            media_type: "photo".into(),
            url: "https://example.org/photo.jpg".into(),
            local_path: None,
            alt_text: Some("An axolotl next to a telescope.".into()),
            video_variants: Vec::new(),
        });
        let mut storage = Storage::open_memory()?;
        storage.store_tweets(std::slice::from_ref(&historical))?;
        assert!(storage.get_tweet("original")?.unwrap().is_retweet);
        storage.store_tweet_archive(&mut sparse)?;

        let corrected = storage.get_tweet("original")?.unwrap();
        assert!(!corrected.is_retweet);
        assert_eq!(corrected.full_text, historical.full_text);
        assert_eq!(corrected.in_reply_to_status_id, historical.in_reply_to_status_id);
        assert_eq!(corrected.in_reply_to_user_id, historical.in_reply_to_user_id);
        assert_eq!(corrected.in_reply_to_screen_name, historical.in_reply_to_screen_name);
        assert_eq!(
            serde_json::to_value(&corrected.media)?,
            serde_json::to_value(&historical.media)?
        );
        assert!(!sparse.tweets[0].is_retweet);
        assert_eq!(
            serde_json::to_value(&sparse.tweets[0])?,
            serde_json::to_value(&corrected)?
        );
        assert_eq!(storage.get_tweet_replies("parent")?[0].id, "original");
        let hits = storage.search_tweets("axolotl", 10)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "original");
    }
    Ok(())
}

#[test]
fn partial_import_keeps_note_tails_searchable_across_index_rebuilds() -> anyhow::Result<()> {
    use std::process::Command;

    let folder = TempDir::new()?;
    let data = folder.path().join("data");
    std::fs::create_dir(&data)?;
    std::fs::write(
        data.join("manifest.js"),
        r#"window.YTD.manifest = {"userInfo":{"accountId":"1","userName":"test"}};"#,
    )?;
    let date = "Fri Jan 09 15:12:21 +0000 2026";
    let post = |id: &str, text: &str, created_at: &str| {
        serde_json::json!({
            "tweet": {
                "id_str": id,
                "created_at": created_at,
                "full_text": text,
            }
        })
    };
    let note = |id: &str, text: &str| {
        serde_json::json!({"noteTweet":{
            "noteTweetId":id,"createdAt":"2026-01-09T15:12:21.123Z","core":{"text":text}
        }})
    };
    let write = |file: &str, items: &[serde_json::Value]| -> anyhow::Result<()> {
        let records = serde_json::to_string(items)?;
        let stem = file.replace('-', "_");
        std::fs::write(
            data.join(format!("{file}.js")),
            format!("window.YTD.{stem}.part0 = {records};"),
        )?;
        Ok(())
    };
    let output = TempDir::new()?;
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let run = |index: &std::path::Path, embeddings: &[&str]| -> anyhow::Result<()> {
        let result = Command::new(env!("CARGO_BIN_EXE_xf"))
            .env("XDG_CONFIG_HOME", output.path().join("config"))
            .env_remove("XF_DIMS")
            .env("XF_DAEMON", "0")
            .arg("--db")
            .arg(&db)
            .arg("--index")
            .arg(index)
            .arg("index")
            .arg(folder.path())
            .args(["--only", "tweet", "--quiet"])
            .args(embeddings)
            .output()?;
        anyhow::ensure!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        Ok(())
    };
    let preview = "Observations &amp; notes… https://t.co/report";
    let body = "Observations & notes from an unusually bright kilonova";
    write(
        "tweets",
        &[
            post("1", preview, date),
            post("2", "Draft…", date),
            post("3", "Timing…", date),
            post("4", "Latest…", date),
            post("5", "Conflicting…", date),
            post("6", "Unresolved same… https://t.co/old", date),
            post("7", "Unresolved longer previous…", date),
            post("8", "Astronomy…", date),
        ],
    )?;
    write(
        "note-tweet",
        &[
            note("101", body),
            note("102", "Draft original longer version"),
            note("103", "Timing original longer version"),
            note("104", "Latest version kept expanding"),
            note("105", "Conflicting original full text"),
            note("108", "Astronomy evidence delayed…"),
        ],
    )?;
    run(&index, &["--sync-embeddings", "--model", "hash"])?;
    std::fs::remove_file(data.join("note-tweet.js"))?;
    run(&index, &["--no-embeddings"])?;
    assert_eq!(Storage::open(&db)?.get_tweet("1")?.unwrap().full_text, body);

    let mut retained = post("1", preview, date);
    retained["tweet"]["favorite_count"] = serde_json::json!("27");
    write(
        "tweets",
        &[
            retained,
            post("2", "Draft", date),
            post("3", "Timing…", "Fri Jan 09 15:12:22 +0000 2026"),
            post("4", "Latest…", date),
            post("5", "Conflicting…", date),
            post("6", "Unresolved same… https://t.co/new", date),
            post("7", "Unresolved…", date),
            post("8", "Astronomy…", date),
        ],
    )?;
    write(
        "note-tweet",
        &[
            note("104", "Latest version…"),
            note("105", "Conflicting version one"),
            note("106", "Conflicting version two"),
        ],
    )?;
    // Update an existing Tantivy index, then recover a fresh one from SQLite.
    for destination in [&index, &output.path().join("rebuilt")] {
        run(destination, &["--no-embeddings"])?;
        let storage = Storage::open(&db)?;
        let tweet = storage.get_tweet("1")?.unwrap();
        assert_eq!(tweet.full_text, body);
        assert_eq!(tweet.favorite_count, 27);
        assert!(storage.get_embedding("1", "tweet")?.is_some());
        assert!(storage.get_embedding("2", "tweet")?.is_none());
        let sqlite_hits = storage.search_tweets("kilonova", 10)?;
        assert_eq!(sqlite_hits.len(), 1);
        assert_eq!(sqlite_hits[0].id, "1");
        let lexical_hits = SearchEngine::open(destination)?.search("kilonova", None, 10)?;
        assert_eq!(lexical_hits.len(), 1);
        assert_eq!(lexical_hits[0].text, body);
        for (id, expected) in [
            ("2", "Draft"),
            ("3", "Timing…"),
            ("4", "Latest version…"),
            ("5", "Conflicting…"),
            ("6", "Unresolved same… https://t.co/new"),
            ("7", "Unresolved…"),
            ("8", "Astronomy evidence delayed…"),
        ] {
            assert_eq!(storage.get_tweet(id)?.unwrap().full_text, expected);
        }
    }
    Ok(())
}

#[test]
fn note_only_and_status_only_imports_reconcile_and_retract_across_restarts() -> anyhow::Result<()> {
    let root = TempDir::new()?;
    let archive = root.path().join("archive");
    let data = archive.join("data");
    std::fs::create_dir_all(&data)?;
    std::fs::write(data.join("manifest.js"), r#"window.YTD.manifest = {"userInfo":{"accountId":"1","userName":"test"}};"#)?;
    let db = root.path().join("archive.db");
    let index = root.path().join("index");
    let date = "Fri Jan 09 15:12:21 +0000 2026";
    let post = |id: &str, text: &str| serde_json::json!({"tweet":{
        "id_str":id,"created_at":date,"full_text":text,"favorite_count":"17"
    }});
    let note = |id: &str, ts: &str, text: &str| serde_json::json!({"noteTweet":{
        "noteTweetId":id,"createdAt":ts,"core":{"text":text}
    }});
    let second = "2026-01-09T15:12:21.123Z";
    let run = |posts: &[serde_json::Value], notes: &[serde_json::Value], args: &[&str]| -> anyhow::Result<()> {
        for (file, rows) in [("tweets", posts), ("note-tweet", notes)] {
            let path = data.join(format!("{file}.js"));
            if rows.is_empty() {
                if path.exists() { std::fs::remove_file(path)?; }
            } else {
                std::fs::write(path, format!("window.YTD.test.part0 = {};", serde_json::to_string(rows)?))?;
            }
        }
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_xf"))
            .env("XF_DAEMON", "0")
            .env("XDG_CONFIG_HOME", root.path().join("config"))
            .env_remove("XF_DIMS")
            .arg("--db").arg(&db).arg("--index").arg(&index)
            .arg("index").arg(&archive).args(["--only", "tweet", "--quiet"]).args(args)
            .output()?;
        anyhow::ensure!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        Ok(())
    };
    let alpha = "Alpha journal with firsttail";
    let beta = "Beta journal with secondtail";
    run(&[post("B", "Beta journal…")], &[note("note-A", second, alpha)], &["--sync-embeddings", "--model", "hash"])?;
    assert!(Storage::open(&db)?.get_embedding("B", "tweet")?.is_some());
    run(&[], &[note("note-B", second, beta)], &["--no-embeddings"])?;
    {
        let storage = Storage::open(&db)?;
        let tweet = storage.get_tweet("B")?.unwrap();
        assert_eq!(tweet.full_text, beta);
        assert_eq!(tweet.favorite_count, 17);
        assert!(storage.get_embedding("B", "tweet")?.is_none());
        assert_eq!(storage.search_tweets("secondtail", 3)?[0].id, "B");
        assert!(storage.get_tweet("note-B")?.is_none());
        assert_eq!(SearchEngine::open(&index)?.search("secondtail", None, 3)?[0].id, "B");
    }
    run(&[post("A", "Alpha journal…")], &[], &["--no-embeddings"])?;
    assert_eq!(SearchEngine::open(&index)?.search("firsttail", None, 3)?[0].id, "A");

    // A second status competes for the previously unique note; a conflicting
    // variant of a different Note ID arrives in another creation second.
    run(&[post("A2", "Alpha journal…")], &[note("note-B", "2026-01-10T12:00:00Z", "Unrelated revision")], &["--no-embeddings"])?;
    let storage = Storage::open(&db)?;
    for (id, preview) in [("A", "Alpha journal…"), ("A2", "Alpha journal…"), ("B", "Beta journal…")] {
        assert_eq!(storage.get_tweet(id)?.unwrap().full_text, preview);
    }
    for token in ["firsttail", "secondtail"] {
        assert!(storage.search_tweets(token, 5)?.is_empty());
        assert!(SearchEngine::open(&index)?.search(token, None, 5)?.is_empty());
    }
    drop(storage);
    run(&[post("fresh", "Alpha journal…")], &[], &["--force", "--no-embeddings"])?;
    assert_eq!(Storage::open(&db)?.get_tweet("fresh")?.unwrap().full_text, "Alpha journal…");
    Ok(())
}

#[test]
fn group_conversations_keep_names_and_observed_members_across_imports_and_repair()
-> anyhow::Result<()> {
    let dir = TempDir::new()?;
    let data = dir.path().join("data");
    std::fs::create_dir(&data)?;
    let path = data.join("direct-messages-group-part1.js");
    std::fs::write(&path, include_str!("fixtures/group-dm-events.js"))?;
    let parser = ArchiveParser::new(dir.path());
    let mut storage = Storage::open_memory()?;
    let archive = parser.parse_dm_archive()?;
    assert_eq!(storage.store_dm_archive(&archive)?, 1);

    // An older partial archive has one additional historical member but no bodies.
    std::fs::write(
        &path,
        r#"window.YTD.direct_messages_group.part1 = [
        {"dmConversation":{"conversationId":"room-1","messages":[
            {"conversationNameUpdate":{"initiatingUserId":"600","name":"Old name","createdAt":"2026-01-12T08:00:00Z"}},
            {"participantsJoin":{"initiatingUserId":"100","userIds":["600"],"createdAt":"2026-01-09T17:00:00Z"}}
        ]}}
    ];"#,
    )?;
    let partial = parser.parse_dm_archive()?;
    for _ in 0..2 {
        assert_eq!(storage.store_dm_archive(&partial)?, 0);
    }
    storage.rebuild_dm_conversations()?;
    let listed = storage.get_dm_conversation_summaries(None)?;
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].name.as_deref(), Some("Archive [team]"));
    assert_eq!(listed[0].participant_ids, ["100", "200", "300", "600"]);
    assert_eq!(listed[0].message_count, 1);
    assert_eq!(listed[1].conversation_id, "room-2");
    assert_eq!(listed[1].participant_ids, ["400", "500"]);
    assert_eq!(listed[1].message_count, 0);
    assert!(listed[1].first_message_at.is_none());
    assert_eq!(storage.search_dms("archived", 5)?.len(), 1);
    Ok(())
}

#[test]
fn test_storage_and_retrieval() {
    let temp_dir = TempDir::new().unwrap();
    let archive_path = create_test_archive(&temp_dir);

    // Parse
    let parser = ArchiveParser::new(&archive_path);
    let tweets = parser.parse_tweets().unwrap();
    let likes = parser.parse_likes().unwrap();
    let followers = parser.parse_followers().unwrap();

    // Store
    let mut storage = Storage::open_memory().unwrap();
    storage.store_tweets(&tweets).unwrap();
    storage.store_likes(&likes).unwrap();
    storage.store_followers(&followers).unwrap();

    // Verify stats
    let stats = storage.get_stats().unwrap();
    assert_eq!(stats.tweets_count, 2);
    assert_eq!(stats.likes_count, 1);
    assert_eq!(stats.followers_count, 2);

    // Test retrieval
    let tweet = storage.get_tweet("1234567890").unwrap();
    assert!(tweet.is_some());
    assert!(tweet.unwrap().full_text.contains("Rust"));

    // Test FTS search
    let results = storage.search_tweets("rust", 10).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].id, "1234567890");
}

#[test]
fn test_tantivy_indexing_and_search() {
    let temp_dir = TempDir::new().unwrap();
    let archive_path = create_test_archive(&temp_dir);

    // Parse
    let parser = ArchiveParser::new(&archive_path);
    let tweets = parser.parse_tweets().unwrap();
    let likes = parser.parse_likes().unwrap();

    // Index with Tantivy
    let engine = SearchEngine::open_memory().unwrap();
    let mut writer = engine.writer(15_000_000).unwrap();

    engine.index_tweets(&mut writer, &tweets).unwrap();
    engine.index_likes(&mut writer, &likes).unwrap();

    writer.commit().unwrap();
    engine.reload().unwrap();

    // Verify document count
    assert_eq!(engine.doc_count(), 3); // 2 tweets + 1 like

    // Test search
    let results = engine.search("rust", None, 10).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].result_type, SearchResultType::Tweet);

    // Test search with type filter
    let results = engine
        .search("database", Some(&[xf::search::DocType::Like]), 10)
        .unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].result_type, SearchResultType::Like);
}

#[test]
fn test_combined_storage_and_search() {
    let temp_dir = TempDir::new().unwrap();
    let archive_path = create_test_archive(&temp_dir);

    // This simulates the full indexing workflow
    let parser = ArchiveParser::new(&archive_path);
    let tweets = parser.parse_tweets().unwrap();

    // Store in SQLite
    let mut storage = Storage::open_memory().unwrap();
    storage.store_tweets(&tweets).unwrap();

    // Index in Tantivy
    let engine = SearchEngine::open_memory().unwrap();
    let mut writer = engine.writer(15_000_000).unwrap();
    engine.index_tweets(&mut writer, &tweets).unwrap();
    writer.commit().unwrap();
    engine.reload().unwrap();

    // Search with Tantivy
    let tantivy_results = engine.search("tantivy", None, 10).unwrap();
    assert_eq!(tantivy_results.len(), 1);

    // Use ID from Tantivy to fetch full record from SQLite
    let tweet_id = &tantivy_results[0].id;
    let full_tweet = storage.get_tweet(tweet_id).unwrap().unwrap();
    assert!(full_tweet.full_text.contains("Tantivy"));
    assert_eq!(full_tweet.favorite_count, 100);
}

#[test]
fn deleted_posts_survive_folder_and_zip_indexing_with_search_and_bookmarks() {
    use std::io::Write;
    use std::process::Command;

    let archive = TempDir::new().unwrap();
    let archive_path = create_test_archive(&archive);
    let data = archive_path.join("data");
    std::fs::write(
        data.join("manifest.js"),
        r#"window.YTD.manifest = {"userInfo":{"accountId":"1","userName":"test"}};"#,
    )
    .unwrap();
    std::fs::write(
        data.join("deleted-tweets-part1.js"),
        r#"window.YTD.deleted_tweets.part1 = [
            {"tweet":{"id_str":"1234567892","created_at":"Fri Jan 10 12:00:00 +0000 2025",
                      "full_text":"deletedmarker retained in my local archive 🦀","favorite_count":"17",
                      "extended_entities":{"media":[{"id_str":"m1","type":"video",
                        "media_url_https":"https://pbs.twimg.com/preview.jpg","ext_alt_text":"A red crab",
                        "video_info":{"variants":[
                          {"content_type":"video/mp4","bitrate":256,"url":"https://video.twimg.com/low.mp4?tag=1"},
                          {"content_type":"video/mp4","bitrate":832,"url":"https://video.twimg.com/high.mp4?tag=2"}
                        ]}}]}}},
            {"tweet":{"id_str":"1234567890","created_at":"Wed Jan 08 12:00:00 +0000 2025",
                      "full_text":"obsoletecopy must not overwrite the live tweet"}}
        ];"#,
    )
    .unwrap();
    std::fs::write(
        data.join("bookmarks.js"),
        r#"window.YTD.bookmark.part0 = [{"bookmark":{"tweetId":"1234567892"}}];"#,
    )
    .unwrap();

    std::fs::create_dir(data.join("deleted_tweets_media")).unwrap();
    std::fs::write(
        data.join("deleted_tweets_media/1234567892-high.mp4"),
        b"video",
    )
    .unwrap();
    let output = TempDir::new().unwrap();
    let zip_path = output.path().join("archive.zip");
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&zip_path).unwrap());
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for name in [
        "manifest.js",
        "tweets.js",
        "deleted-tweets-part1.js",
        "bookmarks.js",
    ] {
        zip.start_file(format!("export/data/{name}"), options)
            .unwrap();
        zip.write_all(&std::fs::read(data.join(name)).unwrap())
            .unwrap();
    }
    zip.start_file(
        "export/data/deleted_tweets_media/1234567892-low.mp4",
        options,
    )
    .unwrap();
    zip.write_all(b"lower resolution video").unwrap();
    zip.finish().unwrap();

    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    for source in [&archive_path, &zip_path] {
        let result = Command::new(env!("CARGO_BIN_EXE_xf"))
            .env("XDG_CONFIG_HOME", output.path().join("config"))
            .env_remove("XF_DIMS")
            .env("XF_DAEMON", "0")
            .arg("--db")
            .arg(&db)
            .arg("--index")
            .arg(&index)
            .arg("index")
            .arg(source)
            .args([
                "--only",
                "tweet,bookmark",
                "--sync-embeddings",
                "--model",
                "hash",
                "--quiet",
            ])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let storage = Storage::open(&db).unwrap();
        let engine = SearchEngine::open(&index).unwrap();
        assert_eq!(storage.get_stats().unwrap().tweets_count, 3);
        assert_eq!(engine.doc_count(), 4);
        let deleted = storage.get_tweet("1234567892").unwrap().unwrap();
        assert_eq!(deleted.favorite_count, 17);
        let media = &deleted.media[0];
        let path = if source == &zip_path {
            "data/deleted_tweets_media/1234567892-low.mp4"
        } else {
            "data/deleted_tweets_media/1234567892-high.mp4"
        };
        assert_eq!(media.local_path.as_deref(), Some(path));
        assert_eq!(media.alt_text.as_deref(), Some("A red crab"));
        assert_eq!(
            media.playback_url(),
            Some("https://video.twimg.com/high.mp4?tag=2")
        );
        let detail = Command::new(env!("CARGO_BIN_EXE_xf"))
            .arg("--db")
            .arg(&db)
            .args(["tweet", "1234567892", "--no-color"])
            .output()
            .unwrap();
        assert!(detail.status.success());
        assert!(String::from_utf8(detail.stdout).unwrap().contains(path));
        assert_eq!(
            storage.search_tweets("deletedmarker", 10).unwrap()[0].id,
            deleted.id
        );
        let primary = engine.search("deletedmarker", None, 10).unwrap();
        let fallback = storage.search_fts("deletedmarker", None, 10).unwrap();
        assert_eq!(primary.len(), 2);
        assert_eq!(fallback.len(), 2);
        assert!(primary.iter().any(|result| result.id == deleted.id));
        assert!(
            primary
                .iter()
                .any(|result| result.result_type == SearchResultType::Bookmark)
        );
        assert!(engine.search("obsoletecopy", None, 10).unwrap().is_empty());
        assert_eq!(
            storage
                .get_tweet("1234567890")
                .unwrap()
                .unwrap()
                .favorite_count,
            42
        );
        assert!(
            storage
                .get_embedding(&deleted.id, "tweet")
                .unwrap()
                .is_some()
        );
        assert_eq!(storage.embedding_count().unwrap(), 4);
    }
}

#[test]
fn test_empty_archive() {
    let temp_dir = TempDir::new().unwrap();
    let data_dir = temp_dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();

    // Create empty files
    std::fs::write(data_dir.join("tweets.js"), "window.YTD.tweets.part0 = []").unwrap();
    std::fs::write(data_dir.join("like.js"), "window.YTD.like.part0 = []").unwrap();

    let parser = ArchiveParser::new(temp_dir.path());

    let tweets = parser.parse_tweets().unwrap();
    assert!(tweets.is_empty());

    let likes = parser.parse_likes().unwrap();
    assert!(likes.is_empty());
}

#[test]
fn test_search_ranking() {
    // Test that more relevant results are ranked higher
    let engine = SearchEngine::open_memory().unwrap();
    let mut writer = engine.writer(15_000_000).unwrap();

    let tweets = vec![
        Tweet {
            id: "1".to_string(),
            referenced_tweets: Vec::new(),
            created_at: Utc::now(),
            full_text: "Rust is a great programming language".to_string(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: None,
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec![],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
        },
        Tweet {
            id: "2".to_string(),
            referenced_tweets: Vec::new(),
            created_at: Utc::now(),
            full_text: "Rust Rust Rust programming with Rust is all about Rust".to_string(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: None,
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec![],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
        },
    ];

    engine.index_tweets(&mut writer, &tweets).unwrap();
    writer.commit().unwrap();
    engine.reload().unwrap();

    let results = engine.search("rust", None, 10).unwrap();
    assert_eq!(results.len(), 2);

    // The tweet with more "rust" occurrences should rank higher (BM25)
    assert_eq!(results[0].id, "2");
    assert!(results[0].score > results[1].score);
}

#[test]
fn test_data_files_listing() {
    let temp_dir = TempDir::new().unwrap();
    let data_dir = temp_dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();

    // Create various files
    std::fs::write(data_dir.join("tweets.js"), "").unwrap();
    std::fs::write(data_dir.join("like.js"), "").unwrap();
    std::fs::write(data_dir.join("follower.js"), "").unwrap();
    std::fs::write(data_dir.join("not-js.txt"), "").unwrap();

    let parser = ArchiveParser::new(temp_dir.path());
    let files = parser.list_data_files().unwrap();

    assert!(files.contains(&"tweets.js".to_string()));
    assert!(files.contains(&"like.js".to_string()));
    assert!(files.contains(&"follower.js".to_string()));
    assert!(!files.contains(&"not-js.txt".to_string()));
}

#[test]
fn test_unicode_content() {
    let engine = SearchEngine::open_memory().unwrap();
    let mut writer = engine.writer(15_000_000).unwrap();

    let tweets = vec![
        Tweet {
            id: "unicode1".to_string(),
            referenced_tweets: Vec::new(),
            created_at: Utc::now(),
            full_text: "Testing unicode: emoji and symbols".to_string(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: None,
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec![],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
        },
        Tweet {
            id: "unicode2".to_string(),
            referenced_tweets: Vec::new(),
            created_at: Utc::now(),
            full_text: "Japanese text".to_string(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: Some("ja".to_string()),
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec![],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
        },
    ];

    engine.index_tweets(&mut writer, &tweets).unwrap();
    writer.commit().unwrap();
    engine.reload().unwrap();

    // Search for unicode content
    let results = engine.search("emoji", None, 10).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].id, "unicode1");

    let results = engine.search("Japanese", None, 10).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].id, "unicode2");
}

#[test]
fn index_zip_reads_current_contents_and_preserves_sibling_directories() {
    use std::io::Write;
    use std::process::Command;

    let root = TempDir::new().unwrap();
    let zip_path = root.path().join("export.zip");
    let sibling = root.path().join("export/data");
    std::fs::create_dir_all(&sibling).unwrap();
    std::fs::write(sibling.join("manifest.js"), "unrelated sibling").unwrap();
    let db = root.path().join("archive.db");
    let index = root.path().join("index");

    for (prefix, text) in [("", "original"), ("nested/", "replacement")] {
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&zip_path).unwrap());
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        zip.start_file(format!("{prefix}data/manifest.js"), options)
            .unwrap();
        zip.write_all(
            br#"window.YTD.manifest = {"userInfo":{"accountId":"1","userName":"test"}};"#,
        )
        .unwrap();
        zip.start_file(format!("{prefix}data/like-part1.js"), options)
            .unwrap();
        write!(
            zip,
            "window.YTD.like.part1 = [{}];",
            serde_json::json!({"like": {"tweetId": "101", "fullText": text}})
        )
        .unwrap();
        zip.finish().unwrap();

        let result = Command::new(env!("CARGO_BIN_EXE_xf"))
            .arg("--db")
            .arg(&db)
            .arg("--index")
            .arg(&index)
            .arg("index")
            .arg(&zip_path)
            .args(["--only", "like", "--no-embeddings"])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let conn = rusqlite::Connection::open(&db).unwrap();
        let actual: String = conn
            .query_row(
                "SELECT full_text FROM likes WHERE tweet_id = '101'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(actual, text);
        assert_eq!(
            std::fs::read_to_string(sibling.join("manifest.js")).unwrap(),
            "unrelated sibling"
        );
        assert!(!sibling.join("like-part1.js").exists());
    }
}

#[test]
fn import_publishes_wrapped_archives_and_preserves_previous_files_on_failure() {
    use std::fs;
    use std::io::Write;
    use std::process::Command;

    let root = TempDir::new().unwrap();
    let zip_path = root.path().join("archive.zip");
    let output = root.path().join("extracted");
    let make_zip = |files: &[(&str, &str)]| {
        let mut zip = zip::ZipWriter::new(fs::File::create(&zip_path).unwrap());
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for &(name, data) in files {
            zip.start_file(name, options).unwrap();
            zip.write_all(data.as_bytes()).unwrap();
        }
        zip.finish().unwrap();
    };
    let import_command = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_xf"));
        cmd.env("XDG_CONFIG_HOME", root.path().join("config"))
            .env_remove("XF_DIMS")
            .env("XF_MODEL", "hash")
            .env("XF_DAEMON", "0")
            .arg("--db")
            .arg(root.path().join("archive.db"))
            .arg("--index")
            .arg(root.path().join("index"))
            .arg("import")
            .arg(&zip_path)
            .arg("-o")
            .arg(&output);
        cmd
    };
    let import = |flags: &[&str]| import_command().args(flags).output().unwrap();
    let manifest = r#"window.YTD.manifest = {"userInfo":{"accountId":"1","userName":"test"}};"#;
    make_zip(&[
        ("export/data/manifest.js", manifest),
        (
            "export/data/like.js",
            r#"window.YTD.like.part0 = [{"like":{"tweetId":"901","fullText":"wrapped import"}}];"#,
        ),
        ("export/media/photo.jpg", "photo"),
        ("outside.txt", "outside"),
    ]);
    let result = import(&[]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(fs::read(output.join("media/photo.jpg")).unwrap(), b"photo");
    assert!(!output.join("outside.txt").exists());
    let conn = rusqlite::Connection::open(root.path().join("archive.db")).unwrap();
    let liked_text: String = conn
        .query_row(
            "SELECT full_text FROM likes WHERE tweet_id = '901'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(liked_text, "wrapped import");
    drop(conn);

    let no_account_id = r#"window.YTD.manifest = {"userInfo":{"userName":"test"}};"#;
    for (entries, expected_error) in [
        (vec![("data/manifest.js", "malformed")], "no '=' found"),
        (
            vec![("data/manifest.js", no_account_id)],
            "Archive has no account ID",
        ),
        (
            vec![
                ("data/manifest.js", manifest),
                (
                    "data/account.js",
                    r#"window.YTD.account.part0 = [{"account":{"accountId":"2"}}];"#,
                ),
            ],
            "Account IDs in manifest.js and account.js disagree",
        ),
        (
            vec![("data/like.js", "window.YTD.like.part0 = [];")],
            "Missing data/manifest.js",
        ),
        (
            vec![
                ("a/data/manifest.js", manifest),
                ("b/data/manifest.js", manifest),
            ],
            "Multiple archive manifests",
        ),
    ] {
        make_zip(&entries);
        let result = import(&["--force", "--no-index"]);
        assert!(!result.status.success());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(expected_error), "{stderr}");
        assert_eq!(fs::read(output.join("media/photo.jpg")).unwrap(), b"photo");
        assert_eq!(
            fs::read_to_string(output.join("data/manifest.js")).unwrap(),
            manifest
        );
    }
    make_zip(&[
        ("data/manifest.js", manifest),
        ("data/tweets.js", "bad data"),
    ]);
    assert!(!import(&["--force"]).status.success());
    assert_eq!(fs::read(output.join("media/photo.jpg")).unwrap(), b"photo");

    // Embedding validation runs after the SQLite transaction and lexical
    // commit. The extraction must agree with both stores on that failure path.
    let updated_like =
        r#"window.YTD.like.part0 = [{"like":{"tweetId":"901","fullText":"phosphorescence"}}];"#;
    make_zip(&[
        ("data/manifest.js", manifest),
        ("data/like.js", updated_like),
    ]);
    let result = import_command()
        .arg("--force")
        .env("XF_DIMS", "13")
        .output()
        .unwrap();
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("MRL dimensions must be"), "{stderr}");
    assert!(
        stderr.contains("Archive data and lexical index committed"),
        "{stderr}"
    );
    assert_eq!(
        fs::read_to_string(output.join("data/like.js")).unwrap(),
        updated_like
    );
    assert!(!output.join("media/photo.jpg").exists());
    {
        let conn = rusqlite::Connection::open(root.path().join("archive.db")).unwrap();
        let text: String = conn
            .query_row(
                "SELECT full_text FROM likes WHERE tweet_id = '901'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(text, "phosphorescence");
        let search = SearchEngine::open(&root.path().join("index")).unwrap();
        let hits = search.search("phosphorescence", None, 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "901");
    }

    // Older manifests can obtain the verified identity from account.js.
    make_zip(&[
        ("data/manifest.js", no_account_id),
        (
            "data/account.js",
            r#"window.YTD.account.part0 = [{"account":{"accountId":"1"}}];"#,
        ),
        ("replacement.txt", "new"),
    ]);
    assert!(import(&["--force", "--no-index"]).status.success());
    assert!(!output.join("media/photo.jpg").exists());
    assert_eq!(fs::read(output.join("replacement.txt")).unwrap(), b"new");

    // Force replaces an extraction. Even --no-index must preserve a database
    // or index the user previously chose to keep inside that extraction.
    for flag in ["--db", "--index"] {
        let nested = output.join(if flag == "--db" { "nested.db" } else { "nested-index" });
        let marker = if flag == "--index" {
            fs::create_dir(&nested).unwrap();
            nested.join("meta.json")
        } else {
            nested.clone()
        };
        fs::write(&marker, b"previously indexed archive").unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_xf"))
            .args(["import", "--force", "--no-index"])
            .arg(&zip_path)
            .arg("-o")
            .arg(&output)
            .arg(flag)
            .arg(&nested)
            .output()
            .unwrap();
        assert!(!run.status.success());
        assert!(String::from_utf8_lossy(&run.stderr).contains("would remove the configured"));
        assert_eq!(fs::read(&marker).unwrap(), b"previously indexed archive");
    }


    fs::rename(&output, root.path().join("saved")).unwrap();
    fs::create_dir(&output).unwrap();
    fs::create_dir(output.join("data")).unwrap();
    fs::write(output.join("data/manifest.js"), no_account_id).unwrap();
    fs::write(output.join("notes"), "personal files").unwrap();
    let result = import(&["--force", "--no-index"]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("Refusing to replace"));
    assert_eq!(fs::read(output.join("notes")).unwrap(), b"personal files");
}
