//! End-to-end CLI tests for xf.
//!
//! These tests run the actual xf binary and verify:
//! - Command-line interface behavior
//! - Output format and content
//! - Error handling and messages
//! - Integration between all components
//!
//! # Test Organization
//!
//! Tests are organized by command:
//! - `test_index_*` - Index command tests
//! - `test_search_*` - Search command tests
//! - `test_stats_*` - Stats command tests
//! - `test_cli_*` - General CLI tests (flags, help, version)
//!
//! # Logging
//!
//! All tests use detailed logging for debugging:
//! - Test start/end timestamps
//! - Command output capture
//! - Timing information

use assert_cmd::Command;
use assert_cmd::cargo::cargo_bin_cmd;
use predicates::prelude::*;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tempfile::TempDir;
use xf::canonicalize::canonicalize_for_embedding;
use xf::embedder::Embedder;
use xf::hash_embedder::HashEmbedder;
use xf::hybrid;
use xf::model::SearchResult;
use xf::search::{DocLookup, DocType, SearchEngine};
use xf::storage::Storage;
use xf::vector::VectorIndex;

// =============================================================================
// Test Utilities
// =============================================================================

/// Log a test event with timestamp
macro_rules! test_log {
    ($($arg:tt)*) => {
        let timestamp = chrono::Utc::now().format("%H:%M:%S%.3f");
        eprintln!("[TEST {}] {}", timestamp, format!($($arg)*));
    };
}

/// Create a test archive with the given data files
fn create_test_archive(
    tweets: Option<&str>,
    likes: Option<&str>,
    followers: Option<&str>,
    following: Option<&str>,
    dms: Option<&str>,
) -> (TempDir, PathBuf) {
    let temp_dir = TempDir::new().expect("Failed to create temp directory");
    let data_dir = temp_dir.path().join("data");
    fs::create_dir_all(&data_dir).expect("Failed to create data directory");

    if let Some(content) = tweets {
        fs::write(data_dir.join("tweets.js"), content).expect("Failed to write tweets.js");
    }
    if let Some(content) = likes {
        fs::write(data_dir.join("like.js"), content).expect("Failed to write like.js");
    }
    if let Some(content) = followers {
        fs::write(data_dir.join("follower.js"), content).expect("Failed to write follower.js");
    }
    if let Some(content) = following {
        fs::write(data_dir.join("following.js"), content).expect("Failed to write following.js");
    }
    if let Some(content) = dms {
        fs::write(data_dir.join("direct-messages.js"), content)
            .expect("Failed to write direct-messages.js");
    }
    fs::write(data_dir.join("manifest.js"), SAMPLE_MANIFEST).expect("Failed to write manifest.js");

    let archive_path = temp_dir.path().to_path_buf();
    (temp_dir, archive_path)
}

/// Create a minimal valid test archive
fn create_minimal_archive() -> (TempDir, PathBuf) {
    create_test_archive(
        Some(SAMPLE_TWEETS),
        Some(SAMPLE_LIKES),
        Some(SAMPLE_FOLLOWERS),
        Some(SAMPLE_FOLLOWING),
        None,
    )
}

/// Create an archive with Unicode content for edge case testing
fn create_unicode_archive() -> (TempDir, PathBuf) {
    create_test_archive(Some(SAMPLE_UNICODE_TWEETS), None, None, None, None)
}

/// Create an archive with empty data files
fn create_empty_archive() -> (TempDir, PathBuf) {
    create_test_archive(
        Some("window.YTD.tweets.part0 = []"),
        Some("window.YTD.like.part0 = []"),
        Some("window.YTD.follower.part0 = []"),
        Some("window.YTD.following.part0 = []"),
        None,
    )
}

/// Get the xf command ready for testing
fn xf_cmd() -> Command {
    cargo_bin_cmd!("xf")
}

fn xf_cmd_with_isolated_models(db_path: &Path, index_path: &Path) -> Command {
    let mut cmd = xf_cmd();
    cmd.env("XDG_CONFIG_HOME", db_path.with_extension("config"))
        .env_remove("XF_MODEL")
        .env_remove("XF_DIMS")
        .env_remove("XF_TWO_TIER_FAST_MODEL")
        .env_remove("XF_TWO_TIER_QUALITY_MODEL")
        .env("XF_TWO_TIER_BLEND", "0.7")
        .env("XF_RERANKER", "none")
        .env("XF_DAEMON", "0")
        .arg("--db")
        .arg(db_path)
        .arg("--index")
        .arg(index_path);
    cmd
}

fn parse_search_results(output: &std::process::Output) -> Vec<SearchResult> {
    assert!(
        output.status.success(),
        "xf search failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let missing_json_message = format!(
        "Expected JSON output, got: {stdout}\nstderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json_start = stdout
        .char_indices()
        .find(|(_, ch)| *ch == '[' || *ch == '{')
        .map(|(idx, _)| idx)
        .expect(&missing_json_message);

    let json_slice = &stdout[json_start..];
    let parse_message = format!(
        "Failed to parse JSON output\nstdout: {stdout}\nstderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_str(json_slice).expect(&parse_message)
}

fn parse_stats_json(output: &std::process::Output) -> Value {
    assert!(
        output.status.success(),
        "xf stats failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let missing_json_message = format!(
        "Expected JSON output, got: {stdout}\nstderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json_start = stdout
        .char_indices()
        .find(|(_, ch)| *ch == '{' || *ch == '[')
        .map(|(idx, _)| idx)
        .expect(&missing_json_message);

    let json_slice = &stdout[json_start..];
    let parse_message = format!(
        "Failed to parse JSON output\nstdout: {stdout}\nstderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_str(json_slice).expect(&parse_message)
}

fn parse_operation_report(output: &std::process::Output) -> Value {
    assert!(
        output.status.success(),
        "archive operation failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    // Parse the entire stream: a progress line, welcome banner, or second
    // completion record must fail the machine-output contract.
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "expected exactly one JSON report: {error}\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn extract_stat_value(output: &str, label: &str) -> Option<String> {
    output.lines().find_map(|line| {
        let line = line.trim_end();
        line.find(label).map(|idx| {
            let value = line[idx + label.len()..].trim();
            value.replace(',', "")
        })
    })
}

fn format_id_scores(results: &[SearchResult]) -> String {
    results
        .iter()
        .map(|result| format!("{}:{:.6}", result.id, result.score))
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_id_scores_pairs(pairs: &[(String, f32)]) -> String {
    pairs
        .iter()
        .map(|(id, score)| format!("{id}:{score:.6}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn expected_semantic_results(
    db_path: &Path,
    index_path: &Path,
    query: &str,
    limit: usize,
    doc_types: &[DocType],
) -> Vec<SearchResult> {
    let storage = Storage::open(db_path).expect("Failed to open storage");
    let search_engine = SearchEngine::open(index_path).expect("Failed to open search index");
    let vector_index =
        VectorIndex::load_from_storage(&storage).expect("Failed to load vector index");

    let canonical_query = canonicalize_for_embedding(query);
    assert!(
        !canonical_query.is_empty(),
        "Canonical query should not be empty"
    );

    let embedder = HashEmbedder::default();
    let query_embedding = embedder
        .embed(&canonical_query)
        .expect("Failed to embed query");

    let type_strs: Vec<&str> = doc_types.iter().map(|t| t.as_str()).collect();
    let semantic_hits = vector_index.search_top_k(
        &query_embedding,
        limit.saturating_mul(hybrid::CANDIDATE_MULTIPLIER),
        Some(&type_strs),
    );

    let lookups: Vec<_> = semantic_hits
        .iter()
        .map(|hit| DocLookup::with_type(&hit.doc_id, hit.doc_type))
        .collect();
    let fetched = search_engine
        .get_by_ids(&lookups)
        .expect("Failed to fetch semantic results");

    let mut results = Vec::new();
    for (hit, result) in semantic_hits.into_iter().zip(fetched) {
        if let Some(mut result) = result {
            result.score = hit.score;
            results.push(result);
        }
    }

    if results.len() > limit {
        results.truncate(limit);
    }

    results
}

fn expected_hybrid_scores(
    db_path: &Path,
    index_path: &Path,
    query: &str,
    limit: usize,
    offset: usize,
    doc_types: &[DocType],
) -> Vec<(String, f32)> {
    let storage = Storage::open(db_path).expect("Failed to open storage");
    let search_engine = SearchEngine::open(index_path).expect("Failed to open search index");
    let vector_index =
        VectorIndex::load_from_storage(&storage).expect("Failed to load vector index");

    let canonical_query = canonicalize_for_embedding(query);
    let embedder = HashEmbedder::default();
    let candidate_count = hybrid::candidate_count(limit, offset);

    let lexical_results = search_engine
        .search(query, Some(doc_types), candidate_count)
        .expect("Failed to run lexical search");

    let semantic_results = if canonical_query.is_empty() {
        Vec::new()
    } else {
        let query_embedding = embedder
            .embed(&canonical_query)
            .expect("Failed to embed query");
        let type_strs: Vec<&str> = doc_types.iter().map(|t| t.as_str()).collect();
        vector_index.search_top_k(&query_embedding, candidate_count, Some(&type_strs))
    };

    let fused = hybrid::rrf_fuse(
        &lexical_results,
        &semantic_results,
        limit.saturating_add(offset),
        0,
    );

    fused
        .into_iter()
        .map(|hit| (hit.doc_id.to_string(), hit.score))
        .collect()
}

// =============================================================================
// Sample Test Data
// =============================================================================

const SAMPLE_TWEETS: &str = r#"window.YTD.tweets.part0 = [
    {
        "tweet": {
            "id_str": "1234567890123456789",
            "created_at": "Wed Jan 08 12:00:00 +0000 2025",
            "full_text": "Hello world! This is a test tweet about Rust programming. #rust #programming",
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
            "id_str": "1234567890123456790",
            "created_at": "Thu Jan 09 14:30:00 +0000 2025",
            "full_text": "Learning about Tantivy search engine. It's incredibly fast for full-text search!",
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
    },
    {
        "tweet": {
            "id_str": "1234567890123456791",
            "created_at": "Fri Jan 10 09:15:00 +0000 2025",
            "full_text": "SQLite is an amazing embedded database. Perfect for local data storage.",
            "source": "<a href=\"https://x.com\">X Web App</a>",
            "favorite_count": "55",
            "retweet_count": "12",
            "lang": "en",
            "entities": {
                "hashtags": [{"text": "sqlite"}, {"text": "database"}],
                "user_mentions": [],
                "urls": []
            }
        }
    }
]"#;

const SAMPLE_MANIFEST: &str = r#"window.YTD.manifest.part0 = {
    "userInfo": {
        "accountId": "999999999",
        "userName": "test_user",
        "displayName": "Test User"
    },
    "archiveInfo": {
        "sizeBytes": "1234",
        "generationDate": "2025-01-01T00:00:00Z",
        "isPartialArchive": false
    }
}"#;

const SAMPLE_LIKES: &str = r#"window.YTD.like.part0 = [
    {
        "like": {
            "tweetId": "9876543210987654321",
            "fullText": "Great article about database optimization techniques and query performance",
            "expandedUrl": "https://example.com/article"
        }
    },
    {
        "like": {
            "tweetId": "9876543210987654322",
            "fullText": "Interesting thread on Rust async programming patterns",
            "expandedUrl": "https://example.com/thread"
        }
    }
]"#;

const SAMPLE_FOLLOWERS: &str = r#"window.YTD.follower.part0 = [
    {"follower": {"accountId": "111111111", "userLink": "https://x.com/user111"}},
    {"follower": {"accountId": "222222222", "userLink": "https://x.com/user222"}},
    {"follower": {"accountId": "333333333", "userLink": "https://x.com/user333"}}
]"#;

const SAMPLE_FOLLOWING: &str = r#"window.YTD.following.part0 = [
    {"following": {"accountId": "444444444", "userLink": "https://x.com/user444"}},
    {"following": {"accountId": "555555555", "userLink": "https://x.com/user555"}}
]"#;

const SAMPLE_UNICODE_TWEETS: &str = r#"window.YTD.tweets.part0 = [
    {
        "tweet": {
            "id_str": "1000000000000000001",
            "created_at": "Wed Jan 08 12:00:00 +0000 2025",
            "full_text": "Testing emoji support: 🦀 Rust is awesome! 🚀 Let's go!",
            "source": "<a href=\"https://x.com\">X Web App</a>",
            "favorite_count": "10",
            "retweet_count": "2",
            "lang": "en",
            "entities": {"hashtags": [], "user_mentions": [], "urls": []}
        }
    },
    {
        "tweet": {
            "id_str": "1000000000000000002",
            "created_at": "Thu Jan 09 14:30:00 +0000 2025",
            "full_text": "日本語のテストツイート。Unicode handling test!",
            "source": "<a href=\"https://x.com\">X Web App</a>",
            "favorite_count": "5",
            "retweet_count": "1",
            "lang": "ja",
            "entities": {"hashtags": [], "user_mentions": [], "urls": []}
        }
    },
    {
        "tweet": {
            "id_str": "1000000000000000003",
            "created_at": "Fri Jan 10 09:15:00 +0000 2025",
            "full_text": "Special chars: <>&\"' and newlines\nare handled correctly",
            "source": "<a href=\"https://x.com\">X Web App</a>",
            "favorite_count": "3",
            "retweet_count": "0",
            "lang": "en",
            "entities": {"hashtags": [], "user_mentions": [], "urls": []}
        }
    }
]"#;

// =============================================================================
// Help and Version Tests
// =============================================================================

#[test]
fn test_cli_help() {
    test_log!("Starting test_cli_help");
    let start = Instant::now();

    let mut cmd = xf_cmd();
    cmd.arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("xf"))
        .stdout(predicate::str::contains("Usage"));

    test_log!("test_cli_help completed in {:?}", start.elapsed());
}

#[test]
fn test_search_help_examples_and_types() {
    test_log!("Starting test_search_help_examples_and_types");
    let start = Instant::now();

    let mut cmd = xf_cmd();
    cmd.arg("search")
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("Examples:"))
        .stdout(predicate::str::contains("xf search \"hello world\""))
        .stdout(predicate::str::contains("Formats:"))
        .stdout(predicate::str::contains("tweet"))
        .stdout(predicate::str::contains("like"))
        .stdout(predicate::str::contains("dm"))
        .stdout(predicate::str::contains("grok"))
        .stdout(predicate::str::contains("follower").not())
        .stdout(predicate::str::contains("following").not())
        .stdout(predicate::str::contains("block").not())
        .stdout(predicate::str::contains("mute").not());

    test_log!(
        "test_search_help_examples_and_types completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_cli_version() {
    test_log!("Starting test_cli_version");
    let start = Instant::now();

    let mut cmd = xf_cmd();
    cmd.arg("--version")
        .assert()
        .success()
        .stdout(predicate::str::contains("xf"));

    test_log!("test_cli_version completed in {:?}", start.elapsed());
}

#[test]
fn test_cli_no_args() {
    test_log!("Starting test_cli_no_args");
    let start = Instant::now();

    let mut cmd = xf_cmd();
    // Running with no args should show help or error
    let output = cmd.output().expect("Failed to run command");

    // Either succeeds with help or fails with usage hint
    assert!(output.status.success() || !output.stderr.is_empty());

    test_log!("test_cli_no_args completed in {:?}", start.elapsed());
}

// =============================================================================
// Index Command Tests
// =============================================================================

#[test]
fn index_machine_output_reports_committed_totals_without_progress() {
    let (_archive, archive_path) = create_minimal_archive();
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");

    for (format, verbosity) in [
        ("json", "--verbose"),
        ("jsonl", "--quiet"),
        ("json-pretty", "--verbose"),
    ] {
        let output = xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(&archive_path)
            .args(["--no-embeddings", "--format", format, verbosity])
            .output()
            .unwrap();
        let report = parse_operation_report(&output);
        assert_eq!(report["operation"], "index");
        assert_eq!(
            report["archive_path"],
            archive_path.to_string_lossy().as_ref()
        );
        assert_eq!(report["database_path"], db.to_string_lossy().as_ref());
        assert_eq!(report["index_path"], index.to_string_lossy().as_ref());
        assert_eq!(report["account_id"], "999999999");
        assert_eq!(report["username"], "test_user");
        assert_eq!(report["embeddings"]["status"], "skipped");
        assert_eq!(report["documents_indexed"], 5);
        assert_eq!(report["stats"]["tweets_count"], 3);
        assert_eq!(report["stats"]["likes_count"], 2);
        assert_eq!(report["stats"]["followers_count"], 3);
        assert!(report["elapsed_ms"].as_u64().is_some());
        assert_eq!(SearchEngine::open(&index).unwrap().doc_count(), 5);
        if format == "jsonl" {
            assert_eq!(String::from_utf8_lossy(&output.stdout).lines().count(), 1);
        }
    }

    fs::write(archive_path.join("data/like.js"), "invalid archive data").unwrap();
    xf_cmd_with_isolated_models(&db, &index)
        .arg("index")
        .arg(&archive_path)
        .args(["--no-embeddings", "--format", "json", "--verbose"])
        .assert()
        .failure()
        .stdout(predicate::str::is_empty());
    assert_eq!(SearchEngine::open(&index).unwrap().doc_count(), 5);
}

#[test]
fn index_machine_output_marks_synchronous_embeddings_completed() {
    let (_archive, archive_path) = create_minimal_archive();
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let output = xf_cmd_with_isolated_models(&db, &index)
        .arg("index")
        .arg(&archive_path)
        .args([
            "--model",
            "hash",
            "--sync-embeddings",
            "--format",
            "json",
            "--verbose",
        ])
        .output()
        .unwrap();
    let report = parse_operation_report(&output);
    assert_eq!(report["operation"], "index");
    assert_eq!(report["embeddings"]["status"], "completed");
    assert!(report["embeddings"].get("job_id").is_none());
    assert_eq!(report["documents_indexed"], 5);
    let storage = Storage::open_existing(&db).unwrap();
    assert_eq!(VectorIndex::load_from_storage(&storage).unwrap().len(), 5);
    assert!(index.join(xf::vector::VECTOR_INDEX_FILENAME).is_file());
}

#[test]
fn import_machine_output_reports_one_operation_with_optional_indexing() {
    use std::io::Write;

    let dir = TempDir::new().unwrap();
    let source = dir.path().join("archive.zip");
    let files = [
        ("export/data/manifest.js", SAMPLE_MANIFEST),
        ("export/data/tweets.js", SAMPLE_TWEETS),
        ("export/media/photo.jpg", "archived attachment"),
    ];
    let mut zip = zip::ZipWriter::new(fs::File::create(&source).unwrap());
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, content) in files {
        zip.start_file(name, options).unwrap();
        zip.write_all(content.as_bytes()).unwrap();
    }
    zip.finish().unwrap();

    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    for no_index in [true, false] {
        let destination = dir
            .path()
            .join(if no_index { "extracted" } else { "indexed" });
        let mut command = xf_cmd_with_isolated_models(&db, &index);
        command
            .env("XF_MODEL", "hash")
            .env("XF_DAEMON_SOCK", dir.path().join("missing.sock"))
            .env_remove("XF_DAEMON_SOCKET")
            .arg("import")
            .arg(&source)
            .arg("--output")
            .arg(&destination)
            .args(["--format", "jsonl", "--verbose"]);
        if no_index {
            command.arg("--no-index");
        }
        let output = command.output().unwrap();
        let report = parse_operation_report(&output);
        assert_eq!(String::from_utf8_lossy(&output.stdout).lines().count(), 1);
        assert_eq!(report["operation"], "import");
        assert_eq!(report["archive_path"], source.to_string_lossy().as_ref());
        assert_eq!(
            report["output_path"],
            destination.to_string_lossy().as_ref()
        );
        assert_eq!(report["extracted_files"], 3);
        assert_eq!(
            report["extracted_bytes"].as_u64(),
            Some(files.iter().map(|(_, content)| content.len() as u64).sum())
        );
        assert!(destination.join("media/photo.jpg").is_file());
        if no_index {
            assert!(report["index"].is_null());
            assert!(!db.exists());
            assert!(!index.exists());
        } else {
            assert_eq!(report["index"]["embeddings"]["status"], "completed");
            assert_eq!(report["index"]["documents_indexed"], 3);
            assert_eq!(report["index"]["stats"]["tweets_count"], 3);
            assert_eq!(
                report["index"]["archive_path"],
                destination.to_string_lossy().as_ref()
            );
            assert_eq!(SearchEngine::open(&index).unwrap().doc_count(), 3);
        }
    }

    let output = xf_cmd_with_isolated_models(&db, &index)
        .arg("index")
        .arg(&source)
        .args(["--no-embeddings", "--format", "json", "--quiet"])
        .output()
        .unwrap();
    let report = parse_operation_report(&output);
    assert_eq!(report["archive_path"], source.to_string_lossy().as_ref());
    assert_eq!(report["documents_indexed"], 3);
}

#[test]
fn test_index_valid_archive() {
    test_log!("Starting test_index_valid_archive");
    let start = Instant::now();

    let (_temp_dir, archive_path) = create_minimal_archive();
    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("test_index");

    test_log!("Archive path: {:?}", archive_path);
    test_log!("Database path: {:?}", db_path);
    test_log!("Index path: {:?}", index_path);

    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    // Verify database was created
    assert!(db_path.exists(), "Database file should exist");

    // Verify index directory was created
    assert!(index_path.exists(), "Index directory should exist");

    test_log!(
        "test_index_valid_archive completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_index_empty_archive() {
    test_log!("Starting test_index_empty_archive");
    let start = Instant::now();

    let (_temp_dir, archive_path) = create_empty_archive();
    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("test_index");

    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    test_log!(
        "test_index_empty_archive completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_index_nonexistent_path() {
    test_log!("Starting test_index_nonexistent_path");
    let start = Instant::now();

    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg("/nonexistent/path/to/archive")
        .assert()
        .failure();

    test_log!(
        "test_index_nonexistent_path completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_index_unicode_content() {
    test_log!("Starting test_index_unicode_content");
    let start = Instant::now();

    let (_temp_dir, archive_path) = create_unicode_archive();
    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("test_index");

    test_log!("Testing with Unicode content archive");

    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    test_log!(
        "test_index_unicode_content completed in {:?}",
        start.elapsed()
    );
}

// =============================================================================
// Search Command Tests
// =============================================================================

/// Helper to create an indexed archive and return paths.
/// Returns (`archive_temp`, `output_dir`, `db_path`, `index_path`).
/// Note: `archive_temp` must be kept alive to prevent cleanup during tests,
/// even though we've already indexed the data.
fn create_indexed_archive() -> (TempDir, TempDir, PathBuf, PathBuf) {
    let (archive_temp, archive_path) = create_minimal_archive();
    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("test_index");

    // Index the archive
    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    // Return archive_temp to keep it alive (prevents early cleanup)
    (archive_temp, output_dir, db_path, index_path)
}

#[test]
fn two_tier_search_runs_only_the_requested_vector_pass() {
    use xf::vector::{
        VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME, write_vector_index_named,
    };

    let (_archive, path) = create_minimal_archive();
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    xf_cmd()
        .arg("index")
        .arg(path)
        .arg("--db")
        .arg(&db)
        .arg("--index")
        .arg(&index)
        .arg("--no-embeddings")
        .assert()
        .success();

    let store = Storage::open(&db).unwrap();
    let query = "unmatchedsemanticquery";
    let vector = HashEmbedder::default().embed(query).unwrap();
    for (tier, file, id) in [
        ("fast", VECTOR_INDEX_FAST_FILENAME, "1234567890123456790"),
        (
            "quality",
            VECTOR_INDEX_QUALITY_FILENAME,
            "1234567890123456791",
        ),
    ] {
        store
            .store_embedding_with_model(id, "tweet", &vector, None, tier)
            .unwrap();
        store.set_embedding_model(tier, "hash-fnv1a-384").unwrap();
        write_vector_index_named(&index, &store, file, Some(tier)).unwrap();
    }
    let search = |flag: &str, disabled_model: &str| {
        let output = xf_cmd()
            .args(["search", query, "--format", "json", "--no-daemon", flag])
            .arg("--db")
            .arg(&db)
            .arg("--index")
            .arg(&index)
            .env(disabled_model, "invalid-unused-model")
            .output()
            .unwrap();
        parse_search_results(&output)
            .into_iter()
            .map(|hit| hit.id)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        search("--fast-only", "XF_TWO_TIER_QUALITY_MODEL"),
        ["1234567890123456790"]
    );
    assert_eq!(
        search("--quality-only", "XF_TWO_TIER_FAST_MODEL"),
        ["1234567890123456791"]
    );
    fs::rename(
        index.join(VECTOR_INDEX_QUALITY_FILENAME),
        dir.path().join("quality.bak"),
    )
    .unwrap();
    xf_cmd()
        .args(["search", query, "--quality-only", "--no-daemon"])
        .arg("--db")
        .arg(&db)
        .arg("--index")
        .arg(&index)
        .assert()
        .failure()
        .stderr(predicate::str::contains("No quality vector index"));
}

#[test]
fn explicit_prefixes_reach_long_note_tails_before_filtering_and_pagination() {
    let prefix = "Archive research & results from https://example.org/report";
    let full_text = format!(
        "{prefix}. {} anchor phrase astronomy internationalization Überraschungen",
        "Background discussion of archive preservation. ".repeat(120)
    );
    let posts: Vec<_> = [("9007199254740993123", "Fri Jan 09"), ("9007199254740993124", "Sat Jan 10")]
        .into_iter()
        .map(|(id, day)| serde_json::json!({"tweet":{
            "id_str":id, "created_at":format!("{day} 15:12:21 +0000 2026"),
            "full_text":"Archive research &amp; results from https://t.co/archive…",
            "entities":{"urls":[{"url":"https://t.co/archive","expanded_url":"https://example.org/report"}]}
        }}))
        .collect();
    let tweets = format!("window.YTD.tweets.part0 = {};", serde_json::json!(posts));
    let (_archive, path) = create_test_archive(Some(&tweets), None, None, None, None);
    let notes: Vec<_> = [9, 10]
        .into_iter()
        .map(|day| {
            serde_json::json!({"noteTweet":{
                "noteTweetId":format!("separate-note-{day}"),
                "createdAt":format!("2026-01-{day:02}T15:12:21.123Z"),
                "core":{"text":full_text}
            }})
        })
        .collect();
    fs::write(
        path.join("data/note-tweet.js"),
        format!(
            "window.YTD.note_tweet.part0 = {};",
            serde_json::json!(notes)
        ),
    )
    .unwrap();
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let fallback = dir.path().join("absent-index");
    xf_cmd_with_isolated_models(&db, &index)
        .args(["index", "--only", "tweet", "--no-embeddings"])
        .arg(path)
        .assert()
        .success();
    for search_index in [&index, &fallback] {
        for query in [
            "astro*",
            "text:ASTRO*",
            "INTERNATIONALIZATIO*",
            "ÜBERRASCH*",
            "\"anchor phrase\" AND astro*",
        ] {
            let output = xf_cmd_with_isolated_models(&db, search_index)
                .args([
                    "search",
                    query,
                    "--types",
                    "tweet",
                    "--mode",
                    "lexical",
                    "--sort",
                    "date-desc",
                    "--offset",
                    "1",
                    "--limit",
                    "1",
                    "--since",
                    "2026-01-09",
                    "--until",
                    "2026-01-10",
                    "--format",
                    "json",
                ])
                .output()
                .unwrap();
            let rows = parse_search_results(&output);
            assert_eq!(rows.len(), 1, "{query}");
            assert_eq!(rows[0].id, "9007199254740993123", "{query}");
            assert_eq!(rows[0].text, full_text, "{query}");
        }
    }
}

#[test]
fn hybrid_and_two_tier_pages_match_a_complete_ranking_in_both_lexical_engines() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let fallback = dir.path().join("sqlite-only");
    fs::create_dir_all(&fallback).unwrap();
    let query = "paginationneedle";
    let source_id = |prefix: &str, rank: usize| {
        if rank < 39 {
            format!("common-{rank:03}")
        } else if rank == 120 {
            "late-intersection".into()
        } else {
            format!("{prefix}-{rank:03}")
        }
    };
    let make_tweet = |id: String, text: String, rank: usize| xf::model::Tweet {
        id,
        referenced_tweets: Vec::new(),
        created_at: chrono::DateTime::from_timestamp(
            1_700_000_000,
            u32::try_from(rank).unwrap() * 1_000,
        )
        .unwrap(),
        full_text: text,
        source: None,
        favorite_count: i64::try_from(200 - rank).unwrap(),
        retweet_count: 0,
        lang: None,
        in_reply_to_status_id: (rank % 3 == 0).then(|| "parent".into()),
        in_reply_to_user_id: None,
        in_reply_to_screen_name: None,
        is_retweet: false,
        hashtags: Vec::new(),
        user_mentions: Vec::new(),
        urls: Vec::new(),
        media: Vec::new(),
    };
    let mut tweets: Vec<_> = (0..200)
        .map(|rank| {
            make_tweet(
                source_id("a", rank),
                format!("{query} {}", "filler ".repeat(rank + 1)),
                rank,
            )
        })
        .collect();
    for rank in 39..200 {
        if rank != 120 {
            tweets.push(make_tweet(
                source_id("b", rank),
                "unrelated body".into(),
                rank,
            ));
        }
    }
    let mut storage = Storage::open(&db).unwrap();
    storage.store_tweets(&tweets).unwrap();
    let engine = SearchEngine::open(&index).unwrap();
    let mut writer = engine.writer(15_000_000).unwrap();
    engine.index_tweets(&mut writer, &tweets).unwrap();
    engine.commit_for_storage(&mut writer, &storage).unwrap();
    let embedder = HashEmbedder::default();
    let query_vector = embedder.embed(query).unwrap();
    let orthogonal_axis = query_vector.iter().position(|value| *value == 0.0).unwrap();
    for rank in 0..200 {
        let score = 1.0 - f32::from(u16::try_from(rank).unwrap()) * 0.004;
        let mut vector: Vec<_> = query_vector.iter().map(|value| value * score).collect();
        vector[orthogonal_axis] = (1.0 - score * score).sqrt();
        for slot in ["default", "fast", "quality"] {
            storage
                .store_embedding_with_model(&source_id("b", rank), "tweet", &vector, None, slot)
                .unwrap();
        }
    }
    for slot in ["default", "fast", "quality"] {
        storage
            .set_embedding_model(slot, embedder.model_name())
            .unwrap();
    }
    for path in [&index, &fallback] {
        xf::vector::write_primary_vector_index(path, &storage, "default").unwrap();
        xf::vector::write_vector_index_named(
            path,
            &storage,
            xf::vector::VECTOR_INDEX_FAST_FILENAME,
            Some("fast"),
        )
        .unwrap();
        xf::vector::write_vector_index_named(
            path,
            &storage,
            xf::vector::VECTOR_INDEX_QUALITY_FILENAME,
            Some("quality"),
        )
        .unwrap();
    }
    drop(writer);
    drop(engine);
    drop(storage);

    for path in [&index, &fallback] {
        for mode in ["hybrid", "two-tier"] {
            for extra in [
                &[][..],
                &[
                    "--rerank",
                    "--reranker",
                    "hash-reranker",
                    "--rerank-top",
                    "100",
                ][..],
                &["--replies-only", "--sort", "date"][..],
            ] {
                let run = |offset: usize, limit: usize| {
                    let output = xf_cmd_with_isolated_models(&db, path)
                        .args([
                            "search",
                            query,
                            "--mode",
                            mode,
                            "--format",
                            "json",
                            "--no-daemon",
                        ])
                        .arg("--offset")
                        .arg(offset.to_string())
                        .arg("--limit")
                        .arg(limit.to_string())
                        .args(extra)
                        .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "30000")
                        .output()
                        .unwrap();
                    parse_search_results(&output)
                        .into_iter()
                        .map(|row| {
                            (
                                row.id,
                                row.result_type,
                                row.score.to_bits(),
                                row.rerank_score.map(f32::to_bits),
                                row.created_at,
                            )
                        })
                        .collect::<Vec<_>>()
                };
                let complete = run(0, 60);
                let pages: Vec<_> = [0, 20, 40]
                    .into_iter()
                    .flat_map(|offset| run(offset, 20))
                    .collect();
                assert_eq!(complete.len(), 60);
                assert_eq!(
                    pages,
                    complete,
                    "mode={mode}, engine={}, extra={extra:?}",
                    path.display()
                );
                if extra.is_empty() {
                    assert!(complete.iter().any(|row| row.0 == "late-intersection"));
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn tweet_metadata_filters_scope_every_ranking_before_pagination() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let fallback = dir.path().join("sqlite-only");
    fs::create_dir_all(&fallback).unwrap();
    let query = "facetneedle";
    let tweets: Vec<_> = (0_u32..133)
        .map(|number| {
            let eligible = number >= 128;
            xf::model::Tweet {
                id: format!("tweet-{number:03}"),
                referenced_tweets: Vec::new(),
                created_at: chrono::DateTime::from_timestamp(1_700_000_000, number * 1_000)
                    .unwrap(),
                full_text: if eligible {
                    format!("{query} {}", "filler ".repeat(200))
                } else {
                    format!("{query} rust")
                },
                source: None,
                favorite_count: i64::from(number),
                retweet_count: 50,
                lang: Some(if eligible { "en" } else { "fr" }.into()),
                in_reply_to_status_id: None,
                in_reply_to_user_id: None,
                in_reply_to_screen_name: None,
                is_retweet: !eligible,
                hashtags: vec![if eligible { "Rust" } else { "rustacean" }.into()],
                user_mentions: Vec::new(),
                urls: Vec::new(),
                media: vec![xf::model::TweetMedia {
                    id: format!("media-{number}"),
                    media_type: if eligible { "photo" } else { "video" }.into(),
                    url: "https://example.invalid/archived-media".into(),
                    local_path: None,
                    alt_text: None,
                    video_variants: Vec::new(),
                }],
            }
        })
        .collect();
    // A liked copy shares a matching tweet's ID, but must never enter its scope.
    let like = xf::model::Like {
        tweet_id: "tweet-128".into(),
        full_text: Some(query.into()),
        expanded_url: None,
    };
    let mut storage = Storage::open(&db).unwrap();
    storage.store_tweets(&tweets).unwrap();
    storage.store_likes(std::slice::from_ref(&like)).unwrap();
    let engine = SearchEngine::open(&index).unwrap();
    let mut writer = engine.writer(15_000_000).unwrap();
    engine.index_tweets(&mut writer, &tweets).unwrap();
    engine.index_likes(&mut writer, &[like]).unwrap();
    engine.commit_for_storage(&mut writer, &storage).unwrap();
    let embedder = HashEmbedder::default();
    let vector = embedder.embed(query).unwrap();
    for slot in ["default", "fast", "quality"] {
        for tweet in &tweets {
            storage
                .store_embedding_with_model(&tweet.id, "tweet", &vector, None, slot)
                .unwrap();
        }
        storage
            .store_embedding_with_model("tweet-128", "like", &vector, None, slot)
            .unwrap();
        storage
            .set_embedding_model(slot, embedder.model_name())
            .unwrap();
    }
    for path in [&index, &fallback] {
        xf::vector::write_primary_vector_index(path, &storage, "default").unwrap();
        for (slot, filename) in [
            ("fast", xf::vector::VECTOR_INDEX_FAST_FILENAME),
            ("quality", xf::vector::VECTOR_INDEX_QUALITY_FILENAME),
        ] {
            xf::vector::write_vector_index_named(path, &storage, filename, Some(slot)).unwrap();
        }
    }
    drop(writer);
    drop(engine);
    drop(storage);

    for path in [&index, &fallback] {
        for mode in ["lexical", "semantic", "hybrid", "two-tier"] {
            for sort in ["relevance", "date", "date-desc", "engagement"] {
                let run = |offset: usize, limit: usize, extra: &[&str]| {
                    let output = xf_cmd_with_isolated_models(&db, path)
                        .args([
                            "search",
                            query,
                            "--mode",
                            mode,
                            "--format",
                            "json",
                            "--lang",
                            "EN",
                            "--hashtag",
                            "#rUsT",
                            "--media",
                            "photo",
                            "--no-retweets",
                            "--no-daemon",
                            "--sort",
                            sort,
                        ])
                        .arg("--offset")
                        .arg(offset.to_string())
                        .arg("--limit")
                        .arg(limit.to_string())
                        .args(extra)
                        .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "30000")
                        .output()
                        .unwrap();
                    let rows = parse_search_results(&output);
                    assert!(rows.iter().all(|row| {
                        row.result_type == xf::model::SearchResultType::Tweet
                            && (128..133).any(|n| row.id == format!("tweet-{n:03}"))
                    }));
                    rows.into_iter().map(|row| row.id).collect::<Vec<_>>()
                };
                let complete = run(0, 20, &[]);
                assert_eq!(complete.len(), 5, "mode={mode}, sort={sort}, {path:?}");
                let pages: Vec<_> = [0, 2, 4]
                    .into_iter()
                    .flat_map(|offset| run(offset, 2, &[]))
                    .collect();
                assert_eq!(pages, complete, "mode={mode}, sort={sort}, {path:?}");
                assert!(run(5, 2, &[]).is_empty());
                if sort == "relevance" {
                    assert_eq!(
                        run(
                            0,
                            2,
                            &[
                                "--rerank",
                                "--reranker",
                                "hash-reranker",
                                "--rerank-top",
                                "5",
                            ]
                        )
                        .len(),
                        2
                    );
                }
            }
        }
    }
    for flags in [
        &["--lang", "en", "--types", "like"][..],
        &["--hashtag", "rust", "--types", "tweet,dm"][..],
        &["--media", "photo", "--sender", "someone"][..],
        &["--no-retweets", "--retweets-only"][..],
    ] {
        xf_cmd_with_isolated_models(&db, &index)
            .args(["search", query, "--mode", "lexical"])
            .args(flags)
            .assert()
            .failure();
    }
    // An empty metadata scope needs no model files, even for semantic search.
    let output = xf_cmd_with_isolated_models(&db, &index)
        .args([
            "search",
            query,
            "--mode",
            "semantic",
            "--lang",
            "zz",
            "--model",
            "not-an-installed-model",
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(parse_search_results(&output).is_empty());
}

#[test]
fn zero_quality_budget_does_not_change_the_ranking_at_an_empty_page() {
    let (_archive, archive_path) = create_test_archive(Some(SAMPLE_TWEETS), None, None, None, None);
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let fallback = dir.path().join("sqlite-only");
    fs::create_dir_all(&fallback).unwrap();
    xf_cmd_with_isolated_models(&db, &index)
        .arg("index")
        .arg(archive_path)
        .arg("--no-embeddings")
        .assert()
        .success();
    let storage = Storage::open(&db).unwrap();
    let query = "qualitypaginationneedle";
    let embedder = HashEmbedder::default();
    let vector = embedder.embed(query).unwrap();
    for (slot, id) in [
        ("fast", "1234567890123456789"),
        ("quality", "1234567890123456791"),
    ] {
        storage
            .store_embedding_with_model(id, "tweet", &vector, None, slot)
            .unwrap();
        storage
            .set_embedding_model(slot, embedder.model_name())
            .unwrap();
    }
    for path in [&index, &fallback] {
        xf::vector::write_vector_index_named(
            path,
            &storage,
            xf::vector::VECTOR_INDEX_FAST_FILENAME,
            Some("fast"),
        )
        .unwrap();
        xf::vector::write_vector_index_named(
            path,
            &storage,
            xf::vector::VECTOR_INDEX_QUALITY_FILENAME,
            Some("quality"),
        )
        .unwrap();
    }
    drop(storage);
    for path in [&index, &fallback] {
        let run = |offset: usize, limit: usize, extra: &[&str]| {
            let output = xf_cmd_with_isolated_models(&db, path)
                .args([
                    "search",
                    query,
                    "--mode",
                    "two-tier",
                    "--format",
                    "json",
                    "--no-daemon",
                ])
                .arg("--offset")
                .arg(offset.to_string())
                .arg("--limit")
                .arg(limit.to_string())
                .args(extra)
                .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "0")
                .output()
                .unwrap();
            parse_search_results(&output)
                .into_iter()
                .map(|row| row.id)
                .collect::<Vec<_>>()
        };
        assert_eq!(run(0, 10, &[]), ["1234567890123456789"]);
        assert_eq!(run(0, 1, &[]), ["1234567890123456789"]);
        assert!(run(1, 1, &[]).is_empty());
        // The only fast hit is January 8. If every fast hit fails the date
        // predicate, quality is mandatory even with an optional budget of zero.
        assert_eq!(
            run(0, 1, &["--since", "2025-01-10"]),
            ["1234567890123456791"]
        );
    }
}

#[test]
fn list_conversations_matches_archived_participants_before_the_limit() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let storage = Storage::open(&db).unwrap();
    // A legacy direct-conversation row stores a comma-separated member list.
    // An event-only group records its members exclusively in metadata.
    storage.connection().execute_batch(
        r#"INSERT INTO dm_conversations (conversation_id, participant_ids, message_count, last_message_at)
           VALUES ('unrelated-room', '420,9', 1, '2025-02-01T00:00:00Z'),
                  ('direct-room', '8,42', 1, '2025-01-01T00:00:00Z'),
                  ('event-room', '', 0, NULL);
           INSERT INTO dm_group_metadata (conversation_id, details_json)
           VALUES ('event-room', '{"latest_name":null,"participant_ids":["42","7"]}');"#,
    ).unwrap();
    drop(storage);
    let command = || xf_cmd_with_isolated_models(&db, &index);
    let ids = |participant: &str, limit: &str| {
        let output = command()
            .args([
                "list",
                "conversations",
                "--participant",
                participant,
                "--limit",
                limit,
                "--format",
                "json",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Vec<xf::model::DmConversationSummary>>(&output.stdout)
            .unwrap()
            .into_iter()
            .map(|row| row.conversation_id)
            .collect::<Vec<_>>()
    };
    assert_eq!(ids("42", "1"), ["direct-room"]);
    assert_eq!(ids("42", "2"), ["direct-room", "event-room"]);
    assert_eq!(ids("420", "2"), ["unrelated-room"]);
    assert!(ids("4", "2").is_empty());
    assert!(ids("42", "0").is_empty());
    command()
        .args(["list", "tweets", "--participant", "42"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("list conversations"));
    command()
        .args(["shell", "--no-history", "--page-size", "1"])
        .write_stdin("list conversations --participant 42\nquit\n")
        .assert()
        .success()
        .stdout(predicate::str::contains("direct-room"))
        .stdout(predicate::str::contains("unrelated-room").not())
        .stdout(predicate::str::contains("event-room").not());
}

#[test]
fn conversation_search_restricts_each_ranking_before_pagination() {
    let room = "room'42-with-an-exact-long-id";
    let sender = "sender'42";
    let participant = "guest'42";
    let message = |id: &str, author: &str, recipient: Option<&str>| serde_json::json!({"messageCreate": {
        "id": id, "senderId": author, "recipientId": recipient, "text": "needle",
        "createdAt": "2025-01-01T00:00:00Z"
    }});
    // More outside messages than the hybrid candidate window. Filtering only
    // the final page would keep the higher-scoring outsiders and lose our DMs.
    let outsiders: Vec<_> = (0..130).map(|i| format!("a{i:03}")).collect();
    let mut direct: Vec<_> = outsiders.iter()
        .map(|id| message(id, "other", Some(sender)))
        .collect();
    direct.push(message("y", sender, Some("other")));
    let archive = serde_json::json!([{"dmConversation": {"conversationId": "outside", "messages": direct}}]);
    let data = format!("window.YTD.direct_messages.part0 = {archive};");
    let (_archive, path) = create_test_archive(None, None, None, None, Some(&data));
    let group = serde_json::json!([{"dmConversation": {"conversationId": room, "messages": [
        {"participantsJoin": {"userIds": [participant]}},
        message("z1", sender, None), message("z2", "other", None)
    ]}}]);
    fs::write(
        path.join("data/direct-messages-group.js"),
        format!("window.YTD.direct_messages_group.part0 = {group};"),
    ).unwrap();
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let command = || xf_cmd_with_isolated_models(&db, &index);
    command().args(["index", "--no-embeddings"]).arg(path).assert().success();

    command()
        .args(["list", "conversations", "--format", "text"])
        .assert()
        .success()
        .stdout(predicate::str::contains(room));

    // Empty scopes require neither model files nor a running daemon.
    for mode in ["lexical", "semantic", "hybrid", "two-tier"] {
        for flag in ["--conversation", "--sender", "--participant"] {
            let output = command()
                .args([
                    "search", "needle", flag, "missing", "--mode", mode,
                    "--no-daemon", "--format", "json",
                ])
                .output()
                .unwrap();
            assert!(parse_search_results(&output).is_empty(), "{flag} {mode}");
        }
    }

    let store = Storage::open(&db).unwrap();
    let query = HashEmbedder::default().embed("needle").unwrap();
    let mut vectors: Vec<_> = outsiders.iter()
        .map(|id| (id.clone(), "dm".to_owned(), query.clone(), None))
        .collect();
    let distant: Vec<_> = query.iter().map(|v| -v).collect();
    for id in ["y", "z1", "z2"] {
        vectors.push((id.into(), "dm".into(), distant.clone(), None));
    }
    for slot in ["default", "fast", "quality"] {
        store.store_embeddings_batch_with_model(&vectors, slot).unwrap();
        store.set_embedding_model(slot, "hash-fnv1a-384").unwrap();
    }
    store.set_primary_embedding_model_id("default").unwrap();
    drop(store);

    for sqlite_only in [false, true] {
        if sqlite_only {
            fs::rename(&index, dir.path().join("saved-index")).unwrap();
        }
        for mode in ["lexical", "semantic", "hybrid", "two-tier"] {
            let mut ids = Vec::new();
            for offset in ["0", "1"] {
                let result = command().args([
                    "search", "needle", "--conversation", room, "--mode", mode,
                    "--limit", "1", "--offset", offset, "--no-daemon", "--format", "json",
                ]).output().unwrap();
                let rows = parse_search_results(&result);
                assert_eq!(rows.len(), 1, "{mode} sqlite_only={sqlite_only} offset={offset}");
                assert_eq!(rows[0].metadata["conversation_id"], room);
                ids.push(rows[0].id.clone());
            }
            ids.sort();
            assert_eq!(ids, ["z1", "z2"]);

            let by_participant = command().args([
                "search", "needle", "--participant", participant, "--mode", mode,
                "--limit", "2", "--no-daemon", "--format", "json",
            ]).output().unwrap();
            let mut in_room = parse_search_results(&by_participant);
            in_room.sort_by(|a, b| a.id.cmp(&b.id));
            assert_eq!(in_room.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["z1", "z2"]);

            let by_sender = command().args([
                "search", "needle", "--sender", sender, "--mode", mode,
                "--no-daemon", "--format", "json", "--limit", "2",
            ]).output().unwrap();
            let mut sent = parse_search_results(&by_sender);
            sent.sort_by(|a, b| a.id.cmp(&b.id));
            assert_eq!(sent.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["y", "z1"]);
            assert!(sent.iter().all(|r| r.metadata["sender_id"] == sender));

            let combined = command().args([
                "search", "needle", "--sender", sender, "--conversation", room,
                "--participant", participant, "--mode", mode,
                "--no-daemon", "--format", "json", "--limit", "1",
            ]).output().unwrap();
            let matches = parse_search_results(&combined);
            assert_eq!(matches.len(), 1);
            assert_eq!(matches[0].id, "z1");
        }
        let output = command().args([
            "search", "", "--sender", sender, "--conversation", room, "--context",
            "--mode", "lexical", "--format", "json",
        ]).output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let context: Value = serde_json::from_slice(&output.stdout).unwrap();
        let groups = context.as_array().unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0]["conversation_id"], room);
        let messages = groups[0]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert!(messages.iter().all(|m| m["is_match"] == (m["id"] == "z1")));
    }
    let disjoint = command().args([
        "search", "", "--participant", participant, "--conversation", "outside",
        "--mode", "lexical", "--format", "json",
    ]).output().unwrap();
    assert!(parse_search_results(&disjoint).is_empty());
    command().args(["search", "needle", "--participant", participant, "--types", "tweet"])
        .assert().failure().stderr(predicate::str::contains("--participant only supports --types dm"));
    command().args(["search", "needle", "--sender", sender, "--types", "tweet"])
        .assert().failure().stderr(predicate::str::contains("--sender only supports --types dm"));
    command().args(["search", "needle", "--conversation", room, "--types", "tweet"])
        .assert().failure().stderr(predicate::str::contains("--conversation only supports --types dm"));
}

#[test]
fn grok_chat_and_sender_search_restricts_all_modes_before_pagination() {
    use xf::model::{DirectMessage, DmConversation, GrokMessage};

    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let chat = "chat_%'雪_under_score";
    let role = "assistant_role";
    let message = |chat: &str, sender: &str, nanos| GrokMessage {
        chat_id: chat.into(), message: "needle".into(), sender: sender.into(),
        created_at: chrono::DateTime::from_timestamp(1_700_000_000, nanos).unwrap(),
        grok_mode: Some("fun".into()),
    };
    let selected = [message(chat, role, 1), message(chat, role, 2)];
    let mut messages: Vec<_> = (0..130).map(|i| message("outside", "user", i)).collect();
    messages.extend(selected.iter().cloned());
    messages.extend([message(chat, "user", 1), message("chat_A'雪_under_score", role, 1)]);
    let dm = DmConversation {
        conversation_id: chat.into(),
        messages: vec![DirectMessage {
            id: selected[0].search_document_id(), conversation_id: chat.into(),
            sender_id: role.into(), recipient_id: "recipient".into(), text: "needle".into(),
            created_at: selected[0].created_at, urls: vec![], media_urls: vec![],
            media_paths: Default::default(),
        }],
    };
    let mut store = Storage::open(&db).unwrap();
    store.store_grok_messages(&messages).unwrap();
    store.store_dm_conversations(std::slice::from_ref(&dm)).unwrap();
    {
        let engine = SearchEngine::open(&index).unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();
        engine.index_grok_messages(&mut writer, &messages).unwrap();
        engine.index_dms(&mut writer, std::slice::from_ref(&dm)).unwrap();
        engine.commit_for_storage(&mut writer, &store).unwrap();
    }
    let command = || xf_cmd_with_isolated_models(&db, &index);
    for mode in ["lexical", "semantic", "hybrid", "two-tier"] {
        let output = command().args([
            "search", "needle", "--types", "grok", "--conversation", "missing",
            "--mode", mode, "--daemon", "--format", "json",
        ]).output().unwrap();
        assert!(parse_search_results(&output).is_empty(), "{mode}");
    }
    let vector = HashEmbedder::default().embed("needle").unwrap();
    let distant: Vec<_> = vector.iter().map(|value| -value).collect();
    let mut vectors: Vec<_> = messages.iter().map(|message| {
        let embedding = if message.chat_id == chat { &distant } else { &vector };
        (message.search_document_id(), "grok".into(), embedding.clone(), None)
    }).collect();
    vectors.push((dm.messages[0].id.clone(), "dm".into(), vector, None));
    for slot in ["default", "fast", "quality"] {
        store.store_embeddings_batch_with_model(&vectors, slot).unwrap();
        store.set_embedding_model(slot, "hash-fnv1a-384").unwrap();
    }
    store.set_primary_embedding_model_id("default").unwrap();
    drop(store);
    for sqlite_only in [false, true] {
        if sqlite_only {
            fs::rename(&index, dir.path().join("saved-index")).unwrap();
        }
        for mode in ["lexical", "semantic", "hybrid", "two-tier"] {
            let mut ids = Vec::new();
            for offset in ["0", "1"] {
                let output = command().args([
                    "search", "needle", "--types", "grok", "--conversation", chat,
                    "--sender", role, "--mode", mode, "--limit", "1", "--offset", offset,
                    "--no-daemon", "--format", "json", "--reranker", "hash-reranker",
                ]).output().unwrap();
                let rows = parse_search_results(&output);
                assert_eq!(rows.len(), 1, "{mode} sqlite_only={sqlite_only} offset={offset}");
                assert_eq!(rows[0].result_type, xf::SearchResultType::GrokMessage);
                assert_eq!(rows[0].metadata["chat_id"], chat);
                assert_eq!(rows[0].metadata["sender"], role);
                ids.push(rows[0].id.clone());
            }
            ids.sort();
            let mut expected: Vec<_> = selected.iter().map(GrokMessage::search_document_id).collect();
            expected.sort();
            assert_eq!(ids, expected, "{mode} sqlite_only={sqlite_only}");
        }
        let default_dm = command().args([
            "search", "needle", "--conversation", chat, "--sender", role,
            "--mode", "lexical", "--format", "json",
        ]).output().unwrap();
        let rows = parse_search_results(&default_dm);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].result_type, xf::SearchResultType::DirectMessage);
        let context = command().args([
            "search", "needle", "--types", "grok", "--conversation", chat,
            "--sender", role, "--context", "--mode", "lexical", "--sort", "date",
            "--limit", "1", "--format", "json",
        ]).output().unwrap();
        assert!(context.status.success(), "{}", String::from_utf8_lossy(&context.stderr));
        let rooms: Vec<Value> = serde_json::from_slice(&context.stdout).unwrap();
        assert_eq!(rooms.len(), 1);
        assert_eq!(rooms[0]["chat_id"], chat);
        let transcript = rooms[0]["messages"].as_array().unwrap();
        assert_eq!(transcript.len(), 3);
        assert_eq!(transcript.iter().filter(|row| row["is_match"] == true).count(), 1);
        assert!(transcript.iter().any(|row| row["sender"] == "user" && row["is_match"] == false));
    }
    for types in ["dm,grok", "all", "tweet"] {
        command().args(["search", "needle", "--types", types, "--conversation", chat])
            .assert().failure().stderr(predicate::str::contains("only supports --types dm or --types grok"));
    }
    command().args(["search", "needle", "--types", "grok", "--participant", role])
        .assert().failure().stderr(predicate::str::contains("--participant only supports --types dm"));
}

#[test]
fn test_search_basic_query() {
    test_log!("Starting test_search_basic_query");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    test_log!("Searching for 'rust'");

    let mut cmd = xf_cmd();
    cmd.arg("search")
        .arg("rust")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success()
        .stdout(predicate::str::contains("Rust").or(predicate::str::contains("rust")));

    test_log!("test_search_basic_query completed in {:?}", start.elapsed());
}

#[test]
fn test_search_no_results() {
    test_log!("Starting test_search_no_results");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    test_log!("Searching for 'xyznonexistent123'");

    let mut cmd = xf_cmd();
    cmd.arg("search")
        .arg("xyznonexistent123")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    test_log!("test_search_no_results completed in {:?}", start.elapsed());
}

#[test]
fn test_search_with_limit() {
    test_log!("Starting test_search_with_limit");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    test_log!("Searching with limit 1");

    let mut cmd = xf_cmd();
    cmd.arg("search")
        .arg("tweet")
        .arg("--limit")
        .arg("1")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    test_log!("test_search_with_limit completed in {:?}", start.elapsed());
}

#[test]
fn test_search_type_filter_tweets() {
    test_log!("Starting test_search_type_filter_tweets");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    test_log!("Searching with type filter: tweet");

    let mut cmd = xf_cmd();
    cmd.arg("search")
        .arg("rust")
        .arg("--types")
        .arg("tweet")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    test_log!(
        "test_search_type_filter_tweets completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_search_type_filter_likes() {
    test_log!("Starting test_search_type_filter_likes");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    test_log!("Searching with type filter: like");

    let mut cmd = xf_cmd();
    cmd.arg("search")
        .arg("database")
        .arg("--types")
        .arg("like")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    test_log!(
        "test_search_type_filter_likes completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_search_with_named_period_filters() {
    test_log!("Starting test_search_with_named_period_filters");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    test_log!("Searching with named period filters");

    let mut cmd = xf_cmd();
    cmd.arg("search")
        .arg("rust")
        .arg("--since")
        .arg("Jan 2025")
        .arg("--until")
        .arg("Jan 2025")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success()
        .stdout(predicate::str::contains("Rust").or(predicate::str::contains("rust")));

    test_log!(
        "test_search_with_named_period_filters completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_search_verbose_date_parse_output() {
    test_log!("Starting test_search_verbose_date_parse_output");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    test_log!("Searching with verbose date parsing output");

    let mut cmd = xf_cmd();
    cmd.arg("search")
        .arg("rust")
        .arg("--since")
        .arg("2025-01-09")
        .arg("--verbose")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success()
        .stderr(predicate::str::contains("Parsed --since '2025-01-09' as"));

    test_log!(
        "test_search_verbose_date_parse_output completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_search_invalid_date_expression() {
    test_log!("Starting test_search_invalid_date_expression");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    test_log!("Searching with invalid date expression");

    let mut cmd = xf_cmd();
    cmd.arg("search")
        .arg("rust")
        .arg("--since")
        .arg("notadate")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .failure()
        .stderr(predicate::str::contains("could not be parsed"));

    test_log!(
        "test_search_invalid_date_expression completed in {:?}",
        start.elapsed()
    );
}

// =============================================================================
// Stats Command Tests
// =============================================================================

#[test]
fn test_stats_after_indexing() {
    test_log!("Starting test_stats_after_indexing");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    test_log!("Getting stats");

    let mut cmd = xf_cmd();
    cmd.arg("stats")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success()
        // Should contain count information
        .stdout(
            predicate::str::contains("tweet")
                .or(predicate::str::contains("Tweet"))
                .or(predicate::str::contains("3")),
        );

    test_log!(
        "test_stats_after_indexing completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_stats_nonexistent_db() {
    test_log!("Starting test_stats_nonexistent_db");
    let start = Instant::now();

    let mut cmd = xf_cmd();
    cmd.arg("stats")
        .arg("--db")
        .arg("/nonexistent/path/to/db.db")
        .assert()
        .failure();

    test_log!(
        "test_stats_nonexistent_db completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_stats_text_output_counts() {
    test_log!("Starting test_stats_text_output_counts");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    let mut cmd = xf_cmd();
    let output = cmd
        .arg("stats")
        .arg("--no-color")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .env("NO_COLOR", "1")
        .output()
        .expect("Failed to run stats command");

    assert!(
        output.status.success(),
        "xf stats failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let expectations = [
        ("Tweets:", "3"),
        ("Likes:", "2"),
        ("DM Conversations:", "0"),
        ("DM Messages:", "0"),
        ("Grok Messages:", "0"),
        ("Followers:", "3"),
        ("Following:", "2"),
        ("Blocks:", "0"),
        ("Mutes:", "0"),
    ];

    for (label, expected) in expectations {
        let value = extract_stat_value(&stdout, label)
            .unwrap_or_else(|| panic!("Missing stats line for label: {label}"));
        assert_eq!(value, expected, "Mismatch for {label}");
    }

    test_log!(
        "test_stats_text_output_counts completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_stats_json_output_counts() {
    test_log!("Starting test_stats_json_output_counts");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    let mut cmd = xf_cmd();
    let output = cmd
        .arg("stats")
        .arg("--format")
        .arg("json")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .output()
        .expect("Failed to run stats command");

    let json = parse_stats_json(&output);
    assert_eq!(json["tweets_count"].as_i64(), Some(3));
    assert_eq!(json["likes_count"].as_i64(), Some(2));
    assert_eq!(json["dm_conversations_count"].as_i64(), Some(0));
    assert_eq!(json["dms_count"].as_i64(), Some(0));
    assert_eq!(json["grok_messages_count"].as_i64(), Some(0));
    assert_eq!(json["followers_count"].as_i64(), Some(3));
    assert_eq!(json["following_count"].as_i64(), Some(2));
    assert_eq!(json["blocks_count"].as_i64(), Some(0));
    assert_eq!(json["mutes_count"].as_i64(), Some(0));
    assert!(json["first_tweet_date"].is_string());
    assert!(json["last_tweet_date"].is_string());

    test_log!(
        "test_stats_json_output_counts completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_stats_json_detailed_output() {
    test_log!("Starting test_stats_json_detailed_output");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    let mut cmd = xf_cmd();
    let output = cmd
        .arg("stats")
        .arg("--format")
        .arg("json")
        .arg("--detailed")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .output()
        .expect("Failed to run stats command");

    let json = parse_stats_json(&output);
    let stats = json
        .get("stats")
        .and_then(|value| value.as_object())
        .expect("Missing stats object in detailed output");
    assert_eq!(stats.get("tweets_count").and_then(Value::as_i64), Some(3));
    assert_eq!(stats.get("likes_count").and_then(Value::as_i64), Some(2));
    assert!(json.get("detailed").and_then(Value::as_array).is_some());

    test_log!(
        "test_stats_json_detailed_output completed in {:?}",
        start.elapsed()
    );
}

// =============================================================================
// Output Format Tests
// =============================================================================

#[test]
fn test_search_json_output() {
    test_log!("Starting test_search_json_output");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    test_log!("Searching with JSON output format");

    let mut cmd = xf_cmd();
    let output = cmd
        .arg("search")
        .arg("rust")
        .arg("--format")
        .arg("json")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .output()
        .expect("Failed to run command");

    if output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        // JSON output should be valid JSON or empty
        if !stdout.trim().is_empty() {
            // Should at least have JSON-like structure
            assert!(
                stdout.contains('[') || stdout.contains('{'),
                "JSON output should contain JSON structure: {stdout}"
            );
        }
    }

    test_log!("test_search_json_output completed in {:?}", start.elapsed());
}

#[test]
fn test_search_semantic_score_semantics() {
    test_log!("Starting test_search_semantic_score_semantics");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();
    let query = "rust";
    let limit = 3usize;
    let doc_types = [DocType::Tweet];

    let mut cmd = xf_cmd();
    let output = cmd
        .arg("search")
        .arg(query)
        .arg("--mode")
        .arg("semantic")
        .arg("--types")
        .arg("tweet")
        .arg("--limit")
        .arg(limit.to_string())
        .arg("--format")
        .arg("json")
        .arg("--quiet") // Suppress INFO logs that pollute JSON output
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .output()
        .expect("Failed to run command");

    let results = parse_search_results(&output);
    let expected_results =
        expected_semantic_results(&db_path, &index_path, query, limit, &doc_types);

    assert!(
        !expected_results.is_empty(),
        "Expected semantic results to be non-empty"
    );

    let actual_ids: Vec<_> = results.iter().map(|r| r.id.clone()).collect();
    let expected_ids: Vec<_> = expected_results.iter().map(|r| r.id.clone()).collect();
    assert_eq!(
        actual_ids,
        expected_ids,
        "Semantic result ids mismatch\nactual: {}\nexpected: {}",
        format_id_scores(&results),
        format_id_scores(&expected_results)
    );

    for (idx, (actual, expected_result)) in results.iter().zip(expected_results.iter()).enumerate()
    {
        let delta = (actual.score - expected_result.score).abs();
        assert!(
            delta <= 1e-6,
            "Semantic score mismatch at idx {idx} id {}: actual {:.6} expected {:.6}\nactual: {}\nexpected: {}",
            actual.id,
            actual.score,
            expected_result.score,
            format_id_scores(&results),
            format_id_scores(&expected_results)
        );
    }

    test_log!(
        "test_search_semantic_score_semantics completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_search_hybrid_score_semantics() {
    test_log!("Starting test_search_hybrid_score_semantics");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();
    let query = "rust";
    let limit = 3usize;
    let offset = 0usize;
    let doc_types = [DocType::Tweet];

    let mut cmd = xf_cmd();
    let output = cmd
        .arg("search")
        .arg(query)
        .arg("--mode")
        .arg("hybrid")
        .arg("--types")
        .arg("tweet")
        .arg("--limit")
        .arg(limit.to_string())
        .arg("--format")
        .arg("json")
        .arg("--quiet") // Suppress INFO logs that pollute JSON output
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .output()
        .expect("Failed to run command");

    let results = parse_search_results(&output);
    let expected = expected_hybrid_scores(&db_path, &index_path, query, limit, offset, &doc_types);

    assert!(
        !expected.is_empty(),
        "Expected hybrid results to be non-empty"
    );

    let actual_pairs: Vec<(String, f32)> =
        results.iter().map(|r| (r.id.clone(), r.score)).collect();
    let actual_ids: Vec<_> = actual_pairs.iter().map(|(id, _)| id.clone()).collect();
    let expected_ids: Vec<_> = expected.iter().map(|(id, _)| id.clone()).collect();

    assert_eq!(
        actual_ids,
        expected_ids,
        "Hybrid result ids mismatch\nactual: {}\nexpected: {}",
        format_id_scores_pairs(&actual_pairs),
        format_id_scores_pairs(&expected)
    );

    for (idx, ((actual_id, actual_score), (_, expected_score))) in
        actual_pairs.iter().zip(expected.iter()).enumerate()
    {
        let delta = (*actual_score - *expected_score).abs();
        assert!(
            delta <= 1e-6,
            "Hybrid score mismatch at idx {idx} id {}: actual {:.6} expected {:.6}\nactual: {}\nexpected: {}",
            actual_id,
            actual_score,
            expected_score,
            format_id_scores_pairs(&actual_pairs),
            format_id_scores_pairs(&expected)
        );
    }

    test_log!(
        "test_search_hybrid_score_semantics completed in {:?}",
        start.elapsed()
    );
}

// =============================================================================
// Error Handling Tests
// =============================================================================

#[test]
fn test_invalid_command() {
    test_log!("Starting test_invalid_command");
    let start = Instant::now();

    let mut cmd = xf_cmd();
    cmd.arg("nonexistent_command")
        .assert()
        .failure()
        .stderr(predicate::str::contains("error").or(predicate::str::contains("unrecognized")));

    test_log!("test_invalid_command completed in {:?}", start.elapsed());
}

#[test]
fn test_missing_required_args() {
    test_log!("Starting test_missing_required_args");
    let start = Instant::now();

    // Index with non-existent archive path should fail
    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg("/nonexistent/path/to/archive")
        .assert()
        .failure();

    // Search without query should fail
    let mut cmd = xf_cmd();
    cmd.arg("search").assert().failure();

    test_log!(
        "test_missing_required_args completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_search_missing_index() {
    test_log!("Starting test_search_missing_index");
    let start = Instant::now();

    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("missing_index");

    fs::write(&db_path, "").expect("Failed to create test db file");

    let mut cmd = xf_cmd();
    cmd.arg("search")
        .arg("rust")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .failure()
        .stderr(predicate::str::contains("Search index missing"));

    test_log!(
        "test_search_missing_index completed in {:?}",
        start.elapsed()
    );
}

// =============================================================================
// Quiet/Verbose Mode Tests
// =============================================================================

#[test]
fn test_quiet_mode() {
    test_log!("Starting test_quiet_mode");
    let start = Instant::now();

    let (_temp_dir, archive_path) = create_minimal_archive();
    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("test_index");

    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .arg("--quiet")
        .assert()
        .success();

    test_log!("test_quiet_mode completed in {:?}", start.elapsed());
}

#[test]
fn test_verbose_mode() {
    test_log!("Starting test_verbose_mode");
    let start = Instant::now();

    let (_temp_dir, archive_path) = create_minimal_archive();
    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("test_index");

    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .arg("--verbose")
        .assert()
        .success();

    test_log!("test_verbose_mode completed in {:?}", start.elapsed());
}

// =============================================================================
// Performance Tests (Basic)
// =============================================================================

#[test]
fn test_index_performance_basic() {
    test_log!("Starting test_index_performance_basic");
    let start = Instant::now();

    let (_temp_dir, archive_path) = create_minimal_archive();
    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("test_index");

    let index_start = Instant::now();

    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    let index_time = index_start.elapsed();
    test_log!("Indexing took {:?}", index_time);

    // Basic performance check - indexing a small archive should be fast
    assert!(
        index_time.as_secs() < 30,
        "Indexing small archive took too long: {index_time:?}"
    );

    test_log!(
        "test_index_performance_basic completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_search_performance_basic() {
    test_log!("Starting test_search_performance_basic");
    let start = Instant::now();

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    let search_start = Instant::now();

    let mut cmd = xf_cmd();
    cmd.arg("search")
        .arg("rust")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    let search_time = search_start.elapsed();
    test_log!("Search took {:?}", search_time);

    // Search should be very fast (sub-second)
    assert!(
        search_time.as_secs() < 5,
        "Search took too long: {search_time:?}"
    );

    test_log!(
        "test_search_performance_basic completed in {:?}",
        start.elapsed()
    );
}

// =============================================================================
// Doctor Command Tests (xf-11.4.6)
// =============================================================================

#[test]
fn test_doctor_with_valid_archive() {
    test_log!("Starting test_doctor_with_valid_archive");
    let start = Instant::now();

    let (_archive_temp, archive_path) = create_minimal_archive();
    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("test_index");

    // First index the archive
    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    // Then run doctor with archive path
    let mut cmd = xf_cmd();
    cmd.arg("doctor")
        .arg("--archive")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success()
        .stdout(predicate::str::contains("Archive").or(predicate::str::contains("passed")));

    test_log!(
        "test_doctor_with_valid_archive completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_doctor_json_output() {
    test_log!("Starting test_doctor_json_output");
    let start = Instant::now();

    let (_archive_temp, archive_path) = create_minimal_archive();
    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("test_index");

    // First index the archive
    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    // Run doctor with JSON output (use --quiet to suppress info logs)
    let mut cmd = xf_cmd();
    let output = cmd
        .arg("--quiet") // Suppress info logs that could pollute JSON output
        .arg("doctor")
        .arg("--archive")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .arg("--format")
        .arg("json")
        .output()
        .expect("Failed to run command");

    assert!(output.status.success(), "Doctor command should succeed");

    let stdout = String::from_utf8_lossy(&output.stdout);
    // Validate JSON structure
    let json: serde_json::Value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
        test_log!("Doctor JSON parse failed: {e}. Output: {stdout}");
        serde_json::Value::Null
    });
    assert!(
        json.is_object(),
        "Output should be valid JSON object. Output: {stdout}"
    );

    // Check expected fields in JSON output
    assert!(json.get("checks").is_some(), "Should have 'checks' field");
    assert!(json.get("summary").is_some(), "Should have 'summary' field");
    assert!(
        json.get("runtime_ms").is_some(),
        "Should have 'runtime_ms' field"
    );

    test_log!("test_doctor_json_output completed in {:?}", start.elapsed());
}

#[test]
fn test_doctor_without_archive() {
    test_log!("Starting test_doctor_without_archive");
    let start = Instant::now();

    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("nonexistent.db");
    let index_path = output_dir.path().join("nonexistent_index");

    // Run doctor without archive or database - should warn but not crash
    let mut cmd = xf_cmd();
    cmd.arg("doctor")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success() // Should succeed even with warnings
        .stdout(predicate::str::contains("warning").or(predicate::str::contains("Warning")));

    test_log!(
        "test_doctor_without_archive completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_doctor_performance_check() {
    test_log!("Starting test_doctor_performance_check");
    let start = Instant::now();

    let (_archive_temp, archive_path) = create_minimal_archive();
    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("test_index");

    // Index first
    let mut cmd = xf_cmd();
    cmd.arg("index")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success();

    // Run doctor and check performance benchmarks are included
    let mut cmd = xf_cmd();
    cmd.arg("doctor")
        .arg("--archive")
        .arg(&archive_path)
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .success()
        // Should include performance checks
        .stdout(predicate::str::contains("Performance").or(predicate::str::contains("Latency")));

    // Doctor should complete reasonably fast
    let elapsed = start.elapsed();
    assert!(
        elapsed.as_secs() < 30,
        "Doctor command took too long: {elapsed:?}"
    );

    test_log!("test_doctor_performance_check completed in {:?}", elapsed);
}

// =============================================================================
// Shell Command Tests (xf-11.3.4)
// =============================================================================

#[test]
fn test_shell_help() {
    test_log!("Starting test_shell_help");
    let start = Instant::now();

    let mut cmd = xf_cmd();
    cmd.arg("shell")
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("Launch interactive REPL mode"))
        .stdout(predicate::str::contains("--prompt"))
        .stdout(predicate::str::contains("--page-size"))
        .stdout(predicate::str::contains("--no-history"))
        .stdout(predicate::str::contains("--history-file"));

    test_log!("test_shell_help completed in {:?}", start.elapsed());
}

#[test]
fn test_shell_requires_database() {
    test_log!("Starting test_shell_requires_database");
    let start = Instant::now();

    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("nonexistent.db");
    let index_path = output_dir.path().join("nonexistent_index");

    // Shell should fail when database doesn't exist
    let mut cmd = xf_cmd();
    cmd.arg("shell")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .failure()
        .stderr(predicate::str::contains("No archive indexed yet"));

    test_log!(
        "test_shell_requires_database completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_shell_requires_index() {
    test_log!("Starting test_shell_requires_index");
    let start = Instant::now();

    let output_dir = TempDir::new().expect("Failed to create output dir");
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("nonexistent_index");

    // Create an empty db file
    fs::write(&db_path, "").expect("Failed to create test db file");

    // Shell should fail when index doesn't exist
    let mut cmd = xf_cmd();
    cmd.arg("shell")
        .arg("--db")
        .arg(&db_path)
        .arg("--index")
        .arg(&index_path)
        .assert()
        .failure()
        .stderr(predicate::str::contains("Search index missing"));

    test_log!(
        "test_shell_requires_index completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_shell_custom_prompt_parsing() {
    test_log!("Starting test_shell_custom_prompt_parsing");
    let start = Instant::now();

    // Verify that custom prompt option is parsed correctly via help
    let mut cmd = xf_cmd();
    cmd.arg("shell")
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("--prompt"))
        .stdout(predicate::str::contains("Custom prompt string"));

    test_log!(
        "test_shell_custom_prompt_parsing completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_shell_page_size_parsing() {
    test_log!("Starting test_shell_page_size_parsing");
    let start = Instant::now();

    // Verify that page-size option is parsed correctly via help
    let mut cmd = xf_cmd();
    cmd.arg("shell")
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("--page-size"))
        .stdout(predicate::str::contains("Number of results per page"));

    test_log!(
        "test_shell_page_size_parsing completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_shell_no_history_parsing() {
    test_log!("Starting test_shell_no_history_parsing");
    let start = Instant::now();

    // Verify that no-history option is parsed correctly via help
    let mut cmd = xf_cmd();
    cmd.arg("shell")
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("--no-history"))
        .stdout(predicate::str::contains("Disable history file"));

    test_log!(
        "test_shell_no_history_parsing completed in {:?}",
        start.elapsed()
    );
}

#[test]
fn test_shell_history_file_parsing() {
    test_log!("Starting test_shell_history_file_parsing");
    let start = Instant::now();

    // Verify that history-file option is parsed correctly via help
    let mut cmd = xf_cmd();
    cmd.arg("shell")
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("--history-file"))
        .stdout(predicate::str::contains("Path to history file"));

    test_log!(
        "test_shell_history_file_parsing completed in {:?}",
        start.elapsed()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_machine_formats_never_suppressed_by_effective_quiet() {
    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    // 1. Empty lexical search with --format json emits "[]"
    let out = xf_cmd()
        .args([
            "search",
            "xyznonexistent123",
            "--mode",
            "lexical",
            "--format",
            "json",
            "--db",
            db_path.to_str().unwrap(),
            "--index",
            index_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "[]");

    // 2. Non-empty search with --format csv emits header + rows
    let out = xf_cmd()
        .args([
            "search",
            "rust",
            "--format",
            "csv",
            "--db",
            db_path.to_str().unwrap(),
            "--index",
            index_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let csv_stdout = String::from_utf8_lossy(&out.stdout);
    assert!(csv_stdout.starts_with("type,id,created_at,score,text\n"));
    assert!(csv_stdout.lines().count() >= 2);

    // 3. Compact search preserves [tweet] bracket prefix
    let out = xf_cmd()
        .args([
            "search",
            "rust",
            "--format",
            "compact",
            "--db",
            db_path.to_str().unwrap(),
            "--index",
            index_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let compact_stdout = String::from_utf8_lossy(&out.stdout);
    assert!(compact_stdout.contains("[tweet]"));

    // 4. xf list tweets --format json emits valid JSON array
    let out = xf_cmd()
        .args([
            "list",
            "tweets",
            "--format",
            "json",
            "--db",
            db_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let list_json: Value = serde_json::from_slice(&out.stdout)
        .expect("xf list tweets --format json must be valid JSON");
    assert!(list_json.is_array());
    assert_ne!(list_json.as_array().unwrap().len(), 0);

    // 5. xf export tweets --format json and --format toon emit non-empty stdout
    let out = xf_cmd()
        .args([
            "export",
            "tweets",
            "--format",
            "json",
            "--db",
            db_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let export_json: Value = serde_json::from_slice(&out.stdout)
        .expect("xf export tweets --format json must be valid JSON");
    assert!(export_json.is_array());

    let out = xf_cmd()
        .args([
            "export",
            "tweets",
            "--format",
            "toon",
            "--db",
            db_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_ne!(String::from_utf8_lossy(&out.stdout).trim(), "");

    // 6. xf config --show --format json emits valid JSON object
    let out = xf_cmd()
        .args([
            "config",
            "--show",
            "--format",
            "json",
            "--db",
            db_path.to_str().unwrap(),
            "--index",
            index_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let cfg_json: Value = serde_json::from_slice(&out.stdout)
        .expect("xf config --show --format json must be valid JSON");
    assert!(cfg_json.is_object());

    // 7. xf models list --format json emits valid JSON array
    let out = xf_cmd()
        .args(["models", "list", "--format", "json"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let models_json: Value = serde_json::from_slice(&out.stdout)
        .expect("xf models list --format json must be valid JSON");
    assert!(models_json.is_array());
}

#[test]
fn test_search_fts5_fallback_when_tantivy_index_absent() {
    let (_archive_temp, output_dir, db_path, _index_path) = create_indexed_archive();
    let absent_index_path = output_dir.path().join("absent_tantivy_index");

    let output = xf_cmd()
        .args([
            "search",
            "rust",
            "--mode",
            "lexical",
            "--format",
            "json",
            "--quiet",
            "--db",
            db_path.to_str().unwrap(),
            "--index",
            absent_index_path.to_str().unwrap(),
        ])
        .output()
        .expect("Failed to run FTS5 fallback search");

    let results = parse_search_results(&output);
    assert!(
        !results.is_empty(),
        "SQLite FTS5 fallback should return results when Tantivy index is absent"
    );
    assert!(
        results
            .iter()
            .any(|r| r.text.to_lowercase().contains("rust"))
    );
}

#[test]
fn test_search_rerank_hash_reranker_and_date_sort() {
    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    let output = xf_cmd()
        .args([
            "search",
            "rust",
            "--rerank",
            "--reranker",
            "hash-reranker",
            "--format",
            "json",
            "--quiet",
            "--db",
            db_path.to_str().unwrap(),
            "--index",
            index_path.to_str().unwrap(),
        ])
        .output()
        .expect("Failed to run reranked search");

    let results = parse_search_results(&output);
    assert!(!results.is_empty());
    assert!(
        results.iter().all(|r| r.rerank_score.is_some()),
        "Expected rerank_score to be populated when --rerank is set"
    );

    // Verify --sort date orders ascending by created_at
    let asc_out = xf_cmd()
        .args([
            "search",
            "tweet OR search OR database",
            "--mode",
            "lexical",
            "--types",
            "tweet",
            "--sort",
            "date",
            "--format",
            "json",
            "--quiet",
            "--db",
            db_path.to_str().unwrap(),
            "--index",
            index_path.to_str().unwrap(),
        ])
        .output()
        .expect("Failed to run date-sorted search");
    let asc_results = parse_search_results(&asc_out);
    assert!(asc_results.len() >= 2);
    for pair in asc_results.windows(2) {
        assert!(pair[0].created_at <= pair[1].created_at);
    }
}

#[test]
fn test_two_tier_resolves_the_models_for_selected_vector_files() {
    for has_tier_files in [true, false] {
        let (_archive_dir, archive_path) =
            create_test_archive(Some(SAMPLE_TWEETS), None, None, None, None);
        let output_dir = TempDir::new().unwrap();
        let db_path = output_dir.path().join("archive.db");
        let index_path = output_dir.path().join("index");
        let isolated_cmd = || xf_cmd_with_isolated_models(&db_path, &index_path);
        isolated_cmd()
            .arg("index")
            .arg(&archive_path)
            .arg("--no-embeddings")
            .assert()
            .success();
        let query = "modelslotneedle";
        assert!(
            SearchEngine::open(&index_path)
                .unwrap()
                .search(query, None, 20)
                .unwrap()
                .is_empty()
        );
        let storage = Storage::open(&db_path).unwrap();
        let embedder = HashEmbedder::default();
        let embedding = embedder.embed(query).unwrap();
        let opposite: Vec<f32> = embedding.iter().map(|value| -*value).collect();
        for slot in ["default", "fast", "quality"] {
            storage
                .store_embedding_with_model("1234567890123456789", "tweet", &embedding, None, slot)
                .unwrap();
            storage
                .store_embedding_with_model("1234567890123456790", "tweet", &opposite, None, slot)
                .unwrap();
            storage
                .set_embedding_model(slot, embedder.model_name())
                .unwrap();
        }
        // The unused slot must never determine the query's vector space.
        storage
            .set_embedding_model(
                if has_tier_files { "default" } else { "fast" },
                "xf-test-unknown-embedder",
            )
            .unwrap();
        xf::vector::write_primary_vector_index(&index_path, &storage, "default").unwrap();
        if has_tier_files {
            for (filename, slot) in [
                (xf::vector::VECTOR_INDEX_FAST_FILENAME, "fast"),
                (xf::vector::VECTOR_INDEX_QUALITY_FILENAME, "quality"),
            ] {
                xf::vector::write_vector_index_named(&index_path, &storage, filename, Some(slot))
                    .unwrap();
            }
        }
        drop(storage);
        for fast_only in [true, false] {
            let mut cmd = isolated_cmd();
            cmd.args([
                "search",
                query,
                "--mode",
                "two-tier",
                "--no-daemon",
                "--limit",
                "1",
                "--format",
                "json",
            ]);
            if fast_only {
                cmd.arg("--fast-only")
                    .env("XF_TWO_TIER_QUALITY_MODEL", "xf-test-unknown-quality-model");
            }
            if fast_only && !has_tier_files {
                cmd.assert()
                    .failure()
                    .stderr(predicate::str::contains("No fast vector index"));
                continue;
            }
            let output = cmd.output().unwrap();
            let results = parse_search_results(&output);
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].id, "1234567890123456789");
            assert!(
                !String::from_utf8_lossy(&output.stderr).contains("DEGRADED"),
                "unexpected model fallback: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}

#[test]
fn test_primary_embedding_slot_controls_files_fallback_and_repair() {
    use xf::vector::{VECTOR_INDEX_QUALITY_FILENAME, write_primary_vector_index};

    let (_archive_dir, archive_path) =
        create_test_archive(Some(SAMPLE_TWEETS), None, None, None, None);
    let output_dir = TempDir::new().unwrap();
    let db_path = output_dir.path().join("archive.db");
    let index_path = output_dir.path().join("index");
    let isolated_cmd = || xf_cmd_with_isolated_models(&db_path, &index_path);
    isolated_cmd()
        .arg("index")
        .arg(&archive_path)
        .arg("--no-embeddings")
        .assert()
        .success();

    let query = "primaryslotneedle";
    assert!(
        SearchEngine::open(&index_path)
            .unwrap()
            .search(query, None, 20)
            .unwrap()
            .is_empty()
    );
    let storage = Storage::open(&db_path).unwrap();
    let embedder = HashEmbedder::default();
    let embedding = embedder.embed(query).unwrap();
    assert_eq!(embedding.len(), 384);
    for (slot, id) in [
        ("default", "1234567890123456789"),
        ("fast", "1234567890123456790"),
        ("quality", "1234567890123456791"),
    ] {
        storage
            .store_embedding_with_model(id, "tweet", &embedding, None, slot)
            .unwrap();
        storage
            .set_embedding_model(slot, embedder.model_name())
            .unwrap();
        write_primary_vector_index(&index_path, &storage, slot).unwrap();
    }
    // The default file remains present, but quality is the selected primary slot.
    storage
        .set_embedding_model("default", "xf-test-unknown-default-model")
        .unwrap();
    let assert_selected = |expected: &str| {
        for mode in ["semantic", "hybrid"] {
            let output = isolated_cmd()
                .args([
                    "search",
                    query,
                    "--mode",
                    mode,
                    "--no-daemon",
                    "--limit",
                    "10",
                    "--format",
                    "json",
                ])
                .output()
                .unwrap();
            let results = parse_search_results(&output);
            assert_eq!(results.len(), 1, "{mode} should use only the selected slot");
            assert_eq!(results[0].id, expected, "{mode}");
            assert!(
                !String::from_utf8_lossy(&output.stderr).contains("DEGRADED"),
                "unexpected model fallback: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };

    assert_selected("1234567890123456791");
    let quality_file = index_path.join(VECTOR_INDEX_QUALITY_FILENAME);
    fs::rename(&quality_file, output_dir.path().join("quality.backup")).unwrap();
    assert_selected("1234567890123456791");

    let repair = isolated_cmd()
        .args(["doctor", "--fix", "--format", "json", "--quiet"])
        .output()
        .unwrap();
    assert!(
        repair.status.success(),
        "doctor --fix failed: {} {}",
        String::from_utf8_lossy(&repair.stdout),
        String::from_utf8_lossy(&repair.stderr)
    );
    assert!(
        quality_file.exists(),
        "doctor must rebuild the selected file"
    );
    assert_eq!(storage.primary_embedding_model_id().unwrap(), "quality");
    assert_selected("1234567890123456791");

    storage
        .set_embedding_model("default", embedder.model_name())
        .unwrap();
    write_primary_vector_index(&index_path, &storage, "default").unwrap();
    assert_selected("1234567890123456789");
}

#[cfg(unix)]
#[test]
fn daemon_submit_refuses_stale_socket() {
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    drop(Storage::open(&db).unwrap());
    let socket = dir.path().join("stale.sock");
    drop(std::os::unix::net::UnixListener::bind(&socket).unwrap());

    xf_cmd_with_isolated_models(&db, &index)
        .env("XF_DAEMON_SOCK", &socket)
        .args(["daemon", "submit"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("auto-spawn disabled"));
}

#[test]
fn index_tier_models_publish_the_requested_hash_widths() {
    let (_archive, archive_path) = create_minimal_archive();
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    xf_cmd_with_isolated_models(&db, &index)
        .env("XF_TWO_TIER_FAST_MODEL", "unknown-config-fast")
        .env("XF_TWO_TIER_QUALITY_MODEL", "unknown-config-quality")
        .env("XF_DIMS", "256")
        .arg("index")
        .arg(&archive_path)
        .args([
            "--fast-model",
            "hash",
            "--quality-model",
            "fnv1a",
            "--dimensions",
            "128",
            "--sync-embeddings",
        ])
        .assert()
        .success();

    let storage = Storage::open(&db).unwrap();
    assert_eq!(storage.primary_embedding_model_id().unwrap(), "quality");
    for (slot, filename) in [
        ("fast", xf::vector::VECTOR_INDEX_FAST_FILENAME),
        ("quality", xf::vector::VECTOR_INDEX_QUALITY_FILENAME),
    ] {
        assert_eq!(
            storage.get_embedding_model(slot).unwrap().as_deref(),
            Some("hash-fnv1a-384")
        );
        let vectors = VectorIndex::load_named(&index, filename).unwrap().unwrap();
        assert_eq!(vectors.dimension(), 128);
        assert!(!vectors.is_empty());
        assert_eq!(storage.sample_embedding(slot).unwrap().unwrap().len(), 128);
    }
    assert_eq!(storage.embedding_count_for_model("default").unwrap(), 0);
}

#[test]
fn independent_sync_tiers_publish_the_successful_peer_after_sql_failure() {
    for rejected in ["fast", "quality", "both"] {
        let (_archive, archive_path) = create_minimal_archive();
        let dir = TempDir::new().unwrap();
        let db = dir.path().join("archive.db");
        let index = dir.path().join("index");
        let run = |width: &str| {
            let mut command = xf_cmd_with_isolated_models(&db, &index);
            command.arg("index").arg(&archive_path).args([
                "--fast-model",
                "hash",
                "--quality-model",
                "hash",
                "--dimensions",
                width,
                "--sync-embeddings",
            ]);
            command
        };
        run("128").assert().success();
        let storage = Storage::open_existing(&db).unwrap();
        let previous: Vec<_> = [
            ("fast", xf::vector::VECTOR_INDEX_FAST_FILENAME),
            ("quality", xf::vector::VECTOR_INDEX_QUALITY_FILENAME),
        ]
        .into_iter()
        .map(|(slot, filename)| {
            (
                slot,
                filename,
                storage.get_embedding_generation(slot).unwrap(),
                fs::read(index.join(filename)).unwrap(),
            )
        })
        .collect();
        let predicate = match rejected {
            "fast" => "NEW.model_id = 'fast'",
            "quality" => "NEW.model_id = 'quality'",
            _ => "1",
        };
        storage
            .connection()
            .execute_batch(&format!(
                "CREATE TRIGGER reject_tier BEFORE INSERT ON embeddings WHEN {predicate}
             BEGIN SELECT RAISE(ABORT, 'injected slot publication failure'); END;"
            ))
            .unwrap();
        drop(storage);

        let result = run("256")
            .assert()
            .failure()
            .stderr(predicate::str::contains("Two-tier embeddings incomplete"))
            .stderr(predicate::str::contains(
                "injected slot publication failure",
            ));
        if rejected != "both" {
            let label = if rejected == "fast" {
                "Quality"
            } else {
                "Fast"
            };
            result.stdout(predicate::str::contains(format!(
                "{label} vector index written"
            )));
        }
        let storage = Storage::open_existing(&db).unwrap();
        let primary = if rejected == "quality" {
            "fast"
        } else {
            "quality"
        };
        assert_eq!(storage.primary_embedding_model_id().unwrap(), primary);
        for (slot, filename, generation, bytes) in previous {
            let failed = rejected == slot || rejected == "both";
            assert_eq!(
                storage.get_embedding_generation(slot).unwrap() == generation,
                failed
            );
            let vectors = VectorIndex::load_current_named(&index, &storage, filename, slot)
                .unwrap()
                .unwrap();
            assert_eq!(vectors.dimension(), if failed { 128 } else { 256 });
            assert_eq!(
                storage.sample_embedding(slot).unwrap().unwrap().len(),
                vectors.dimension()
            );
            if failed {
                assert_eq!(fs::read(index.join(filename)).unwrap(), bytes);
            }
        }
    }
}

#[test]
fn independent_sync_tiers_continue_after_a_peer_cache_write_fails() {
    for blocked_slot in ["fast", "quality"] {
        let (_archive, archive_path) = create_minimal_archive();
        let dir = TempDir::new().unwrap();
        let db = dir.path().join("archive.db");
        let index = dir.path().join("index");
        let run = |width: &str| {
            let mut command = xf_cmd_with_isolated_models(&db, &index);
            command.arg("index").arg(&archive_path).args([
                "--fast-model",
                "hash",
                "--quality-model",
                "hash",
                "--dimensions",
                width,
                "--sync-embeddings",
            ]);
            command
        };
        run("128").assert().success();
        let (filename, peer, peer_filename) = if blocked_slot == "fast" {
            (
                xf::vector::VECTOR_INDEX_FAST_FILENAME,
                "quality",
                xf::vector::VECTOR_INDEX_QUALITY_FILENAME,
            )
        } else {
            (
                xf::vector::VECTOR_INDEX_QUALITY_FILENAME,
                "fast",
                xf::vector::VECTOR_INDEX_FAST_FILENAME,
            )
        };
        let previous = Storage::open_existing(&db)
            .unwrap()
            .get_embedding_generation(blocked_slot)
            .unwrap();
        let destination = index.join(filename);
        let previous_bytes = fs::read(&destination).unwrap();
        let old_cache = dir.path().join("previous.idx");
        fs::rename(&destination, &old_cache).unwrap();
        fs::create_dir(&destination).unwrap();

        run("256")
            .assert()
            .failure()
            .stderr(predicate::str::contains(format!(
                "Could not publish the {blocked_slot} vector file"
            )))
            .stderr(predicate::str::contains(format!("{peer} pass completed")));
        let storage = Storage::open_existing(&db).unwrap();
        assert_eq!(storage.primary_embedding_model_id().unwrap(), peer);
        assert_ne!(
            storage.get_embedding_generation(blocked_slot).unwrap(),
            previous
        );
        assert_eq!(
            storage
                .sample_embedding(blocked_slot)
                .unwrap()
                .unwrap()
                .len(),
            256
        );
        assert_eq!(
            VectorIndex::load_current_named(&index, &storage, peer_filename, peer)
                .unwrap()
                .unwrap()
                .dimension(),
            256
        );

        // The old cache remains untouched and must fail the new SQLite generation check.
        fs::rename(&destination, dir.path().join("blocked-destination")).unwrap();
        fs::rename(&old_cache, &destination).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), previous_bytes);
        assert_eq!(
            VectorIndex::load_named(&index, filename)
                .unwrap()
                .unwrap()
                .dimension(),
            128
        );
        assert!(
            VectorIndex::load_current_named(&index, &storage, filename, blocked_slot)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn invalid_index_models_preserve_the_archive_before_force_or_download() {
    let (_archive, archive_path) = create_minimal_archive();
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    xf_cmd_with_isolated_models(&db, &index)
        .arg("index")
        .arg(&archive_path)
        .args(["--model", "hash", "--sync-embeddings"])
        .assert()
        .success();
    let previous_database = fs::read(&db).unwrap();
    let previous_index = fs::read(index.join("meta.json")).unwrap();
    let vector_path = index.join(xf::vector::VECTOR_INDEX_FILENAME);
    let previous_vectors = fs::read(&vector_path).unwrap();
    fs::write(
        archive_path.join("data/tweets.js"),
        "window.YTD.tweets.part0 = [];",
    )
    .unwrap();

    for (options, message) in [
        (vec!["--two-tier", "--model", "hash"], "--model"),
        (vec!["--fast-model", "unknown-fast"], "unknown-fast"),
        (
            vec!["--quality-model", "unknown-quality"],
            "unknown-quality",
        ),
        (vec!["--two-tier", "--dimensions", "256"], "quality model"),
        (
            vec!["--quality-model", "potion-retrieval-32M"],
            "unsupported",
        ),
        (vec!["--model", "unknown-single"], "unknown-single"),
    ] {
        xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(&archive_path)
            .arg("--force")
            .args(&options)
            .assert()
            .failure()
            .stderr(predicate::str::contains(message));
        assert_eq!(fs::read(&db).unwrap(), previous_database, "{options:?}");
        assert_eq!(fs::read(index.join("meta.json")).unwrap(), previous_index);
        assert_eq!(fs::read(&vector_path).unwrap(), previous_vectors);
    }
}

#[cfg(unix)]
#[test]
fn index_and_daemon_submit_send_the_same_explicit_tier_models() {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;
    use std::time::Duration;
    use xf::daemon::{Envelope, Request, Response};

    for index_archive in [true, false] {
        let (_archive, archive_path) = create_minimal_archive();
        let dir = tempfile::tempdir_in("/tmp").unwrap();
        let db = dir.path().join("archive.db");
        let index = dir.path().join("index");
        if !index_archive {
            drop(Storage::open(&db).unwrap());
        }
        let socket = dir.path().join("jobs.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        listener.set_nonblocking(true).unwrap();
        let server = std::thread::spawn(move || {
            let started = Instant::now();
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(
                            started.elapsed() < Duration::from_secs(15),
                            "no submission arrived"
                        );
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) => panic!("accept failed: {error}"),
                }
            };
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let mut size = [0; 4];
            stream.read_exact(&mut size).unwrap();
            let mut frame = vec![0; u32::from_be_bytes(size) as usize];
            stream.read_exact(&mut frame).unwrap();
            let envelope: Envelope = rmp_serde::from_slice(&frame).unwrap();
            let Request::SubmitEmbeddingJobWithDimensions { job, dimensions } =
                envelope.to_request().unwrap()
            else {
                panic!("expected submission with explicit dimensions");
            };
            assert!(job.two_tier);
            assert_eq!(
                job.fast_model.as_deref(),
                Some("static-retrieval-mrl-en-v1")
            );
            assert_eq!(job.quality_model.as_deref(), Some("nomic-embed-text-v1.5"));
            assert_eq!(dimensions, 256);
            let response = Envelope::from_response(
                envelope.id,
                &Response::JobSubmitted {
                    job_id: 42,
                    estimated_docs: 3,
                },
            )
            .unwrap();
            let frame = rmp_serde::to_vec_named(&response).unwrap();
            stream
                .write_all(&u32::try_from(frame.len()).unwrap().to_be_bytes())
                .unwrap();
            stream.write_all(&frame).unwrap();
        });

        let mut command = xf_cmd_with_isolated_models(&db, &index);
        command
            .env("XF_DAEMON_SOCK", &socket)
            .env_remove("XF_DAEMON_SOCKET")
            .env("XF_TWO_TIER_FAST_MODEL", "unknown-config-fast")
            .env("XF_TWO_TIER_QUALITY_MODEL", "unknown-config-quality");
        if index_archive {
            command
                .arg("index")
                .arg(&archive_path)
                .args(["--format", "json", "--verbose"]);
        } else {
            command.args(["daemon", "submit"]);
        }
        let output = command
            .args([
                "--fast-model",
                "static-retrieval-mrl-en-v1",
                "--quality-model",
                "nomic-embed-text-v1.5",
                "--dimensions",
                "256",
            ])
            .output()
            .unwrap();
        if index_archive {
            let report = parse_operation_report(&output);
            assert_eq!(report["embeddings"]["status"], "queued");
            assert_eq!(report["embeddings"]["job_id"], 42);
            assert_eq!(report["embeddings"]["estimated_docs"], 3);
        } else {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        server.join().unwrap();
    }
}

#[cfg(unix)]
#[test]
fn index_preserves_unknown_daemon_submission() {
    use std::io::Read;

    let (_archive, archive_path) = create_minimal_archive();
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let socket = dir.path().join("jobs.sock");
    let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut size = [0; 4];
        stream.read_exact(&mut size).unwrap();
        let mut frame = vec![0; u32::from_be_bytes(size) as usize];
        stream.read_exact(&mut frame).unwrap();
        let envelope: xf::daemon::Envelope = rmp_serde::from_slice(&frame).unwrap();
        assert!(matches!(
            envelope.to_request().unwrap(),
            xf::daemon::Request::SubmitEmbeddingJob { .. }
        ));
    });

    xf_cmd_with_isolated_models(&db, &index)
        .env("XF_DAEMON_SOCK", &socket)
        .arg("index")
        .arg(&archive_path)
        .assert()
        .failure()
        .stderr(predicate::str::contains("xf daemon status"));
    server.join().unwrap();
    assert_eq!(
        Storage::open(&db)
            .unwrap()
            .embedding_count_for_model("default")
            .unwrap(),
        0
    );
}

#[test]
fn daemon_status_reads_persisted_jobs_without_a_running_process() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let socket = dir.path().join("stopped.sock");
    let status = || {
        let output = xf_cmd_with_isolated_models(&db, &index)
            .env("XF_DAEMON_SOCK", &socket)
            .args(["daemon", "status", "--format", "json"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    let empty = status();
    assert_eq!(empty["running"], false);
    assert_eq!(empty["embedding_jobs"], serde_json::json!([]));
    assert!(!db.exists() && !socket.exists());

    let storage = xf::storage::Storage::open(&db).unwrap();
    let id = storage
        .upsert_embedding_job("archive.db", "fast", 10)
        .unwrap();
    storage.start_embedding_job(id).unwrap();
    storage.update_job_progress(id, 4).unwrap();
    storage.set_meta("schema_version", "1").unwrap();
    let report = status();
    assert_eq!(report["running"], false);
    assert_eq!(report["embedding_jobs"][0]["id"], id);
    assert_eq!(report["embedding_jobs"][0]["status"], "in_progress");
    assert_eq!(report["embedding_jobs"][0]["progress_pct"], 40.0);
    assert_eq!(
        storage.get_meta("schema_version").unwrap().as_deref(),
        Some("1")
    );
    assert!(!socket.exists());
}

#[test]
fn daemon_cancel_scopes_by_archive_and_slot_without_starting_a_daemon() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let storage = xf::storage::Storage::open(&db).unwrap();
    let fast = storage
        .upsert_embedding_job("old/path", "fast", 10)
        .unwrap();
    let quality = storage
        .upsert_embedding_job("old/path", "quality", 10)
        .unwrap();
    storage.start_embedding_job(quality).unwrap();

    let cancel = |args: &[&str]| {
        let output = xf_cmd_with_isolated_models(&db, &index)
            .args(["daemon", "cancel", "--format", "json"])
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success());
        let response: Value = serde_json::from_slice(&output.stdout).unwrap();
        response["cancelled_count"].as_u64().unwrap()
    };
    assert_eq!(cancel(&["--slot", "quality"]), 1);
    assert_eq!(cancel(&["--slot", "quality"]), 0);
    let fast_job = storage.get_embedding_job(fast).unwrap().unwrap();
    assert_eq!(fast_job.status.as_str(), "pending");
    assert_eq!(cancel(&[]), 1);
    assert_eq!(cancel(&[]), 0);

    let missing = dir.path().join("missing.db");
    xf_cmd_with_isolated_models(&missing, &index)
        .args(["daemon", "cancel"])
        .assert()
        .failure();
    assert!(!missing.exists());
}

#[test]
#[allow(clippy::too_many_lines)]
fn tweet_references_survive_details_and_reports() -> anyhow::Result<()> {
    let outer_id = "9007199254740993123";
    let retweet_id = "9007199254740993001";
    let quote_id = "9007199254740993002";
    let outer_body = "RT @researcher: An archived preview…";
    let retweet_body = "Retainedbody, with [red]literal markup[/] and <script>archived</script>.";
    let quote_body = "Quotedbody preserved beyond the original preview.";
    let posts = serde_json::json!([
        {"tweet":{
            "id_str":outer_id, "created_at":"Fri Jan 09 15:12:21 +0000 2026",
            "full_text":outer_body,
            "retweeted_status":{
                "id_str":retweet_id, "full_text":retweet_body,
                "user":{"id_str":"9007199254740993000", "screen_name":"researcher"},
                "entities":{"urls":[{"url":"https://t.co/nested", "expanded_url":"https://research.example/nestedarchivepath"}]},
                "quoted_status":{
                    "id_str":quote_id, "full_text":quote_body,
                    "user":{"id_str":"9007199254740993003", "screen_name":"quoteauthor"}
                }
            }
        }},
        {"tweet":{
            "id_str":"9007199254740993124", "created_at":"Sat Jan 10 15:12:21 +0000 2026",
            "full_text":"An ordinary newer post"
        }}
    ]);
    let tweets = format!("window.YTD.tweets.part0 = {posts};");
    let (_archive, path) = create_test_archive(Some(&tweets), None, None, None, None);
    let output = TempDir::new()?;
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let command = || xf_cmd_with_isolated_models(&db, &index);
    command()
        .args(["index", "--only", "tweet", "--no-embeddings"])
        .arg(path)
        .assert()
        .success();
    let run = |args: &[&str]| -> anyhow::Result<String> {
        let result = command().args(args).output()?;
        anyhow::ensure!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        Ok(String::from_utf8(result.stdout)?)
    };

    let detail: xf::Tweet = serde_json::from_str(&run(&["tweet", outer_id, "--format", "json"])?)?;
    assert_eq!(detail.id, outer_id);
    assert_eq!(detail.full_text, outer_body);
    assert_eq!(detail.referenced_tweets.len(), 2);
    assert_eq!(detail.referenced_tweets[0].id, retweet_id);
    assert_eq!(detail.referenced_tweets[0].full_text.as_deref(), Some(retweet_body));
    assert_eq!(detail.referenced_tweets[1].id, quote_id);
    assert_eq!(detail.referenced_tweets[1].full_text.as_deref(), Some(quote_body));
    let plain = run(&["tweet", outer_id, "--format", "text"])?;
    for expected in [
        outer_body, retweet_body, quote_body, "Retweeted post", "Quoted post",
        retweet_id, quote_id, "@researcher", "@quoteauthor", "nestedarchivepath",
    ] {
        assert!(plain.contains(expected), "missing {expected:?} from {plain}");
    }
    for args in [
        vec!["tweet", outer_id, "--thread", "--format", "text"],
        vec!["search", "Quotedbody", "--mode", "lexical", "--context", "--format", "text"],
    ] {
        let context = run(&args)?;
        assert!(context.contains(retweet_body) && context.contains(quote_body));
        assert!(context.contains("@researcher") && context.contains("@quoteauthor"));
    }

    for verb in ["list", "export"] {
        let rows: Vec<xf::Tweet> = serde_json::from_str(&run(&[verb, "tweets", "--format", "json"])?)?;
        assert_eq!(rows.len(), 2, "nested statuses remain attached to outer records");
        assert!(rows[0].referenced_tweets.is_empty(), "newest plain row comes first");
        assert_eq!(rows[1], detail);
        let csv = run(&[verb, "tweets", "--format", "csv"])?;
        assert!(csv.lines().next().unwrap().split(',').any(|field| field == "referenced_tweets"));
        assert!(csv.contains("Retainedbody") && csv.contains("Quotedbody"));
        assert!(csv.contains(retweet_id) && csv.contains(quote_id));
        assert_eq!(csv.lines().count(), 3, "one header and two outer records");
    }

    for format in ["html", "markdown"] {
        let report = output.path().join(format!("references.{format}"));
        command()
            .args(["export", "tweets", "--report", format, "--output"])
            .arg(&report)
            .assert()
            .success();
        let content = fs::read_to_string(report)?;
        for expected in [
            "An archived preview", "Retainedbody", "Quotedbody", "Retweeted post",
            "Quoted post", retweet_id, quote_id, "researcher", "quoteauthor", "nestedarchivepath",
        ] {
            assert!(content.contains(expected), "{format} omitted {expected:?}");
        }
        assert!(!content.contains("<script>"), "archive text must remain literal");
        if format == "html" {
            assert!(content.contains("&lt;script&gt;archived&lt;/script&gt;"));
            assert_eq!(content.matches("<article>").count(), 2);
            assert_eq!(content.matches("<aside>").count(), 2);
        } else {
            assert!(content.contains("#### Retweeted post"));
            assert!(content.contains("#### Quoted post"));
            assert!(content.contains(r"\[red\]literal markup\[\/\]"));
        }
    }
    Ok(())
}

#[test]
fn tweet_replies_only_includes_immediate_children_even_when_parent_is_missing() {
    let entries: Vec<_> = [
        ("root", None),
        ("b", Some("root")),
        ("a", Some("root")),
        ("grandchild", Some("a")),
        ("orphan", Some("outside")),
    ]
    .into_iter()
    .map(|(id, parent)| {
        serde_json::json!({"tweet": {
            "id_str": id, "full_text": id, "created_at": "Wed Jan 08 12:00:00 +0000 2025",
            "in_reply_to_status_id_str": parent
        }})
    })
    .collect();
    let tweets = format!("window.YTD.tweets.part0 = {}", serde_json::json!(entries));
    let (_archive, path) = create_test_archive(Some(&tweets), None, None, None, None);
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let command = || xf_cmd_with_isolated_models(&db, &index);
    command()
        .args(["index", "--only", "tweet", "--no-embeddings"])
        .arg(path)
        .assert()
        .success();
    for (id, expected) in [
        ("root", vec!["root", "a", "b"]),
        ("outside", vec!["orphan"]),
        ("absent", vec![]),
    ] {
        let output = command()
            .args(["tweet", id, "-r", "--format", "jsonl"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let items: Vec<xf::model::Tweet> = String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            items.iter().map(|t| t.id.as_str()).collect::<Vec<_>>(),
            expected
        );
    }
    command()
        .args(["tweet", "root", "--replies", "--thread"])
        .assert()
        .failure();
}

#[test]
#[allow(clippy::too_many_lines)]
fn tweet_context_thread_ids_reopen_threads_with_unarchived_parents() {
    let external_parent = "9007199254740993";
    let left = "9007199254740994";
    let right = "9007199254740995";
    let child = "9007199254740996";
    let deepest = "9007199254740997";
    let entries: Vec<_> = [
        (deepest, Some(child), "12:02:00", "threadneedle deepest reply"),
        (right, Some(external_parent), "12:00:00", "second archived branch"),
        (child, Some(right), "12:01:00", "middle reply"),
        (left, Some(external_parent), "12:00:00", "threadneedle first branch"),
        (
            "unrelated",
            Some("9007199254740992"),
            "12:00:00",
            "a different conversation",
        ),
        ("root-null", None, "12:00:00", "standalone post"),
        ("root-empty", Some(""), "12:00:00", "another standalone post"),
    ]
    .into_iter()
    .map(|(id, parent, time, body)| {
        serde_json::json!({"tweet": {
            "id_str": id, "full_text": body,
            "created_at": format!("Wed Jan 08 {time} +0000 2025"),
            "in_reply_to_status_id_str": parent
        }})
    })
    .collect();
    let tweets = format!("window.YTD.tweets.part0 = {}", serde_json::json!(entries));
    let (_archive, path) = create_test_archive(Some(&tweets), None, None, None, None);
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let fallback = output.path().join("missing-index");
    xf_cmd_with_isolated_models(&db, &index)
        .args(["index", "--only", "tweet", "--no-embeddings"])
        .arg(path)
        .assert()
        .success();

    // A paginated context from either search engine exposes the same reusable
    // thread identifier, even though its root is outside the account's archive.
    for search_index in [&index, &fallback] {
        let found = xf_cmd_with_isolated_models(&db, search_index)
            .args([
                "search",
                "threadneedle",
                "--types",
                "tweet",
                "--context",
                "--mode",
                "lexical",
                "--sort",
                "date-desc",
                "--limit",
                "1",
                "--format",
                "json",
            ])
            .output()
            .unwrap();
        assert!(
            found.status.success(),
            "{}",
            String::from_utf8_lossy(&found.stderr)
        );
        let contexts: Vec<Value> = serde_json::from_slice(&found.stdout).unwrap();
        assert_eq!(contexts.len(), 1);
        let thread_id = contexts[0]["thread_id"].as_str().unwrap();
        assert_eq!(thread_id, external_parent);
        let messages = contexts[0]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 4);
        for (position, (message, id)) in messages
            .iter()
            .zip([left, right, child, deepest])
            .enumerate()
        {
            assert_eq!(message["id"], id);
            assert_eq!(message["is_match"], position == 3);
        }
        let reopened = xf_cmd_with_isolated_models(&db, search_index)
            .args(["tweet", thread_id, "--thread", "--format", "json"])
            .output()
            .unwrap();
        assert!(
            reopened.status.success(),
            "{}",
            String::from_utf8_lossy(&reopened.stderr)
        );
        let rows: Vec<Value> = serde_json::from_slice(&reopened.stdout).unwrap();
        let expected: Vec<_> = messages
            .iter()
            .map(|message| message["tweet"].clone())
            .collect();
        assert_eq!(rows, expected);
        assert!(rows.iter().all(|tweet| tweet["id"] != external_parent));
    }

    // Direct replies remain a narrower view, and an unknown ID has no thread.
    for (id, flag, expected) in [
        (external_parent, "--replies", vec![left, right]),
        ("unknown", "--thread", vec![]),
    ] {
        let result = xf_cmd_with_isolated_models(&db, &index)
            .args(["tweet", id, flag, "--format", "json"])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let rows: Vec<xf::model::Tweet> = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(
            rows.iter().map(|tweet| tweet.id.as_str()).collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn indexing_bookmarks_before_text_sources_resolves_both_tweets_and_likes() {
    let (_archive, archive_path) = create_minimal_archive();
    // The only text for the liked bookmark is in a later part of this export.
    fs::write(archive_path.join("data/like-part1.js"), SAMPLE_LIKES).unwrap();
    fs::write(
        archive_path.join("data/like.js"),
        r#"window.YTD.like.part0 = [{"like":{"tweetId":"9876543210987654322"}}]"#,
    )
    .unwrap();
    fs::write(
        archive_path.join("data/bookmark.js"),
        r#"window.YTD.bookmark.part0 = [
            {"bookmark":{"tweetId":"1234567890123456789"}},
            {"bookmark":{"tweetId":"9876543210987654322"}},
            {"bookmark":{"tweetId":"unavailable"}}
        ]"#,
    )
    .unwrap();
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    xf_cmd_with_isolated_models(&db, &index)
        .args([
            "-v",
            "index",
            "--no-embeddings",
            "--only",
            "bookmark,like,tweet,like",
        ])
        .env("XF_LOG_FILE", dir.path().join("index.log"))
        .env_remove("RUST_LOG")
        .arg(&archive_path)
        .assert()
        .success();

    let log = fs::read_to_string(dir.path().join("index.log")).unwrap();
    for collection in ["tweets", "likes", "bookmarks"] {
        assert_eq!(log.matches(&format!("Parsing {collection}...")).count(), 1);
    }
    let results = xf_cmd_with_isolated_models(&db, &index)
        .args(["search", "rust", "--types", "bookmark", "--format", "json"])
        .arg("--quiet")
        .output()
        .unwrap();
    let hits = parse_search_results(&results);
    let mut ids: Vec<_> = hits.iter().map(|hit| hit.id.as_str()).collect();
    ids.sort_unstable();
    assert_eq!(ids, ["bm_1234567890123456789", "bm_9876543210987654322"]);
}

#[test]
#[allow(clippy::too_many_lines)]
fn bookmark_metadata_revisions_refresh_search_and_all_vector_slots() -> anyhow::Result<()> {
    let id = "9007199254740993123";
    let bookmark_id = format!("bm_{id}");
    let unrelated_id = "9007199254740993999";
    let body = "RT @researcher: Saved commentary https://t.co/resource";
    let created_at = "Fri Jan 09 15:12:21 +0000 2026";
    let posts = |revision: &str| {
        serde_json::json!([{"tweet": {
            "id_str": id, "created_at": created_at, "full_text": body,
            "entities": {
                "urls": [{
                    "url": "https://t.co/resource",
                    "expanded_url": format!("https://archive.example/{revision}linkmarker")
                }],
                "media": [{
                    "id_str": "9007199254740993000", "type": "photo",
                    "media_url_https": "https://pbs.twimg.com/media/saved.jpg",
                    "ext_alt_text": format!("{revision}mediamarker")
                }]
            },
            "retweeted_status": {
                "id_str": "9007199254740993001",
                "full_text": format!("{revision}retweetmarker"),
                "user": {"screen_name": "researcher"}
            },
            "quoted_status": {
                "id_str": "9007199254740993002",
                "full_text": format!("{revision}quotemarker"),
                "user": {"screen_name": "quoteauthor"}
            }
        }}])
    };
    let likes = serde_json::json!([{"like": {
        "tweetId": unrelated_id, "fullText": "Unaffected liked record"
    }}]);
    let (_archive, archive) = create_test_archive(
        Some(&format!("window.YTD.tweet.part0 = {};", posts("old"))),
        Some(&format!("window.YTD.like.part0 = {likes};")),
        None,
        None,
        None,
    );
    fs::write(
        archive.join("data/bookmark.js"),
        format!(r#"window.YTD.bookmark.part0 = [{{"bookmark":{{"tweetId":"{id}"}}}}];"#),
    )?;
    let output = TempDir::new()?;
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let fallback = output.path().join("absent-index");
    let import = |path: &Path, only: &str, embeddings: bool| {
        let mut command = xf_cmd_with_isolated_models(&db, &index);
        command.args(["index", "--only", only]).arg(path);
        if embeddings {
            command.args(["--sync-embeddings", "--model", "hash-fnv1a-384"]);
        } else {
            command.arg("--no-embeddings");
        }
        command.assert().success();
    };
    let search = |path: &Path, term: &str, mode: &str| {
        let result = xf_cmd_with_isolated_models(&db, path)
            .args([
                "search",
                term,
                "--mode",
                mode,
                "--types",
                "bookmark",
                "--no-daemon",
                "--format",
                "json",
            ])
            .output()
            .unwrap();
        parse_search_results(&result)
    };
    let bookmark_text = |storage: &Storage| {
        let tweet = storage.get_tweet(id).unwrap().unwrap();
        assert_eq!(
            tweet.full_text, body,
            "hydration must preserve the authored body"
        );
        let bookmarks = storage.get_all_bookmarks(None).unwrap();
        assert_eq!(bookmarks.len(), 1);
        assert_eq!(bookmarks[0].tweet_id, id);
        let text = bookmarks[0].full_text.clone().unwrap();
        assert_eq!(text, tweet.searchable_text());
        text
    };
    // Seed every slot with the actual vectors generated by the CLI. This also
    // leaves an unrelated like in each slot when the bookmark is invalidated.
    let seed_tiers = |storage: &Storage| -> anyhow::Result<_> {
        let vectors = storage.load_all_embeddings_filtered(Some("default"))?;
        for slot in ["fast", "quality"] {
            storage.set_embedding_model(slot, "hash-fnv1a-384")?;
            for (doc_id, kind, vector) in &vectors {
                storage.store_embedding_with_model(doc_id, kind, vector, None, slot)?;
            }
        }
        Ok(vectors)
    };
    let markers = ["linkmarker", "mediamarker", "retweetmarker", "quotemarker"];
    let slots = ["default", "fast", "quality"];
    import(&archive, "bookmark,tweet,like", true);
    let storage = Storage::open(&db)?;
    let initial_text = bookmark_text(&storage);
    for marker in markers {
        assert!(initial_text.contains(&format!("old{marker}")));
    }
    let initial_vectors = seed_tiers(&storage)?;
    assert_eq!(initial_vectors.len(), 3);
    let bookmark_vector = &initial_vectors
        .iter()
        .find(|(doc_id, kind, _)| doc_id == &bookmark_id && kind == "bookmark")
        .unwrap()
        .2;
    let expected = HashEmbedder::default().embed(&initial_text)?;
    assert_eq!(bookmark_vector.len(), expected.len());
    assert!(
        bookmark_vector
            .iter()
            .zip(expected)
            .all(|(actual, expected)| (*actual - expected).abs() < 0.001)
    );
    let unrelated_vector = initial_vectors
        .iter()
        .find(|(doc_id, kind, _)| doc_id == unrelated_id && kind == "like")
        .unwrap()
        .2
        .clone();
    let original_generations = slots.map(|slot| storage.get_embedding_generation(slot).unwrap());
    drop(storage);
    for search_index in [&index, &fallback] {
        for marker in markers {
            let hits = search(search_index, &format!("old{marker}"), "lexical");
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].id, bookmark_id);
            assert_eq!(hits[0].result_type, xf::SearchResultType::Bookmark);
            assert_eq!(hits[0].text, initial_text);
        }
        let hits = search(search_index, "oldquotemarker", "semantic");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, bookmark_id);
        assert!(hits[0].score > 0.0);
    }

    // The next export omits bookmarks and likes and changes metadata only:
    // the tweet's ID, timestamp, and outer body are all unchanged.
    let (_delta, delta) = create_test_archive(
        Some(&format!("window.YTD.tweet.part0 = {};", posts("new"))),
        None,
        None,
        None,
        None,
    );
    import(&delta, "tweet", false);
    let storage = Storage::open(&db)?;
    let revised_text = bookmark_text(&storage);
    for marker in markers {
        assert!(revised_text.contains(&format!("new{marker}")));
        assert!(!revised_text.contains(&format!("old{marker}")));
    }
    for (slot, generation) in slots.into_iter().zip(original_generations) {
        let vectors = storage.load_all_embeddings_filtered(Some(slot))?;
        assert_eq!(
            vectors.len(),
            1,
            "{slot}: both changed tweet and bookmark must expire"
        );
        assert_eq!(
            (vectors[0].0.as_str(), vectors[0].1.as_str()),
            (unrelated_id, "like")
        );
        assert_eq!(vectors[0].2, unrelated_vector);
        assert_ne!(storage.get_embedding_generation(slot)?, generation);
    }
    drop(storage);
    for search_index in [&index, &fallback] {
        for marker in markers {
            assert!(search(search_index, &format!("old{marker}"), "lexical").is_empty());
            let hits = search(search_index, &format!("new{marker}"), "lexical");
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].id, bookmark_id);
            assert_eq!(hits[0].text, revised_text);
        }
        assert!(search(search_index, "newquotemarker", "semantic").is_empty());
    }

    // Rebuild through the CLI, then repeat a sparse tweet-only export. Omitted
    // metadata is incomplete evidence and must retain the recovered projection.
    import(&delta, "tweet", true);
    let storage = Storage::open(&db)?;
    let rebuilt = seed_tiers(&storage)?;
    assert_eq!(rebuilt.len(), 3);
    let generations = slots.map(|slot| storage.get_embedding_generation(slot).unwrap());
    let lexical_generation = storage.lexical_generation()?;
    drop(storage);
    let sparse = serde_json::json!([{"tweet": {
        "id_str": id, "created_at": created_at, "full_text": body
    }}]);
    let (_sparse, sparse_path) = create_test_archive(
        Some(&format!("window.YTD.tweet.part0 = {sparse};")),
        None,
        None,
        None,
        None,
    );
    for _ in 0..2 {
        import(&sparse_path, "tweet", false);
        let storage = Storage::open(&db)?;
        assert_eq!(bookmark_text(&storage), revised_text);
        assert_eq!(storage.lexical_generation()?, lexical_generation);
        for (slot, generation) in slots.into_iter().zip(&generations) {
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
            assert_eq!(storage.load_all_embeddings_filtered(Some(slot))?, rebuilt);
        }
    }
    for search_index in [&index, &fallback] {
        let hits = search(search_index, "newquotemarker", "semantic");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, bookmark_id);
        assert_eq!(hits[0].text, revised_text);
    }
    assert!(!fallback.exists());
    Ok(())
}

#[test]
fn partial_like_import_updates_retained_bookmark_search_and_vectors() {
    let (archive, path) = create_minimal_archive();
    let id = "9876543210987654321";
    let bookmark_id = format!("bm_{id}");
    fs::write(
        archive.path().join("data/bookmark.js"),
        format!(r#"window.YTD.bookmark.part0 = [{{"bookmark":{{"tweetId":"{id}"}}}}]"#),
    )
    .unwrap();
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let command = || xf_cmd_with_isolated_models(&db, &index);
    command()
        .args(["index", "--no-embeddings", "--only", "like,bookmark"])
        .arg(path)
        .assert()
        .success();

    let storage = Storage::open(&db).unwrap();
    storage
        .store_embedding(&bookmark_id, "bookmark", &[1.0, 0.0], None)
        .unwrap();
    drop(storage);

    let likes = SAMPLE_LIKES.replace("database optimization", "bookmarkrevision");
    let (_delta, delta_path) = create_test_archive(None, Some(&likes), None, None, None);
    command()
        .args(["index", "--no-embeddings", "--only", "like"])
        .arg(delta_path)
        .assert()
        .success();
    let storage = Storage::open(&db).unwrap();
    assert!(
        storage
            .get_embedding(&bookmark_id, "bookmark")
            .unwrap()
            .is_none()
    );
    assert_eq!(
        storage.search_bookmarks("bookmarkrevision", 10).unwrap()[0].tweet_id,
        id
    );
    for (term, expected) in [("bookmarkrevision", 1), ("optimization", 0)] {
        let found = command()
            .args([
                "search", term, "--mode", "lexical", "--types", "bookmark", "--format", "json",
            ])
            .output()
            .unwrap();
        assert_eq!(parse_search_results(&found).len(), expected);
    }

    // An ID-only later export is incomplete evidence, not a request to discard
    // known text. Both the like and its retained bookmark must keep their vectors.
    for slot in ["default", "fast", "quality"] {
        storage
            .store_embedding_with_model(&bookmark_id, "bookmark", &[1.0, 0.0], None, slot)
            .unwrap();
        storage
            .store_embedding_with_model(id, "like", &[1.0, 0.0], None, slot)
            .unwrap();
    }
    let generations: Vec<_> = ["default", "fast", "quality"]
        .map(|slot| storage.get_embedding_generation(slot).unwrap())
        .into_iter()
        .collect();
    drop(storage);
    let textless = format!(r#"window.YTD.like.part0 = [{{"like":{{"tweetId":"{id}"}}}}]"#);
    let (_delta, delta_path) = create_test_archive(None, Some(&textless), None, None, None);
    command()
        .args(["index", "--no-embeddings", "--only", "like"])
        .arg(delta_path)
        .assert()
        .success();
    let storage = Storage::open(&db).unwrap();
    let bookmarks = storage.get_all_bookmarks(None).unwrap();
    assert_eq!(bookmarks.len(), 1);
    assert_eq!(bookmarks[0].tweet_id, id);
    assert!(
        bookmarks[0]
            .full_text
            .as_deref()
            .unwrap()
            .contains("bookmarkrevision")
    );
    assert_eq!(
        storage
            .search_bookmarks("bookmarkrevision", 10)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        storage.search_likes("bookmarkrevision", 10).unwrap().len(),
        1
    );
    for (slot, generation) in ["default", "fast", "quality"].into_iter().zip(generations) {
        assert_eq!(storage.embedding_count_for_model(slot).unwrap(), 2);
        assert_eq!(storage.get_embedding_generation(slot).unwrap(), generation);
    }
    for (kind, expected_id) in [("bookmark", bookmark_id.as_str()), ("like", id)] {
        let found = command()
            .args([
                "search",
                "bookmarkrevision",
                "--mode",
                "lexical",
                "--types",
                kind,
                "--format",
                "json",
            ])
            .output()
            .unwrap();
        let hits = parse_search_results(&found);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, expected_id);
    }
}

#[test]
fn sparse_like_archives_preserve_search_indexes_and_vectors() {
    let likes = r#"window.YTD.like.part0 = [{"like":{
        "tweetId":"991", "fullText":"retainedneedle original archive text",
        "expandedUrl":"https://x.com/example/status/991"
    }}]"#;
    let (_archive, path) = create_test_archive(None, Some(likes), None, None, None);
    fs::write(
        path.join("data/bookmark.js"),
        r#"window.YTD.bookmark.part0 = [{"bookmark":{"tweetId":"991"}}]"#,
    )
    .unwrap();
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let fallback = output.path().join("absent-index");
    let command = || xf_cmd_with_isolated_models(&db, &index);
    command()
        .args([
            "index",
            "--only",
            "like,bookmark",
            "--sync-embeddings",
            "--model",
            "hash-fnv1a-384",
        ])
        .arg(&path)
        .assert()
        .success();
    let storage = Storage::open(&db).unwrap();
    let generation = storage.get_embedding_generation("default").unwrap();
    let vectors = storage.load_all_embeddings().unwrap();
    assert_eq!(vectors.len(), 2);
    drop(storage);

    for sparse in [
        r#"window.YTD.like.part0 = [{"like":{"tweetId":"991"}}]"#,
        r#"window.YTD.like.part0 = [{"like":{"tweetId":"991","fullText":"","expandedUrl":""}}]"#,
    ] {
        let (_delta, delta_path) = create_test_archive(None, Some(sparse), None, None, None);
        command()
            .args(["index", "--only", "like", "--no-embeddings"])
            .arg(delta_path)
            .assert()
            .success();
        let storage = Storage::open(&db).unwrap();
        assert_eq!(
            storage.get_embedding_generation("default").unwrap(),
            generation
        );
        assert_eq!(storage.load_all_embeddings().unwrap(), vectors);
        assert!(
            VectorIndex::load_current_named(
                &index,
                &storage,
                xf::vector::VECTOR_INDEX_FILENAME,
                "default",
            )
            .unwrap()
            .is_some()
        );
        let stored = storage.get_all_likes(None).unwrap();
        assert_eq!(
            stored[0].expanded_url.as_deref(),
            Some("https://x.com/example/status/991")
        );
        for search_index in [&index, &fallback] {
            for mode in ["lexical", "semantic", "hybrid"] {
                let found = xf_cmd_with_isolated_models(&db, search_index)
                    .args([
                        "search",
                        "retainedneedle",
                        "--mode",
                        mode,
                        "--types",
                        "like,bookmark",
                        "--no-daemon",
                        "--format",
                        "json",
                    ])
                    .output()
                    .unwrap();
                let mut hits = parse_search_results(&found);
                hits.sort_by(|a, b| a.id.cmp(&b.id));
                assert_eq!(
                    hits.iter().map(|hit| hit.id.as_str()).collect::<Vec<_>>(),
                    ["991", "bm_991"]
                );
                assert!(
                    hits.iter()
                        .all(|hit| hit.text == "retainedneedle original archive text")
                );
            }
        }
    }

    // An explicit full rebuild still uses only the newly supplied archive.
    let sparse = r#"window.YTD.like.part0 = [{"like":{"tweetId":"991"}}]"#;
    let (_delta, delta_path) = create_test_archive(None, Some(sparse), None, None, None);
    command()
        .args(["index", "--force", "--only", "like", "--no-embeddings"])
        .arg(delta_path)
        .assert()
        .success();
    let storage = Storage::open(&db).unwrap();
    assert!(storage.get_all_likes(None).unwrap()[0].full_text.is_none());
    assert!(storage.get_all_bookmarks(None).unwrap().is_empty());
    assert_eq!(storage.embedding_count().unwrap(), 0);
    assert!(
        storage
            .search_likes("retainedneedle", 10)
            .unwrap()
            .is_empty()
    );
}

// XDG_CONFIG_HOME isolates the persisted score threshold for this CLI run.
#[cfg(target_os = "linux")]
#[test]
fn date_sort_applies_min_score_before_limiting() {
    let tweets = r#"window.YTD.tweets.part0 = [
        {"tweet":{"id_str":"101","created_at":"Wed Jan 08 12:00:00 +0000 2025","full_text":"needle once among many other unrelated words"}},
        {"tweet":{"id_str":"102","created_at":"Thu Jan 09 12:00:00 +0000 2025","full_text":"needle needle needle needle"}}
    ]"#;
    let (_archive, archive_path) = create_test_archive(Some(tweets), None, None, None, None);
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let command = || xf_cmd_with_isolated_models(&db, &index);
    command()
        .args(["index", "--no-embeddings"])
        .arg(archive_path)
        .assert()
        .success();

    let search = |sort, limit| {
        let output = command()
            .args([
                "search",
                "text:needle",
                "--mode",
                "lexical",
                "--sort",
                sort,
                "--limit",
                limit,
                "--format",
                "json",
                "--quiet",
            ])
            .output()
            .unwrap();
        parse_search_results(&output)
    };
    let ranked = search("relevance", "2");
    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].id, "102");
    assert!(ranked[0].score > ranked[1].score);
    let threshold = f32::midpoint(ranked[0].score, ranked[1].score);
    command()
        .args(["config", "--set", &format!("search.min_score={threshold}")])
        .assert()
        .success();

    let page = search("date", "1");
    assert_eq!(page.len(), 1);
    assert_eq!(page[0].id, ranked[0].id);
    assert_eq!(page[0].score.to_bits(), ranked[0].score.to_bits());
}

#[test]
fn test_env_limit_and_format_overrides() {
    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();

    let output = xf_cmd()
        .env("XF_LIMIT", "1")
        .env("XF_FORMAT", "json")
        .args([
            "search",
            "rust",
            "--quiet",
            "--db",
            db_path.to_str().unwrap(),
            "--index",
            index_path.to_str().unwrap(),
        ])
        .output()
        .expect("Failed to run search with XF_LIMIT and XF_FORMAT");

    let results = parse_search_results(&output);
    assert_eq!(results.len(), 1, "XF_LIMIT=1 should cap default limit to 1");
}

#[test]
fn test_doctor_fix_rebuilds_corrupted_vector_index() {
    let (archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();
    let vector_file = index_path.join("vector.idx");
    fs::write(&vector_file, b"").expect("truncate vector.idx");

    let output = xf_cmd()
        .args([
            "doctor",
            "--fix",
            "--archive",
            archive_temp.path().to_str().unwrap(),
            "--format",
            "json",
            "--quiet",
            "--db",
            db_path.to_str().unwrap(),
            "--index",
            index_path.to_str().unwrap(),
        ])
        .output()
        .expect("Failed to run xf doctor --fix");

    assert!(
        output.status.success(),
        "xf doctor --fix failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let meta = fs::metadata(&vector_file).expect("vector.idx metadata");
    assert!(
        meta.len() >= 32,
        "Expected xf doctor --fix to rebuild vector.idx, got {} bytes",
        meta.len()
    );
}

#[test]
fn test_doctor_fix_rebuilds_same_size_stale_vector_generation() {
    let (archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();
    let storage = Storage::open(&db_path).unwrap();
    let count = storage.embedding_count_for_model("default").unwrap();
    let (doc_id, doc_type, original) = storage
        .load_all_embeddings_filtered(Some("default"))
        .unwrap()
        .into_iter()
        .next()
        .expect("indexed archive has embeddings");
    let replacement: Vec<_> = original.iter().map(|component| -component).collect();
    storage
        .store_embedding(&doc_id, &doc_type, &replacement, None)
        .unwrap();
    assert_eq!(storage.embedding_count_for_model("default").unwrap(), count);
    assert!(
        VectorIndex::load_current_named(&index_path, &storage, "vector.idx", "default")
            .unwrap()
            .is_none()
    );
    drop(storage);

    xf_cmd_with_isolated_models(&db_path, &index_path)
        .args(["doctor", "--fix", "--archive"])
        .arg(archive_temp.path())
        .args(["--format", "json", "--quiet"])
        .assert()
        .success();

    let storage = Storage::open(&db_path).unwrap();
    let repaired = VectorIndex::load_current_named(&index_path, &storage, "vector.idx", "default")
        .unwrap()
        .expect("doctor must rebuild a stale generation even at the same record count");
    assert_eq!(repaired.len(), usize::try_from(count).unwrap());
}

#[test]
fn test_issue_14_reindex_idempotent_and_doctor_clean() {
    let (archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();
    let generation = Storage::open(&db_path).unwrap().lexical_generation().unwrap();
    let committed = fs::read(index_path.join("meta.json")).unwrap();
    let archive_str = archive_temp.path().to_str().unwrap();
    let db_str = db_path.to_str().unwrap();
    let idx_str = index_path.to_str().unwrap();

    // Re-index the same archive three additional times without --force (issue #14).
    for pass in 2..=4 {
        let out = xf_cmd()
            .args([
                "index",
                archive_str,
                "--db",
                db_str,
                "--index",
                idx_str,
                "--quiet",
            ])
            .output()
            .expect("Failed to re-index archive");
        assert!(
            out.status.success(),
            "Re-index pass {pass} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(Storage::open(&db_path).unwrap().lexical_generation().unwrap(), generation);
        assert_eq!(fs::read(index_path.join("meta.json")).unwrap(), committed);
    }

    // Verify Tantivy doc count equals SQLite indexable doc count (3 tweets + 2 likes = 5).
    let engine = SearchEngine::open(&index_path).expect("Failed to open search index");
    assert_eq!(
        engine.doc_count(),
        5,
        "Re-indexing without --force must not duplicate Tantivy documents"
    );

    // Verify xf doctor reports zero count drift and exits cleanly.
    let doctor_out = xf_cmd()
        .args([
            "doctor",
            "--archive",
            archive_str,
            "--format",
            "json",
            "--quiet",
            "--db",
            db_str,
            "--index",
            idx_str,
        ])
        .output()
        .expect("Failed to run xf doctor");
    assert!(
        doctor_out.status.success(),
        "xf doctor failed after repeated re-index: stdout={} stderr={}",
        String::from_utf8_lossy(&doctor_out.stdout),
        String::from_utf8_lossy(&doctor_out.stderr)
    );

    // Verify searches still return full unique results without duplicates stealing --limit slots.
    let search_out = xf_cmd()
        .args([
            "search", "rust", "--mode", "lexical", "--limit", "2", "--format", "json", "--quiet",
            "--db", db_str, "--index", idx_str,
        ])
        .output()
        .expect("Failed to run lexical search after re-index");
    let results = parse_search_results(&search_out);
    assert_eq!(
        results.len(),
        2,
        "Expected both matching docs (tweet + like) to fill --limit 2 after repeated re-indexing"
    );
}

#[test]
fn incremental_index_reuses_semantic_generation_and_repairs_cache_after_metadata_edit() {
    let (_source, archive) = create_minimal_archive();
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let cache = index.join(xf::vector::VECTOR_INDEX_FILENAME);
    let run = || {
        xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(&archive)
            .args(["--sync-embeddings", "--model", "hash", "--quiet"])
            .assert()
            .success();
    };
    run();
    let storage = Storage::open(&db).unwrap();
    let initial = storage.get_embedding_generation("default").unwrap().unwrap();
    let lexical = storage.lexical_generation().unwrap();
    let bytes = fs::read(&cache).unwrap();
    run();
    assert_eq!(storage.lexical_generation().unwrap(), lexical);
    assert_eq!(storage.get_embedding_generation("default").unwrap().unwrap(), initial);

    let tweets = archive.join("data/tweets.js");
    let edit = SAMPLE_TWEETS.replace(r#""favorite_count": "42""#, r#""favorite_count": "43""#);
    fs::write(&tweets, &edit).unwrap();
    fs::write(&cache, b"truncated").unwrap();
    run();
    assert_ne!(storage.lexical_generation().unwrap(), lexical);
    assert_eq!(storage.get_embedding_generation("default").unwrap().unwrap(), initial);
    assert_eq!(fs::read(&cache).unwrap(), bytes);
    let engine = SearchEngine::open(&index).unwrap();
    let results = engine.search("Hello", Some(&[DocType::Tweet]), 1).unwrap();
    assert_eq!(results[0].metadata["favorite_count"], 43);

    fs::write(&tweets, edit.replace("Hello world", "Changed body")).unwrap();
    run();
    assert_ne!(storage.get_embedding_generation("default").unwrap().unwrap(), initial);
    assert!(VectorIndex::load_current_named(
        &index, &storage, xf::vector::VECTOR_INDEX_FILENAME, "default",
    ).unwrap().is_some());
}

#[test]
fn test_index_account_isolation_and_handle_changes() {
    let (archive, path) = create_minimal_archive();
    let outputs = TempDir::new().unwrap();
    let db = outputs.path().join("archive.db");
    let index = outputs.path().join("index");
    let run = || {
        xf_cmd()
            .arg("index")
            .arg(&path)
            .arg("--no-embeddings")
            .arg("--db")
            .arg(&db)
            .arg("--index")
            .arg(&index)
            .assert()
    };
    run().success();
    let manifest = archive.path().join("data/manifest.js");
    let renamed = SAMPLE_MANIFEST.replace("test_user", "newhandle");
    fs::write(&manifest, &renamed).unwrap();
    run().success();
    let before = Storage::open(&db)
        .unwrap()
        .get_archive_info()
        .unwrap()
        .unwrap();
    assert_eq!(before.username, "newhandle");

    fs::write(&manifest, renamed.replace("999999999", "123")).unwrap();
    fs::write(
        archive.path().join("data/like.js"),
        r#"window.YTD.like.part0 = [{"like":{"tweetId":"foreign","fullText":"foreignmarker"}}]"#,
    )
    .unwrap();
    run().failure().stderr(predicate::str::contains(
        "different or unidentified X account",
    ));
    // A fresh database must not let the second archive take over the first index.
    let second_db = outputs.path().join("second.db");
    let second_index = outputs.path().join("second-index");
    let index_second = |destination: &Path| {
        xf_cmd()
            .arg("index")
            .arg(&path)
            .arg("--no-embeddings")
            .arg("--db")
            .arg(&second_db)
            .arg("--index")
            .arg(destination)
            .assert()
    };
    index_second(&index).failure();
    index_second(&second_index).success();
    xf_cmd()
        .args(["search", "rust", "--db"])
        .arg(&second_db)
        .arg("--index")
        .arg(&index)
        .assert()
        .failure()
        .stderr(predicate::str::contains("different accounts"));
    let storage = Storage::open(&db).unwrap();
    assert_eq!(
        storage.get_archive_info().unwrap().unwrap().account_id,
        before.account_id
    );
    assert!(
        storage
            .search_fts("foreignmarker", None, 10)
            .unwrap()
            .is_empty()
    );
    assert!(
        SearchEngine::open(&index)
            .unwrap()
            .search("foreignmarker", None, 10)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn test_index_partial_archives_preserve_existing_search_results() {
    let dms = r#"window.YTD.direct_message.part0 = [{"dmConversation": {
        "conversationId": "alice-bob", "messages": [{"messageCreate": {
            "id": "dm-old", "senderId": "alice", "recipientId": "bob",
            "text": "old conversation message", "createdAt": "2025-01-08T12:00:00Z"
        }}]
    }}]"#;
    let (original, original_path) = create_test_archive(
        Some(SAMPLE_TWEETS),
        Some(SAMPLE_LIKES),
        None,
        None,
        Some(dms),
    );
    fs::write(
        original.path().join("data/bookmark.js"),
        r#"window.YTD.bookmark.part0 = [{"bookmark": {"tweetId": "1234567890123456790"}}]"#,
    )
    .unwrap();
    fs::write(
        original.path().join("data/grok-chat-item.js"),
        r#"window.YTD.grok.part0 = [
            {"grokChatItem":{"chatId":"chat","sender":"user","createdAt":"2025-01-08T12:00:00.001Z","message":"obsoleteword"}},
            {"grokChatItem":{"chatId":"chat","sender":"user","createdAt":"2025-01-08T12:00:00.002Z","message":"retainedword"}}
        ]"#,
    )
    .unwrap();
    let delta_tweets = r#"window.YTD.tweets.part0 = [
        {"tweet": {"id_str": "1234567890123456789", "created_at": "Wed Jan 08 12:00:00 +0000 2025",
            "full_text": "updatedmarker replaces the old text"}},
        {"tweet": {"id_str": "new-tweet", "created_at": "Fri Jan 10 12:00:00 +0000 2025",
            "full_text": "new archive addition"}}
    ]"#;
    let delta_dms = r#"window.YTD.direct_message.part0 = [{"dmConversation": {
        "conversationId": "alice-bob", "messages": [{"messageCreate": {
            "id": "dm-new", "senderId": "bob", "recipientId": "alice",
            "text": "new conversation message", "createdAt": "2025-01-10T12:00:00Z"
        }}]
    }}]"#;
    // The later export omits likes and bookmarks and contains only some tweets/DMs.
    let (_delta, delta_path) =
        create_test_archive(Some(delta_tweets), None, None, None, Some(delta_dms));
    let output_dir = TempDir::new().unwrap();
    let db_path = output_dir.path().join("test.db");
    let index_path = output_dir.path().join("test_index");
    fs::write(
        delta_path.join("data/grok-chat-item.js"),
        r#"window.YTD.grok.part0 = [
            {"grokChatItem":{"chatId":"chat","sender":"user","createdAt":"2025-01-08T12:00:00.001Z","message":"correctedword"}},
            {"grokChatItem":{"chatId":"chat","sender":"ai","createdAt":"2025-01-08T12:00:00.001Z","message":"addedword"}}
        ]"#,
    )
    .unwrap();
    let (_empty, empty_path) = create_test_archive(None, None, None, None, None);
    for archive in [&original_path, &delta_path, &delta_path, &empty_path] {
        xf_cmd()
            .arg("index")
            .arg(archive)
            .args(["--no-embeddings", "--quiet"])
            .arg("--db")
            .arg(&db_path)
            .arg("--index")
            .arg(&index_path)
            .assert()
            .success();
    }

    let storage = Storage::open(&db_path).unwrap();
    let engine = SearchEngine::open(&index_path).unwrap();
    assert_eq!(
        engine.doc_count(),
        12,
        "Partial reimports must merge without duplicates"
    );
    let lookups = [
        DocLookup {
            id: "1234567890123456790",
            doc_type: Some("tweet"),
        },
        DocLookup {
            id: "bm_1234567890123456790",
            doc_type: Some("bookmark"),
        },
        DocLookup {
            id: "dm-old",
            doc_type: Some("dm"),
        },
        DocLookup {
            id: "dm-new",
            doc_type: Some("dm"),
        },
        DocLookup {
            id: "new-tweet",
            doc_type: Some("tweet"),
        },
    ];
    assert!(
        engine
            .get_by_ids(&lookups)
            .unwrap()
            .iter()
            .all(Option::is_some)
    );
    let primary = engine.search("", None, 100).unwrap();
    let fallback = storage.search_fts("", None, 100).unwrap();
    let keys = |results: Vec<SearchResult>| {
        results
            .into_iter()
            .map(|r| (r.result_type.to_string(), r.id, r.text))
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert_eq!(
        keys(primary),
        keys(fallback),
        "Primary and fallback search must agree"
    );
    for (word, count) in [
        ("retainedword", 1),
        ("correctedword", 1),
        ("addedword", 1),
        ("obsoleteword", 0),
    ] {
        assert_eq!(
            engine
                .search(word, Some(&[DocType::GrokMessage]), 10)
                .unwrap()
                .len(),
            count
        );
        assert_eq!(storage.search_grok(word, 10).unwrap().len(), count);
    }
    let updated = engine
        .search("updatedmarker", Some(&[DocType::Tweet]), 10)
        .unwrap();
    assert_eq!(updated.len(), 1);
    assert_eq!(updated[0].id, "1234567890123456789");
    assert!(
        engine
            .search("hello", Some(&[DocType::Tweet]), 10)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn shared_link_destinations_flow_through_indexing_search_and_raw_exports() {
    let destination = "https://archive.example/stellarpathmarker";
    let tweet_body = "Read https://t.co/post";
    let dm_body = "Sent https://t.co/message";
    let tweets = serde_json::json!([
        {"tweet": {
            "id_str": "701", "created_at": "Wed Jan 08 12:00:00 +0000 2025",
            "full_text": tweet_body,
            "entities": {"urls": [{
                "url": "https://t.co/post", "expanded_url": destination,
                "display_url": "archive.example/stellarpathmarker"
            }]}
        }},
        {"tweet": {
            "id_str": "702", "created_at": "Wed Jan 08 12:00:00 +0000 2025",
            "full_text": "Unrelated retained record"
        }}
    ]);
    let messages = |first_destination: &str| {
        serde_json::json!([{"dmConversation": {
            "conversationId": "room",
            "messages": [
                {"messageCreate": {
                    "id": "701", "senderId": "author", "recipientId": "reader",
                    "createdAt": "2025-01-08T12:00:00Z", "text": dm_body,
                    "urls": [{"url": "https://t.co/message", "expanded": first_destination}]
                }},
                {"messageCreate": {
                    "id": "703", "senderId": "author", "recipientId": "reader",
                    "createdAt": "2025-01-08T12:00:01Z", "text": "",
                    "urls": [{"url": "https://t.co/onlylink", "expanded": destination}]
                }}
            ]
        }}])
    };
    let (_archive, archive) = create_test_archive(
        Some(&format!("window.YTD.tweet.part0 = {tweets};")),
        None,
        None,
        None,
        Some(&format!(
            "window.YTD.direct_messages.part0 = {};",
            messages(destination)
        )),
    );
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let fallback = output.path().join("absent-index");
    let command = || xf_cmd_with_isolated_models(&db, &index);
    command()
        .arg("index")
        .arg(&archive)
        .args([
            "--only",
            "tweet,dm",
            "--sync-embeddings",
            "--two-tier",
            "--fast-model",
            "hash-fnv1a-384",
            "--quality-model",
            "hash-fnv1a-384",
        ])
        .assert()
        .success();

    let storage = Storage::open(&db).unwrap();
    let embedder = HashEmbedder::default();
    for slot in ["fast", "quality"] {
        let vectors = storage.load_all_embeddings_filtered(Some(slot)).unwrap();
        assert_eq!(vectors.len(), 4, "{slot}: URL-only DMs need embeddings too");
        for (id, kind, text) in [
            ("701", "tweet", format!("{tweet_body}\n{destination}")),
            ("701", "dm", format!("{dm_body}\n{destination}")),
            ("703", "dm", destination.to_owned()),
        ] {
            let vector = &vectors
                .iter()
                .find(|(doc_id, doc_type, _)| doc_id == id && doc_type == kind)
                .unwrap()
                .2;
            let expected = embedder.embed(&text).unwrap();
            assert_eq!(vector.len(), expected.len());
            assert!(
                vector
                    .iter()
                    .zip(expected)
                    .all(|(actual, expected)| (*actual - expected).abs() < 0.001),
                "{slot} {kind}/{id}: destination must reach actual embedding input"
            );
        }
    }
    drop(storage);

    for search_index in [&index, &fallback] {
        for mode in ["lexical", "semantic", "hybrid", "two-tier"] {
            let result = xf_cmd_with_isolated_models(&db, search_index)
                .args([
                    "search",
                    "stellarpathmarker",
                    "--types",
                    "tweet,dm",
                    "--mode",
                    mode,
                    "--no-daemon",
                    "--reranker",
                    "hash-reranker",
                    "--limit",
                    "100",
                    "--format",
                    "json",
                ])
                .output()
                .unwrap();
            let rows = parse_search_results(&result);
            if mode == "lexical" {
                assert_eq!(rows.len(), 3);
            }
            for (id, kind) in [
                ("701", xf::SearchResultType::Tweet),
                ("701", xf::SearchResultType::DirectMessage),
                ("703", xf::SearchResultType::DirectMessage),
            ] {
                let row = rows
                    .iter()
                    .find(|row| row.id == id && row.result_type == kind)
                    .unwrap_or_else(|| panic!("missing {kind:?}/{id} in {mode}"));
                assert!(row.text.contains(destination), "{mode} {id}");
                assert_eq!(row.metadata["urls"][0]["expanded_url"], destination);
            }
        }
    }
    for (target, field, expected) in [
        ("tweets", "full_text", tweet_body),
        ("dms", "text", dm_body),
    ] {
        let exported = command()
            .args(["export", target, "--format", "json"])
            .output()
            .unwrap();
        assert!(
            exported.status.success(),
            "{}",
            String::from_utf8_lossy(&exported.stderr)
        );
        let rows: Vec<Value> = serde_json::from_slice(&exported.stdout).unwrap();
        let row = rows.iter().find(|row| row["id"] == "701").unwrap();
        assert_eq!(row[field], expected, "raw {target} body must stay unchanged");
    }

    // Changing only a shared destination retires the DM's vectors in both tiers,
    // while retaining the same-ID tweet and the unchanged URL-only message.
    fs::write(
        archive.join("data/direct-messages.js"),
        format!(
            "window.YTD.direct_messages.part0 = {};",
            messages("https://archive.example/revisedpathmarker")
        ),
    )
    .unwrap();
    command()
        .arg("index")
        .arg(&archive)
        .args(["--only", "dm", "--no-embeddings"])
        .assert()
        .success();
    let storage = Storage::open(&db).unwrap();
    for slot in ["fast", "quality"] {
        let vectors = storage.load_all_embeddings_filtered(Some(slot)).unwrap();
        assert_eq!(vectors.len(), 3);
        assert!(
            !vectors
                .iter()
                .any(|(id, kind, _)| id == "701" && kind == "dm")
        );
        assert!(
            vectors
                .iter()
                .any(|(id, kind, _)| id == "701" && kind == "tweet")
        );
        assert!(
            vectors
                .iter()
                .any(|(id, kind, _)| id == "703" && kind == "dm")
        );
    }
    for search_index in [&index, &fallback] {
        let found = xf_cmd_with_isolated_models(&db, search_index)
            .args([
                "search",
                "revisedpathmarker",
                "--types",
                "dm",
                "--mode",
                "lexical",
                "--format",
                "json",
            ])
            .output()
            .unwrap();
        let rows = parse_search_results(&found);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].id, "701");
    }
    assert!(!fallback.exists());
}

#[test]
fn test_index_content_updates_invalidate_semantic_results_until_rebuilt() {
    let (_original, original_path) = create_minimal_archive();
    let output_dir = TempDir::new().unwrap();
    let db_path = output_dir.path().join("archive.db");
    let index_path = output_dir.path().join("index");
    xf_cmd_with_isolated_models(&db_path, &index_path)
        .arg("index")
        .arg(&original_path)
        .args(["--sync-embeddings", "--model", "hash-fnv1a-384", "--quiet"])
        .assert()
        .success();

    let storage = Storage::open(&db_path).unwrap();
    let original_generation = storage.get_embedding_generation("default").unwrap();
    assert_eq!(storage.embedding_count_for_model("default").unwrap(), 5);
    assert!(
        VectorIndex::load_current_named(
            &index_path,
            &storage,
            xf::vector::VECTOR_INDEX_FILENAME,
            "default",
        )
        .unwrap()
        .is_some()
    );
    drop(storage);

    let changed_tweets = r#"window.YTD.tweets.part0 = [{"tweet": {
        "id_str": "1234567890123456789",
        "created_at": "Wed Jan 08 12:00:00 +0000 2025",
        "full_text": "correctedmarker is the replacement content"
    }}]"#;
    let changed_likes = r#"window.YTD.like.part0 = [{"like": {
        "tweetId": "9876543210987654321",
        "fullText": "revisedlikemarker is the replacement like content",
        "expandedUrl": "https://example.com/article"
    }}]"#;
    let (_delta, delta_path) =
        create_test_archive(Some(changed_tweets), Some(changed_likes), None, None, None);
    xf_cmd_with_isolated_models(&db_path, &index_path)
        .arg("index")
        .arg(&delta_path)
        .args(["--no-embeddings", "--quiet"])
        .assert()
        .success();

    let storage = Storage::open(&db_path).unwrap();
    assert_eq!(storage.embedding_count_for_model("default").unwrap(), 3);
    assert_ne!(
        storage.get_embedding_generation("default").unwrap(),
        original_generation,
        "Changing content must invalidate the previously published vector file"
    );
    assert!(
        VectorIndex::load_current_named(
            &index_path,
            &storage,
            xf::vector::VECTOR_INDEX_FILENAME,
            "default",
        )
        .unwrap()
        .is_none()
    );
    drop(storage);

    let search = |mode: &str, query: &str| {
        let output = xf_cmd_with_isolated_models(&db_path, &index_path)
            .args([
                "search",
                query,
                "--mode",
                mode,
                "--limit",
                "100",
                "--no-daemon",
                "--format",
                "json",
                "--quiet",
            ])
            .output()
            .unwrap();
        parse_search_results(&output)
    };
    let pending = search("semantic", "Rust database");
    assert_eq!(pending.len(), 3, "Unchanged records must remain searchable");
    assert!(pending.iter().all(|result| {
        result.id != "1234567890123456789" && result.id != "9876543210987654321"
    }));
    let lexical = search("lexical", "correctedmarker");
    assert_eq!(lexical.len(), 1);
    assert_eq!(lexical[0].id, "1234567890123456789");

    xf_cmd_with_isolated_models(&db_path, &index_path)
        .arg("index")
        .arg(&delta_path)
        .args(["--sync-embeddings", "--model", "hash-fnv1a-384", "--quiet"])
        .assert()
        .success();

    let rebuilt = search("semantic", "correctedmarker");
    assert_eq!(rebuilt.len(), 5);
    assert_eq!(rebuilt[0].id, "1234567890123456789");
    assert!(
        rebuilt
            .iter()
            .any(|result| result.id == "9876543210987654321"
                && result.text == "revisedlikemarker is the replacement like content"),
        "Incremental embedding regeneration must use the new nonempty like text"
    );
    test_log!(
        "Content update invalidated old vectors, retained unchanged documents, and rebuilt current content"
    );
}

#[test]
fn test_index_reconstructs_missing_and_empty_indexes_from_retained_database() {
    let dms = r#"window.YTD.direct_message.part0 = [{"dmConversation":{
        "conversationId":"alice-bob","messages":[{"messageCreate":{
            "id":"retained-dm","senderId":"alice","recipientId":"bob",
            "text":"retainedconversation","createdAt":"2025-01-08T12:00:00Z"
        }}]
    }}]"#;
    let (_original, original) = create_test_archive(
        Some(SAMPLE_TWEETS),
        Some(SAMPLE_LIKES),
        None,
        None,
        Some(dms),
    );
    fs::write(
        original.join("data/grok-chat-item.js"),
        r#"window.YTD.grok.part0 = [{"grokChatItem":{
            "chatId":"retained-chat","sender":"user","createdAt":"2025-01-08T12:00:00Z",
            "message":"retainedgrok"
        }}]"#,
    )
    .unwrap();
    fs::write(
        original.join("data/bookmark.js"),
        r#"window.YTD.bookmark.part0 = [{"bookmark":{"tweetId":"1234567890123456790"}}]"#,
    )
    .unwrap();
    let (_delta, delta) = create_test_archive(
        Some(
            r#"window.YTD.tweets.part0 = [
            {"tweet":{"id_str":"1234567890123456789","created_at":"Wed Jan 08 12:00:00 +0000 2025",
                      "full_text":"updatedmarker replaces hello"}},
            {"tweet":{"id_str":"new-tweet","created_at":"Fri Jan 10 12:00:00 +0000 2025",
                      "full_text":"newmarker additional post"}}
        ]"#,
        ),
        Some(
            r#"window.YTD.like.part0 = [{"like":{"tweetId":"excluded-like","fullText":"excludedmarker"}}]"#,
        ),
        None,
        None,
        None,
    );
    let outputs = TempDir::new().unwrap();
    let db = outputs.path().join("archive.db");
    let initial = outputs.path().join("initial-index");
    xf_cmd_with_isolated_models(&db, &initial)
        .arg("index")
        .arg(&original)
        .arg("--no-embeddings")
        .assert()
        .success();
    let missing = outputs.path().join("missing-index");
    let empty = outputs.path().join("empty-index");
    {
        let engine = SearchEngine::open(&empty).unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();
        let mut commit = writer.prepare_commit().unwrap();
        commit.set_payload("999999999");
        commit.commit().unwrap();
    }
    for index in [&missing, &empty] {
        for _ in 0..2 {
            xf_cmd_with_isolated_models(&db, index)
                .arg("index")
                .arg(&delta)
                .args(["--only", "tweet", "--no-embeddings"])
                .assert()
                .success();
            let storage = Storage::open(&db).unwrap();
            let engine = SearchEngine::open(index).unwrap();
            assert_eq!(engine.doc_count(), 9);
            assert_eq!(storage.indexable_document_count().unwrap(), 9);
            assert_eq!(engine.account_id().unwrap().as_deref(), Some("999999999"));
            let keys = |results: Vec<SearchResult>| {
                results
                    .into_iter()
                    .map(|result| (result.result_type.to_string(), result.id, result.text))
                    .collect::<std::collections::BTreeSet<_>>()
            };
            assert_eq!(
                keys(engine.search("", None, 100).unwrap()),
                keys(storage.search_fts("", None, 100).unwrap())
            );
            assert!(
                engine
                    .search("excludedmarker", None, 10)
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(engine.search("updatedmarker", None, 10).unwrap().len(), 1);
            let output = xf_cmd_with_isolated_models(&db, index)
                .args([
                    "search",
                    "retainedconversation",
                    "--mode",
                    "lexical",
                    "--format",
                    "json",
                ])
                .output()
                .unwrap();
            assert_eq!(parse_search_results(&output)[0].id, "retained-dm");
        }
    }
}

#[cfg(unix)]
#[test]
fn test_issue_15_broken_pipe_exits_cleanly() {
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Command as StdCommand, Stdio};

    let (_archive_temp, _output_dir, db_path, index_path) = create_indexed_archive();
    let db_str = db_path.to_str().unwrap();
    let idx_str = index_path.to_str().unwrap();
    let bin = env!("CARGO_BIN_EXE_xf");

    let invocations: Vec<Vec<&str>> = vec![
        vec!["stats", "--db", db_str, "--index", idx_str],
        vec![
            "search", "rust", "--mode", "lexical", "--format", "json", "--db", db_str, "--index",
            idx_str,
        ],
        vec!["--help"],
        vec!["completions", "bash"],
    ];

    for args in invocations {
        // Create an OS pipe and close the read end BEFORE spawning so the very first
        // stdout write deterministically hits EPIPE (issue #15).
        let (rx, tx) = std::io::pipe().expect("create OS pipe");
        drop(rx);

        let output = StdCommand::new(bin)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::from(tx))
            .stderr(Stdio::piped())
            .output()
            .expect("spawn xf with closed stdout pipe");

        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_ne!(
            output.status.code(),
            Some(134),
            "xf {args:?} aborted with exit 134 on closed stdout; stderr={stderr}"
        );
        assert_ne!(
            output.status.signal(),
            Some(6), // SIGABRT
            "xf {args:?} died with SIGABRT on closed stdout; stderr={stderr}"
        );
        assert!(
            !stderr.contains("panicked at") && !stderr.contains("Broken pipe"),
            "xf {args:?} panicked on closed stdout; status={:?} stderr={stderr}",
            output.status
        );
    }
}

#[test]
fn test_structured_logging_writes_to_xf_log_file() {
    let (_archive_temp, archive_path) = create_minimal_archive();
    let output_dir = tempfile::tempdir().expect("create output dir");
    let db_path = output_dir.path().join("xf.db");
    let index_path = output_dir.path().join("index");
    let log_path = output_dir.path().join("xf-e2e.log");

    let archive_str = archive_path.to_str().unwrap();
    let db_str = db_path.to_str().unwrap();
    let idx_str = index_path.to_str().unwrap();
    let log_str = log_path.to_str().unwrap();

    // First invocation with -v and XF_LOG_FILE writes info logs to file + stderr
    let out1 = xf_cmd()
        .args([
            "-v",
            "index",
            archive_str,
            "--db",
            db_str,
            "--index",
            idx_str,
        ])
        .env("XF_LOG_FILE", log_str)
        .env("XF_LOG_FORMAT", "compact")
        .env_remove("RUST_LOG")
        .output()
        .expect("run xf -v index with XF_LOG_FILE");
    assert!(
        out1.status.success(),
        "xf -v index failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );

    let first_content = std::fs::read_to_string(&log_path).expect("log file should exist");
    assert!(
        first_content.contains("Indexed") || first_content.contains("Stored"),
        "expected xf info logs in XF_LOG_FILE, got: {first_content}"
    );
    let first_len = first_content.len();

    // Second invocation appends rather than truncating existing log content
    let out2 = xf_cmd()
        .args([
            "-v",
            "index",
            archive_str,
            "--force",
            "--db",
            db_str,
            "--index",
            idx_str,
        ])
        .env("XF_LOG_FILE", log_str)
        .env("XF_LOG_FORMAT", "full")
        .env_remove("RUST_LOG")
        .output()
        .expect("run second xf -v index with XF_LOG_FILE");
    assert!(
        out2.status.success(),
        "second xf -v index failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );

    let second_content = std::fs::read_to_string(&log_path).expect("read appended log file");
    assert!(
        second_content.len() > first_len,
        "expected XF_LOG_FILE to append logs (len {} -> {})",
        first_len,
        second_content.len()
    );
    assert!(
        second_content.starts_with(&first_content),
        "existing log entries must be preserved in append mode"
    );
}

#[test]
fn dm_only_import_preserves_offline_attachments_in_search_context_and_exports() {
    use std::io::Write;

    let remote = "https://ton.twitter.com/dm/501/photo.jpg?token=archived";
    let missing = "https://ton.twitter.com/dm/501/missing.mp4";
    let group_remote = "https://ton.twitter.com/dm/502/clip.mp4";
    let direct = serde_json::json!([{"dmConversation": {
        "conversationId": "100-200", "messages": [{"messageCreate": {
            "id": "501", "senderId": "100", "recipientId": "200",
            "createdAt": "2025-01-02T12:00:00Z", "text": "",
            "mediaUrls": [remote, missing]
        }}]
    }}]);
    let group = serde_json::json!([{"dmConversation": {
        "conversationId": "group-room", "messages": [{"messageCreate": {
            "id": "502", "senderId": "100",
            "createdAt": "2025-01-03T12:00:00Z", "text": "",
            "mediaUrls": [group_remote]
        }}]
    }}]);
    let (_archive, archive_path) = create_test_archive(
        None,
        None,
        None,
        None,
        Some(&format!("window.YTD.direct_messages.part0 = {direct};")),
    );
    fs::write(
        archive_path.join("data/direct-messages-group.js"),
        format!("window.YTD.direct_messages_group.part0 = {group};"),
    )
    .unwrap();
    let paths = [
        "data/direct_messages_media/501-photo.jpg",
        "data/direct_messages_group_media/502-clip.mp4",
        // A file in another collection must not be attributed to this message.
        "data/tweets_media/501-missing.mp4",
        "data/direct_messages_group_media/501-missing.mp4",
    ];
    for relative in paths {
        let file = archive_path.join(relative);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, b"archived attachment bytes").unwrap();
    }
    let destination = TempDir::new().unwrap();
    let zip_path = destination.path().join("archive.zip");
    let mut zip = zip::ZipWriter::new(fs::File::create(&zip_path).unwrap());
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for relative in [
        "data/manifest.js",
        "data/direct-messages.js",
        "data/direct-messages-group.js",
    ]
    .into_iter()
    .chain(paths)
    {
        zip.start_file(format!("wrapped/{relative}"), options)
            .unwrap();
        zip.write_all(&fs::read(archive_path.join(relative)).unwrap())
            .unwrap();
    }
    zip.finish().unwrap();

    for (name, source) in [("directory", &archive_path), ("zip", &zip_path)] {
        let db = destination.path().join(format!("{name}.db"));
        let index = db.with_extension("index");
        xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(source)
            .args(["--only", "dm", "--no-embeddings"])
            .assert()
            .success();
        let storage = Storage::open_existing(&db).unwrap();
        let direct = storage.get_conversation_messages("100-200").unwrap();
        assert_eq!(direct[0].media_urls, [remote, missing]);
        assert_eq!(direct[0].media_paths.len(), 1);
        assert_eq!(direct[0].media_paths[remote], paths[0]);
        assert_eq!(
            storage.get_conversation_messages("group-room").unwrap()[0].media_paths[group_remote],
            paths[1]
        );

        for (room, url, local) in [
            ("100-200", remote, paths[0]),
            ("group-room", group_remote, paths[1]),
        ] {
            let output = xf_cmd_with_isolated_models(&db, &index)
                .args([
                    "search",
                    "type:dm",
                    "--mode",
                    "lexical",
                    "--conversation",
                    room,
                    "--format",
                    "json",
                ])
                .output()
                .unwrap();
            let hits = parse_search_results(&output);
            assert_eq!(hits.len(), 1);
            assert!(
                hits[0].text.is_empty(),
                "Attachments must not replace the archived body"
            );
            assert_eq!(hits[0].metadata["media_paths"][url], local);
            let output = xf_cmd_with_isolated_models(&db, &index)
                .args([
                    "search",
                    "type:dm",
                    "--mode",
                    "lexical",
                    "--conversation",
                    room,
                    "--context",
                    "--format",
                    "json",
                ])
                .assert()
                .success()
                .get_output()
                .stdout
                .clone();
            let contexts: Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(contexts[0]["messages"][0]["media_paths"][url], local);
            xf_cmd_with_isolated_models(&db, &index)
                .args([
                    "search",
                    "type:dm",
                    "--mode",
                    "lexical",
                    "--conversation",
                    room,
                    "--context",
                ])
                .assert()
                .success()
                .stdout(predicate::str::contains(format!("Attachment: {local}")));
            let output = xf_cmd_with_isolated_models(&db, &index)
                .args(["export", "dms", "--conversation", room, "--format", "json"])
                .assert()
                .success()
                .get_output()
                .stdout
                .clone();
            let transcript: Value = serde_json::from_slice(&output).unwrap();
            assert_eq!(transcript[0]["media_paths"][url], local);
            xf_cmd_with_isolated_models(&db, &index)
                .args(["export", "dms", "--conversation", room, "--format", "csv"])
                .assert()
                .success()
                .stdout(predicate::str::contains(local));
            xf_cmd_with_isolated_models(&db, &index)
                .args(["export", "dms", "--conversation", room, "--report", "html"])
                .assert()
                .success()
                .stdout(predicate::str::contains(format!(
                    "<dt>Attachment</dt><dd>{local}</dd>"
                )));
        }
        xf_cmd_with_isolated_models(&db, &index)
            .args([
                "search",
                "type:dm",
                "--mode",
                "lexical",
                "--conversation",
                "100-200",
                "--context",
            ])
            .assert()
            .success()
            .stdout(predicate::str::contains(format!("Attachment: {missing}")));

        let assert_attachments = |bytes: &[u8], copies: usize| {
            let text = String::from_utf8_lossy(bytes);
            for location in [paths[0], paths[1], missing] {
                assert_eq!(
                    text.matches(&format!("Attachment: {location}")).count(),
                    copies,
                    "Expected {copies} visible copies of {location}: {text}"
                );
            }
            for remote_url in [remote, group_remote] {
                assert!(
                    !text.contains(&format!("Attachment: {remote_url}")),
                    "Resolved attachments should display their local path: {text}"
                );
            }
        };
        let fallback_index = destination.path().join(format!("{name}-missing-index"));
        for search_index in [&index, &fallback_index] {
            let output = xf_cmd_with_isolated_models(&db, search_index)
                .args(["search", "type:dm", "--mode", "lexical"])
                .assert()
                .success()
                .get_output()
                .stdout
                .clone();
            assert_attachments(&output, 1);
            xf_cmd_with_isolated_models(&db, search_index)
                .args(["search", "type:dm", "--mode", "lexical", "--quiet"])
                .assert()
                .success()
                .stdout(predicate::str::is_empty());
            xf_cmd_with_isolated_models(&db, search_index)
                .args([
                    "search",
                    "type:dm",
                    "--mode",
                    "lexical",
                    "--conversation",
                    "100-200",
                    "--context",
                    "--quiet",
                ])
                .assert()
                .success()
                .stdout(predicate::str::is_empty());
            let output = xf_cmd_with_isolated_models(&db, search_index)
                .args(["list", "dms"])
                .assert()
                .success()
                .get_output()
                .stdout
                .clone();
            assert_attachments(&output, 1);
            xf_cmd_with_isolated_models(&db, search_index)
                .args(["list", "dms", "--quiet"])
                .assert()
                .success()
                .stdout(predicate::str::is_empty());

            // Each attachment appears once in the list, once across the two
            // result pages, and once in its selected result's detail view.
            let output = xf_cmd_with_isolated_models(&db, search_index)
                .args(["shell", "--no-history", "--page-size", "2"])
                .write_stdin(
                    "list dms\nmode lexical\nlimit 1\nsearch type:dm\nmore\nshow 1\nshow 2\nquit\n",
                )
                .assert()
                .success()
                .get_output()
                .stdout
                .clone();
            assert_attachments(&output, 3);
        }
    }
}

#[test]
fn index_combined_selection_excludes_private_records_from_directory_and_zip() {
    use std::io::Write;

    let (_archive, archive_path) = create_minimal_archive();
    // Excluded collections must not even be parsed. These would fail an import
    // if --only caused the explicit --skip to be ignored.
    for filename in ["direct-messages.js", "grok-chat-item.js"] {
        fs::write(archive_path.join("data").join(filename), "[invalid private data").unwrap();
    }
    let destination = TempDir::new().unwrap();
    let zip_path = destination.path().join("archive.zip");
    let mut zip = zip::ZipWriter::new(fs::File::create(&zip_path).unwrap());
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Stored);
    for filename in [
        "manifest.js",
        "tweets.js",
        "like.js",
        "direct-messages.js",
        "grok-chat-item.js",
    ] {
        zip.start_file(format!("wrapped/data/{filename}"), options).unwrap();
        zip.write_all(&fs::read(archive_path.join("data").join(filename)).unwrap()).unwrap();
    }
    zip.finish().unwrap();

    for (source_name, source) in [("directory", &archive_path), ("zip", &zip_path)] {
        for (only, expected_likes) in [("all", 2), ("tweet,dm,grok", 0)] {
            let db = destination.path().join(format!("{source_name}-{only}.db"));
            let index = db.with_extension("index");
            xf_cmd_with_isolated_models(&db, &index)
                .arg("index")
                .arg(source)
                .args(["--only", only, "--skip", "dm,grok", "--no-embeddings"])
                .assert()
                .success();
            let storage = Storage::open_existing(&db).unwrap();
            let counts = storage.get_all_counts().unwrap();
            assert_eq!(counts.tweets_count, 3);
            assert_eq!(counts.likes_count, expected_likes);
            assert_eq!(counts.dms_count, 0);
            assert_eq!(counts.grok_messages_count, 0);
            assert_eq!(
                SearchEngine::open_existing(&index).unwrap().doc_count(),
                u64::try_from(3 + expected_likes).unwrap()
            );
        }
    }
}

#[test]
fn index_combined_selection_preserves_previously_archived_excluded_messages() {
    let (_archive, archive_path) = create_minimal_archive();
    let source = archive_path.join("data/direct-messages.js");
    let dms = serde_json::json!([{"dmConversation": {
        "conversationId": "100-200",
        "messages": [{"messageCreate": {
            "id": "message-1", "senderId": "100", "recipientId": "200",
            "createdAt": "2026-01-09T15:12:21Z", "text": "previous private message"
        }}]
    }}]);
    fs::write(&source, format!("window.YTD.direct_message.part0 = {dms};")).unwrap();
    let destination = TempDir::new().unwrap();
    let db = destination.path().join("archive.db");
    let index = destination.path().join("index");
    let run = |args: &[&str]| {
        xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(&archive_path)
            .arg("--no-embeddings")
            .args(args)
            .assert()
    };
    run(&["--only", "dm"]).success();
    fs::write(&source, "[malformed incoming messages").unwrap();
    run(&["--only", "all", "--skip", "dm,grok"]).success();
    let storage = Storage::open_existing(&db).unwrap();
    let messages = storage.get_all_dms(None).unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].text, "previous private message");
    assert_eq!(storage.get_all_counts().unwrap().tweets_count, 3);
    assert_eq!(
        SearchEngine::open_existing(&index)
            .unwrap()
            .search("private", Some(&[DocType::DirectMessage]), 10)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn index_empty_combined_selection_precedes_creation_and_force_rebuild() {
    let (_archive, archive_path) = create_minimal_archive();
    let destination = TempDir::new().unwrap();
    let db_dir = destination.path().join("database");
    let db = db_dir.join("archive.db");
    let index = destination.path().join("index");
    let run = |args: &[&str]| {
        xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(&archive_path)
            .arg("--no-embeddings")
            .args(args)
            .assert()
    };
    for (only, skip) in [("tweet", "tweet"), ("all,tweet", "all,dm")] {
        run(&["--force", "--only", only, "--skip", skip])
            .failure()
            .stderr(predicate::str::contains("No data types selected"));
        assert!(!db_dir.exists());
        assert!(!index.exists());
    }
    run(&[]).success();
    let database = fs::read(&db).unwrap();
    let lexical = fs::read(index.join("meta.json")).unwrap();
    run(&["--force", "--only", "tweet", "--skip", "tweet"])
        .failure()
        .stderr(predicate::str::contains("No data types selected"));
    assert_eq!(fs::read(&db).unwrap(), database);
    assert_eq!(fs::read(index.join("meta.json")).unwrap(), lexical);
}

#[cfg(target_os = "linux")]
#[test]
fn index_validates_effective_configured_exclusions_and_config_writes() {
    let (_archive, archive_path) = create_minimal_archive();
    let destination = TempDir::new().unwrap();
    let db = destination.path().join("database/archive.db");
    let index = destination.path().join("index");
    let config_dir = destination.path().join("configuration/xf");
    fs::create_dir_all(&config_dir).unwrap();
    let config_path = config_dir.join("config.toml");
    let mut config = xf::config::Config::default();
    let run = |args: &[&str]| {
        xf_cmd_with_isolated_models(&db, &index)
            .env("XDG_CONFIG_HOME", config_dir.parent().unwrap())
            .arg("index")
            .arg(&archive_path)
            .arg("--no-embeddings")
            .args(args)
            .assert()
    };
    for (skip, message) in [("all", "No data types selected"), ("dmm", "indexing.skip_types")] {
        config.indexing.skip_types = vec![skip.to_owned()];
        fs::write(&config_path, toml::to_string(&config).unwrap()).unwrap();
        run(&["--force"])
            .failure()
            .stderr(predicate::str::contains(message));
        assert!(!db.parent().unwrap().exists());
        assert!(!index.exists());
    }

    // An explicit CLI selection replaces an unused invalid configured default.
    run(&["--only", "tweet"]).success();
    run(&["--skip", "dm,grok"]).success();
    let counts = Storage::open_existing(&db).unwrap().get_all_counts().unwrap();
    assert_eq!((counts.tweets_count, counts.likes_count), (3, 2));
    let database = fs::read(&db).unwrap();
    let lexical = fs::read(index.join("meta.json")).unwrap();
    config.indexing.skip_types = vec!["all".into()];
    fs::write(&config_path, toml::to_string(&config).unwrap()).unwrap();
    run(&["--force"])
        .failure()
        .stderr(predicate::str::contains("No data types selected"));
    assert_eq!(fs::read(&db).unwrap(), database);
    assert_eq!(fs::read(index.join("meta.json")).unwrap(), lexical);

    let original_config = fs::read(&config_path).unwrap();
    xf_cmd_with_isolated_models(&db, &index)
        .env("XDG_CONFIG_HOME", config_dir.parent().unwrap())
        .args(["config", "--set", "indexing.skip_types=dmm"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("indexing.skip_types"));
    assert_eq!(fs::read(&config_path).unwrap(), original_config);
    xf_cmd_with_isolated_models(&db, &index)
        .env("XDG_CONFIG_HOME", config_dir.parent().unwrap())
        .args(["config", "--set", "indexing.skip_types=DM,grok"])
        .assert()
        .success();
    let saved = xf::config::Config::load_from_file(&config_path).unwrap();
    assert_eq!(saved.indexing.skip_types, ["DM", "grok"]);
}

#[test]
fn test_index_preflights_later_parts_before_updating_existing_data() {
    let (_archive, archive_path) = create_minimal_archive();
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let run = |args: &[&str]| {
        xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(&archive_path)
            .arg("--no-embeddings")
            .args(args)
            .assert()
    };
    run(&["--only", "tweet,like"]).success();
    let previous_database = fs::read(&db).unwrap();
    let previous_index = fs::read(index.join("meta.json")).unwrap();

    // Both the account metadata and the first collection would change before
    // the old importer discovered the malformed later likes part.
    fs::write(
        archive_path.join("data/manifest.js"),
        SAMPLE_MANIFEST.replace("test_user", "renamed_user"),
    )
    .unwrap();
    fs::write(
        archive_path.join("data/tweets.js"),
        SAMPLE_TWEETS.replace("Hello world!", "uncommittedmarker"),
    )
    .unwrap();
    fs::write(
        archive_path.join("data/like-part12.js"),
        "window.YTD.like.part12 = [",
    )
    .unwrap();

    run(&["--only", "tweet,like"])
        .failure()
        .stderr(predicate::str::contains("like-part12.js"));
    assert_eq!(fs::read(&db).unwrap(), previous_database);
    assert_eq!(fs::read(index.join("meta.json")).unwrap(), previous_index);
    {
        let storage = Storage::open(&db).unwrap();
        assert_eq!(
            storage.get_archive_info().unwrap().unwrap().username,
            "test_user"
        );
        assert!(
            storage
                .search_fts("uncommittedmarker", None, 10)
                .unwrap()
                .is_empty()
        );
        assert!(
            SearchEngine::open(&index)
                .unwrap()
                .search("uncommittedmarker", None, 10)
                .unwrap()
                .is_empty()
        );
    }

    // An intentionally excluded collection does not prevent a valid import.
    run(&["--only", "tweet"]).success();
    let storage = Storage::open(&db).unwrap();
    assert_eq!(storage.get_all_counts().unwrap().likes_count, 2);
    assert_eq!(
        storage
            .search_fts("uncommittedmarker", None, 10)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn test_index_rejects_malformed_records_before_reimport_or_force() {
    for (kind, filename, invalid, field) in [
        (
            "tweet",
            "tweets-part12.js",
            serde_json::json!([{"tweet":{
                "id_str":"invalid", "created_at":"Fri Jan 09 15:12:21 +0000 2026", "full_text":null
            }}]),
            "full_text",
        ),
        (
            "like",
            "like-part12.js",
            serde_json::json!([{"like":{"tweetId":"invalid", "fullText":false}}]),
            "fullText",
        ),
        (
            "dm",
            "direct-messages-part12.js",
            serde_json::json!([{"dmConversation":{"conversationId":"conversation", "messages":[
                {"messageCreate":{"id":"invalid", "senderId":"sender", "text":"lost body", "createdAt":"invalid"}}
            ]}}]),
            "createdAt",
        ),
        (
            "grok",
            "grok-chat-item-part12.js",
            serde_json::json!([{"grokChatItem":{"chatId":"invalid", "createdAt":"2026-01-09T15:12:21Z"}}]),
            "message",
        ),
        (
            "bookmark",
            "bookmarks-part12.js",
            serde_json::json!([{"bookmark":{"tweetId":""}}]),
            "tweetId",
        ),
        (
            "follower",
            "follower-part12.js",
            serde_json::json!([{"follower":{"accountId":42}}]),
            "accountId",
        ),
        (
            "following",
            "following-part12.js",
            serde_json::json!([{"following":{"accountId":"   "}}]),
            "accountId",
        ),
        (
            "block",
            "block-part12.js",
            serde_json::json!([{"blocking":{"userLink":"https://x.com/i/user/42"}}]),
            "accountId",
        ),
        (
            "mute",
            "mute-part12.js",
            serde_json::json!([{"muting":{"accountId":"42","userLink":false}}]),
            "userLink",
        ),
    ] {
        let started = Instant::now();
        test_log!("Checking malformed {kind} records before archive mutation");
        let (_archive, archive_path) = create_minimal_archive();
        let output = TempDir::new().unwrap();
        let db = output.path().join("archive.db");
        let index = output.path().join("index");
        xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(&archive_path)
            .arg("--sync-embeddings")
            .arg("--model")
            .arg("hash")
            .assert()
            .success();

        let previous_database = fs::read(&db).unwrap();
        let previous_index = fs::read(index.join("meta.json")).unwrap();
        let vector_path = index.join(xf::vector::VECTOR_INDEX_FILENAME);
        let previous_vectors = fs::read(&vector_path).unwrap();
        fs::write(
            archive_path.join("data/manifest.js"),
            SAMPLE_MANIFEST.replace("test_user", "uncommitted_user"),
        )
        .unwrap();
        fs::write(
            archive_path.join("data/tweets.js"),
            SAMPLE_TWEETS.replace("Hello world!", "uncommittedmarker"),
        )
        .unwrap();
        fs::write(
            archive_path.join("data").join(filename),
            format!("window.YTD.fixture.part12 = {invalid};"),
        )
        .unwrap();

        for force in [false, true] {
            let mut command = xf_cmd_with_isolated_models(&db, &index);
            command
                .arg("index")
                .arg(&archive_path)
                .arg("--no-embeddings");
            if force {
                command.arg("--force");
            }
            command
                .assert()
                .failure()
                .stderr(predicate::str::contains(filename))
                .stderr(predicate::str::contains("record 1"))
                .stderr(predicate::str::contains(field));
            assert_eq!(fs::read(&db).unwrap(), previous_database);
            assert_eq!(fs::read(index.join("meta.json")).unwrap(), previous_index);
            assert_eq!(fs::read(&vector_path).unwrap(), previous_vectors);
        }

        // Selection is still meaningful: an invalid unselected dataset does
        // not block a valid import of unrelated data.
        let selected = if kind == "tweet" { "like" } else { "tweet" };
        xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(&archive_path)
            .arg("--only")
            .arg(selected)
            .arg("--no-embeddings")
            .assert()
            .success();
        test_log!(
            "Malformed {kind} import checks passed in {:?}",
            started.elapsed()
        );
    }
}

#[test]
fn test_index_preflight_failure_does_not_create_storage_destinations() {
    let (_archive, archive_path) = create_minimal_archive();
    fs::write(
        archive_path.join("data/like.js"),
        "window.YTD.like.part0 = {}",
    )
    .unwrap();
    let output = TempDir::new().unwrap();
    let database_dir = output.path().join("database");
    let db = database_dir.join("archive.db");
    let index = output.path().join("index");
    let run = |args: &[&str]| {
        xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(&archive_path)
            .arg("--no-embeddings")
            .args(args)
            .assert()
    };

    run(&[])
        .failure()
        .stderr(predicate::str::contains("Expected JSON array"));
    assert!(!database_dir.exists());
    assert!(!index.exists());

    run(&["--skip", "like"]).success();
    let counts = Storage::open(&db).unwrap().get_all_counts().unwrap();
    assert_eq!((counts.tweets_count, counts.likes_count), (3, 0));
    assert_eq!(SearchEngine::open(&index).unwrap().doc_count(), 3);
}

#[test]
fn missing_or_short_declared_part_prevents_force_rebuild_of_an_existing_archive() {
    let (_archive, archive_path) = create_minimal_archive();
    let destination = TempDir::new().unwrap();
    let db = destination.path().join("archive.db");
    let index = destination.path().join("index");
    let run = |args: &[&str]| {
        xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(&archive_path)
            .arg("--no-embeddings")
            .args(args)
            .assert()
    };
    run(&[]).success();
    let database = fs::read(&db).unwrap();
    let lexical = fs::read(index.join("meta.json")).unwrap();

    let (prefix, body) = SAMPLE_MANIFEST.split_once('=').unwrap();
    let mut manifest: serde_json::Value = serde_json::from_str(body).unwrap();
    manifest["dataTypes"] = serde_json::json!({"like":{"files":[
        {"fileName":"data/like.js","count":2},
        {"fileName":"data/like-part1.js","count":"1"}
    ]}});
    fs::write(archive_path.join("data/manifest.js"), format!("{prefix}= {manifest}")).unwrap();
    run(&["--force"])
        .failure()
        .stderr(predicate::str::contains("data/like-part1.js"));
    assert_eq!(fs::read(&db).unwrap(), database);
    assert_eq!(fs::read(index.join("meta.json")).unwrap(), lexical);

    fs::write(archive_path.join("data/like-part1.js"), "window.YTD.like.part1 = [];").unwrap();
    run(&["--force"])
        .failure()
        .stderr(predicate::str::contains("like-part1.js contains 0 records, manifest.js declares 1"));
    assert_eq!(fs::read(&db).unwrap(), database);
    assert_eq!(fs::read(index.join("meta.json")).unwrap(), lexical);
    run(&["--only", "tweet"]).success();
}

#[test]
fn force_checks_filters_and_later_parts_before_replacing_existing_data() {
    let (_archive, archive_path) = create_minimal_archive();
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let run = |args: &[&str]| {
        xf_cmd()
            .arg("index")
            .arg(&archive_path)
            .arg("--db")
            .arg(&db)
            .arg("--index")
            .arg(&index)
            .arg("--no-embeddings")
            .args(args)
            .assert()
    };
    run(&[]).success();
    fs::write(
        archive_path.join("data/like-part12.js"),
        "window.YTD.like.part12 = [",
    )
    .unwrap();
    run(&["--force", "--skip", "all"]).failure();
    run(&["--force"]).failure();
    let counts = Storage::open(&db).unwrap().get_all_counts().unwrap();
    assert_eq!(counts.likes_count, 2);
    assert_eq!(SearchEngine::open(&index).unwrap().doc_count(), 5);

    // The broken part is outside this selection. A valid force rebuild clears
    // the previous collection, including data types excluded this time.
    run(&["--force", "--only", "tweet"]).success();
    let counts = Storage::open(&db).unwrap().get_all_counts().unwrap();
    assert_eq!((counts.tweets_count, counts.likes_count), (3, 0));
    assert_eq!(SearchEngine::open(&index).unwrap().doc_count(), 3);
}

#[test]
fn force_rebuild_rolls_back_failed_writes_and_keeps_existing_readers() {
    let (_archive, path) = create_minimal_archive();
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let run = |args: &[&str]| {
        xf_cmd()
            .arg("--db").arg(&db)
            .arg("--index").arg(&index)
            .arg("index").arg(&path)
            .arg("--no-embeddings").args(args).assert()
    };
    run(&[]).success();
    let conn = rusqlite::Connection::open(&db).unwrap();
    let count = || {
        conn.query_row("SELECT count(*) FROM tweets", [], |r| r.get::<_, i64>(0)).unwrap()
    };
    let generation = || {
        conn.query_row("SELECT value FROM meta WHERE key='lexical_generation'", [], |r| r.get::<_, String>(0)).unwrap()
    };
    let previous = generation();
    conn.execute_batch("CREATE TRIGGER reject_like BEFORE INSERT ON likes
                        BEGIN SELECT RAISE(ABORT, 'failed after clearing archive'); END;").unwrap();
    run(&["--force", "--only", "like"])
        .failure()
        .stderr(predicate::str::contains("failed after clearing archive"));
    assert_eq!(count(), 3);
    assert_eq!(generation(), previous);
    assert_eq!(SearchEngine::open(&index).unwrap().doc_count(), 5);

    conn.execute_batch("DROP TRIGGER reject_like; BEGIN").unwrap();
    assert_eq!(count(), 3);
    run(&["--force", "--only", "like"]).success();
    assert_eq!(count(), 3, "existing WAL reader keeps the previous snapshot");
    conn.execute_batch("COMMIT").unwrap();
    assert_eq!(count(), 0);
    assert_ne!(generation(), previous);
    assert_eq!(SearchEngine::open(&index).unwrap().doc_count(), 2);
}

#[test]
fn force_refuses_unrelated_databases_and_nonempty_index_directories() {
    let (_archive, archive_path) = create_minimal_archive();
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let run = |database: &Path, directory: &Path, args: &[&str]| {
        xf_cmd()
            .arg("index")
            .arg(&archive_path)
            .arg("--db")
            .arg(database)
            .arg("--index")
            .arg(directory)
            .arg("--no-embeddings")
            .args(args)
            .assert()
    };
    run(&db, &index, &[]).success();
    let unrelated_db = output.path().join("other.db");
    {
        let conn = rusqlite::Connection::open(&unrelated_db).unwrap();
        conn.execute("CREATE TABLE personal_notes (body TEXT)", [])
            .unwrap();
    }
    // The active writer must retain its lock and indexed data.
    let engine = SearchEngine::open(&index).unwrap();
    let writer = engine.writer(50_000_000).unwrap();
    run(&db, &index, &["--force"]).failure();
    assert_eq!(engine.doc_count(), 5);
    drop(writer);
    drop(engine);
    // A daemon can be writing embeddings without holding a Tantivy lock.
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch("BEGIN IMMEDIATE").unwrap();
    run(&db, &index, &["--force"]).failure();
    conn.execute_batch("ROLLBACK").unwrap();
    drop(conn);
    assert_eq!(
        Storage::open(&db)
            .unwrap()
            .get_all_counts()
            .unwrap()
            .tweets_count,
        3
    );
    assert_eq!(SearchEngine::open(&index).unwrap().doc_count(), 5);
    let original = fs::read(&unrelated_db).unwrap();
    run(&unrelated_db, &index, &["--force"]).failure();
    assert_eq!(fs::read(&unrelated_db).unwrap(), original);
    assert_eq!(SearchEngine::open(&index).unwrap().doc_count(), 5);

    for directory in [output.path().join("unrelated"), index] {
        fs::create_dir_all(directory.join("personal")).unwrap();
        let note = directory.join("personal/notes");
        fs::write(&note, "keep this").unwrap();
        run(&db, &directory, &["--force"]).failure();
        assert_eq!(fs::read_to_string(&note).unwrap(), "keep this");
        assert_eq!(
            Storage::open(&db)
                .unwrap()
                .get_all_counts()
                .unwrap()
                .tweets_count,
            3
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_index_repairs_stale_nonempty_index_from_retained_database() {
    let (_original, original) = create_minimal_archive();
    let (_empty, empty) = create_empty_archive();
    let (_delta, delta) = create_test_archive(
        Some(
            r#"window.YTD.tweets.part0 = [{"tweet":{
                "id_str":"excluded-tweet","created_at":"Wed Jan 08 12:00:00 +0000 2025",
                "full_text":"excludedmarker"
            }}]"#,
        ),
        Some(
            r#"window.YTD.like.part0 = [{"like":{
                "tweetId":"new-like","fullText":"deltalikemarker retained new like"
            }}]"#,
        ),
        None,
        None,
        None,
    );
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    xf_cmd_with_isolated_models(&db, &index)
        .arg("index")
        .arg(&original)
        .arg("--no-embeddings")
        .assert()
        .success();

    let search = |query: &str| {
        let output = xf_cmd_with_isolated_models(&db, &index)
            .args([
                "search", query, "--mode", "lexical", "--format", "json", "--quiet",
            ])
            .output()
            .unwrap();
        parse_search_results(&output)
    };
    let keys = |results: Vec<SearchResult>| {
        results
            .into_iter()
            .map(|result| (result.result_type.to_string(), result.id, result.text))
            .collect::<std::collections::BTreeSet<_>>()
    };
    let mut old_query = "Hello";
    for (archive, marker, count) in [
        (&empty, "currentalphamarker", 5_i64),
        (&delta, "currentbetamarker", 6_i64),
    ] {
        let replacement = format!("{marker} complete replacement body");
        {
            let mut storage = Storage::open(&db).unwrap();
            let engine = SearchEngine::open(&index).unwrap();
            assert!(engine.is_current_for_storage(&storage).unwrap());
            let previous_generation = storage.lexical_generation().unwrap();
            let mut tweet = storage
                .get_all_tweets(None)
                .unwrap()
                .into_iter()
                .find(|tweet| tweet.id == "1234567890123456789")
                .unwrap();
            // A stale index can also contain records absent from the database.
            // Recovery must replace its corpus, not just add incoming records.
            let mut ghost = tweet.clone();
            ghost.id = "index-only-ghost".to_string();
            ghost.full_text = "indexonlyghost".to_string();
            {
                let mut writer = engine.writer(20_000_000).unwrap();
                engine.index_tweets(&mut writer, &[ghost]).unwrap();
                engine.commit_for_storage(&mut writer, &storage).unwrap();
            }
            engine.reload().unwrap();
            assert_eq!(engine.search("indexonlyghost", None, 10).unwrap().len(), 1);

            tweet.full_text.clone_from(&replacement);
            storage.store_tweets(std::slice::from_ref(&tweet)).unwrap();
            assert_ne!(storage.lexical_generation().unwrap(), previous_generation);
            assert!(!engine.is_current_for_storage(&storage).unwrap());
            assert_eq!(engine.search(old_query, None, 10).unwrap().len(), 1);
            assert!(engine.search(marker, None, 10).unwrap().is_empty());
        }

        let fresh = search(marker);
        assert_eq!(fresh.len(), 1);
        assert_eq!(fresh[0].id, "1234567890123456789");
        assert_eq!(fresh[0].text, replacement);
        assert!(search(old_query).is_empty());
        assert!(search("indexonlyghost").is_empty());

        xf_cmd_with_isolated_models(&db, &index)
            .arg("index")
            .arg(archive)
            .args(["--only", "like", "--no-embeddings"])
            .assert()
            .success();
        let storage = Storage::open(&db).unwrap();
        let engine = SearchEngine::open(&index).unwrap();
        assert!(engine.is_current_for_storage(&storage).unwrap());
        assert_eq!(storage.indexable_document_count().unwrap(), count);
        assert_eq!(engine.doc_count(), u64::try_from(count).unwrap());
        assert_eq!(
            keys(engine.search("", None, 100).unwrap()),
            keys(storage.search_fts("", None, 100).unwrap())
        );
        assert_eq!(
            engine.search(marker, None, 10).unwrap()[0].text,
            replacement
        );
        for absent in [old_query, "indexonlyghost", "excludedmarker"] {
            assert!(engine.search(absent, None, 10).unwrap().is_empty());
        }
        assert_eq!(search(marker)[0].text, replacement);
        old_query = marker;
    }
    assert_eq!(search("deltalikemarker")[0].id, "new-like");
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_index_late_write_failure_rolls_back_sources_fts_and_vectors() {
    let (_original, original) = create_minimal_archive();
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    xf_cmd_with_isolated_models(&db, &index)
        .arg("index")
        .arg(&original)
        .args(["--sync-embeddings", "--model", "hash-fnv1a-384", "--quiet"])
        .assert()
        .success();

    let storage = Storage::open(&db).unwrap();
    assert!(
        SearchEngine::open(&index)
            .unwrap()
            .is_current_for_storage(&storage)
            .unwrap()
    );
    let lexical_generation = storage.lexical_generation().unwrap();
    let embedding_generation = storage.get_embedding_generation("default").unwrap();
    let original_tweets = serde_json::to_value(storage.get_all_tweets(None).unwrap()).unwrap();
    let original_likes = serde_json::to_value(storage.get_all_likes(None).unwrap()).unwrap();
    let original_metadata = serde_json::to_value(storage.get_archive_info().unwrap()).unwrap();
    let mut original_vectors = storage.load_all_embeddings_raw().unwrap();
    original_vectors.sort();
    assert_eq!(original_vectors.len(), 5);
    storage
        .connection()
        .execute_batch(
            "CREATE TRIGGER reject_like BEFORE INSERT ON likes
             BEGIN SELECT RAISE(ABORT, 'reject_like'); END;",
        )
        .unwrap();
    drop(storage);
    let index_metadata = fs::read(index.join("meta.json")).unwrap();
    let vector_file = fs::read(index.join(xf::vector::VECTOR_INDEX_FILENAME)).unwrap();

    let changed_tweets = SAMPLE_TWEETS.replace("Hello world!", "uncommittedtweetmarker");
    let changed_likes = SAMPLE_LIKES.replace("Great article", "uncommittedlikemarker");
    let (_incoming, incoming) = create_test_archive(
        Some(&changed_tweets),
        Some(&changed_likes),
        None,
        None,
        None,
    );
    fs::write(
        incoming.join("data/manifest.js"),
        SAMPLE_MANIFEST.replace("test_user", "renamed_user"),
    )
    .unwrap();
    // Parsing succeeds. The database rejects the later likes write, after the
    // importer has attempted metadata, tweet, FTS, and vector invalidation edits.
    xf_cmd_with_isolated_models(&db, &index)
        .arg("index")
        .arg(&incoming)
        .args(["--only", "tweet,like", "--no-embeddings"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("reject_like"));

    let storage = Storage::open(&db).unwrap();
    assert_eq!(storage.lexical_generation().unwrap(), lexical_generation);
    assert_eq!(
        storage.get_embedding_generation("default").unwrap(),
        embedding_generation
    );
    assert_eq!(
        serde_json::to_value(storage.get_all_tweets(None).unwrap()).unwrap(),
        original_tweets
    );
    assert_eq!(
        serde_json::to_value(storage.get_all_likes(None).unwrap()).unwrap(),
        original_likes
    );
    assert_eq!(
        serde_json::to_value(storage.get_archive_info().unwrap()).unwrap(),
        original_metadata
    );
    let mut vectors = storage.load_all_embeddings_raw().unwrap();
    vectors.sort();
    assert_eq!(vectors, original_vectors);
    assert_eq!(
        storage.search_fts("Hello", None, 10).unwrap()[0].id,
        "1234567890123456789"
    );
    for query in ["uncommittedtweetmarker", "uncommittedlikemarker"] {
        assert!(storage.search_fts(query, None, 10).unwrap().is_empty());
        let output = xf_cmd_with_isolated_models(&db, &index)
            .args([
                "search", query, "--mode", "lexical", "--format", "json", "--quiet",
            ])
            .output()
            .unwrap();
        assert!(parse_search_results(&output).is_empty());
    }
    let engine = SearchEngine::open(&index).unwrap();
    assert!(engine.is_current_for_storage(&storage).unwrap());
    assert_eq!(engine.doc_count(), 5);
    assert_eq!(engine.search("Hello", None, 10).unwrap().len(), 1);
    assert_eq!(fs::read(index.join("meta.json")).unwrap(), index_metadata);
    assert_eq!(
        fs::read(index.join(xf::vector::VECTOR_INDEX_FILENAME)).unwrap(),
        vector_file
    );
    assert!(
        VectorIndex::load_current_named(
            &index,
            &storage,
            xf::vector::VECTOR_INDEX_FILENAME,
            "default",
        )
        .unwrap()
        .is_some()
    );
}

#[test]
fn test_search_recovers_when_index_publish_precedes_archive_rollback() {
    let (_original, original) = create_minimal_archive();
    let (_empty, empty) = create_empty_archive();
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    xf_cmd_with_isolated_models(&db, &index)
        .arg("index")
        .arg(&original)
        .arg("--no-embeddings")
        .assert()
        .success();

    let mut storage = Storage::open(&db).unwrap();
    let engine = SearchEngine::open(&index).unwrap();
    let original_generation = storage.lexical_generation().unwrap();
    let mut tweet = storage
        .get_all_tweets(None)
        .unwrap()
        .into_iter()
        .find(|tweet| tweet.id == "1234567890123456789")
        .unwrap();
    let original_text = tweet.full_text.clone();
    tweet.full_text = "uncommittedpublishmarker".to_string();
    let mut writer = engine.writer(20_000_000).unwrap();
    let result = storage.with_archive_transaction(|storage| -> anyhow::Result<()> {
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        engine.index_tweets(&mut writer, std::slice::from_ref(&tweet))?;
        engine.commit_for_storage(&mut writer, storage)?;
        Err(anyhow::anyhow!("simulate failure after index publication"))
    });
    assert!(result.is_err());
    drop(writer);
    engine.reload().unwrap();
    assert_eq!(storage.lexical_generation().unwrap(), original_generation);
    assert!(!engine.is_current_for_storage(&storage).unwrap());
    assert_eq!(
        engine
            .search("uncommittedpublishmarker", None, 10)
            .unwrap()
            .len(),
        1
    );

    let search = |query: &str| {
        let output = xf_cmd_with_isolated_models(&db, &index)
            .args([
                "search", query, "--mode", "lexical", "--format", "json", "--quiet",
            ])
            .output()
            .unwrap();
        parse_search_results(&output)
    };
    assert!(search("uncommittedpublishmarker").is_empty());
    let restored = search("Hello");
    assert_eq!(restored.len(), 1);
    assert_eq!(restored[0].id, "1234567890123456789");
    assert_eq!(restored[0].text, original_text);
    drop(engine);
    drop(storage);

    xf_cmd_with_isolated_models(&db, &index)
        .arg("index")
        .arg(&empty)
        .args(["--only", "like", "--no-embeddings"])
        .assert()
        .success();
    let storage = Storage::open(&db).unwrap();
    let engine = SearchEngine::open(&index).unwrap();
    assert!(engine.is_current_for_storage(&storage).unwrap());
    assert_eq!(engine.doc_count(), 5);
    assert_eq!(
        engine.search("Hello", None, 10).unwrap()[0].text,
        original_text
    );
    assert!(
        engine
            .search("uncommittedpublishmarker", None, 10)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn grok_transcript_export_follows_search_to_one_chronological_chat() {
    let (_archive, archive_path) = create_empty_archive();
    let chat = "chat_%'雪";
    let records = serde_json::json!([
        {"grokChatItem": {
            "chatId": chat, "message": "lastbody", "sender": "user",
            "createdAt": "2025-01-08T12:00:00.000000003Z", "grokMode": "normal"
        }},
        {"grokChatItem": {
            "chatId": "chat_A'雪", "message": "unrelatedbody", "sender": "user",
            "createdAt": "2025-01-08T11:00:00Z"
        }},
        {"grokChatItem": {
            "chatId": chat, "message": "responsebody", "sender": "assistant",
            "createdAt": "2025-01-08T12:00:00.000000002Z", "grokMode": "normal"
        }},
        {"grokChatItem": {
            "chatId": chat, "message": "transcriptneedle firstbody", "sender": "user",
            "createdAt": "2025-01-08T12:00:00.000000001Z", "grokMode": "normal"
        }}
    ]);
    fs::write(
        archive_path.join("data/grok-chat-item.js"),
        format!("window.YTD.grok_chat_item.part0 = {records}"),
    )
    .unwrap();
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let command = || xf_cmd_with_isolated_models(&db, &index);
    command()
        .args(["index", "--only", "grok", "--no-embeddings"])
        .arg(&archive_path)
        .assert()
        .success();
    let found = command()
        .args([
            "search",
            "transcriptneedle",
            "--types",
            "grok",
            "--mode",
            "lexical",
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    let hits = parse_search_results(&found);
    assert_eq!(hits.len(), 1);
    let selected_chat = hits[0].metadata["chat_id"].as_str().unwrap();
    assert_eq!(selected_chat, chat);

    let exported = command()
        .args([
            "export",
            "grok",
            "--conversation",
            selected_chat,
            "--limit",
            "2",
            "--format",
            "jsonl",
        ])
        .output()
        .unwrap();
    assert!(
        exported.status.success(),
        "{}",
        String::from_utf8_lossy(&exported.stderr)
    );
    let rows: Vec<xf::model::GrokMessage> = serde_json::Deserializer::from_slice(&exported.stdout)
        .into_iter()
        .collect::<serde_json::Result<_>>()
        .unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].message, "transcriptneedle firstbody");
    assert_eq!(rows[1].message, "responsebody");
    assert_eq!(rows[0].created_at.timestamp_subsec_nanos(), 1);
    assert_eq!(rows[1].created_at.timestamp_subsec_nanos(), 2);
    assert!(rows.iter().all(|row| row.chat_id == chat));

    let report = output.path().join("grok.html");
    command()
        .args(["export", "grok", "--conversation", chat, "--report", "html"])
        .arg("--output")
        .arg(&report)
        .assert()
        .success();
    let html = fs::read_to_string(report).unwrap();
    assert!(html.contains("firstbody") && html.contains("responsebody"));
    assert!(html.contains("lastbody") && !html.contains("unrelatedbody"));
}

#[test]
fn date_bounded_export_accepts_full_days_and_natural_language() {
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let storage = Storage::open(&db).unwrap();
    storage
        .connection()
        .execute_batch(
            "INSERT INTO tweets(id, full_text, created_at) VALUES
         ('before', 'outsidebefore', '2025-01-01T23:59:59.999999999Z'),
         ('first', 'firstbody', '2025-01-02T00:00:00.000000000Z'),
         ('last', 'lastbody', '2025-01-02T23:59:59.999999999Z'),
         ('after', 'outsideafter', '2025-01-03T00:00:00.000000000Z');",
        )
        .unwrap();
    drop(storage);
    for date in ["2025-01-02", "January 2, 2025"] {
        let exported = xf_cmd_with_isolated_models(&db, &index)
            .env("TZ", "UTC")
            .args([
                "export", "tweets", "--since", date, "--until", date, "--limit", "1", "--format",
                "json",
            ])
            .output()
            .unwrap();
        assert!(
            exported.status.success(),
            "{}",
            String::from_utf8_lossy(&exported.stderr)
        );
        let rows: Vec<Value> = serde_json::from_slice(&exported.stdout).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["id"], "last");
        assert_eq!(rows[0]["full_text"], "lastbody");
    }
    let report = output.path().join("day.html");
    xf_cmd_with_isolated_models(&db, &index)
        .args([
            "export",
            "tweets",
            "--since",
            "2025-01-02",
            "--until",
            "2025-01-02",
            "--report",
            "html",
            "--output",
        ])
        .arg(&report)
        .assert()
        .success();
    let html = fs::read_to_string(report).unwrap();
    assert!(html.contains("firstbody") && html.contains("lastbody"));
    assert!(!html.contains("outsidebefore") && !html.contains("outsideafter"));
    assert!(html.contains(
        "Inclusive UTC date range: 2025-01-02T00:00:00Z through 2025-01-02T23:59:59.999999999Z"
    ));
}

#[test]
fn date_bounded_conversation_export_preserves_exact_instants() {
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let storage = Storage::open(&db).unwrap();
    storage.connection().execute_batch(
        "INSERT INTO dm_conversations(conversation_id) VALUES ('room_1'), ('roomA1');
         INSERT INTO direct_messages(id, conversation_id, sender_id, recipient_id, text, created_at) VALUES
         ('before', 'room_1', 'a', 'b', 'beforebody', '2025-01-02T12:00:00.000000000Z'),
         ('first', 'room_1', 'a', 'b', 'firstbody', '2025-01-02T12:00:00.000000001Z'),
         ('second', 'room_1', 'b', 'a', 'secondbody', '2025-01-02T12:00:00.000000002Z'),
         ('other', 'roomA1', 'a', 'c', 'unrelatedbody', '2025-01-02T12:00:00.000000001Z');
         INSERT INTO grok_messages(chat_id, message, sender, created_at)
         SELECT conversation_id, text, sender_id, created_at FROM direct_messages;",
    ).unwrap();
    drop(storage);
    for target in ["dms", "grok"] {
        let exported = xf_cmd_with_isolated_models(&db, &index)
            .args([
                "export",
                target,
                "--conversation",
                "room_1",
                "--since",
                "2025-01-02T13:00:00.000000001+01:00",
                "--until",
                "2025-01-02T12:00:00.000000001Z",
                "--limit",
                "1",
                "--format",
                "jsonl",
            ])
            .output()
            .unwrap();
        assert!(
            exported.status.success(),
            "{}",
            String::from_utf8_lossy(&exported.stderr)
        );
        let row: Value = serde_json::from_slice(&exported.stdout).unwrap();
        assert_eq!(row["created_at"], "2025-01-02T12:00:00.000000001Z");
        let text = String::from_utf8(exported.stdout).unwrap();
        assert!(text.contains("firstbody"));
        assert!(
            !text.contains("beforebody")
                && !text.contains("secondbody")
                && !text.contains("unrelatedbody")
        );
    }
}

#[test]
fn date_bounded_export_rejects_invalid_selection_before_touching_output() {
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    drop(Storage::open(&db).unwrap());
    let existing = output.path().join("previous.json");
    let absent = output.path().join("absent.json");
    fs::write(&existing, b"previous export").unwrap();
    let cases: &[(&[&str], &str)] = &[
        (
            &["tweets", "--since", "definitely-not-a-date"],
            "could not be parsed",
        ),
        (
            &["tweets", "--since", "2025-01-03", "--until", "2025-01-02"],
            "must not be later",
        ),
        (
            &["likes", "--since", "2025-01-02"],
            "no individual record timestamp",
        ),
    ];
    for (args, message) in cases {
        for destination in [&existing, &absent] {
            xf_cmd_with_isolated_models(&db, &index)
                .arg("export")
                .args(*args)
                .arg("--output")
                .arg(destination)
                .assert()
                .failure()
                .stderr(predicate::str::contains(*message));
            assert_eq!(fs::read(&existing).unwrap(), b"previous export");
            assert!(!absent.exists());
        }
    }
}

#[test]
fn sparse_tweet_archives_preserve_threads_reply_filters_and_vectors() {
    let tweets = r#"window.YTD.tweets.part0 = [
        {"tweet":{"id_str":"100","full_text":"parent body","created_at":"Wed Jan 08 11:00:00 +0000 2025"}},
        {"tweet":{"id_str":"101","full_text":"replyneedle child body","created_at":"Wed Jan 08 12:00:00 +0000 2025",
            "in_reply_to_status_id_str":"100","in_reply_to_user_id_str":"42","in_reply_to_screen_name":"archived_parent"}}
    ]"#;
    let (_archive, path) = create_test_archive(Some(tweets), None, None, None, None);
    let output = TempDir::new().unwrap();
    let db = output.path().join("archive.db");
    let index = output.path().join("index");
    let fallback = output.path().join("absent-index");
    let command = || xf_cmd_with_isolated_models(&db, &index);
    command()
        .args([
            "index",
            "--only",
            "tweet",
            "--sync-embeddings",
            "--model",
            "hash-fnv1a-384",
        ])
        .arg(path)
        .assert()
        .success();
    let storage = Storage::open(&db).unwrap();
    let generation = storage.get_embedding_generation("default").unwrap();
    let vectors = storage.load_all_embeddings().unwrap();
    assert!(!vectors.is_empty());
    drop(storage);

    for empty_fields in [false, true] {
        let mut sparse = serde_json::json!({"tweet":{
            "id_str":"101", "full_text":"replyneedle child body",
            "created_at":"Wed Jan 08 12:00:00 +0000 2025"
        }});
        if empty_fields {
            for field in [
                "in_reply_to_status_id_str",
                "in_reply_to_user_id_str",
                "in_reply_to_screen_name",
            ] {
                sparse["tweet"][field] = serde_json::json!("");
            }
        }
        let content = format!("window.YTD.tweets.part0 = {}", serde_json::json!([sparse]));
        let (_delta, delta_path) = create_test_archive(Some(&content), None, None, None, None);
        command()
            .args(["index", "--only", "tweet", "--no-embeddings"])
            .arg(delta_path)
            .assert()
            .success();
        let storage = Storage::open(&db).unwrap();
        assert_eq!(
            storage.get_embedding_generation("default").unwrap(),
            generation
        );
        assert_eq!(storage.load_all_embeddings().unwrap(), vectors);

        for (selected, flag) in [("100", "--replies"), ("101", "--thread")] {
            let transcript = command()
                .args(["tweet", selected, flag, "--format", "jsonl"])
                .output()
                .unwrap();
            assert!(
                transcript.status.success(),
                "{}",
                String::from_utf8_lossy(&transcript.stderr)
            );
            let rows: Vec<xf::model::Tweet> =
                serde_json::Deserializer::from_slice(&transcript.stdout)
                    .into_iter()
                    .collect::<serde_json::Result<_>>()
                    .unwrap();
            assert_eq!(
                rows.iter()
                    .map(|tweet| tweet.id.as_str())
                    .collect::<Vec<_>>(),
                ["100", "101"]
            );
        }

        for search_index in [&index, &fallback] {
            for mode in ["lexical", "semantic", "hybrid"] {
                for flag in ["--replies-only", "--no-replies"] {
                    let found = xf_cmd_with_isolated_models(&db, search_index)
                        .args([
                            "search",
                            "replyneedle",
                            "--types",
                            "tweet",
                            "--mode",
                            mode,
                            flag,
                            "--no-daemon",
                            "--format",
                            "json",
                        ])
                        .output()
                        .unwrap();
                    let hits = parse_search_results(&found);
                    if flag == "--replies-only" {
                        assert_eq!(hits.len(), 1);
                        assert_eq!(hits[0].id, "101");
                        assert_eq!(hits[0].metadata["in_reply_to_status_id"], "100");
                    } else {
                        assert!(hits.iter().all(|hit| hit.id != "101"));
                    }
                }
            }
        }

        let exported = command()
            .args(["export", "tweets", "--format", "json"])
            .output()
            .unwrap();
        assert!(
            exported.status.success(),
            "{}",
            String::from_utf8_lossy(&exported.stderr)
        );
        let rows: Vec<xf::model::Tweet> = serde_json::from_slice(&exported.stdout).unwrap();
        let reply = rows.iter().find(|tweet| tweet.id == "101").unwrap();
        assert_eq!(reply.in_reply_to_status_id.as_deref(), Some("100"));
        assert_eq!(reply.in_reply_to_user_id.as_deref(), Some("42"));
        assert_eq!(
            reply.in_reply_to_screen_name.as_deref(),
            Some("archived_parent")
        );
    }
}

#[test]
fn extract_only_force_preserves_existing_archive_on_missing_or_corrupt_parts() {
    use std::io::Write;

    let dir = TempDir::new().unwrap();
    let dest = dir.path().join("extracted");
    let data = dest.join("data");
    fs::create_dir_all(&data).unwrap();
    fs::write(data.join("manifest.js"), SAMPLE_MANIFEST).unwrap();
    fs::write(data.join("tweets.js"), SAMPLE_TWEETS).unwrap();
    let source = dir.path().join("replacement.zip");
    let db = dir.path().join("absent.db");
    let index = dir.path().join("absent-index");
    let manifest = format!("window.YTD.manifest = {}", serde_json::json!({
        "userInfo": {"accountId":"999999999", "userName":"test_user"},
        "dataTypes":{"like":{"files":[{"fileName":"data/likes-extra.js","count":"2"}]}}
    }));
    let short = "window.YTD.like.part1 = [];";
    for extra in [None, Some("window.YTD.like.part1 = [broken"), Some(short), Some(SAMPLE_LIKES)] {
        let mut zip = zip::ZipWriter::new(fs::File::create(&source).unwrap());
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        zip.start_file("data/manifest.js", options).unwrap();
        zip.write_all(manifest.as_bytes()).unwrap();
        if let Some(part) = extra {
            zip.start_file("data/likes-extra.js", options).unwrap();
            zip.write_all(part.as_bytes()).unwrap();
        }
        zip.finish().unwrap();
        let result = xf_cmd_with_isolated_models(&db, &index)
            .arg("import").arg(&source).arg("--output").arg(&dest)
            .args(["--force", "--no-index"]).output().unwrap();
        if extra == Some(SAMPLE_LIKES) {
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
            assert_eq!(fs::read_to_string(data.join("likes-extra.js")).unwrap(), SAMPLE_LIKES);
            assert!(!data.join("tweets.js").exists());
        } else {
            assert!(!result.status.success());
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(stderr.contains("kept the existing extraction"), "{stderr}");
            if extra == Some(short) {
                assert!(stderr.contains("likes-extra.js contains 0 records, manifest.js declares 2"), "{stderr}");
            }
            assert_eq!(fs::read_to_string(data.join("tweets.js")).unwrap(), SAMPLE_TWEETS);
            assert_eq!(fs::read_to_string(data.join("manifest.js")).unwrap(), SAMPLE_MANIFEST);
        }
        assert!(!db.exists());
        assert!(!index.exists());
    }
}
