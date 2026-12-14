//! Compare authenticated HTTP searches with the ordinary CLI against a changing archive.

use serde_json::Value;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::Duration;
use xf::{Like, Storage};

struct Service(Child);
impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct HttpReply {
    status: u16,
    headers: HashMap<String, String>,
    body: Value,
}

impl HttpReply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }
}

fn request(
    address: &str,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
) -> anyhow::Result<HttpReply> {
    let mut stream = TcpStream::connect(address)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    write!(stream, "{method} {path} HTTP/1.0\r\nHost: {address}\r\n")?;
    for (name, value) in headers {
        write!(stream, "{name}: {value}\r\n")?;
    }
    write!(stream, "\r\n")?;
    let mut response = String::new();
    stream.read_to_string(&mut response)?;
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    let status = head.split_whitespace().nth(1).unwrap().parse()?;
    let headers = head
        .lines()
        .skip(1)
        .filter_map(|line| {
            line.split_once(':')
                .map(|(name, value)| (name.to_ascii_lowercase(), value.trim().to_owned()))
        })
        .collect();
    let body = if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_str(body)?
    };
    Ok(HttpReply {
        status,
        headers,
        body,
    })
}

fn get(address: &str, path: &str, token: &str) -> anyhow::Result<(u16, Value)> {
    let reply = request(
        address,
        "GET",
        path,
        &[("Authorization", &format!("Bearer {token}"))],
    )?;
    Ok((reply.status, reply.body))
}

fn start(cmd: &mut Command) -> anyhow::Result<(Service, String)> {
    let mut service = Service(
        cmd.env("XF_SERVE_TOKEN", "test-archive")
            .stderr(Stdio::piped())
            .spawn()?,
    );
    let stderr = service.0.stderr.take().unwrap();
    let (send, recv) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if let Some(address) = line.strip_prefix("Listening on http://") {
                let _ = send.send(address.to_owned());
            }
        }
    });
    let address = recv.recv_timeout(Duration::from_secs(15))?;
    assert!(address.starts_with("127.0.0.1:"));
    Ok((service, address))
}

#[test]
fn local_search_authenticates_and_reads_new_commits() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let mut storage = Storage::open(&db)?;
    storage.store_likes(&[Like { tweet_id: "1".into(),
        full_text: Some("unrelated record".into()), expanded_url: None }])?;
    let archive_command = || {
        let mut cmd = Command::new(assert_cmd::cargo::cargo_bin!("xf"));
        cmd.arg("--db").arg(&db).arg("--index").arg(&index)
            .env("XDG_CONFIG_HOME", dir.path()).env("XF_RERANKER", "none");
        cmd
    };
    let (_service, address) = start(archive_command().args(["serve", "--port", "0"]))?;
    let path = "/v1/search?q=meeting+notes&types=like&mode=lexical";
    assert_eq!(get(&address, path, "incorrect")?.0, 401);
    assert_eq!(get(&address, "/v1/search?q=x&db=other", "test-archive")?.0, 400);
    assert_eq!(get(&address, path, "test-archive")?, (200, serde_json::json!([])));
    storage.store_likes(&[Like { tweet_id: "42".into(),
        full_text: Some("meeting notes".into()), expanded_url: None }])?;
    let (status, rows) = get(&address, path, "test-archive")?;
    assert_eq!(status, 200);
    assert_eq!(rows[0]["id"], "42");
    let projected = get(&address, &format!("{path}&fields=id"), "test-archive")?;
    assert_eq!(projected, (200, serde_json::json!([{"id":"42"}])));
    assert_eq!(get(&address, &format!("{path}&fields=unknown"), "test-archive")?.0, 422);
    let expected = archive_command().args(["search", "meeting notes", "--types", "like",
        "--mode", "lexical", "--format", "json"]).output()?;
    anyhow::ensure!(expected.status.success(), "{}", String::from_utf8_lossy(&expected.stderr));
    assert_eq!(rows, serde_json::from_slice::<Value>(&expected.stdout)?);
    // Browser access is opt-in; native authenticated clients still work.
    let denied = request(
        &address,
        "GET",
        path,
        &[
            ("Authorization", "Bearer test-archive"),
            ("Origin", "http://localhost:5173"),
        ],
    )?;
    assert_eq!(denied.status, 403);
    assert_eq!(denied.header("access-control-allow-origin"), None);
    Ok(())
}

#[test]
fn http_tweet_filters_match_cli_pages_and_refresh_after_archive_changes() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let mut storage = Storage::open(&db)?;
    let tweets: Vec<_> = [
        ("photo-older", Some("en"), "Rust", Some("photo"), false),
        ("photo-newer", Some("es"), "Rust", Some("photo"), false),
        ("retweet", Some("en"), "Rust", Some("animated_gif"), true),
        ("video", Some("en"), "Other", Some("video"), false),
        ("plain", Some("en"), "Rust", None, false),
        ("unknown", None, "Rust", None, false),
    ]
    .into_iter()
    .enumerate()
    .map(
        |(position, (id, lang, hashtag, media, is_retweet))| xf::Tweet {
            id: id.into(),
            referenced_tweets: Vec::new(),
            created_at: chrono::DateTime::from_timestamp(
                1_700_000_000 + i64::try_from(position).unwrap(),
                0,
            )
            .unwrap(),
            full_text: "needle".into(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: lang.map(str::to_owned),
            in_reply_to_status_id: None,
            in_reply_to_user_id: id.starts_with("photo-").then(|| "9007199254740993".into()),
            in_reply_to_screen_name: id.starts_with("photo-").then(|| "Alice".into()),
            is_retweet,
            hashtags: vec![hashtag.into()],
            user_mentions: if id.starts_with("photo-") {
                vec![xf::UserMention {
                    id: "000123".into(),
                    screen_name: "Bob".into(),
                    name: None,
                    indices: None,
                }]
            } else {
                Vec::new()
            },
            urls: Vec::new(),
            media: media
                .map(|media_type| xf::model::TweetMedia {
                    id: format!("{id}-attachment"),
                    media_type: media_type.into(),
                    url: format!("https://media.example/{id}"),
                    local_path: None,
                    alt_text: None,
                    video_variants: Vec::new(),
                })
                .into_iter()
                .collect(),
        },
    )
    .collect();
    let likes = [Like {
        tweet_id: "photo-newer".into(),
        full_text: Some("needle".into()),
        expanded_url: None,
    }];
    storage.store_tweets(&tweets)?;
    storage.store_likes(&likes)?;
    let engine = xf::SearchEngine::open(&index)?;
    let mut writer = engine.writer(15_000_000)?;
    engine.index_tweets(&mut writer, &tweets)?;
    engine.index_likes(&mut writer, &likes)?;
    engine.commit_for_storage(&mut writer, &storage)?;
    drop(writer);
    drop(engine);

    let archive_command = || {
        let mut cmd = Command::new(assert_cmd::cargo::cargo_bin!("xf"));
        cmd.arg("--db")
            .arg(&db)
            .arg("--index")
            .arg(&index)
            .env("XDG_CONFIG_HOME", dir.path())
            .env("XF_RERANKER", "none");
        cmd
    };
    let (_service, address) = start(archive_command().args(["serve", "--port", "0"]))?;
    let filtered = "/v1/search?q=needle&mode=lexical&sort=date-desc&lang=EN,es&hashtag=%23RUST&media=photo&no_retweets=true&reply_to=%40ALICE&mention=id:000123&fields=id,result_type";
    let (status, rows) = get(
        &address,
        &format!("{filtered}&limit=1&offset=1"),
        "test-archive",
    )?;
    assert_eq!(status, 200, "{rows}");
    assert_eq!(
        rows,
        serde_json::json!([{"id":"photo-older", "result_type":"tweet"}])
    );
    let expected = archive_command()
        .args([
            "search",
            "needle",
            "--mode",
            "lexical",
            "--sort",
            "date-desc",
            "--lang",
            "EN,es",
            "--hashtag",
            "#RUST",
            "--media",
            "photo",
            "--no-retweets",
            "--reply-to",
            "@ALICE",
            "--mention",
            "id:000123",
            "--limit",
            "1",
            "--offset",
            "1",
            "--fields",
            "id,result_type",
            "--format",
            "json",
        ])
        .output()?;
    anyhow::ensure!(
        expected.status.success(),
        "{}",
        String::from_utf8_lossy(&expected.stderr)
    );
    assert_eq!(rows, serde_json::from_slice::<Value>(&expected.stdout)?);

    for (query, expected) in [
        (
            "retweets_only=true&media=gif",
            serde_json::json!([{"id":"retweet"}]),
        ),
        (
            "media=none",
            serde_json::json!([{"id":"unknown"}, {"id":"plain"}]),
        ),
    ] {
        assert_eq!(
            get(
                &address,
                &format!("/v1/search?q=needle&mode=lexical&sort=date-desc&fields=id&{query}"),
                "test-archive"
            )?,
            (200, expected)
        );
    }
    for (query, expected_status) in [
        ("media=audio", 400),
        ("retweets_only=true&no_retweets=true", 400),
        ("lang=", 400),
        ("hashtag=%23", 400),
        ("reply_to=%40", 400),
        ("mention=id:1.5", 400),
        ("reply_to=alice&types=dm", 422),
        ("lang=en&types=like", 422),
        ("lang=en&sender=alice", 422),
    ] {
        let (status, body) = get(
            &address,
            &format!("/v1/search?q=needle&mode=lexical&{query}"),
            "test-archive",
        )?;
        assert_eq!(status, expected_status, "{query}: {body}");
        assert!(body["error"].is_string());
    }

    // The next request reads updated language even though the Tantivy index is
    // now stale, and pagination counts only tweets that remain eligible.
    let mut changed = tweets[0].clone();
    changed.lang = Some("fr".into());
    storage.store_tweets(&[changed])?;
    assert_eq!(
        get(
            &address,
            &format!("{filtered}&limit=1&offset=1"),
            "test-archive"
        )?,
        (200, serde_json::json!([]))
    );
    assert_eq!(
        get(&address, &format!("{filtered}&limit=1"), "test-archive")?,
        (
            200,
            serde_json::json!([{"id":"photo-newer", "result_type":"tweet"}])
        )
    );
    Ok(())
}

#[test]
fn concurrent_http_searches_keep_query_fields_and_origins_separate() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("archive.db");
    Storage::open(&db)?.store_likes(&[
        Like {
            tweet_id: "1".into(),
            full_text: Some("firstneedle".into()),
            expanded_url: None,
        },
        Like {
            tweet_id: "2".into(),
            full_text: Some("secondneedle".into()),
            expanded_url: None,
        },
    ])?;
    let mut command = Command::new(assert_cmd::cargo::cargo_bin!("xf"));
    command
        .arg("--db")
        .arg(&db)
        .arg("--index")
        .arg(dir.path().join("index"))
        .env("XDG_CONFIG_HOME", dir.path())
        .env("XF_RERANKER", "none")
        .args([
            "serve",
            "--port",
            "0",
            "--workers",
            "2",
            "--allow-origin",
            "http://localhost:5173",
        ]);
    let (_service, address) = start(&mut command)?;
    let ready = std::sync::Arc::new(std::sync::Barrier::new(3));
    let clients: Vec<_> = [
        ("firstneedle", "id,text", Some("http://localhost:5173")),
        ("secondneedle", "id,score", None),
    ]
    .into_iter()
    .map(|(query, fields, origin)| {
        let address = address.clone();
        let ready = std::sync::Arc::clone(&ready);
        std::thread::spawn(move || {
            let mut headers = vec![("Authorization", "Bearer test-archive")];
            if let Some(origin) = origin {
                headers.push(("Origin", origin));
            }
            ready.wait();
            request(
                &address,
                "GET",
                &format!("/v1/search?q={query}&types=like&mode=lexical&limit=1&fields={fields}"),
                &headers,
            )
        })
    })
    .collect();
    ready.wait();
    for (i, client) in clients.into_iter().enumerate() {
        let reply = client.join().expect("HTTP client panicked")?;
        assert_eq!(reply.status, 200, "{}", reply.body);
        let rows = reply.body.as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["id"], (i + 1).to_string());
        assert_eq!(rows[0].as_object().unwrap().len(), 2);
        if i == 0 {
            assert_eq!(rows[0]["text"], "firstneedle");
            assert_eq!(
                reply.header("access-control-allow-origin"),
                Some("http://localhost:5173")
            );
        } else {
            assert!(rows[0]["score"].is_number());
            assert_eq!(reply.header("access-control-allow-origin"), None);
        }
    }
    Ok(())
}

#[test]
fn browser_search_preflights_and_exposes_authenticated_results_and_errors() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("archive.db");
    Storage::open(&db)?.store_likes(&[Like {
        tweet_id: "42".into(),
        full_text: Some("meeting notes".into()),
        expanded_url: None,
    }])?;
    let mut command = Command::new(assert_cmd::cargo::cargo_bin!("xf"));
    command
        .arg("--db")
        .arg(&db)
        .arg("--index")
        .arg(dir.path().join("index"))
        .env("XDG_CONFIG_HOME", dir.path())
        .env("XF_RERANKER", "none")
        .args([
            "serve",
            "--port",
            "0",
            "--allow-origin",
            "http://localhost:5173",
            "--allow-origin",
            "https://EXAMPLE.test:443",
        ]);
    let (_service, address) = start(&mut command)?;
    let origin = "http://localhost:5173";
    let path = "/v1/search?q=meeting+notes&types=like&mode=lexical";
    let preflight = request(
        &address,
        "OPTIONS",
        "/v1/search",
        &[
            ("Origin", origin),
            ("Access-Control-Request-Method", "GET"),
            (
                "Access-Control-Request-Headers",
                "authorization,content-type",
            ),
        ],
    )?;
    assert_eq!(preflight.status, 204, "{}", preflight.body);
    assert!(preflight.body.is_null());
    assert_eq!(
        preflight.header("access-control-allow-origin"),
        Some(origin)
    );
    assert_eq!(
        preflight.header("access-control-allow-methods"),
        Some("GET")
    );
    assert_eq!(
        preflight.header("access-control-allow-headers"),
        Some("Authorization, Content-Type")
    );
    assert_eq!(preflight.header("access-control-allow-credentials"), None);
    assert!(
        preflight
            .header("vary")
            .unwrap()
            .split(", ")
            .any(|name| name == "Origin")
    );
    for origin in [origin, "https://example.test"] {
        let reply = request(
            &address,
            "GET",
            path,
            &[("Origin", origin), ("Authorization", "Bearer test-archive")],
        )?;
        assert_eq!(reply.status, 200, "{}", reply.body);
        assert_eq!(reply.body.as_array().unwrap().len(), 1);
        assert_eq!(reply.body[0]["id"], "42");
        assert_eq!(reply.header("access-control-allow-origin"), Some(origin));
        assert_eq!(reply.header("vary"), Some("Origin"));
    }
    for credentials in [None, Some("Bearer incorrect")] {
        let mut headers = vec![("Origin", origin)];
        if let Some(credentials) = credentials {
            headers.push(("Authorization", credentials));
        }
        let reply = request(&address, "GET", path, &headers)?;
        assert_eq!(reply.status, 401);
        assert_eq!(reply.header("access-control-allow-origin"), Some(origin));
        assert_eq!(reply.header("www-authenticate"), Some("Bearer"));
    }
    for (path, expected_status) in [
        ("/v1/search?q=meeting&limit=1001", 400),
        ("/v1/search?q=meeting&since=invalid-date", 422),
        ("/unknown", 404),
    ] {
        let reply = request(
            &address,
            "GET",
            path,
            &[("Origin", origin), ("Authorization", "Bearer test-archive")],
        )?;
        assert_eq!(reply.status, expected_status, "{}", reply.body);
        assert_eq!(reply.header("access-control-allow-origin"), Some(origin));
        assert!(reply.body["error"].is_string());
    }
    let native = request(
        &address,
        "GET",
        path,
        &[("Authorization", "Bearer test-archive")],
    )?;
    assert_eq!(native.status, 200);
    assert_eq!(native.header("access-control-allow-origin"), None);
    Ok(())
}

#[test]
fn browser_search_rejects_unapproved_origins_and_invalid_preflights() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("archive.db");
    Storage::open(&db)?;
    let mut command = Command::new(assert_cmd::cargo::cargo_bin!("xf"));
    command
        .arg("--db")
        .arg(&db)
        .arg("--index")
        .arg(dir.path().join("index"))
        .env("XDG_CONFIG_HOME", dir.path())
        .env("XF_RERANKER", "none")
        .args([
            "serve",
            "--port",
            "0",
            "--allow-origin",
            "http://localhost:5173",
        ]);
    let (_service, address) = start(&mut command)?;
    let origin = "http://localhost:5173";
    for rejected in [
        "null",
        "http://localhost:5174",
        "http://localhost:5173.attacker.test",
        "https://other.test",
    ] {
        for method in ["GET", "OPTIONS"] {
            let reply = request(
                &address,
                method,
                "/v1/search?q=meeting",
                &[
                    ("Origin", rejected),
                    ("Authorization", "Bearer test-archive"),
                    ("Access-Control-Request-Method", "GET"),
                ],
            )?;
            assert_eq!(reply.status, 403);
            assert_eq!(reply.header("access-control-allow-origin"), None);
            assert_eq!(reply.header("access-control-allow-methods"), None);
        }
    }
    let duplicate_origin = request(
        &address,
        "GET",
        "/v1/search?q=meeting",
        &[
            ("Origin", origin),
            ("Origin", origin),
            ("Authorization", "Bearer test-archive"),
        ],
    )?;
    assert_eq!(duplicate_origin.status, 400);
    assert_eq!(duplicate_origin.header("access-control-allow-origin"), None);
    for (headers, expected_status) in [
        (vec![], 400),
        (vec![("Access-Control-Request-Method", "POST")], 403),
        (vec![("Access-Control-Request-Method", "get")], 403),
        (
            vec![
                ("Access-Control-Request-Method", "GET"),
                ("Access-Control-Request-Method", "GET"),
            ],
            400,
        ),
        (
            vec![
                ("Access-Control-Request-Method", "GET"),
                (
                    "Access-Control-Request-Headers",
                    "authorization,x-unapproved",
                ),
            ],
            403,
        ),
        (
            vec![
                ("Access-Control-Request-Method", "GET"),
                ("Access-Control-Request-Headers", ", ,"),
            ],
            400,
        ),
    ] {
        let mut headers = headers;
        headers.push(("Origin", origin));
        let reply = request(&address, "OPTIONS", "/v1/search", &headers)?;
        assert_eq!(reply.status, expected_status, "{}", reply.body);
        assert_eq!(reply.header("access-control-allow-methods"), None);
        assert_eq!(reply.header("access-control-allow-headers"), None);
    }
    // Request-header names are case-insensitive lists, unlike HTTP methods.
    let reply = request(
        &address,
        "OPTIONS",
        "/v1/search",
        &[
            ("Origin", origin),
            ("Access-Control-Request-Method", "GET"),
            ("Access-Control-Request-Headers", ", AUTHORIZATION, "),
            ("Access-Control-Request-Headers", "Content-Type"),
        ],
    )?;
    assert_eq!(reply.status, 204);
    let without_origin = request(
        &address,
        "OPTIONS",
        "/v1/search",
        &[("Access-Control-Request-Method", "GET")],
    )?;
    assert_eq!(without_origin.status, 400);
    assert_eq!(without_origin.header("access-control-allow-origin"), None);
    Ok(())
}

#[test]
fn local_http_scopes_grok_messages_and_preserves_full_chat_context() -> anyhow::Result<()> {
    use xf::GrokMessage;

    let dir = tempfile::tempdir()?;
    let db = dir.path().join("archive.db");
    let created_at = "2025-01-01T00:00:00.000000001Z".parse()?;
    let messages: Vec<_> = [
        ("chat_own", "assistant"),
        ("chat_own", "user"),
        ("chat_other", "assistant"),
    ]
    .into_iter()
    .map(|(chat_id, sender)| GrokMessage {
        chat_id: chat_id.into(),
        sender: sender.into(),
        message: "meeting notes".into(),
        created_at,
        grok_mode: None,
    })
    .collect();
    Storage::open(&db)?.store_grok_messages(&messages)?;
    let mut command = Command::new(assert_cmd::cargo::cargo_bin!("xf"));
    command
        .arg("--db")
        .arg(&db)
        .arg("--index")
        .arg(dir.path().join("index"))
        .env("XDG_CONFIG_HOME", dir.path())
        .env("XF_RERANKER", "none")
        .args(["serve", "--port", "0"]);
    let (_service, address) = start(&mut command)?;
    let path = "/v1/search?q=meeting+notes&types=grok&conversation=chat_own&sender=assistant&mode=lexical&limit=1";
    let (status, rows) = get(&address, path, "test-archive")?;
    assert_eq!(status, 200, "{rows}");
    assert_eq!(rows.as_array().unwrap().len(), 1);
    assert_eq!(rows[0]["id"], messages[0].search_document_id());
    assert_eq!(rows[0]["metadata"]["chat_id"], "chat_own");
    assert_eq!(rows[0]["metadata"]["sender"], "assistant");
    let (status, chats) = get(&address, &format!("{path}&context=true"), "test-archive")?;
    assert_eq!(status, 200, "{chats}");
    assert_eq!(chats.as_array().unwrap().len(), 1);
    assert_eq!(chats[0]["chat_id"], "chat_own");
    let transcript = chats[0]["messages"].as_array().unwrap();
    assert_eq!(transcript.len(), 2);
    assert!(
        transcript
            .iter()
            .all(|row| row["is_match"] == (row["sender"] == "assistant"))
    );
    for query in [
        "types=grok&participant=assistant",
        "types=dm,grok&conversation=chat_own",
    ] {
        assert_eq!(
            get(
                &address,
                &format!("/v1/search?q=meeting&{query}"),
                "test-archive"
            )?
            .0,
            422
        );
    }
    for query in ["types=grok&conversation=missing", "conversation=chat_own"] {
        assert_eq!(
            get(
                &address,
                &format!("/v1/search?q=meeting&mode=lexical&{query}"),
                "test-archive"
            )?,
            (200, serde_json::json!([]))
        );
    }
    Ok(())
}

#[test]
fn federated_http_uses_one_global_page_and_keeps_overlapping_transcripts_private()
-> anyhow::Result<()> {
    use xf::model::{DirectMessage, DmConversation};

    let dir = tempfile::tempdir()?;
    let mut paths = Vec::new();
    for (name, day) in [("personal", 1), ("work", 2)] {
        let database = dir.path().join(format!("{name}.db"));
        let mut storage = Storage::open(&database)?;
        let messages = [
            ("shared", "needle", day),
            ("reply", "needle", day + 2),
            ("extra", "context", day + 4),
        ]
        .into_iter()
        .map(|(id, text, day)| -> anyhow::Result<_> {
            Ok(DirectMessage {
                id: id.into(),
                conversation_id: "same-room".into(),
                sender_id: name.into(),
                recipient_id: "other".into(),
                text: format!("{name} {text}"),
                created_at: format!("2025-01-{day:02}T12:00:00Z").parse()?,
                urls: Vec::new(),
                media_urls: Vec::new(),
                media_paths: Default::default(),
            })
        })
        .collect::<anyhow::Result<_>>()?;
        storage.store_dm_conversations(&[DmConversation {
            conversation_id: "same-room".into(),
            messages,
        }])?;
        paths.push((database, dir.path().join(format!("{name}-index"))));
    }
    let command = |subcommand: &[&str]| {
        let mut cmd = Command::new(assert_cmd::cargo::cargo_bin!("xf"));
        cmd.args(subcommand)
            .env("XDG_CONFIG_HOME", dir.path())
            .env("XF_RERANKER", "none");
        for (database, index) in &paths {
            cmd.arg("--source").arg(database).arg(index);
        }
        cmd
    };
    let (_service, address) = start(
        command(&["serve", "--port", "0"]).args(["--allow-origin", "http://localhost:5173"]),
    )?;
    let base = "/v1/search?q=needle&types=dm&mode=lexical&sort=date&offset=1&limit=2";
    assert_eq!(get(&address, base, "wrong")?.0, 401);
    assert_eq!(
        get(&address, &format!("{base}&source=other"), "test-archive")?.0,
        400
    );
    let (status, projected) = get(&address, &format!("{base}&fields=id"), "test-archive")?;
    assert_eq!(status, 200);
    for row in projected.as_array().unwrap() {
        assert_eq!(row.as_object().unwrap().len(), 2);
        assert!(row["id"].is_string() && row["source"]["database"].is_string());
    }
    let preflight = request(
        &address,
        "OPTIONS",
        base,
        &[
            ("Origin", "http://localhost:5173"),
            ("Access-Control-Request-Method", "GET"),
            ("Access-Control-Request-Headers", "Authorization"),
        ],
    )?;
    assert_eq!(preflight.status, 204);
    for context in [false, true] {
        let mut cli = command(&["search-all", "needle"]);
        cli.args([
            "--mode", "lexical", "--types", "dm", "--sort", "date", "--offset", "1", "--limit",
            "2", "--format", "json",
        ]);
        if context {
            cli.arg("--context");
        }
        let expected = cli.output()?;
        anyhow::ensure!(
            expected.status.success(),
            "{}",
            String::from_utf8_lossy(&expected.stderr)
        );
        let (status, rows) = get(
            &address,
            &format!("{base}&context={context}"),
            "test-archive",
        )?;
        assert_eq!(status, 200, "{rows}");
        assert_eq!(rows, serde_json::from_slice::<Value>(&expected.stdout)?);
        assert_eq!(rows.as_array().unwrap().len(), 2);
        let browser = request(&address, "GET", &format!("{base}&context={context}"), &[
            ("Origin", "http://localhost:5173"), ("Authorization", "Bearer test-archive"),
        ])?;
        assert_eq!(browser.status, 200);
        assert_eq!(browser.header("access-control-allow-origin"), Some("http://localhost:5173"));
        assert_eq!(browser.body, rows);
        for (row, source) in rows.as_array().unwrap().iter().zip([1, 0]) {
            assert_eq!(row["source"]["database"].as_str(), paths[source].0.to_str());
            if context {
                let messages = row["messages"].as_array().unwrap();
                let label = paths[source].0.file_stem().unwrap().to_str().unwrap();
                assert_eq!(messages.len(), 3);
                assert!(
                    messages
                        .iter()
                        .all(|m| m["text"].as_str().unwrap().starts_with(label))
                );
                assert_eq!(messages.iter().filter(|m| m["is_match"] == true).count(), 1);
            }
        }
    }
    let output = command(&["serve", "--port", "0"])
        .args(["--source"])
        .arg(&paths[0].0)
        .arg(&paths[0].1)
        .env("XF_SERVE_TOKEN", "test-archive")
        .output()?;
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Duplicate archive database"));
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn local_inference_refreshes_queries_and_vector_generations_without_restarting_http()
-> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    std::fs::create_dir(&index)?;
    let mut storage = Storage::open(&db)?;
    let original = "orbital telescope spectroscopy";
    let retained = "coastal tidepool oystercatcher";
    let revised = "botanical mycology chanterelle";
    let like = |id: &str, text: &str| Like {
        tweet_id: id.into(),
        full_text: Some(text.into()),
        expanded_url: None,
    };
    storage.store_likes(&[like("mutable", original), like("retained", retained)])?;

    let rebuild = |storage: &Storage, dimension| -> anyhow::Result<()> {
        xf::generate_embeddings_with_config(
            storage,
            &xf::EmbeddingConfig {
                show_progress: false,
                model: Some("hash".into()),
                dimensions: Some(dimension),
                ..xf::EmbeddingConfig::default()
            },
        )?;
        xf::generate_embeddings_with_config(
            storage,
            &xf::EmbeddingConfig {
                show_progress: false,
                dimensions: Some(dimension),
                two_tier: true,
                fast_model: Some("hash".into()),
                quality_model: Some("hash".into()),
                ..xf::EmbeddingConfig::default()
            },
        )?;
        for slot in ["default", "fast", "quality"] {
            xf::vector::write_vector_index_named(
                &index,
                storage,
                xf::vector::vector_index_filename(slot)?,
                Some(slot),
            )?;
        }
        storage.set_primary_embedding_model_id("default")?;
        Ok(())
    };
    rebuild(&storage, 128)?;

    let archive_command = || {
        let mut command = Command::new(assert_cmd::cargo::cargo_bin!("xf"));
        command
            .arg("--db")
            .arg(&db)
            .arg("--index")
            .arg(&index)
            .env("XDG_CONFIG_HOME", dir.path())
            .env("XF_DAEMON", "false")
            .env("XF_MODEL", "hash")
            .env("XF_TWO_TIER_FAST_MODEL", "hash")
            .env("XF_TWO_TIER_QUALITY_MODEL", "hash")
            .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "10000")
            .env("XF_RERANKER", "hash-reranker")
            .env_remove("XF_RERANK")
            .env_remove("XF_DIMS");
        command
    };
    let (_service, address) =
        start(archive_command().args(["serve", "--port", "0", "--workers", "2"]))?;
    let modes = [
        ("mode=semantic", vec!["--mode", "semantic"]),
        ("mode=hybrid", vec!["--mode", "hybrid"]),
        (
            "mode=semantic&rerank=true",
            vec!["--mode", "semantic", "--rerank"],
        ),
        (
            "mode=hybrid&rerank=true",
            vec!["--mode", "hybrid", "--rerank"],
        ),
        ("fast_only=true", vec!["--fast-only"]),
        ("quality_only=true", vec!["--quality-only"]),
        ("mode=two-tier", vec!["--mode", "two-tier"]),
    ];
    let search = |query: &str, mode: &str, limit| {
        get(
            &address,
            &format!(
                "/v1/search?q={}&types=like&{mode}&limit={limit}&fields=id,text",
                query.replace(' ', "+")
            ),
            "test-archive",
        )
    };

    // Alternating queries must produce their own embeddings on every HTTP
    // worker, even when all three slots share one model configuration. Local
    // reranking must also score the current query after reusing model weights.
    for (mode, _) in &modes {
        for (id, text) in [("mutable", original), ("retained", retained)] {
            assert_eq!(
                search(text, mode, 1)?,
                (200, serde_json::json!([{"id": id, "text": text}])),
                "{mode}: {text}"
            );
        }
    }

    // Leave all mmap files in place while the transaction removes the edited
    // record's vectors. Reusable resources must select the new generation.
    let files: Vec<_> = ["default", "fast", "quality"]
        .into_iter()
        .map(|slot| -> anyhow::Result<_> {
            let filename = xf::vector::vector_index_filename(slot)?;
            Ok((slot, filename, std::fs::read(index.join(filename))?))
        })
        .collect::<anyhow::Result<_>>()?;
    storage.store_likes(&[like("mutable", revised)])?;
    for (slot, filename, bytes) in &files {
        assert_eq!(std::fs::read(index.join(filename))?, *bytes);
        assert_eq!(storage.embedding_count_for_model(slot)?, 1);
        assert!(
            xf::vector::VectorIndex::load_current_named(&index, &storage, filename, slot)?.is_none()
        );
    }
    for (mode, _) in &modes {
        let (status, rows) = search(original, mode, 20)?;
        assert_eq!(status, 200, "{mode}: {rows}");
        assert!(
            rows.as_array().unwrap().iter().all(|row| row["id"] != "mutable"),
            "{mode} reused a vector for the previous body: {rows}"
        );
    }
    let (status, rows) = search(revised, "mode=hybrid", 20)?;
    assert_eq!(status, 200, "{rows}");
    assert!(rows.as_array().unwrap().iter().any(|row| {
        row["id"] == "mutable" && row["text"] == revised
    }));

    // Rebuild at a different width while keeping the same HTTP process alive.
    // Metadata must select a new query configuration, while source hydration
    // and every tier read the freshly published vector generations.
    rebuild(&storage, 256)?;
    for (mode, cli_flags) in &modes {
        for (id, text) in [("retained", retained), ("mutable", revised)] {
            let (status, rows) = search(text, mode, 1)?;
            assert_eq!(status, 200, "{mode}: {rows}");
            assert_eq!(rows, serde_json::json!([{"id": id, "text": text}]));
            let expected = archive_command()
                .args(["search", text, "--types", "like", "--limit", "1"])
                .args(cli_flags)
                .args(["--fields", "id,text", "--format", "json"])
                .output()?;
            anyhow::ensure!(
                expected.status.success(),
                "{}",
                String::from_utf8_lossy(&expected.stderr)
            );
            assert_eq!(rows, serde_json::from_slice::<Value>(&expected.stdout)?);
        }
    }
    Ok(())
}
