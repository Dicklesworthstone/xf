//! Compare authenticated HTTP searches with the ordinary CLI against a changing archive.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::Duration;
use serde_json::Value;
use xf::{Like, Storage};

struct Service(Child);
impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn get(address: &str, path: &str, token: &str) -> anyhow::Result<(u16, Value)> {
    let mut stream = TcpStream::connect(address)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    write!(stream, "GET {path} HTTP/1.0\r\nHost: {address}\r\nAuthorization: Bearer {token}\r\n\r\n")?;
    let mut response = String::new();
    stream.read_to_string(&mut response)?;
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    let status = head.split_whitespace().nth(1).unwrap().parse()?;
    Ok((status, serde_json::from_str(body)?))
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
    let mut service = Service(archive_command().args(["serve", "--port", "0"])
        .env("XF_SERVE_TOKEN", "test-archive").stderr(Stdio::piped()).spawn()?);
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
    let path = "/v1/search?q=meeting+notes&types=like&mode=lexical";
    assert_eq!(get(&address, path, "incorrect")?.0, 401);
    assert_eq!(get(&address, "/v1/search?q=x&db=other", "test-archive")?.0, 400);
    assert_eq!(get(&address, path, "test-archive")?, (200, serde_json::json!([])));
    storage.store_likes(&[Like { tweet_id: "42".into(),
        full_text: Some("meeting notes".into()), expanded_url: None }])?;
    let (status, rows) = get(&address, path, "test-archive")?;
    assert_eq!(status, 200);
    assert_eq!(rows[0]["id"], "42");
    let expected = archive_command().args(["search", "meeting notes", "--types", "like",
        "--mode", "lexical", "--format", "json"]).output()?;
    anyhow::ensure!(expected.status.success(), "{}", String::from_utf8_lossy(&expected.stderr));
    assert_eq!(rows, serde_json::from_slice::<Value>(&expected.stdout)?);
    Ok(())
}
