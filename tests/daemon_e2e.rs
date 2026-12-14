//! E2E lifecycle tests for the daemon.
//!
//! These tests spawn real daemon processes and verify:
//! - Startup and health check
//! - Graceful shutdown
//! - Socket permissions
//! - PID file handling
//! - Signal handling (SIGINT, SIGTERM)
//! - Idle timeout shutdown
//! - Protocol version handling (bd-1nya)
//! - Error responses (bd-1nya)
//! - Client auto-spawn and retry logic (bd-2zll)
//! - Config file and environment variable handling (bd-35ft)
//! - LRU eviction and memory pressure (bd-3k2x)
//! - Daemon reranker error handling (bd-2cnh)
//! - MRL dimension truncation via daemon (bd-ou8b)
//!
//! # Test Infrastructure
//!
//! The `DaemonProcess` struct provides reusable test infrastructure for spawning
//! real daemon processes in isolated temporary directories.
//!
//! # Running Tests
//!
//! Each test daemon has its own socket and PID file in a temporary directory.
//!
//! ```bash
//! # Run all daemon E2E tests (serially)
//! cargo test --test daemon_e2e -- --test-threads=1
//!
//! # Run a specific test with logging
//! RUST_LOG=debug cargo test --test daemon_e2e test_daemon_start_and_health_check -- --nocapture
//! ```

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use serial_test::serial;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::time::sleep;
use xf::daemon::{
    ClientConfig, DaemonClient, Envelope, PROTOCOL_VERSION, Request, Response, error_codes,
};

// =============================================================================
// Test Infrastructure
// =============================================================================

/// Test daemon process wrapper with automatic cleanup.
///
/// Spawns a real `xf daemon` process and provides utilities for
/// interacting with it during tests. Automatically cleans up on drop.
struct DaemonProcess {
    /// The spawned child process.
    child: Child,
    /// Path to the daemon's Unix socket.
    socket_path: PathBuf,
    /// Path to the daemon's PID file.
    pid_path: PathBuf,
    /// Temporary directory holding test files (cleaned up on drop).
    _temp_dir: TempDir,
}

impl DaemonProcess {
    /// Spawn a daemon with default configuration.
    ///
    /// Creates unique socket and PID paths in a temporary directory.
    async fn spawn() -> anyhow::Result<Self> {
        Self::spawn_default().await
    }

    /// Spawn a daemon with custom idle timeout.
    ///
    /// # Arguments
    /// * `idle_timeout_secs` - Idle timeout in seconds (0 = no timeout)
    async fn spawn_with_timeout(idle_timeout_secs: u64) -> anyhow::Result<Self> {
        let temp_dir = TempDir::new()?;
        let socket_path = temp_dir.path().join("daemon.sock");

        let pid_path = xf::daemon::DaemonConfig::pid_path_for_socket(&socket_path);

        let xf_binary = find_xf_binary()?;

        tracing::info!(
            binary = %xf_binary.display(),
            socket = %socket_path.display(),
            pid = %pid_path.display(),
            idle_timeout_secs,
            "spawning test daemon"
        );

        let mut cmd = Command::new(&xf_binary);
        cmd.arg("daemon")
            .arg("start")
            .arg("--foreground")
            .arg("--socket")
            .arg(&socket_path)
            .arg("--idle-timeout")
            .arg(idle_timeout_secs.to_string())
            .env("XF_DAEMON_SOCK", &socket_path)
            .env("RUST_LOG", "xf=debug")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let child = cmd.spawn()?;
        let child_pid = child.id();

        tracing::info!(
            pid = child_pid,
            "daemon process spawned, waiting for socket"
        );

        // Wait for socket to appear
        wait_for_socket(&socket_path, Duration::from_secs(10)).await?;

        tracing::info!(
            socket = %socket_path.display(),
            "daemon socket ready"
        );

        Ok(Self {
            child,
            socket_path,
            pid_path,
            _temp_dir: temp_dir,
        })
    }

    /// Spawn a daemon with a specific max-models limit.
    ///
    /// # Arguments
    /// * `max_models` - Maximum number of models to keep loaded
    async fn spawn_with_max_models(max_models: usize) -> anyhow::Result<Self> {
        let temp_dir = TempDir::new()?;
        let socket_path = temp_dir.path().join("daemon.sock");

        let pid_path = xf::daemon::DaemonConfig::pid_path_for_socket(&socket_path);

        let xf_binary = find_xf_binary()?;

        tracing::info!(
            binary = %xf_binary.display(),
            socket = %socket_path.display(),
            max_models,
            "spawning test daemon with max_models limit"
        );

        let mut cmd = Command::new(&xf_binary);
        cmd.arg("daemon")
            .arg("start")
            .arg("--foreground")
            .arg("--socket")
            .arg(&socket_path)
            .arg("--max-models")
            .arg(max_models.to_string())
            .env("XF_DAEMON_SOCK", &socket_path)
            .env("RUST_LOG", "xf=debug")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let child = cmd.spawn()?;
        let child_pid = child.id();

        tracing::info!(
            pid = child_pid,
            "daemon process spawned, waiting for socket"
        );

        wait_for_socket(&socket_path, Duration::from_secs(10)).await?;

        tracing::info!(socket = %socket_path.display(), "daemon socket ready");

        Ok(Self {
            child,
            socket_path,
            pid_path,
            _temp_dir: temp_dir,
        })
    }

    /// Spawn a daemon with default configuration (5 minute idle timeout).
    async fn spawn_default() -> anyhow::Result<Self> {
        Self::spawn_in(TempDir::new()?).await
    }

    async fn spawn_in(temp_dir: TempDir) -> anyhow::Result<Self> {
        let socket_path = temp_dir.path().join("daemon.sock");

        let pid_path = xf::daemon::DaemonConfig::pid_path_for_socket(&socket_path);

        let xf_binary = find_xf_binary()?;

        tracing::info!(
            binary = %xf_binary.display(),
            socket = %socket_path.display(),
            pid = %pid_path.display(),
            "spawning test daemon"
        );

        let mut cmd = Command::new(&xf_binary);
        cmd.arg("daemon")
            .arg("start")
            .arg("--foreground")
            .arg("--socket")
            .arg(&socket_path)
            .env("XF_DAEMON_SOCK", &socket_path)
            .env("RUST_LOG", "xf=debug")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let child = cmd.spawn()?;
        let child_pid = child.id();

        tracing::info!(
            pid = child_pid,
            "daemon process spawned, waiting for socket"
        );

        // Wait for socket to appear
        wait_for_socket(&socket_path, Duration::from_secs(10)).await?;

        tracing::info!(
            socket = %socket_path.display(),
            "daemon socket ready"
        );

        Ok(Self {
            child,
            socket_path,
            pid_path,
            _temp_dir: temp_dir,
        })
    }

    /// Gracefully stop the daemon by sending SIGINT.
    ///
    /// Note: The daemon only handles SIGINT for graceful shutdown, not SIGTERM.
    #[cfg(unix)]
    async fn stop(&mut self) -> anyhow::Result<()> {
        use nix::sys::signal::{Signal, kill};
        use nix::unistd::Pid;

        tracing::info!(pid = self.child.id(), "stopping daemon");

        // Graceful shutdown via SIGINT (daemon handles ctrl_c)
        #[allow(clippy::cast_possible_wrap)]
        let pid_i32 = self.child.id() as i32;
        let _ = kill(Pid::from_raw(pid_i32), Signal::SIGINT);

        // Wait for process to exit with timeout
        let start = std::time::Instant::now();
        let timeout_duration = Duration::from_secs(5);

        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => {
                    tracing::info!(?status, "daemon stopped");
                    return Ok(());
                }
                Ok(None) => {
                    if start.elapsed() > timeout_duration {
                        tracing::warn!("daemon didn't stop gracefully, killing");
                        let _ = self.child.kill();
                        let _ = self.child.wait();
                        anyhow::bail!("daemon didn't stop within timeout");
                    }
                    sleep(Duration::from_millis(50)).await;
                }
                Err(e) => {
                    tracing::warn!(error = %e, "error waiting for daemon");
                    return Err(e.into());
                }
            }
        }
    }

    #[cfg(not(unix))]
    async fn stop(&mut self) -> anyhow::Result<()> {
        let _ = self.child.kill();
        let _ = self.child.wait();
        Ok(())
    }

    /// Check if the daemon process is still running.
    fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Get the process ID of the daemon.
    fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Wait for the daemon to exit with timeout.
    async fn wait_with_timeout(
        &mut self,
        timeout_duration: Duration,
    ) -> anyhow::Result<std::process::ExitStatus> {
        let start = std::time::Instant::now();

        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => return Ok(status),
                Ok(None) => {
                    if start.elapsed() > timeout_duration {
                        anyhow::bail!("daemon didn't exit within timeout");
                    }
                    sleep(Duration::from_millis(50)).await;
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
}

impl Drop for DaemonProcess {
    fn drop(&mut self) {
        // Best-effort cleanup: try to kill the process if still running
        if self.is_running() {
            tracing::warn!(
                pid = self.child.id(),
                "daemon still running in drop, killing"
            );
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Wait for a socket file to appear with timeout.
async fn wait_for_socket(path: &std::path::Path, timeout_duration: Duration) -> anyhow::Result<()> {
    let start = std::time::Instant::now();

    while start.elapsed() < timeout_duration {
        if path.exists() {
            return Ok(());
        }
        sleep(Duration::from_millis(50)).await;
    }

    anyhow::bail!(
        "socket {} did not appear within {:?}",
        path.display(),
        timeout_duration
    )
}

/// Find the xf binary, checking both debug and release builds.
fn find_xf_binary() -> anyhow::Result<PathBuf> {
    let target_dir =
        std::env::var("CARGO_TARGET_DIR").map_or_else(|_| PathBuf::from("target"), PathBuf::from);

    // Prefer release build if it exists
    let release_path = target_dir.join("release/xf");
    let debug_path = target_dir.join("debug/xf");

    if release_path.exists() {
        return Ok(release_path);
    }

    if debug_path.exists() {
        return Ok(debug_path);
    }

    // Try PATH as fallback
    if let Ok(path) = which::which("xf") {
        return Ok(path);
    }

    anyhow::bail!(
        "xf binary not found. Run `cargo build` or `cargo build --release` first.\n\
         Searched: {}, {}, PATH",
        release_path.display(),
        debug_path.display()
    )
}

// =============================================================================
// Lifecycle Tests
// =============================================================================

#[cfg(unix)]
mod search_inference {
    use super::*;
    use anyhow::Context as _;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;
    use std::thread::{self, JoinHandle};
    use std::time::Instant;
    use xf::storage::Storage;

    fn fixture(slot: &str, model: &str, dimension: usize) -> anyhow::Result<TempDir> {
        let dir = TempDir::new()?;
        let mut storage = Storage::open(dir.path().join("archive.db"))?;
        storage.store_likes(&[xf::model::Like {
            tweet_id: "42".into(),
            full_text: Some("archive needle".into()),
            expanded_url: None,
        }])?;
        let mut embedding = vec![0.0; dimension];
        embedding[0] = 1.0;
        storage.store_embedding_with_model("42", "like", &embedding, None, slot)?;
        storage.set_embedding_model(slot, model)?;
        storage.set_meta(
            &format!("embedding_pipeline.{slot}"),
            xf::storage::EMBEDDING_PIPELINE_REVISION,
        )?;
        storage.set_primary_embedding_model_id(slot)?;
        Ok(dir)
    }

    fn archive_command(dir: &TempDir) -> Command {
        let mut cmd = Command::new(assert_cmd::cargo::cargo_bin!("xf"));
        cmd.current_dir(dir.path())
            .env("XF_DAEMON_SOCK", dir.path().join("daemon.sock"))
            .env("XDG_CONFIG_HOME", dir.path().join("config"))
            .env("HF_HOME", dir.path().join("empty-model-cache"))
            .env("FASTEMBED_CACHE_DIR", dir.path().join("empty-model-cache"))
            .env("XF_DAEMON", "true")
            .env("XF_RERANKER", "none")
            .env_remove("XF_RERANK")
            .env_remove("XF_MODEL")
            .env_remove("XF_DIMS")
            .env_remove("XF_TWO_TIER_FAST_MODEL")
            .env_remove("XF_TWO_TIER_QUALITY_MODEL")
            .env_remove("XF_TWO_TIER_BLEND")
            .arg("--db")
            .arg(dir.path().join("archive.db"))
            .arg("--index")
            .arg(dir.path().join("index"));
        cmd
    }

    fn command(dir: &TempDir) -> Command {
        let mut cmd = archive_command(dir);
        cmd.args(["search", "needle", "--format", "json"]);
        cmd
    }

    /// Exercise the real framed protocol without requiring downloaded ML weights.
    fn respond_once(
        dir: &TempDir,
        response: Response,
    ) -> anyhow::Result<JoinHandle<anyhow::Result<Request>>> {
        respond_once_with(dir, move |_| Ok(Some(response)))
    }

    fn respond_once_with(
        dir: &TempDir,
        respond: impl FnOnce(&Request) -> anyhow::Result<Option<Response>> + Send + 'static,
    ) -> anyhow::Result<JoinHandle<anyhow::Result<Request>>> {
        let listener = UnixListener::bind(dir.path().join("daemon.sock"))?;
        listener.set_nonblocking(true)?;
        Ok(thread::spawn(move || {
            let start = Instant::now();
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        anyhow::ensure!(
                            start.elapsed() < Duration::from_secs(10),
                            "No daemon request received"
                        );
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(err) => return Err(err.into()),
                }
            };
            stream.set_read_timeout(Some(Duration::from_secs(2)))?;
            stream.set_write_timeout(Some(Duration::from_secs(2)))?;
            let mut length = [0; 4];
            stream.read_exact(&mut length)?;
            let length = usize::try_from(u32::from_be_bytes(length))?;
            anyhow::ensure!(length < 1024 * 1024, "Oversized test request");
            let mut bytes = vec![0; length];
            stream.read_exact(&mut bytes)?;
            let envelope: Envelope = rmp_serde::from_slice(&bytes)?;
            let request = envelope.to_request()?;
            if let Some(response) = respond(&request)? {
                let reply = rmp_serde::to_vec(&Envelope::from_response(envelope.id, &response)?)?;
                stream.write_all(&u32::try_from(reply.len())?.to_be_bytes())?;
                stream.write_all(&reply)?;
            }
            Ok(request)
        }))
    }

    fn two_tier_fixture() -> anyhow::Result<TempDir> {
        use xf::embedder::Embedder as _;

        let dir = TempDir::new()?;
        let mut storage = Storage::open(dir.path().join("archive.db"))?;
        storage.store_likes(&[
            xf::model::Like {
                tweet_id: "42".into(),
                full_text: Some("first archived document".into()),
                expanded_url: None,
            },
            xf::model::Like {
                tweet_id: "43".into(),
                full_text: Some("second archived document".into()),
                expanded_url: None,
            },
        ])?;
        // No lexical matches: the final order reveals which semantic tier won.
        let fast = xf::hash_embedder::HashEmbedder::default().embed("needle")?;
        let opposite: Vec<_> = fast.iter().map(|value| -*value).collect();
        for (id, fast, quality_axis) in [("42", fast, 0), ("43", opposite, 1)] {
            let mut quality = vec![0.0; 768];
            quality[quality_axis] = 1.0;
            storage.store_embedding_with_model(id, "like", &fast, None, "fast")?;
            storage.store_embedding_with_model(id, "like", &quality, None, "quality")?;
        }
        storage.set_embedding_model("fast", "hash")?;
        storage.set_embedding_model("quality", "embeddinggemma-300m")?;
        storage.set_primary_embedding_model_id("fast")?;
        Ok(dir)
    }

    fn quality_response() -> Response {
        let mut vector = vec![0.0; 768];
        vector[1] = 1.0;
        Response::Embeddings {
            vectors: vec![vector],
        }
    }

    fn result_ids(output: &std::process::Output) -> anyhow::Result<Vec<String>> {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(
            serde_json::from_slice::<Vec<xf::SearchResult>>(&output.stdout)?
                .into_iter()
                .map(|result| result.id)
                .collect(),
        )
    }

    #[test]
    fn daemon_query_inputs_preserve_retrieval_roles_for_every_search_tier() -> anyhow::Result<()> {
        for (model, dimension, expected) in [
            ("multilingual-e5-small", 384, "query: needle"),
            ("nomic-embed-text-v1.5", 768, "search_query: needle"),
            ("all-MiniLM-L6-v2", 384, "needle"),
        ] {
            for (slot, flags) in [
                ("default", vec!["--mode", "semantic"]),
                ("fast", vec!["--fast-only"]),
                ("quality", vec!["--quality-only"]),
            ] {
                let dir = fixture(slot, model, dimension)?;
                let mut vector = vec![0.0; dimension];
                vector[0] = 1.0;
                let stub = respond_once(
                    &dir,
                    Response::Embeddings {
                        vectors: vec![vector],
                    },
                )?;
                let output = command(&dir).args(flags).output()?;
                assert_eq!(result_ids(&output)?, ["42"]);
                assert!(matches!(
                    stub.join().expect("daemon stub panicked")?,
                    Request::Embed { texts, model: requested, dims: Some(dims) }
                        if requested == model && dims == dimension && texts == [expected]
                ));
            }
        }
        Ok(())
    }

    #[test]
    fn legacy_retrieval_indexes_require_reindexing_before_inference() -> anyhow::Result<()> {
        for (model, dimension) in [
            ("multilingual-e5-small", 384),
            ("nomic-embed-text-v1.5", 768),
            ("static-retrieval-mrl-en-v1", 1024),
        ] {
            for (slot, flags) in [
                ("default", vec!["--mode", "semantic"]),
                ("fast", vec!["--fast-only"]),
                ("quality", vec!["--quality-only"]),
            ] {
                let dir = fixture(slot, model, dimension)?;
                let storage = Storage::open(dir.path().join("archive.db"))?;
                storage.set_meta(&format!("embedding_pipeline.{slot}"), "legacy")?;
                drop(storage);

                let output = command(&dir)
                    .env("XF_DAEMON", "false")
                    .args(flags)
                    .output()?;
                assert!(!output.status.success(), "Legacy {slot} index was accepted");
                let error = String::from_utf8_lossy(&output.stderr);
                assert!(error.contains("xf index"), "{error}");
                assert!(error.contains(model), "{error}");
                assert!(error.contains(slot), "{error}");
            }
        }
        Ok(())
    }

    #[test]
    fn missing_fast_model_requires_the_installed_quality_tier_even_at_zero_budget()
    -> anyhow::Result<()> {
        use xf::embedder::Embedder as _;

        let dir = two_tier_fixture()?;
        let storage = Storage::open(dir.path().join("archive.db"))?;
        storage.set_embedding_model("fast", "all-MiniLM-L6-v2")?;
        let query = xf::hash_embedder::HashEmbedder::new(768).embed("needle")?;
        let opposite: Vec<_> = query.iter().map(|value| -*value).collect();
        storage.store_embedding_with_model("42", "like", &opposite, None, "quality")?;
        storage.store_embedding_with_model("43", "like", &query, None, "quality")?;
        storage.set_embedding_model("quality", "hash")?;
        drop(storage);
        let output = command(&dir)
            .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "0")
            .args(["--no-daemon", "--mode", "two-tier", "--limit", "1"])
            .output()?;
        assert_eq!(result_ids(&output)?, ["43"]);

        let fast_only = command(&dir)
            .args(["--no-daemon", "--fast-only"])
            .output()?;
        assert!(!fast_only.status.success());
        assert!(String::from_utf8_lossy(&fast_only.stderr).contains("all-MiniLM-L6-v2"));
        let mismatch = command(&dir)
            .env("XF_TWO_TIER_FAST_MODEL", "hash")
            .args(["--no-daemon", "--mode", "two-tier"])
            .output()?;
        assert!(!mismatch.status.success());
        assert!(String::from_utf8_lossy(&mismatch.stderr).contains("differs from the fast index"));
        Ok(())
    }

    #[test]
    fn two_tier_deadline_returns_fast_results_before_quality_responds() -> anyhow::Result<()> {
        let dir = two_tier_fixture()?;
        let (release, wait) = std::sync::mpsc::channel();
        let stub = respond_once_with(&dir, move |request| {
            assert!(matches!(
                request,
                Request::Embed { model, dims: Some(768), .. } if model == "embeddinggemma-300m"
            ));
            // A response is deliberately withheld until after the CLI returns.
            // The safety timeout makes an implementation regression fail rather
            // than leaving a hung server thread behind.
            wait.recv_timeout(Duration::from_secs(5))?;
            Ok(None)
        })?;
        let start = Instant::now();
        let output = command(&dir)
            .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "500")
            .args(["--mode", "two-tier"])
            .output()?;
        let elapsed = start.elapsed();
        let _ = release.send(());
        let _ = stub.join().expect("daemon stub panicked")?;
        assert_eq!(result_ids(&output)?, ["42", "43"]);
        assert!(
            elapsed < Duration::from_secs(3),
            "The optional quality deadline took {elapsed:?}"
        );
        Ok(())
    }

    #[test]
    fn federated_timeout_keeps_one_quality_worker_and_waits_for_required_results()
    -> anyhow::Result<()> {
        use std::io::{BufRead, BufReader};
        use std::sync::mpsc;

        let sources = [two_tier_fixture()?, two_tier_fixture()?, TempDir::new()?];
        // Only the third archive contains this document, and it has no fast vectors.
        let mut required = Storage::open(sources[2].path().join("archive.db"))?;
        required.store_likes(&[xf::model::Like {
            tweet_id: "99".into(),
            full_text: Some("required archive document".into()),
            expanded_url: None,
        }])?;
        let mut vector = vec![0.0; 768];
        vector[1] = 1.0;
        required.store_embedding_with_model("99", "like", &vector, None, "quality")?;
        required.set_embedding_model("quality", "embeddinggemma-300m")?;
        required.set_primary_embedding_model_id("quality")?;
        drop(required);

        let (release, wait) = mpsc::channel();
        let stub = respond_once_with(&sources[0], move |request| {
            assert!(matches!(
                request, Request::Embed { model, .. } if model == "embeddinggemma-300m"
            ));
            wait.recv_timeout(Duration::from_secs(10))?;
            Ok(Some(quality_response()))
        })?;
        let mut command = archive_command(&sources[0]);
        command
            .env("RUST_LOG", "xf=debug")
            .env("XF_DAEMON_SOCKET", sources[0].path().join("daemon.sock"))
            .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "100")
            .args(["search-all", "needle", "--mode", "two-tier", "--format", "json"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for dir in &sources {
            command
                .arg("--source")
                .arg(dir.path().join("archive.db"))
                .arg(dir.path().join("index"));
        }
        let mut child = command.spawn()?;
        let stderr = child.stderr.take().context("Missing CLI stderr")?;
        // Synchronize on the required call actually waiting, independent of
        // how long indexing or child startup takes on a busy test machine.
        let reader = thread::spawn(move || -> std::io::Result<String> {
            let mut diagnostics = String::new();
            for line in BufReader::new(stderr).lines() {
                let line = line?;
                if line.contains("Waiting for earlier quality refinement before required inference") {
                    let _ = release.send(());
                }
                diagnostics.push_str(&line);
                diagnostics.push('\n');
            }
            Ok(diagnostics)
        });
        let output = child.wait_with_output()?;
        let diagnostics = reader.join().expect("stderr reader panicked")?;
        stub.join().expect("daemon stub panicked")?;
        anyhow::ensure!(output.status.success(), "{diagnostics}");
        assert!(
            diagnostics.contains("Previous archive is still refining"),
            "{diagnostics}"
        );

        let rows: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout)?;
        let expected: [&[&str]; 3] = [&["42", "43"], &["42", "43"], &["99"]];
        for (source, expected) in sources.iter().zip(expected) {
            let path = source.path().join("archive.db").canonicalize()?;
            let ids: Vec<_> = rows
                .iter()
                .filter(|row| row["source"]["database"].as_str() == path.to_str())
                .map(|row| row["id"].as_str().unwrap())
                .collect();
            assert_eq!(ids, expected);
        }
        Ok(())
    }

    #[test]
    fn terminal_displays_fast_page_while_quality_response_is_withheld() -> anyhow::Result<()> {
        use nix::pty::{Winsize, openpty};
        use std::sync::mpsc::{self, RecvTimeoutError};

        struct SearchChild(Child);
        impl Drop for SearchChild {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }

        let dir = two_tier_fixture()?;
        let (release, wait) = mpsc::channel();
        let (requested, received) = mpsc::channel();
        let stub = respond_once_with(&dir, move |_| {
            requested.send(())?;
            wait.recv_timeout(Duration::from_secs(10))?;
            Ok(Some(quality_response()))
        })?;
        let terminal = openpty(
            Some(&Winsize {
                ws_row: 40,
                ws_col: 120,
                ws_xpixel: 0,
                ws_ypixel: 0,
            }),
            None,
        )?;
        let mut child = SearchChild(
            archive_command(&dir)
                .env("NO_COLOR", "1")
                .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "10000")
                .args(["search", "needle", "--mode", "two-tier", "--format", "text"])
                .stdin(Stdio::null())
                .stdout(Stdio::from(terminal.slave))
                .stderr(Stdio::piped())
                .spawn()?,
        );
        let (chunks, output) = mpsc::channel();
        let reader = thread::spawn(move || -> std::io::Result<()> {
            let mut master = std::fs::File::from(terminal.master);
            let mut bytes = [0; 4096];
            loop {
                match master.read(&mut bytes) {
                    Ok(0) => return Ok(()),
                    Ok(len) => {
                        if chunks.send(bytes[..len].to_vec()).is_err() {
                            return Ok(());
                        }
                    }
                    // Linux reports PTY closure as EIO rather than EOF.
                    Err(error) if error.raw_os_error() == Some(nix::errno::Errno::EIO as i32) => {
                        return Ok(());
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error),
                }
            }
        });

        let mut captured = String::new();
        let initial = (|| -> anyhow::Result<()> {
            received.recv_timeout(Duration::from_secs(3))?;
            let deadline = Instant::now() + Duration::from_secs(3);
            while !captured.contains("second archived document") {
                let chunk =
                    output.recv_timeout(deadline.saturating_duration_since(Instant::now()))?;
                captured.push_str(&String::from_utf8_lossy(&chunk));
            }
            anyhow::ensure!(
                captured.contains("Fast results"),
                "Missing initial phase: {captured}"
            );
            anyhow::ensure!(
                !captured.contains("Refined results"),
                "Quality published before its response"
            );
            anyhow::ensure!(
                child.0.try_wait()?.is_none(),
                "Search exited before quality was released"
            );
            let first = captured.find("first archived document").unwrap();
            let second = captured.find("second archived document").unwrap();
            anyhow::ensure!(first < second, "Initial page did not use the fast ranking");
            Ok(())
        })();
        // Release and reap the mock even when the initial-output assertion fails.
        let _ = release.send(());
        let response = stub.join().expect("daemon stub panicked");
        initial?;
        response?;

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match output.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(chunk) => captured.push_str(&String::from_utf8_lossy(&chunk)),
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {
                    anyhow::bail!("Search did not finish after quality was released: {captured}")
                }
            }
        }
        reader.join().expect("PTY reader panicked")?;
        let status = child.0.wait()?;
        let mut stderr = String::new();
        child.0.stderr.take().unwrap().read_to_string(&mut stderr)?;
        anyhow::ensure!(status.success(), "{stderr}");
        let refined = captured
            .split_once("Refined results")
            .context("Missing refined phase")?
            .1;
        let first = refined
            .find("first archived document")
            .context("Missing first document")?;
        let second = refined
            .find("second archived document")
            .context("Missing second document")?;
        assert!(
            second < first,
            "Quality did not change the terminal ranking: {refined}"
        );
        Ok(())
    }

    #[test]
    fn filtered_fast_hits_cannot_skip_the_only_matching_quality_result() -> anyhow::Result<()> {
        for (options, expected) in [
            (vec!["--since", "2025-01-01"], "reply"),
            (vec!["--replies-only"], "reply"),
        ] {
            let dir = two_tier_fixture()?;
            let mut storage = Storage::open(dir.path().join("archive.db"))?;
            storage.store_tweets(&[xf::model::Tweet {
                id: "reply".into(),
                referenced_tweets: Vec::new(),
                created_at: "2025-02-01T12:00:00Z".parse()?,
                full_text: "an archived response".into(),
                source: None,
                favorite_count: 0,
                retweet_count: 0,
                lang: None,
                in_reply_to_status_id: Some("parent".into()),
                in_reply_to_user_id: None,
                in_reply_to_screen_name: None,
                is_retweet: false,
                hashtags: vec![],
                user_mentions: vec![],
                urls: vec![],
                media: vec![],
            }])?;
            let mut vector = vec![0.0; 768];
            vector[1] = 1.0;
            storage.store_embedding_with_model("reply", "tweet", &vector, None, "quality")?;
            drop(storage);
            // Two fast likes cannot answer a date/reply filter. The quality
            // slot adds the only eligible reply.
            let stub = respond_once(&dir, quality_response())?;
            let output = command(&dir)
                .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "0")
                .args(["--mode", "two-tier"])
                .args(options)
                .output()?;
            let ids = result_ids(&output)?;
            assert_eq!(ids, [expected]);
            assert!(matches!(
                stub.join().expect("daemon stub panicked")?,
                Request::Embed {
                    dims: Some(768),
                    ..
                }
            ));
        }
        Ok(())
    }

    #[test]
    fn refined_pages_preserve_fractional_archive_timestamps() -> anyhow::Result<()> {
        use xf::embedder::Embedder as _;

        let dir = two_tier_fixture()?;
        let mut storage = Storage::open(dir.path().join("archive.db"))?;
        let mut messages = Vec::new();
        for (id, time, text) in [
            ("early", "2025-01-01T12:00:00.100Z", "common needle"),
            ("middle", "2025-01-01T12:00:00.200Z", "common"),
            (
                "late",
                "2025-01-01T12:00:00.750Z",
                "common and many other words about another topic",
            ),
        ] {
            messages.push(xf::model::DirectMessage {
                id: id.into(),
                conversation_id: "chat".into(),
                sender_id: "1".into(),
                recipient_id: "2".into(),
                text: text.into(),
                created_at: time.parse()?,
                urls: vec![],
                media_urls: vec![],
                media_paths: Default::default(),
            });
        }
        let conversations = [xf::model::DmConversation {
            conversation_id: "chat".into(),
            messages,
        }];
        storage.store_dm_conversations(&conversations)?;
        let fast = xf::hash_embedder::HashEmbedder::default().embed("needle")?;
        for id in ["early", "late"] {
            let mut quality = vec![0.0; 768];
            quality[usize::from(id == "early")] = 1.0;
            storage.store_embedding_with_model(id, "dm", &fast, None, "fast")?;
            storage.store_embedding_with_model(id, "dm", &quality, None, "quality")?;
        }
        let index = xf::SearchEngine::open(dir.path().join("index"))?;
        let mut writer = index.writer(50_000_000)?;
        index.index_likes(&mut writer, &storage.get_all_likes(None)?)?;
        index.index_dms(&mut writer, &conversations)?;
        index.commit_for_storage(&mut writer, &storage)?;
        drop(writer);
        drop(storage);
        // The lexical hit scores first. The later DM is a vector-only hit.
        for (args, expected) in [
            (vec!["--since", "2025-01-01T12:00:00.500Z"], "late"),
            (vec!["--until", "2025-01-01T12:00:00.500Z"], "early"),
            (vec!["--sort", "date-desc", "--limit", "1"], "late"),
            (vec!["--sort", "date-desc", "--offset", "1"], "early"),
            (vec!["--sort", "engagement", "--limit", "1"], "late"),
        ] {
            let socket = TempDir::new()?;
            let stub = respond_once(&socket, quality_response())?;
            let output = command(&dir)
                .env("XF_DAEMON_SOCK", socket.path().join("daemon.sock"))
                .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "5000")
                .args(["--mode", "two-tier", "--types", "dm"])
                .args(args)
                .output()?;
            let _ = stub.join().expect("daemon stub panicked")?;
            assert_eq!(result_ids(&output)?, [expected]);
        }
        // All three records match "common". A one-row date page must look
        // past two higher lexical scores in the same indexed second.
        for mode in ["lexical", "semantic", "hybrid"] {
            for args in [
                vec!["--sort", "date-desc", "--limit", "1"],
                vec!["--since", "2025-01-01T12:00:00.500Z"],
            ] {
                let output = archive_command(&dir)
                    .args([
                        "search",
                        "common",
                        "--format",
                        "json",
                        "--mode",
                        mode,
                        "--types",
                        "dm",
                        "--no-daemon",
                    ])
                    .args(args)
                    .output()?;
                assert_eq!(result_ids(&output)?, ["late"], "{mode}");
            }
        }
        Ok(())
    }

    #[test]
    fn lexical_matches_can_fill_the_fast_fallback_page() -> anyhow::Result<()> {
        let dir = two_tier_fixture()?;
        let mut storage = Storage::open(dir.path().join("archive.db"))?;
        storage.store_likes(&[xf::model::Like {
            tweet_id: "extra".into(),
            full_text: Some("needle".into()),
            expanded_url: None,
        }])?;
        drop(storage);
        // The two fast likes and a lexical-only match fill a three-row union.
        // Quality has no local backend and must be skipped at zero budget.
        let output = command(&dir)
            .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "0")
            .args(["--mode", "two-tier", "--offset", "2"])
            .output()?;
        assert_eq!(result_ids(&output)?.len(), 1);
        Ok(())
    }

    #[test]
    fn zero_quality_deadline_skips_optional_inference() -> anyhow::Result<()> {
        let dir = two_tier_fixture()?;
        let listener = UnixListener::bind(dir.path().join("daemon.sock"))?;
        listener.set_nonblocking(true)?;
        for (offset, expected) in [("0", vec!["42", "43"]), ("2", vec![])] {
            let output = command(&dir)
                .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "0")
                .args(["--mode", "two-tier", "--offset", offset])
                .output()?;
            assert_eq!(result_ids(&output)?, expected);
        }
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock,
            "A zero budget must not start quality inference"
        );
        Ok(())
    }

    #[test]
    fn zero_result_limit_skips_quality_inference() -> anyhow::Result<()> {
        let dir = two_tier_fixture()?;
        let listener = UnixListener::bind(dir.path().join("daemon.sock"))?;
        listener.set_nonblocking(true)?;
        let output = command(&dir)
            .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "5000")
            .args(["--mode", "two-tier", "--limit", "0"])
            .output()?;
        assert!(result_ids(&output)?.is_empty());
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        Ok(())
    }

    #[test]
    fn completed_quality_refinement_changes_the_ranking() -> anyhow::Result<()> {
        let dir = two_tier_fixture()?;
        let stub = respond_once(&dir, quality_response())?;
        let output = command(&dir)
            .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "5000")
            .args(["--mode", "two-tier"])
            .output()?;
        let _ = stub.join().expect("daemon stub panicked")?;
        assert_eq!(result_ids(&output)?, ["43", "42"]);
        Ok(())
    }

    #[test]
    fn quality_only_requires_quality_even_with_a_zero_optional_budget() -> anyhow::Result<()> {
        for available in [true, false] {
            let dir = two_tier_fixture()?;
            let response = if available {
                quality_response()
            } else {
                Response::Error {
                    code: 500,
                    message: "quality unavailable".into(),
                }
            };
            let stub = respond_once(&dir, response)?;
            let output = command(&dir)
                .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "0")
                .arg("--quality-only")
                .output()?;
            assert!(matches!(
                stub.join().expect("daemon stub panicked")?,
                Request::Embed {
                    dims: Some(768),
                    ..
                }
            ));
            if available {
                assert_eq!(result_ids(&output)?, ["43", "42"]);
            } else {
                assert!(
                    !output.status.success(),
                    "Quality-only must not return the available fast tier"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn refinement_rechecks_both_embedding_generations() -> anyhow::Result<()> {
        for changed_slot in ["fast", "quality"] {
            let dir = two_tier_fixture()?;
            let db_path = dir.path().join("archive.db");
            let stub = respond_once_with(&dir, move |_| {
                // Changing the metadata publishes a new generation while the
                // query is in flight, even though vector dimensions stay equal.
                Storage::open(&db_path)?.set_embedding_model(changed_slot, "hash-fnv1a-384")?;
                Ok(Some(quality_response()))
            })?;
            let output = command(&dir)
                .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "5000")
                .args(["--mode", "two-tier"])
                .output()?;
            let _ = stub.join().expect("daemon stub panicked")?;
            if changed_slot == "quality" {
                // Optional stale quality results are rejected; current fast
                // results remain usable.
                assert_eq!(result_ids(&output)?, ["42", "43"]);
            } else {
                assert!(
                    !output.status.success(),
                    "Changed fast vectors must not be published after refinement"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn daemon_search_does_not_load_the_local_query_model() -> anyhow::Result<()> {
        // The subprocess has an empty model cache. Only the daemon can
        // produce the requested model's query vector.
        let model = "embeddinggemma-300m";
        for (slot, flags) in [
            ("default", vec!["--mode", "semantic", "--daemon"]),
            ("default", vec!["--mode", "hybrid", "--daemon"]),
            ("quality", vec!["--quality-only", "--daemon"]),
            ("fast", vec!["--fast-only", "--daemon"]),
            ("default", vec!["--mode", "semantic"]),
        ] {
            let dir = fixture(slot, model, 768)?;
            let mut query_vector = vec![0.0; 768];
            query_vector[0] = 1.0;
            let stub = respond_once(
                &dir,
                Response::Embeddings {
                    vectors: vec![query_vector],
                },
            )?;
            let output = command(&dir).args(&flags).output()?;
            assert!(
                output.status.success(),
                "{flags:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let results: Vec<xf::SearchResult> = serde_json::from_slice(&output.stdout)?;
            assert_eq!(results.len(), 1, "{flags:?}");
            assert_eq!(results[0].id, "42", "{flags:?}");
            match stub.join().expect("daemon stub panicked")? {
                Request::Embed {
                    model: requested_model,
                    dims,
                    texts,
                } => {
                    assert_eq!(requested_model, model);
                    assert_eq!(dims, Some(768));
                    assert_eq!(texts, ["task: search result | query: needle"]);
                }
                other => panic!("expected query embedding, got {other:?}"),
            }
        }
        Ok(())
    }

    #[test]
    fn shell_queries_use_the_configured_daemon_and_preserve_lexical_fallback() -> anyhow::Result<()>
    {
        let model = "embeddinggemma-300m";
        for (setting, options, prefer_daemon) in [
            (true, None, true),
            (false, None, false),
            (false, Some("--daemon"), true),
            (true, Some("--no-daemon"), false),
        ] {
            let dir = fixture("default", model, 768)?;
            let stub = if prefer_daemon {
                Some(respond_once(&dir, quality_response())?)
            } else {
                None
            };
            let mut child = archive_command(&dir)
                .env("XF_DAEMON", setting.to_string())
                .args(["shell", "--no-history"])
                .args(options)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;
            let input = if prefer_daemon {
                ":mode semantic\nsearch vectoronlyquery\n:quit\n"
            } else {
                ":mode semantic\nsearch vectoronlyquery\n:mode hybrid\nsearch needle\n:quit\n"
            };
            child
                .stdin
                .take()
                .expect("piped stdin")
                .write_all(input.as_bytes())?;
            let output = child.wait_with_output()?;
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{stderr}");
            assert_eq!(
                stderr.contains("Semantic query embedding failed"),
                !prefer_daemon,
                "{stderr}"
            );
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(stdout.contains("archive needle"), "{stdout}");
            if let Some(stub) = stub {
                assert!(matches!(stub.join().expect("daemon stub panicked")?,
                    Request::Embed { model: requested, dims: Some(768), texts }
                    if requested == model && texts == ["task: search result | query: vectoronlyquery"]
                ));
            }
        }
        Ok(())
    }

    #[test]
    fn shell_required_daemon_reports_failed_inference_even_with_lexical_hits() -> anyhow::Result<()> {
        let dir = fixture("default", "hash", 384)?;
        let stub = respond_once(&dir, Response::Error {
            code: 500, message: "test inference unavailable".into(),
        })?;
        let mut child = archive_command(&dir)
            .env("XF_DAEMON", "false")
            .args(["shell", "--daemon", "--no-history"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        child.stdin.take().expect("piped stdin").write_all(b":mode hybrid\nsearch needle\n:quit\n")?;
        let output = child.wait_with_output()?;
        assert!(output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("test inference unavailable"), "{stderr}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains("archive needle"));
        assert!(matches!(stub.join().expect("daemon stub panicked")?, Request::Embed { .. }));
        Ok(())
    }

    #[test]
    fn forced_daemon_search_propagates_errors_in_every_mode() -> anyhow::Result<()> {
        for (slot, flags) in [
            ("default", vec!["--mode", "semantic"]),
            ("default", vec!["--mode", "hybrid"]),
            ("fast", vec!["--fast-only"]),
            ("quality", vec!["--quality-only"]),
        ] {
            let dir = fixture(slot, "hash", 384)?;
            let stub = respond_once(
                &dir,
                Response::Error {
                    code: 500,
                    message: "query inference failed".into(),
                },
            )?;
            let output = command(&dir).args(&flags).arg("--daemon").output()?;
            let _ = stub.join().expect("daemon stub panicked")?;
            assert!(
                !output.status.success(),
                "{flags:?}: daemon failure must not become local results"
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("Required daemon query embedding failed"),
                "{stderr}"
            );
            assert!(stderr.contains("query inference failed"), "{stderr}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn federated_search_embeds_once_per_distinct_model_width() -> anyhow::Result<()> {
        let daemon = DaemonProcess::spawn().await?;
        let mut status = DaemonClient::with_socket_path(daemon.socket_path.clone());
        let mut sources = Vec::new();
        for (model, width) in [("hash", 128), ("fnv1a", 128), ("hash", 256)] {
            let dir = fixture("fast", model, width)?;
            let storage = Storage::open(dir.path().join("archive.db"))?;
            let mut vector = vec![0.0; width];
            vector[0] = 1.0;
            storage.store_embedding_with_model("42", "like", &vector, None, "quality")?;
            storage.set_embedding_model("quality", model)?;
            sources.push(dir);
        }

        for (i, mode) in ["semantic", "hybrid", "two-tier"].into_iter().enumerate() {
            let mut command = archive_command(&sources[0]);
            command
                .env("XF_DAEMON_SOCKET", &daemon.socket_path)
                .env("XF_TWO_TIER_QUALITY_TIMEOUT_MS", "10000")
                .args(["search-all", "needle", "--mode", mode, "--daemon", "--format", "json"]);
            for dir in &sources {
                command
                    .arg("--source")
                    .arg(dir.path().join("archive.db"))
                    .arg(dir.path().join("index"));
            }
            let output = command.output()?;
            anyhow::ensure!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let rows: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout)?;
            assert_eq!(rows.len(), 3, "{mode}");
            let matched_sources: std::collections::HashSet<_> = rows
                .iter()
                .map(|row| row["source"]["database"].as_str().unwrap())
                .collect();
            assert_eq!(matched_sources.len(), 3, "{mode}");
            let info = status.status().await?;
            let model = info
                .models
                .iter()
                .find(|m| m.name == "hash-fnv1a-384")
                .unwrap();
            assert_eq!(model.requests_served, 2 * (u64::try_from(i)? + 1), "{mode}");
        }
        Ok(())
    }

    #[test]
    fn forced_daemon_search_rejects_invalid_query_vectors() -> anyhow::Result<()> {
        for (vectors, expected_error) in [
            (Vec::new(), "expected 1"),
            (vec![vec![1.0; 384], vec![1.0; 384]], "expected 1"),
            (vec![vec![1.0; 383]], "dimension mismatch"),
            (vec![vec![f32::NAN; 384]], "non-finite"),
            (vec![vec![f32::INFINITY; 384]], "non-finite"),
        ] {
            let dir = fixture("default", "hash", 384)?;
            let stub = respond_once(&dir, Response::Embeddings { vectors })?;
            let output = command(&dir)
                .args(["--mode", "hybrid", "--daemon"])
                .output()?;
            let _ = stub.join().expect("daemon stub panicked")?;
            assert!(!output.status.success());
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(stderr.contains(expected_error), "{stderr}");
        }
        Ok(())
    }

    #[test]
    fn no_daemon_search_uses_the_local_model() -> anyhow::Result<()> {
        for (model, dimension, available) in
            [("hash", 384, true), ("embeddinggemma-300m", 768, false)]
        {
            let dir = fixture("default", model, dimension)?;
            let listener = UnixListener::bind(dir.path().join("daemon.sock"))?;
            listener.set_nonblocking(true)?;
            let output = command(&dir)
                .args(["--mode", "semantic", "--no-daemon"])
                .output()?;
            assert_eq!(
                output.status.success(),
                available,
                "{model}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            if available {
                assert_eq!(
                    serde_json::from_slice::<Vec<xf::SearchResult>>(&output.stdout)?.len(),
                    1
                );
            } else {
                let error = String::from_utf8_lossy(&output.stderr);
                assert!(error.contains("Search does not download models"), "{error}");
                assert!(error.contains("empty-model-cache"), "{error}");
            }
            assert_eq!(
                listener.accept().unwrap_err().kind(),
                std::io::ErrorKind::WouldBlock
            );
        }
        Ok(())
    }

    #[test]
    fn automatic_hybrid_search_keeps_lexical_results_when_inference_is_unavailable()
    -> anyhow::Result<()> {
        let dir = fixture("default", "embeddinggemma-300m", 768)?;
        let stub = respond_once(
            &dir,
            Response::Error {
                code: 500,
                message: "model unavailable".into(),
            },
        )?;
        let output = command(&dir).args(["--mode", "hybrid"]).output()?;
        assert!(matches!(
            stub.join().expect("daemon stub panicked")?,
            Request::Embed { .. }
        ));
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let results: Vec<xf::SearchResult> = serde_json::from_slice(&output.stdout)?;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "42");
        Ok(())
    }

    #[test]
    fn reranking_rechecks_only_the_embedding_slots_used_for_retrieval() -> anyhow::Result<()> {
        for (flags, slot, change, expect_success) in [
            (vec!["--mode", "semantic"], "default", "primary", false),
            (vec!["--mode", "hybrid"], "default", "default", false),
            (vec!["--fast-only"], "fast", "fast", false),
            (vec!["--quality-only"], "quality", "quality", false),
            (vec!["--fast-only"], "fast", "quality", true),
            (vec!["--mode", "lexical"], "default", "default", true),
        ] {
            let dir = fixture(slot, "hash", 384)?;
            let db_path = dir.path().join("archive.db");
            let stub = respond_once_with(&dir, move |request| {
                assert!(matches!(request, Request::Rerank { .. }));
                let storage = Storage::open(&db_path)?;
                if change == "primary" {
                    storage.set_primary_embedding_model_id("fast")?;
                } else {
                    storage.set_embedding_model(change, "hash-fnv1a-384")?;
                }
                Ok(Some(Response::Scores { scores: vec![1.0] }))
            })?;
            let output = command(&dir)
                .args(flags)
                .args(["--reranker", "hash-reranker"])
                .output()?;
            let _ = stub.join().expect("daemon stub panicked")?;
            if expect_success {
                assert_eq!(result_ids(&output)?, ["42"]);
            } else {
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(!output.status.success(), "{slot} / {change}");
                assert!(stderr.contains("changed"), "{stderr}");
                assert!(output.stdout.is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn shell_reranks_final_snapshot_and_rejects_changed_vectors_before_export() -> anyhow::Result<()> {
        for change_during_rerank in [false, true] {
            let dir = if change_during_rerank {
                fixture("default", "hash", 384)?
            } else {
                two_tier_fixture()?
            };
            let db = dir.path().join("archive.db");
            let stub = respond_once_with(&dir, move |request| {
                let Request::Rerank { documents, model, .. } = request else {
                    anyhow::bail!("Expected a rerank request");
                };
                assert_eq!(model, "hash-reranker");
                if change_during_rerank {
                    Storage::open(db)?.set_embedding_model("default", "hash-fnv1a-384")?;
                }
                let scores = documents.iter().map(|doc| {
                    if doc.contains("second") { 0.9 } else { 0.1 }
                }).collect();
                Ok(Some(Response::Scores { scores }))
            })?;
            let mut child = archive_command(&dir)
                .env("XF_RERANK", "1")
                .env("XF_RERANKER", "hash-reranker")
                .args(["shell", "--no-history", "--page-size", "1"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;
            let commands = if change_during_rerank {
                ":mode semantic\nsearch needle | export jsonl\n:quit\n"
            } else {
                ":mode lexical\nsearch archived | export jsonl\n:quit\n"
            };
            child.stdin.take().expect("piped stdin").write_all(commands.as_bytes())?;
            let output = child.wait_with_output()?;
            let _ = stub.join().expect("daemon stub panicked")?;
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{stderr}");
            let rows: Vec<xf::SearchResult> = String::from_utf8(output.stdout)?.lines()
                .filter_map(|line| serde_json::from_str(line).ok()).collect();
            if change_during_rerank {
                assert!(stderr.contains("Embeddings changed"), "{stderr}");
                assert!(rows.is_empty());
            } else {
                assert_eq!(rows.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(), ["43", "42"]);
                assert_eq!(rows[0].rerank_score, Some(0.9));
                assert_eq!(rows[1].rerank_score, Some(0.1));
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn required_daemon_reranks_large_search_results_in_original_candidate_order()
    -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let mut storage = Storage::open(dir.path().join("archive.db"))?;
        // Each full body fits in a frame; together the raw texts exceed 10 MiB.
        let padding = ".".repeat(2_650_000);
        let likes: Vec<_> = (1..=4)
            .map(|i| xf::model::Like {
                tweet_id: format!("4{i}"),
                full_text: Some(format!(
                    "{} {} {padding}",
                    "needle ".repeat(i),
                    "other ".repeat(5 - i),
                )),
                expanded_url: None,
            })
            .collect();
        storage.store_likes(&likes)?;
        drop(storage);
        drop(likes);

        let daemon = DaemonProcess::spawn().await?;
        let search = |flag: &str| -> anyhow::Result<Vec<serde_json::Value>> {
            let output = command(&dir)
                .env("XF_DAEMON_SOCKET", &daemon.socket_path)
                .args([
                    "--mode",
                    "lexical",
                    "--reranker",
                    "hash-reranker",
                    "--fields",
                    "id,rerank_score",
                    flag,
                ])
                .output()?;
            anyhow::ensure!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            Ok(serde_json::from_slice(&output.stdout)?)
        };
        let local = search("--no-daemon")?;
        assert_eq!(local.len(), 4);
        assert!(local.iter().all(|row| row["rerank_score"].is_number()));
        assert_eq!(search("--daemon")?, local);
        Ok(())
    }

    #[test]
    fn forced_daemon_reranking_rejects_invalid_scores() -> anyhow::Result<()> {
        for (scores, expected_error) in [
            (Vec::new(), "expected 1"),
            (vec![f32::NAN], "non-finite"),
            (vec![f32::INFINITY], "non-finite"),
        ] {
            let dir = fixture("default", "hash", 384)?;
            let stub = respond_once(&dir, Response::Scores { scores })?;
            let output = command(&dir)
                .args([
                    "--mode",
                    "lexical",
                    "--daemon",
                    "--reranker",
                    "hash-reranker",
                ])
                .output()?;
            let _ = stub.join().expect("daemon stub panicked")?;
            assert!(!output.status.success());
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(stderr.contains(expected_error), "{stderr}");
        }
        Ok(())
    }

    #[test]
    fn daemon_reranking_errors_fall_back_only_when_not_forced() -> anyhow::Result<()> {
        for forced in [false, true] {
            let dir = fixture("default", "hash", 384)?;
            let stub = respond_once(
                &dir,
                Response::Error {
                    code: 500,
                    message: "reranking failed".into(),
                },
            )?;
            let mut cmd = command(&dir);
            cmd.args(["--mode", "lexical", "--reranker", "hash-reranker"]);
            if forced {
                cmd.arg("--daemon");
            }
            let output = cmd.output()?;
            assert!(matches!(
                stub.join().expect("daemon stub panicked")?,
                Request::Rerank { .. }
            ));
            if forced {
                assert!(!output.status.success());
                assert!(
                    String::from_utf8_lossy(&output.stderr)
                        .contains("Required daemon reranking failed")
                );
            } else {
                assert!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                let results: Vec<xf::SearchResult> = serde_json::from_slice(&output.stdout)?;
                assert_eq!(results.len(), 1);
                assert!(results[0].rerank_score.is_some());
            }
        }
        Ok(())
    }
}

/// Queue embeddings from an indexed SQLite archive without the original export.
#[tokio::test]
#[serial]
async fn daemon_submit_embeds_existing_database() -> anyhow::Result<()> {
    use xf::model::Like;
    use xf::storage::{EmbeddingJobStatus, Storage};

    let daemon = DaemonProcess::spawn().await?;
    let dir = TempDir::new()?;
    let db = dir.path().join("archive.db");
    let index = dir.path().join("index");
    let mut storage = Storage::open(&db)?;
    storage.store_likes(&[Like {
        tweet_id: "42".into(),
        full_text: Some("semantic retrieval".into()),
        expanded_url: None,
    }])?;
    let output = Command::new(find_xf_binary()?)
        .env("XF_DAEMON_SOCK", &daemon.socket_path)
        .env("XDG_CONFIG_HOME", dir.path().join("config"))
        .env("XF_DIMS", "256")
        .arg("--db")
        .arg(&db)
        .arg("--index")
        .arg(&index)
        .args([
            "daemon",
            "submit",
            "--model",
            "hash",
            "--dimensions",
            "128",
            "--format",
            "json",
        ])
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let response: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(response["estimated_docs"], 1);
    let id = response["job_id"].as_i64().expect("numeric job ID");
    tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            let job = storage.get_embedding_job(id)?.expect("submitted job");
            match job.status {
                EmbeddingJobStatus::Completed => return anyhow::Ok(()),
                EmbeddingJobStatus::Failed => anyhow::bail!("job failed: {:?}", job.error_message),
                _ => sleep(Duration::from_millis(20)).await,
            }
        }
    })
    .await??;
    assert_eq!(storage.embedding_count_for_model("default")?, 1);
    assert_eq!(storage.sample_embedding("default")?.unwrap().len(), 128);
    assert_eq!(
        xf::vector::VectorIndex::load_named(&index, xf::vector::VECTOR_INDEX_FILENAME)?
            .unwrap()
            .dimension(),
        128
    );
    Ok(())
}

/// Test that daemon starts and responds to health checks.
#[tokio::test]
#[serial]
async fn test_daemon_start_and_health_check() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());
    let health = client.health().await.expect("health check");

    assert!(
        health.uptime_secs < 10,
        "Daemon uptime should be less than 10s, got {}s",
        health.uptime_secs
    );

    tracing::info!(
        uptime = health.uptime_secs,
        models = health.models_loaded,
        "Health check passed"
    );
}

/// CLI clients and daemon startup use the same configured socket. Isolate the
/// default endpoint too, so a daemon running outside the test cannot satisfy it.
#[cfg(target_os = "linux")]
#[tokio::test]
#[serial]
async fn status_follows_the_configured_daemon_endpoint() -> anyhow::Result<()> {
    let dir = tempfile::tempdir_in("/tmp")?;
    let daemon = DaemonProcess::spawn().await?;
    let binary = find_xf_binary()?;
    let config_dir = dir.path().join("xf");
    std::fs::create_dir(&config_dir)?;
    let config_file = config_dir.join("daemon.toml");
    let status = |env: &[(&str, &std::path::Path)]| -> anyhow::Result<bool> {
        let mut cmd = Command::new(&binary);
        cmd.arg("--db")
            .arg(dir.path().join("missing.db"))
            .args(["daemon", "status", "--format", "json"])
            .env("USER", format!("xf-config-test-{}", std::process::id()))
            .env("XDG_CONFIG_HOME", dir.path())
            .env_remove("XF_DAEMON_SOCKET")
            .env_remove("XF_DAEMON_SOCK");
        for &(key, value) in env {
            cmd.env(key, value);
        }
        let output = cmd.output()?;
        anyhow::ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let body: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        body["running"]
            .as_bool()
            .ok_or_else(|| anyhow::anyhow!("missing running status"))
    };
    std::fs::write(
        &config_file,
        format!(
            "[daemon]\nsocket_path = \"{}\"\n",
            daemon.socket_path.display()
        ),
    )?;
    assert!(status(&[])?);
    let absent = dir.path().join("absent.sock");
    assert!(!status(&[("XF_DAEMON_SOCK", &absent)])?);
    assert!(status(&[
        ("XF_DAEMON_SOCKET", &daemon.socket_path),
        ("XF_DAEMON_SOCK", &absent),
    ])?);
    assert!(!status(&[
        ("XF_DAEMON_SOCKET", &absent),
        ("XF_DAEMON_SOCK", &daemon.socket_path),
    ])?);
    std::fs::write(config_file, "[invalid")?;
    assert!(status(&[]).is_err());
    Ok(())
}

/// Test that daemon stops gracefully and cleans up socket file.
#[tokio::test]
#[serial]
async fn test_daemon_graceful_stop() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let mut daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let socket_path = daemon.socket_path.clone();

    assert!(socket_path.exists(), "Socket should exist before stop");

    daemon.stop().await.expect("graceful stop");

    tokio::time::sleep(Duration::from_millis(200)).await;

    assert!(
        !socket_path.exists(),
        "Socket should be removed after stop: {}",
        socket_path.display()
    );

    assert!(
        !daemon.pid_path.exists(),
        "PID file should be removed after stop"
    );

    tracing::info!("Graceful stop and cleanup verified");
}

/// Test that socket has correct permissions (0600 - owner only).
#[tokio::test]
#[serial]
#[cfg(unix)]
async fn test_socket_permissions_are_0600() {
    use std::os::unix::fs::PermissionsExt;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let metadata = std::fs::metadata(&daemon.socket_path).expect("socket metadata");
    let mode = metadata.permissions().mode() & 0o777;

    assert_eq!(
        mode, 0o600,
        "Socket should be owner-only (0600), got {mode:o}"
    );

    tracing::info!(mode = format!("{:o}", mode), "Socket permissions verified");
}

/// Test that PID file is written with a valid process ID.
///
/// Note: When running tests in parallel, the global PID file may contain
/// the PID of another daemon instance. This test verifies the PID file
/// exists and contains a valid PID, but not necessarily this daemon's PID.
/// For accurate PID verification, run tests with `--test-threads=1`.
#[tokio::test]
#[serial]
async fn test_pid_file_is_written() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    // PID file should exist
    assert!(
        daemon.pid_path.exists(),
        "PID file should exist at {}",
        daemon.pid_path.display()
    );

    // PID file should contain a valid number
    let pid_content = std::fs::read_to_string(&daemon.pid_path).expect("read PID file");
    let file_pid: u32 = pid_content.trim().parse().expect("parse PID");
    assert!(file_pid > 0, "PID should be positive");

    // Note: file_pid may not match daemon.pid() if tests run in parallel
    // because all daemons share the same PID file path
    tracing::info!(
        file_pid,
        process_pid = daemon.pid(),
        "PID file verified (shared file, may differ in parallel)"
    );
}

/// Test that idle timeout triggers automatic shutdown.
#[tokio::test]
#[serial]
async fn test_idle_timeout_triggers_shutdown() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    // Spawn with very short idle timeout (2 seconds)
    let mut daemon = DaemonProcess::spawn_with_timeout(2)
        .await
        .expect("spawn daemon with timeout");

    let socket_path = daemon.socket_path.clone();

    tracing::info!("Waiting for idle timeout (2s + buffer)...");

    // Wait longer than the timeout
    tokio::time::sleep(Duration::from_secs(4)).await;

    // Daemon should have exited
    let status = daemon.child.try_wait().expect("check daemon status");

    assert!(
        status.is_some(),
        "Daemon should have exited after idle timeout"
    );

    // Socket should be cleaned up
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !socket_path.exists(),
        "Socket should be removed after idle timeout"
    );

    tracing::info!(?status, "Idle timeout shutdown verified");
}

/// Test that SIGINT causes clean shutdown.
#[tokio::test]
#[serial]
#[cfg(unix)]
async fn test_sigint_clean_shutdown() {
    use nix::sys::signal::{Signal, kill};
    use nix::unistd::Pid;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let mut daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let socket_path = daemon.socket_path.clone();
    let pid = daemon.pid();

    tracing::info!(pid, "Sending SIGINT");

    #[allow(clippy::cast_possible_wrap)]
    let pid_i32 = pid as i32;
    kill(Pid::from_raw(pid_i32), Signal::SIGINT).expect("send SIGINT");

    let status = daemon
        .wait_with_timeout(Duration::from_secs(5))
        .await
        .expect("wait for daemon");

    assert!(status.success(), "Daemon should exit cleanly on SIGINT");

    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !socket_path.exists(),
        "Socket should be cleaned up on SIGINT"
    );

    tracing::info!(?status, "SIGINT handling verified");
}

/// Test that SIGTERM terminates the daemon.
///
/// Note: Currently the daemon does not handle SIGTERM for graceful shutdown,
/// it only handles SIGINT. SIGTERM will kill the process without cleanup.
#[tokio::test]
#[serial]
#[cfg(unix)]
async fn test_sigterm_terminates_daemon() {
    use nix::sys::signal::{Signal, kill};
    use nix::unistd::Pid;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let mut daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let pid = daemon.pid();

    tracing::info!(pid, "Sending SIGTERM");

    #[allow(clippy::cast_possible_wrap)]
    let pid_i32 = pid as i32;
    kill(Pid::from_raw(pid_i32), Signal::SIGTERM).expect("send SIGTERM");

    let status = daemon
        .wait_with_timeout(Duration::from_secs(5))
        .await
        .expect("wait for daemon");

    // SIGTERM causes immediate termination (exit code 15 = signal 15)
    // The daemon doesn't get a chance to clean up
    assert!(!status.success(), "SIGTERM should cause non-zero exit");

    tracing::info!(?status, "SIGTERM termination verified");
}

/// Test that daemon status endpoint provides expected info.
#[tokio::test]
#[serial]
async fn test_daemon_status_endpoint() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());
    let status = client.status().await.expect("status request");

    assert!(
        status.uptime_secs < 10,
        "Uptime should be reasonable: {}s",
        status.uptime_secs
    );
    assert!(status.rss_mb > 0.0, "RSS should be positive");
    // Note: in_flight may be non-zero during parallel test runs

    tracing::info!(
        uptime = status.uptime_secs,
        rss_mb = status.rss_mb,
        models = status.models.len(),
        requests = status.requests_served,
        in_flight = status.in_flight,
        "Status endpoint verified"
    );
}

/// Test that multiple clients can connect sequentially.
#[tokio::test]
#[serial]
async fn test_multiple_sequential_clients() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    for i in 0..5 {
        let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());
        let health = client.health().await.expect("health check");
        tracing::info!(
            iteration = i,
            uptime = health.uptime_secs,
            "Client {} connected",
            i
        );
    }

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());
    let status = client.status().await.expect("final status");

    assert!(
        status.requests_served >= 5,
        "Should have served at least 5 requests, got {}",
        status.requests_served
    );

    tracing::info!(
        requests = status.requests_served,
        "Multiple sequential clients verified"
    );
}

/// Test that daemon handles rapid reconnections.
#[tokio::test]
#[serial]
async fn test_rapid_reconnections() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut handles = vec![];
    for i in 0..10 {
        let socket = daemon.socket_path.clone();
        handles.push(tokio::spawn(async move {
            let mut client = DaemonClient::with_socket_path(socket);
            client.health().await.map(|h| (i, h))
        }));
    }

    let results: Vec<_> = futures::future::join_all(handles).await;
    let successes = results
        .iter()
        .filter(|r| r.as_ref().ok().and_then(|r| r.as_ref().ok()).is_some())
        .count();

    assert!(
        successes >= 8,
        "At least 80% of rapid connections should succeed, got {successes}/10"
    );

    tracing::info!(successes, "Rapid reconnections test passed");
}

/// Test daemon restarts cleanly after normal shutdown.
#[tokio::test]
#[serial]
async fn test_daemon_restart_after_shutdown() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    // First daemon
    let mut daemon1 = DaemonProcess::spawn().await.expect("spawn first daemon");
    let mut client1 = DaemonClient::with_socket_path(daemon1.socket_path.clone());
    client1.health().await.expect("first health check");

    daemon1.stop().await.expect("stop first daemon");

    // Second daemon
    let daemon2 = DaemonProcess::spawn().await.expect("spawn second daemon");
    let mut client2 = DaemonClient::with_socket_path(daemon2.socket_path.clone());
    let health2 = client2.health().await.expect("second health check");

    assert!(
        health2.uptime_secs < 5,
        "Second daemon should be fresh, uptime: {}",
        health2.uptime_secs
    );

    tracing::info!("Daemon restart test passed");
}

// =============================================================================
// Lock File and PID File Tests (bd-376e)
// =============================================================================

/// Test that PID file contains the correct process ID.
///
/// This is a more rigorous version of test_pid_file_is_written that verifies
/// the PID in the file matches the actual daemon process ID when tests run
/// serially.
#[tokio::test]
#[serial]
async fn test_pid_file_contains_correct_process_id() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    // PID file should exist
    assert!(
        daemon.pid_path.exists(),
        "PID file should exist at {}",
        daemon.pid_path.display()
    );

    // Read and parse the PID
    let pid_content = std::fs::read_to_string(&daemon.pid_path).expect("read PID file");
    let file_pid: u32 = pid_content.trim().parse().expect("parse PID");

    // In serial mode, the PID should match our daemon
    let process_pid = daemon.pid();
    assert_eq!(
        file_pid, process_pid,
        "PID file should contain daemon's PID: file={file_pid}, process={process_pid}"
    );

    tracing::info!(
        file_pid,
        process_pid,
        "PID file contains correct process ID"
    );
}

/// A second start must preserve the original daemon's listener and PID.
#[cfg(unix)]
#[tokio::test]
#[serial]
async fn second_daemon_cannot_replace_a_live_listener() -> anyhow::Result<()> {
    use std::os::unix::fs::MetadataExt;

    let mut first = DaemonProcess::spawn().await?;
    let mut client = DaemonClient::with_config(
        ClientConfig::default()
            .with_socket_path(first.socket_path.clone())
            .without_auto_spawn(),
    );
    client.health().await?;
    let original = std::fs::metadata(&first.socket_path)?;
    let pid = first.child.id().to_string();
    for foreground in [true, false] {
        let mut command = Command::new(find_xf_binary()?);
        command
            .args(["daemon", "start", "--socket"])
            .arg(&first.socket_path);
        if foreground {
            command.arg("--foreground");
        }
        let mut second = command
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let start = std::time::Instant::now();
        let status = loop {
            if let Some(status) = second.try_wait()? {
                break status;
            }
            if start.elapsed() > Duration::from_secs(10) {
                let _ = second.kill();
                let _ = second.wait();
                anyhow::bail!("duplicate daemon startup did not return");
            }
            sleep(Duration::from_millis(20)).await;
        };
        assert!(!status.success(), "duplicate daemon start reported success");
        let after = std::fs::metadata(&first.socket_path)?;
        assert_eq!((after.dev(), after.ino()), (original.dev(), original.ino()));
        assert_eq!(std::fs::read_to_string(&first.pid_path)?.trim(), pid);
        client.health().await?;
    }
    first.stop().await?;
    Ok(())
}

/// Test that a stale PID file (pointing to non-existent process) doesn't prevent startup.
#[tokio::test]
#[serial]
#[cfg(unix)]
async fn test_stale_pid_file_does_not_block_startup() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let dir = TempDir::new().expect("test directory");
    let pid_path = xf::daemon::DaemonConfig::pid_path_for_socket(&dir.path().join("daemon.sock"));

    // Create a stale PID file with a non-existent PID
    // Using 4194304 (max PID + 1 on most Linux systems) ensures it doesn't exist
    let stale_pid = 4_194_304u32;
    std::fs::write(&pid_path, stale_pid.to_string()).expect("write stale PID");
    tracing::info!(stale_pid, "Created stale PID file");

    let daemon = DaemonProcess::spawn_in(dir)
        .await
        .expect("spawn daemon with stale PID");

    // Verify daemon is running and PID file was updated
    let new_pid_content = std::fs::read_to_string(&pid_path).expect("read new PID");
    let new_pid: u32 = new_pid_content.trim().parse().expect("parse new PID");

    assert_ne!(
        new_pid, stale_pid,
        "PID file should be updated from stale PID"
    );
    assert_eq!(
        new_pid,
        daemon.pid(),
        "PID file should contain new daemon's PID"
    );

    tracing::info!(
        stale_pid,
        new_pid,
        "Stale PID file was overwritten successfully"
    );
}

/// Test that PID file is removed after clean shutdown (SIGINT).
#[tokio::test]
#[serial]
#[cfg(unix)]
async fn test_pid_file_removed_on_clean_shutdown() {
    use nix::sys::signal::{Signal, kill};
    use nix::unistd::Pid;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let mut daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let pid_path = daemon.pid_path.clone();

    // Verify PID file exists
    assert!(pid_path.exists(), "PID file should exist before shutdown");

    // Send SIGINT for graceful shutdown
    #[allow(clippy::cast_possible_wrap)]
    let pid_i32 = daemon.pid() as i32;
    kill(Pid::from_raw(pid_i32), Signal::SIGINT).expect("send SIGINT");

    // Wait for daemon to exit
    daemon
        .wait_with_timeout(Duration::from_secs(5))
        .await
        .expect("wait for shutdown");

    // Give filesystem a moment to sync
    sleep(Duration::from_millis(100)).await;

    // PID file should be removed
    assert!(
        !pid_path.exists(),
        "PID file should be removed after clean shutdown: {}",
        pid_path.display()
    );

    tracing::info!("PID file cleanup on clean shutdown verified");
}

/// Test that PID file remains after crash (SIGKILL).
///
/// When a daemon crashes or is killed forcefully, it doesn't get a chance
/// to clean up its PID file. This test verifies the PID file persists,
/// which is important for stale detection logic.
#[tokio::test]
#[serial]
#[cfg(unix)]
async fn test_pid_file_persists_after_crash() {
    use nix::sys::signal::{Signal, kill};
    use nix::unistd::Pid;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let mut daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let pid_path = daemon.pid_path.clone();
    let original_pid = daemon.pid();

    // Verify PID file exists with correct content
    assert!(pid_path.exists(), "PID file should exist");
    let pid_content = std::fs::read_to_string(&pid_path).expect("read PID");
    let file_pid: u32 = pid_content.trim().parse().expect("parse PID");
    assert_eq!(file_pid, original_pid);

    // Kill daemon forcefully (SIGKILL - no cleanup opportunity)
    #[allow(clippy::cast_possible_wrap)]
    let pid_i32 = original_pid as i32;
    kill(Pid::from_raw(pid_i32), Signal::SIGKILL).expect("send SIGKILL");

    // Wait for process to be reaped
    let _ = daemon.child.wait();
    sleep(Duration::from_millis(100)).await;

    // PID file should still exist (no cleanup was possible)
    assert!(
        pid_path.exists(),
        "PID file should persist after SIGKILL crash"
    );

    // And should still contain the original (now stale) PID
    let stale_content = std::fs::read_to_string(&pid_path).expect("read stale PID");
    let stale_pid: u32 = stale_content.trim().parse().expect("parse stale PID");
    assert_eq!(
        stale_pid, original_pid,
        "Stale PID file should contain crashed daemon's PID"
    );

    tracing::info!(
        original_pid,
        "PID file persistence after crash verified (stale PID: {})",
        stale_pid
    );

    // Clean up the stale PID file
    let _ = std::fs::remove_file(&pid_path);
}

/// Test that socket file is removed on clean shutdown.
#[tokio::test]
#[serial]
async fn test_socket_removed_on_clean_shutdown() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let mut daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let socket_path = daemon.socket_path.clone();

    assert!(socket_path.exists(), "Socket should exist before shutdown");

    daemon.stop().await.expect("graceful stop");
    sleep(Duration::from_millis(200)).await;

    assert!(
        !socket_path.exists(),
        "Socket should be removed after clean shutdown"
    );

    tracing::info!("Socket cleanup on clean shutdown verified");
}

/// Test that socket file persists after crash (for stale detection).
#[tokio::test]
#[serial]
#[cfg(unix)]
async fn test_socket_persists_after_crash() {
    use nix::sys::signal::{Signal, kill};
    use nix::unistd::Pid;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let mut daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let socket_path = daemon.socket_path.clone();

    assert!(socket_path.exists(), "Socket should exist");

    // Kill forcefully
    #[allow(clippy::cast_possible_wrap)]
    let pid_i32 = daemon.pid() as i32;
    kill(Pid::from_raw(pid_i32), Signal::SIGKILL).expect("send SIGKILL");

    let _ = daemon.child.wait();
    sleep(Duration::from_millis(100)).await;

    // Socket file may or may not persist depending on kernel behavior
    // This is system-dependent - document the actual behavior
    let socket_exists = socket_path.exists();
    tracing::info!(
        socket_exists,
        "Socket persistence after SIGKILL: {}",
        if socket_exists {
            "persists (stale socket)"
        } else {
            "removed by kernel"
        }
    );

    // Clean up if it exists
    let _ = std::fs::remove_file(&socket_path);
}

// =============================================================================
// Protocol Version and Error Handling Tests (bd-1nya)
// =============================================================================

/// Test that protocol version mismatch returns appropriate error.
#[tokio::test]
#[serial]
#[cfg(unix)]
#[allow(clippy::cast_possible_truncation)] // Test message sizes are always small
async fn test_protocol_version_mismatch_rejected() {
    use tokio::net::UnixStream;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    // Reject both the legacy inference semantics and an unknown future version.
    for version in [1, 99] {
        let mut stream = UnixStream::connect(&daemon.socket_path)
            .await
            .expect("connect to socket");

        let bad_envelope = Envelope {
            version,
            id: 1,
            payload: rmp_serde::to_vec(&Request::Health).expect("serialize request"),
        };

        let bytes = rmp_serde::to_vec(&bad_envelope).expect("serialize envelope");

        stream
            .write_u32(bytes.len() as u32)
            .await
            .expect("write length");
        stream.write_all(&bytes).await.expect("write payload");

        let len = stream.read_u32().await.expect("read response length");
        let mut buf = vec![0u8; len as usize];
        stream.read_exact(&mut buf).await.expect("read response");

        let response_envelope: Envelope = rmp_serde::from_slice(&buf).expect("decode envelope");
        let response: Response =
            rmp_serde::from_slice(&response_envelope.payload).expect("decode response");

        match response {
            Response::Error { code, message } => {
                assert_eq!(
                    code,
                    error_codes::VERSION_MISMATCH,
                    "Expected VERSION_MISMATCH error code for protocol {version}"
                );
                assert!(
                    message.contains("version"),
                    "Error message should mention version: {message}"
                );
                tracing::info!(
                    code,
                    version,
                    message = message.as_str(),
                    "Version mismatch error received"
                );
            }
            _ => panic!("Expected Error response, got {response:?}"),
        }
    }
}

/// Test that requests for unknown models return appropriate error.
#[tokio::test]
#[serial]
async fn test_unknown_model_returns_error() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    // Try to embed with non-existent model
    let result = client
        .embed(&["test text"], Some("nonexistent-model-xyz-12345"), None)
        .await;

    assert!(result.is_err(), "Unknown model should return error");
    let err = result.unwrap_err();
    tracing::info!(error = %err, "Unknown model error received");

    // Error should indicate unknown model
    let err_str = err.to_string();
    assert!(
        err_str.contains("unknown") || err_str.contains("not found"),
        "Error should indicate unknown model: {err_str}"
    );
}

/// Test that requests for unknown reranker return appropriate error.
#[tokio::test]
#[serial]
async fn test_unknown_reranker_returns_error() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    // Try to rerank with non-existent model
    let result = client
        .rerank("test query", &["doc1", "doc2"], Some("fake-reranker-model"))
        .await;

    assert!(result.is_err(), "Unknown reranker should return error");
    let err = result.unwrap_err();
    tracing::info!(error = %err, "Unknown reranker error received");
}

/// Test that oversized requests are rejected.
#[tokio::test]
#[serial]
#[cfg(unix)]
async fn test_oversized_request_rejected() {
    use tokio::net::UnixStream;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    // Connect directly to socket
    let mut stream = UnixStream::connect(&daemon.socket_path)
        .await
        .expect("connect to socket");

    // Claim we're sending 20MB (exceeds 10MB limit)
    let oversized_len: u32 = 20 * 1024 * 1024;
    stream
        .write_u32(oversized_len)
        .await
        .expect("write oversized length");

    // Try to read response - connection should be closed or error
    let mut buf = [0u8; 1];
    let result = stream.read(&mut buf).await;

    // Either error or 0 bytes (connection closed)
    match result {
        Ok(0) => {
            tracing::info!("Connection closed after oversized request (expected)");
        }
        Ok(n) => {
            tracing::warn!(bytes = n, "Unexpected data received");
        }
        Err(e) => {
            tracing::info!(error = %e, "Connection error after oversized request (expected)");
        }
    }

    // Verify daemon is still healthy after rejecting oversized request
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());
    let health = client.health().await;
    assert!(
        health.is_ok(),
        "Daemon should still be healthy after rejecting oversized request"
    );

    tracing::info!("Oversized request rejection verified");
}

/// Test that malformed request data is handled gracefully.
#[tokio::test]
#[serial]
#[cfg(unix)]
#[allow(clippy::cast_possible_truncation)] // Test message sizes are always small
async fn test_malformed_request_handled() {
    use tokio::net::UnixStream;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    // Connect directly to socket
    let mut stream = UnixStream::connect(&daemon.socket_path)
        .await
        .expect("connect to socket");

    // Send garbage data that's not valid MessagePack
    let garbage = b"this is not valid messagepack data at all!!!";
    stream
        .write_u32(garbage.len() as u32)
        .await
        .expect("write length");
    stream.write_all(garbage).await.expect("write garbage");

    // The daemon should either close the connection or return an error
    // Either way, it shouldn't crash
    sleep(Duration::from_millis(100)).await;

    // Verify daemon is still running by making a valid request with a new connection
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());
    let health = client.health().await;

    assert!(
        health.is_ok(),
        "Daemon should still be healthy after malformed request"
    );
    tracing::info!("Daemon survived malformed request");
}

/// Test that the daemon returns correct protocol version in responses.
#[tokio::test]
#[serial]
#[cfg(unix)]
#[allow(clippy::cast_possible_truncation)] // Test message sizes are always small
async fn test_response_has_correct_protocol_version() {
    use tokio::net::UnixStream;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    // Connect directly to socket
    let mut stream = UnixStream::connect(&daemon.socket_path)
        .await
        .expect("connect to socket");

    // Create a valid health request
    let envelope = Envelope::from_request(42, &Request::Health).expect("create envelope");
    let bytes = rmp_serde::to_vec(&envelope).expect("serialize");

    // Send request
    stream
        .write_u32(bytes.len() as u32)
        .await
        .expect("write length");
    stream.write_all(&bytes).await.expect("write payload");

    // Read response
    let len = stream.read_u32().await.expect("read response length");
    let mut buf = vec![0u8; len as usize];
    stream.read_exact(&mut buf).await.expect("read response");

    let response_envelope: Envelope = rmp_serde::from_slice(&buf).expect("decode envelope");

    assert_eq!(
        response_envelope.version, PROTOCOL_VERSION,
        "Response should have current protocol version"
    );
    assert_eq!(
        response_envelope.id, 42,
        "Response should have matching request ID"
    );

    tracing::info!(
        version = response_envelope.version,
        id = response_envelope.id,
        "Protocol version in response verified"
    );
}

/// Test request ID correlation in responses.
#[tokio::test]
#[serial]
#[cfg(unix)]
#[allow(clippy::cast_possible_truncation)] // Test message sizes are always small
async fn test_request_id_correlation() {
    use tokio::net::UnixStream;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    // Test with multiple request IDs
    for request_id in [1u64, 42, 12345, u64::MAX] {
        let mut stream = UnixStream::connect(&daemon.socket_path)
            .await
            .expect("connect to socket");

        let envelope =
            Envelope::from_request(request_id, &Request::Health).expect("create envelope");
        let bytes = rmp_serde::to_vec(&envelope).expect("serialize");

        stream
            .write_u32(bytes.len() as u32)
            .await
            .expect("write length");
        stream.write_all(&bytes).await.expect("write payload");

        let len = stream.read_u32().await.expect("read response length");
        let mut buf = vec![0u8; len as usize];
        stream.read_exact(&mut buf).await.expect("read response");

        let response_envelope: Envelope = rmp_serde::from_slice(&buf).expect("decode envelope");

        assert_eq!(
            response_envelope.id, request_id,
            "Response ID should match request ID"
        );

        tracing::info!(request_id, "Request ID correlation verified");
    }
}

// =============================================================================
// Client Auto-Spawn and Retry Tests (bd-2zll)
// =============================================================================

/// Test that a client with auto_spawn disabled fails immediately when no daemon is running.
#[tokio::test]
#[serial]
async fn test_no_auto_spawn_when_disabled() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let temp_dir = TempDir::new().expect("create temp dir");
    let socket_path = temp_dir.path().join("no-spawn.sock");

    let config = ClientConfig::default()
        .with_socket_path(socket_path.clone())
        .without_auto_spawn();
    let mut client = DaemonClient::with_config(config);

    // Should fail immediately without spawning
    let result = client.health().await;
    assert!(result.is_err(), "health check should fail without daemon");
    assert!(
        !socket_path.exists(),
        "socket should not exist - daemon should not have been spawned"
    );

    tracing::info!("auto_spawn disabled correctly prevents daemon spawn");
}

/// Test that connection timeout is enforced when daemon is not running.
#[tokio::test]
#[serial]
async fn test_connection_timeout_without_daemon() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let temp_dir = TempDir::new().expect("create temp dir");
    let socket_path = temp_dir.path().join("timeout-test.sock");

    let config = ClientConfig::default()
        .with_socket_path(socket_path)
        .without_auto_spawn();
    let mut client = DaemonClient::with_config(config);

    let start = std::time::Instant::now();
    let result = client.health().await;
    let elapsed = start.elapsed();

    assert!(result.is_err(), "should fail when no daemon is running");
    // Should not wait forever - connect_timeout is 2s by default
    assert!(
        elapsed < Duration::from_secs(10),
        "should not wait forever, elapsed: {elapsed:?}"
    );

    tracing::info!(
        elapsed_ms = elapsed.as_millis(),
        "connection timeout enforced correctly"
    );
}

/// Test that is_daemon_running returns false when socket doesn't exist.
#[tokio::test]
#[serial]
async fn test_is_daemon_running_false_when_no_socket() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let temp_dir = TempDir::new().expect("create temp dir");
    let socket_path = temp_dir.path().join("nonexistent.sock");

    let client = DaemonClient::with_socket_path(socket_path);
    assert!(
        !client.is_daemon_running(),
        "should report not running when socket doesn't exist"
    );

    tracing::info!("is_daemon_running correctly returns false for nonexistent socket");
}

/// Test that is_daemon_running returns true when socket exists.
#[tokio::test]
#[serial]
async fn test_is_daemon_running_true_when_socket_exists() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let client = DaemonClient::with_socket_path(daemon.socket_path.clone());
    assert!(
        client.is_daemon_running(),
        "should report running when daemon socket exists"
    );

    tracing::info!("is_daemon_running correctly detects running daemon");
}

/// Test that daemon_pid returns None when PID file doesn't exist.
#[tokio::test]
#[serial]
async fn test_daemon_pid_returns_none_when_no_pid_file() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let temp_dir = TempDir::new().expect("create temp dir");
    let socket_path = temp_dir.path().join("no-pid.sock");

    // Create a client that points to a nonexistent PID file
    let mut config = ClientConfig::default().with_socket_path(socket_path);
    config.pid_path = temp_dir.path().join("nonexistent.pid");
    let client = DaemonClient::with_config(config);

    assert_eq!(
        client.daemon_pid(),
        None,
        "should return None when PID file doesn't exist"
    );

    tracing::info!("daemon_pid correctly returns None for missing PID file");
}

/// Test that client can make multiple sequential health checks.
#[tokio::test]
#[serial]
async fn test_multiple_sequential_health_checks() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    // Make 5 sequential health checks
    for i in 0..5 {
        let health = client
            .health()
            .await
            .unwrap_or_else(|e| panic!("health check {i} failed: {e}"));
        assert!(
            health.uptime_secs < 30,
            "uptime should be reasonable at iteration {i}"
        );
    }

    tracing::info!("5 sequential health checks succeeded");
}

/// Test that spawn_wait configuration affects auto-spawn behavior.
///
/// When auto_spawn is disabled, the client should fail quickly regardless
/// of spawn_wait setting.
#[tokio::test]
#[serial]
async fn test_spawn_wait_with_no_auto_spawn() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let temp_dir = TempDir::new().expect("create temp dir");
    let socket_path = temp_dir.path().join("spawn-wait.sock");

    let mut config = ClientConfig::default()
        .with_socket_path(socket_path)
        .without_auto_spawn();
    // Set a long spawn_wait - should not matter with auto_spawn=false
    config.spawn_wait = Duration::from_secs(30);

    let mut client = DaemonClient::with_config(config);

    let start = std::time::Instant::now();
    let result = client.health().await;
    let elapsed = start.elapsed();

    assert!(result.is_err());
    // Should NOT wait 30 seconds - auto_spawn is disabled, so spawn_wait is irrelevant
    assert!(
        elapsed < Duration::from_secs(5),
        "should not honor spawn_wait when auto_spawn is disabled, elapsed: {elapsed:?}"
    );

    tracing::info!(
        elapsed_ms = elapsed.as_millis(),
        "spawn_wait correctly ignored when auto_spawn disabled"
    );
}

// =============================================================================
// Config File and Environment Variable E2E Tests (bd-35ft)
// =============================================================================

/// Test that ResourceConfig loads valid TOML correctly.
#[test]
fn test_resource_config_load_valid_toml() {
    use xf::daemon::ResourceConfig;

    let config_content = r#"
[daemon]
nice_level = 15
memory_limit_mb = 1024
max_threads = 2
idle_timeout_secs = 600
io_priority = "best_effort"
socket_path = "/tmp/test-xf.sock"
"#;

    let mut file = tempfile::NamedTempFile::new().expect("create temp file");
    std::io::Write::write_all(&mut file, config_content.as_bytes()).expect("write config");
    let path = file.path().to_path_buf();

    let config = ResourceConfig::load(Some(&path)).expect("load config");

    assert_eq!(config.nice_level, 15);
    assert_eq!(config.memory_limit_mb, 1024);
    assert_eq!(config.max_threads, 2);
    assert_eq!(config.idle_timeout, Duration::from_secs(600));

    tracing::info!(?config, "Valid TOML config loaded correctly");
}

/// Test that ResourceConfig handles invalid TOML gracefully.
#[test]
fn test_resource_config_load_invalid_toml() {
    use xf::daemon::ResourceConfig;

    let config_content = "this is not valid toml {{{";

    let mut file = tempfile::NamedTempFile::new().expect("create temp file");
    std::io::Write::write_all(&mut file, config_content.as_bytes()).expect("write config");
    let path = file.path().to_path_buf();

    let result = ResourceConfig::load(Some(&path));
    assert!(result.is_err(), "invalid TOML should return an error");

    tracing::info!(
        error = %result.unwrap_err(),
        "Invalid TOML correctly rejected"
    );
}

/// Test that ResourceConfig uses defaults when file doesn't exist.
#[test]
fn test_resource_config_missing_file_uses_defaults() {
    use xf::daemon::ResourceConfig;

    let path = PathBuf::from("/nonexistent/path/config.toml");
    let config = ResourceConfig::load(Some(&path)).expect("should use defaults");

    // Should use defaults
    assert_eq!(config.nice_level, 10);
    assert_eq!(config.memory_limit_mb, 2048);
    assert_eq!(config.idle_timeout, Duration::from_secs(30 * 60));

    tracing::info!("Missing file correctly uses defaults");
}

/// Test that DaemonConfig::load produces valid default config.
#[test]
fn test_daemon_config_load_defaults() {
    use xf::daemon::DaemonConfig;

    let config = DaemonConfig::load(None).expect("load default config");

    assert!(
        config.max_models > 0,
        "max_models should be positive by default"
    );
    assert!(
        config.idle_timeout.as_secs() > 0,
        "idle_timeout should be positive by default"
    );

    tracing::info!(
        max_models = config.max_models,
        idle_timeout_secs = config.idle_timeout.as_secs(),
        socket = %config.socket_path.display(),
        "DaemonConfig defaults loaded"
    );
}

/// Test that DaemonConfig loads resources from a TOML config file.
#[test]
fn test_daemon_config_load_from_toml_file() {
    use xf::daemon::DaemonConfig;

    let config_content = r"
[daemon]
nice_level = 5
memory_limit_mb = 512
max_threads = 1
idle_timeout_secs = 120
";

    let mut file = tempfile::NamedTempFile::new().expect("create temp file");
    std::io::Write::write_all(&mut file, config_content.as_bytes()).expect("write config");
    let path = file.path().to_path_buf();

    let config = DaemonConfig::load(Some(&path)).expect("load config from file");

    assert_eq!(config.resources.nice_level, 5);
    assert_eq!(config.resources.memory_limit_mb, 512);
    assert_eq!(config.resources.max_threads, 1);

    tracing::info!("DaemonConfig loaded from TOML file correctly");
}

/// Test that effective_threads clamps to available CPUs.
#[test]
fn test_effective_threads_clamps_to_cpu_count() {
    use xf::daemon::ResourceConfig;

    let cpus = num_cpus::get();

    // Set max_threads way higher than CPU count
    let config_content = r"
[daemon]
max_threads = 99999
";
    let mut file = tempfile::NamedTempFile::new().expect("create temp file");
    std::io::Write::write_all(&mut file, config_content.as_bytes()).expect("write config");
    let path = file.path().to_path_buf();

    let config = ResourceConfig::load(Some(&path)).expect("load config");

    assert_eq!(
        config.effective_threads(),
        cpus,
        "effective_threads should be clamped to CPU count ({cpus})"
    );

    tracing::info!(
        max_threads = config.max_threads,
        effective = config.effective_threads(),
        cpus,
        "effective_threads correctly clamped"
    );
}

/// Test that daemon uses idle timeout from config.
#[tokio::test]
#[serial]
async fn test_daemon_respects_config_idle_timeout() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    // Spawn daemon with very short idle timeout
    let daemon = DaemonProcess::spawn_with_timeout(3)
        .await
        .expect("spawn daemon with short timeout");

    // Verify daemon is running
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());
    let health = client.health().await.expect("initial health check");
    assert!(health.uptime_secs < 5, "daemon should be freshly started");

    tracing::info!(
        uptime = health.uptime_secs,
        "daemon started with short idle timeout"
    );

    // Note: We don't wait for the idle timeout here because that's already
    // covered by test_idle_timeout_triggers_shutdown. This test just verifies
    // the config value is accepted without error.
}

/// Test that DaemonConfig socket path override works end-to-end.
#[tokio::test]
#[serial]
async fn test_daemon_custom_socket_path() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let temp_dir = TempDir::new().expect("create temp dir");
    let custom_socket = temp_dir.path().join("custom-daemon.sock");

    let xf_binary = find_xf_binary().expect("find xf binary");

    let child = Command::new(&xf_binary)
        .arg("daemon")
        .arg("start")
        .arg("--foreground")
        .arg("--socket")
        .arg(&custom_socket)
        .arg("--idle-timeout")
        .arg("300")
        .env("XF_DAEMON_SOCK", &custom_socket)
        .env("RUST_LOG", "xf=debug")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn daemon");

    // Wait for socket to appear
    wait_for_socket(&custom_socket, Duration::from_secs(10))
        .await
        .expect("custom socket should appear");

    // Connect to the custom socket
    let mut client = DaemonClient::with_socket_path(custom_socket.clone());
    let health = client
        .health()
        .await
        .expect("health check on custom socket");
    assert!(health.uptime_secs < 10);

    tracing::info!(
        socket = %custom_socket.display(),
        uptime = health.uptime_secs,
        "custom socket path works end-to-end"
    );

    // Cleanup: create a wrapper to stop the process
    let mut daemon = DaemonProcess {
        child,
        socket_path: custom_socket,
        pid_path: PathBuf::from("/tmp/nonexistent.pid"),
        _temp_dir: temp_dir,
    };
    let _ = daemon.stop().await;
}

// =============================================================================
// LRU Eviction and Memory Pressure Tests (bd-3k2x)
// =============================================================================

/// Test that a single model loads and appears in status.
#[tokio::test]
#[serial]
async fn test_single_model_loading_and_status() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn_with_max_models(4)
        .await
        .expect("spawn daemon");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    // Load hash embedder via embed request
    let result = client
        .embed(&["test sentence"], Some("hash"), None)
        .await
        .expect("embed with hash");
    assert!(!result.is_empty(), "should return embeddings");
    assert!(!result[0].is_empty(), "embedding should have dimensions");

    // Check status shows the loaded model
    let status = client.status().await.expect("status check");
    assert_eq!(status.models.len(), 1, "should have exactly 1 model loaded");
    assert_eq!(status.models[0].name, "hash-fnv1a-384");
    assert_eq!(status.models[0].model_type, "embedder");
    assert!(
        status.models[0].requests_served >= 1,
        "should have served at least 1 request"
    );

    tracing::info!(
        model = %status.models[0].name,
        requests = status.models[0].requests_served,
        "single model loading verified"
    );
}

/// Test that requests_served counter increments correctly.
#[tokio::test]
#[serial]
async fn test_model_requests_served_counter() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn_with_max_models(4)
        .await
        .expect("spawn daemon");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    let request_count = 5;
    for i in 0..request_count {
        client
            .embed(&[&format!("test {i}")], Some("hash"), None)
            .await
            .unwrap_or_else(|e| panic!("embed request {i} failed: {e}"));
    }

    let status = client.status().await.expect("status check");
    assert_eq!(status.models.len(), 1);
    assert!(
        status.models[0].requests_served >= request_count,
        "expected >= {request_count} requests, got {}",
        status.models[0].requests_served
    );

    tracing::info!(
        requests = status.models[0].requests_served,
        "request counter verified after {request_count} requests"
    );
}

/// Test that overall requests_served on status tracks total requests.
#[tokio::test]
#[serial]
async fn test_total_requests_served_counter() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    // Make several requests (health + embeds)
    let _ = client.health().await.expect("health check");
    for i in 0..3 {
        let _ = client
            .embed(&[&format!("req {i}")], Some("hash"), None)
            .await
            .expect("embed");
    }

    let status = client.status().await.expect("status check");
    // At least 4 requests: 1 health + 3 embeds (status itself counts too)
    assert!(
        status.requests_served >= 4,
        "expected >= 4 total requests served, got {}",
        status.requests_served
    );

    tracing::info!(
        total = status.requests_served,
        "total requests_served counter verified"
    );
}

/// Test that RSS memory reporting returns a reasonable value.
#[tokio::test]
#[serial]
async fn test_status_rss_mb_is_reasonable() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    let status = client.status().await.expect("status check");

    // RSS should be positive on Linux (our CI/test platform)
    #[cfg(target_os = "linux")]
    assert!(
        status.rss_mb > 0.0,
        "RSS should be positive on Linux, got {}",
        status.rss_mb
    );

    // RSS should be reasonable (< 1GB for a daemon that hasn't loaded ML models)
    assert!(
        status.rss_mb < 1024.0,
        "RSS should be under 1GB without ML models, got {} MB",
        status.rss_mb
    );

    tracing::info!(rss_mb = status.rss_mb, "RSS memory reporting verified");
}

/// Test that status shows no models when daemon just started.
#[tokio::test]
#[serial]
async fn test_no_models_loaded_on_fresh_start() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    let status = client.status().await.expect("status check");
    assert!(
        status.models.is_empty(),
        "fresh daemon should have no models loaded, got {}",
        status.models.len()
    );

    tracing::info!("fresh daemon correctly starts with no models");
}

/// Test that max_models=1 limits the loaded model count.
///
/// Since only the hash embedder is guaranteed available without model downloads,
/// this test verifies the max_models argument is accepted and the daemon operates
/// correctly with a restricted model limit.
#[tokio::test]
#[serial]
async fn test_max_models_limits_loaded_count() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn_with_max_models(1)
        .await
        .expect("spawn daemon with max_models=1");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    // Load hash embedder
    client
        .embed(&["test"], Some("hash"), None)
        .await
        .expect("embed with hash");

    let status = client.status().await.expect("status check");
    assert!(
        status.models.len() <= 1,
        "should have at most 1 model loaded with max_models=1, got {}",
        status.models.len()
    );

    tracing::info!(loaded = status.models.len(), "max_models=1 limit honored");
}

/// Test that embedding results are deterministic across multiple calls.
#[tokio::test]
#[serial]
async fn test_hash_embedder_deterministic_results() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    let text = "deterministic test input";
    let result1 = client
        .embed(&[text], Some("hash"), None)
        .await
        .expect("first embed");
    let result2 = client
        .embed(&[text], Some("hash"), None)
        .await
        .expect("second embed");

    assert_eq!(
        result1.len(),
        result2.len(),
        "should return same number of embeddings"
    );
    assert_eq!(
        result1[0].len(),
        result2[0].len(),
        "embeddings should have same dimensions"
    );

    // Compare bitwise for exact equality (hash embedder should be perfectly deterministic)
    for (i, (a, b)) in result1[0].iter().zip(result2[0].iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "embedding dimension {i} should be identical across calls"
        );
    }

    tracing::info!(
        dims = result1[0].len(),
        "hash embedder determinism verified"
    );
}

/// Test batch embedding with multiple texts.
#[tokio::test]
#[serial]
async fn test_batch_embedding() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    let texts = &["first text", "second text", "third text"];
    let results = client
        .embed(texts, Some("hash"), None)
        .await
        .expect("batch embed");

    assert_eq!(
        results.len(),
        texts.len(),
        "should return one embedding per input text"
    );

    // Each embedding should have the same dimension
    let dim = results[0].len();
    for (i, emb) in results.iter().enumerate() {
        assert_eq!(
            emb.len(),
            dim,
            "embedding {i} should have same dimension as first ({dim})"
        );
    }

    // Different inputs should produce different embeddings
    assert_ne!(
        results[0], results[1],
        "different texts should produce different embeddings"
    );

    tracing::info!(count = results.len(), dim, "batch embedding verified");
}

/// Test that in_flight counter is zero when no requests are active.
#[tokio::test]
#[serial]
async fn test_in_flight_zero_when_idle() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    // Do a request first to ensure daemon is warmed up
    let _ = client.health().await.expect("health check");

    // Small delay to let in_flight settle
    sleep(Duration::from_millis(50)).await;

    let status = client.status().await.expect("status check");
    // The status request itself may be in_flight=1, but after response it should be 0
    // We check that it's at most 1 (the status request itself)
    assert!(
        status.in_flight <= 1,
        "in_flight should be 0 or 1 (status request itself), got {}",
        status.in_flight
    );

    tracing::info!(
        in_flight = status.in_flight,
        "in_flight counter is low when idle"
    );
}

// =============================================================================
// Daemon Reranker E2E Tests (bd-2cnh)
// =============================================================================

/// Test that reranking with 'none' reranker returns an error.
///
/// The "none" reranker is a sentinel indicating no reranking should be done.
/// When explicitly requested, the daemon returns an UNKNOWN_MODEL error.
#[tokio::test]
#[serial]
async fn test_rerank_none_reranker_returns_error() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    let result = client
        .rerank("test query", &["doc one", "doc two"], Some("none"))
        .await;

    assert!(result.is_err(), "'none' reranker should return error");
    let err_str = result.unwrap_err().to_string();
    tracing::info!(
        error = err_str.as_str(),
        "'none' reranker correctly rejected"
    );
}

/// Test that reranking with an unknown model returns an error.
#[tokio::test]
#[serial]
async fn test_rerank_unknown_model_returns_error() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    let result = client
        .rerank(
            "machine learning",
            &["doc1", "doc2"],
            Some("totally-fake-reranker-xyz"),
        )
        .await;

    assert!(result.is_err(), "unknown reranker should return error");
    let err_str = result.unwrap_err().to_string();
    tracing::info!(error = err_str.as_str(), "unknown reranker error verified");
}

/// Test rerank with empty documents list.
#[tokio::test]
#[serial]
async fn test_rerank_empty_documents() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    // Empty docs with "none" reranker - should still error on the reranker
    let result = client.rerank("query", &[], Some("none")).await;

    // Expected: error because "none" reranker is not a real reranker
    assert!(
        result.is_err(),
        "empty documents with 'none' reranker should error"
    );

    tracing::info!("empty documents rerank correctly handled");
}

/// Test rerank protocol via raw request (using "none" model to test error path).
#[tokio::test]
#[serial]
#[cfg(unix)]
#[allow(clippy::cast_possible_truncation)]
async fn test_rerank_protocol_error_path() {
    use tokio::net::UnixStream;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut stream = UnixStream::connect(&daemon.socket_path)
        .await
        .expect("connect to socket");

    // Send a rerank request with "none" reranker via raw protocol
    let request = Request::Rerank {
        query: "test query".to_string(),
        documents: vec!["document one".to_string(), "document two".to_string()],
        model: "none".to_string(),
    };

    let envelope = Envelope::from_request(100, &request).expect("create envelope");
    let bytes = rmp_serde::to_vec(&envelope).expect("serialize");

    stream
        .write_u32(bytes.len() as u32)
        .await
        .expect("write length");
    stream.write_all(&bytes).await.expect("write payload");

    // Read response
    let len = stream.read_u32().await.expect("read response length");
    let mut buf = vec![0u8; len as usize];
    stream.read_exact(&mut buf).await.expect("read response");

    let resp_envelope: Envelope = rmp_serde::from_slice(&buf).expect("decode envelope");
    assert_eq!(resp_envelope.id, 100, "response ID should match request");

    let response: Response =
        rmp_serde::from_slice(&resp_envelope.payload).expect("decode response");

    match response {
        Response::Error { code, message } => {
            assert_eq!(
                code,
                error_codes::UNKNOWN_MODEL,
                "expected UNKNOWN_MODEL error for 'none' reranker"
            );
            tracing::info!(
                code,
                message = message.as_str(),
                "rerank 'none' correctly returns UNKNOWN_MODEL error via protocol"
            );
        }
        _ => panic!("expected Error response for 'none' reranker, got {response:?}"),
    }
}

/// Test that daemon remains healthy after reranker errors.
#[tokio::test]
#[serial]
async fn test_daemon_healthy_after_reranker_errors() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    // Trigger multiple reranker errors
    for model in &["none", "fake-model-1", "fake-model-2"] {
        let _ = client.rerank("query", &["doc"], Some(model)).await;
    }

    // Daemon should still be healthy
    let health = client.health().await.expect("health after errors");
    assert!(
        health.uptime_secs < 30,
        "daemon should still be running after errors"
    );

    // Embed should still work
    let embed = client
        .embed(&["still works"], Some("hash"), None)
        .await
        .expect("embed after reranker errors");
    assert_ne!(embed, Vec::<Vec<f32>>::new());

    tracing::info!(
        uptime = health.uptime_secs,
        "daemon remains healthy after reranker errors"
    );
}

/// Omitted model names resolve to installed defaults, including on hosts with
/// only the built-in embedder and reranker. Both requests use the real daemon.
#[tokio::test]
#[serial]
async fn daemon_serves_default_embedding_and_reranking_models() -> anyhow::Result<()> {
    let daemon = DaemonProcess::spawn().await?;
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    let vectors = client.embed(&["example query"], None, None).await?;
    assert_eq!(vectors.len(), 1);
    assert_eq!(vectors[0].len(), 384);
    let scores = client.rerank("example", &["example query", "other"], None).await?;
    assert_eq!(scores.len(), 2);
    assert!(scores.iter().all(|score| score.is_finite()));
    Ok(())
}

// =============================================================================
// MRL Dimension Truncation E2E Tests (bd-ou8b)
// =============================================================================

/// Test that embedding with dims=None returns full native dimensions.
///
/// The hash embedder has a native dimension of 384. Without MRL truncation,
/// the full embedding should be returned.
#[tokio::test]
#[serial]
async fn test_embed_without_dims_returns_full_dimensions() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    let result = client
        .embed(&["test text for full dimensions"], Some("hash"), None)
        .await
        .expect("embed without dims");

    assert_eq!(result.len(), 1);
    // Hash embedder defaults to 384 dimensions
    assert_eq!(
        result[0].len(),
        384,
        "hash embedder should return 384 dimensions by default"
    );

    tracing::info!(
        dims = result[0].len(),
        "full dimensions verified without MRL"
    );
}

/// Test that embedding with dims equal to native dimension succeeds.
///
/// When dims matches the model's native dimension, embeddings are returned
/// without any truncation.
#[tokio::test]
#[serial]
async fn test_embed_dims_equals_native_succeeds() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    // Request exactly the native dimension (384 for hash embedder)
    let result = client
        .embed(&["test text"], Some("hash"), Some(384))
        .await
        .expect("embed with native dims");

    assert_eq!(result.len(), 1);
    assert_eq!(
        result[0].len(),
        384,
        "should return embeddings at native dimension"
    );

    tracing::info!("dims=native (384) correctly returns full embeddings");
}

/// Compare a dimensioned daemon request with vectors used by the local indexer.
#[tokio::test]
#[serial]
async fn test_daemon_hash_matches_local_at_indexed_width() {
    use xf::embedder::Embedder;
    use xf::hash_embedder::HashEmbedder;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    let texts = ["broadband satellite telemetry", "annual earnings forecast"];
    for width in [128, 1024] {
        let vectors = client
            .embed(&texts, Some("hash"), Some(width))
            .await
            .expect("daemon should serve the indexed hash width");
        assert_eq!(
            vectors,
            HashEmbedder::new(width).embed_batch(&texts).unwrap()
        );
    }
}

/// Test dimension truncation via raw protocol.
///
/// Sends an embed request with dims parameter via raw protocol to verify
/// the envelope correctly carries the dims field end-to-end.
#[tokio::test]
#[serial]
#[cfg(unix)]
#[allow(clippy::cast_possible_truncation)]
async fn test_dims_parameter_protocol_roundtrip() {
    use tokio::net::UnixStream;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut stream = UnixStream::connect(&daemon.socket_path)
        .await
        .expect("connect to socket");

    // Send embed request with dims=384 (native, should succeed)
    let request = Request::Embed {
        texts: vec!["protocol test".to_string()],
        model: "hash".to_string(),
        dims: Some(384),
    };

    let envelope = Envelope::from_request(200, &request).expect("create envelope");
    let bytes = rmp_serde::to_vec(&envelope).expect("serialize");

    stream
        .write_u32(bytes.len() as u32)
        .await
        .expect("write length");
    stream.write_all(&bytes).await.expect("write payload");

    let len = stream.read_u32().await.expect("read response length");
    let mut buf = vec![0u8; len as usize];
    stream.read_exact(&mut buf).await.expect("read response");

    let resp_envelope: Envelope = rmp_serde::from_slice(&buf).expect("decode envelope");
    assert_eq!(resp_envelope.id, 200);

    let response: Response =
        rmp_serde::from_slice(&resp_envelope.payload).expect("decode response");

    match response {
        Response::Embeddings { vectors } => {
            assert_eq!(vectors.len(), 1);
            assert_eq!(vectors[0].len(), 384);
            tracing::info!("dims=384 protocol roundtrip succeeded");
        }
        Response::Error { code, message } => {
            panic!("unexpected error {code}: {message}");
        }
        _ => panic!("unexpected response: {response:?}"),
    }
}

/// Unsupported hash widths receive a protocol error identifying the bad width.
#[tokio::test]
#[serial]
#[cfg(unix)]
#[allow(clippy::cast_possible_truncation)]
async fn test_unsupported_hash_width_error_message() {
    use tokio::net::UnixStream;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");

    let mut stream = UnixStream::connect(&daemon.socket_path)
        .await
        .expect("connect to socket");

    let request = Request::Embed {
        texts: vec!["test".to_string()],
        model: "hash".to_string(),
        dims: Some(127),
    };

    let envelope = Envelope::from_request(201, &request).expect("create envelope");
    let bytes = rmp_serde::to_vec(&envelope).expect("serialize");

    stream
        .write_u32(bytes.len() as u32)
        .await
        .expect("write length");
    stream.write_all(&bytes).await.expect("write payload");

    let len = stream.read_u32().await.expect("read response length");
    let mut buf = vec![0u8; len as usize];
    stream.read_exact(&mut buf).await.expect("read response");

    let resp_envelope: Envelope = rmp_serde::from_slice(&buf).expect("decode envelope");
    let response: Response =
        rmp_serde::from_slice(&resp_envelope.payload).expect("decode response");

    match response {
        Response::Error { code, message } => {
            assert_eq!(code, error_codes::INVALID_REQUEST);
            assert!(
                message.contains("127"),
                "missing requested width: {message}"
            );
        }
        _ => panic!("expected Error response, got {response:?}"),
    }
}

/// Test that the daemon remains functional after rejecting unsupported widths.
#[tokio::test]
#[serial]
async fn test_daemon_healthy_after_dimension_errors() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    for dims in [0, 127] {
        assert!(
            client
                .embed(&["test"], Some("hash"), Some(dims))
                .await
                .is_err()
        );
    }

    // Daemon should still be healthy and serving valid requests
    let health = client.health().await.expect("health after MRL errors");
    assert!(health.uptime_secs < 30);

    let embed = client
        .embed(&["still works"], Some("hash"), None)
        .await
        .expect("embed after MRL errors");
    assert_eq!(embed[0].len(), 384);

    tracing::info!(
        uptime = health.uptime_secs,
        "daemon healthy after MRL truncation errors"
    );
}

/// Test batch embedding with dims parameter (native dims).
#[tokio::test]
#[serial]
async fn test_batch_embed_with_native_dims() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let daemon = DaemonProcess::spawn().await.expect("spawn daemon");
    let mut client = DaemonClient::with_socket_path(daemon.socket_path.clone());

    let texts = &["text one", "text two", "text three"];
    let result = client
        .embed(texts, Some("hash"), Some(384))
        .await
        .expect("batch embed with native dims");

    assert_eq!(result.len(), 3, "should return 3 embeddings");
    for (i, emb) in result.iter().enumerate() {
        assert_eq!(emb.len(), 384, "embedding {i} should have 384 dims");
    }

    tracing::info!("batch embed with native dims verified");
}

/// Verify background `xf daemon start --config <path>` forwards `--config` to the child
/// and honors both `daemon.toml` `idle_timeout_secs` and `XF_DAEMON_TIMEOUT` when
/// `--idle-timeout` is omitted on the CLI (bd-dg1s).
#[tokio::test]
#[serial]
async fn test_daemon_start_background_forwards_config_and_honors_env_timeout() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("xf=debug,daemon_e2e=debug")
        .try_init();

    let xf_binary = find_xf_binary().expect("find xf binary");

    // Part A: Background spawn with --config only (no --socket, no --idle-timeout)
    let temp_dir = tempfile::tempdir_in("/tmp").expect("create /tmp tempdir");
    let sock_a = temp_dir.path().join("bg-config.sock");
    let toml_path = temp_dir.path().join("daemon.toml");
    std::fs::write(
        &toml_path,
        format!(
            "[daemon]\nidle_timeout_secs = 2\nsocket_path = \"{}\"\n",
            sock_a.display()
        ),
    )
    .expect("write daemon.toml");

    let status = Command::new(&xf_binary)
        .args(["daemon", "start", "--config"])
        .arg(&toml_path)
        .env_remove("XF_DAEMON_TIMEOUT")
        .env_remove("XF_DAEMON_SOCK")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .status()
        .expect("spawn background daemon with --config");
    assert!(status.success(), "background daemon start should succeed");

    // Child must bind the socket from daemon.toml
    wait_for_socket(&sock_a, Duration::from_secs(10))
        .await
        .expect("background daemon should bind socket from forwarded --config");

    let mut client_a = DaemonClient::with_config(
        ClientConfig::default()
            .with_socket_path(sock_a.clone())
            .without_auto_spawn(),
    );
    let health_a = client_a.health().await.expect("health on --config socket");
    assert!(health_a.uptime_secs < 10);

    // Wait for the 2s idle_timeout_secs from daemon.toml to shut the child down cleanly
    let deadline = tokio::time::Instant::now() + Duration::from_secs(8);
    while sock_a.exists() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(
        !sock_a.exists(),
        "background daemon should honor idle_timeout_secs = 2 from daemon.toml and remove socket"
    );

    // Part B: Foreground start honoring XF_DAEMON_TIMEOUT without --idle-timeout
    let sock_b = temp_dir.path().join("env-timeout.sock");
    let mut child_b = Command::new(&xf_binary)
        .args(["daemon", "start", "--foreground", "--socket"])
        .arg(&sock_b)
        .env("XF_DAEMON_TIMEOUT", "2")
        .env_remove("XF_DAEMON_SOCK")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn daemon with XF_DAEMON_TIMEOUT");

    wait_for_socket(&sock_b, Duration::from_secs(10))
        .await
        .expect("socket should appear for XF_DAEMON_TIMEOUT daemon");

    let mut client_b = DaemonClient::with_config(
        ClientConfig::default()
            .with_socket_path(sock_b.clone())
            .without_auto_spawn(),
    );
    let _ = client_b
        .health()
        .await
        .expect("health on env-timeout socket");

    let deadline_b = tokio::time::Instant::now() + Duration::from_secs(8);
    let mut exit_status = None;
    while tokio::time::Instant::now() < deadline_b {
        if let Ok(Some(st)) = child_b.try_wait() {
            exit_status = Some(st);
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    if exit_status.is_none() {
        let _ = child_b.kill();
    }
    let final_status = exit_status.unwrap_or_else(|| child_b.wait().expect("wait child_b"));
    assert!(
        exit_status.is_some() && final_status.success(),
        "daemon should honor XF_DAEMON_TIMEOUT=2 when --idle-timeout is omitted (status={final_status:?})"
    );
}
