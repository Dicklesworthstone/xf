//! Daemon client for communicating with the model daemon.
//!
//! The client handles:
//! - Connection to existing daemon
//! - Auto-spawning daemon if not running
//! - Retry with exponential backoff
//! - Fallback to direct inference on failure

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(unix)]
use tokio::io::{AsyncReadExt, AsyncWriteExt};
#[cfg(unix)]
use tokio::net::UnixStream;

use super::protocol::{Envelope, MAX_FRAME_BYTES, PROTOCOL_VERSION, Request, Response};

/// Job paths cross a process boundary. Resolve relative paths while they
/// still refer to the submitting client's working directory.
fn job_path(path: &str) -> anyhow::Result<String> {
    let absolute = std::path::absolute(path)?;
    absolute
        .into_os_string()
        .into_string()
        .map_err(|_| anyhow::anyhow!("Embedding job path is not valid UTF-8"))
}

/// The daemon rejected an invalid job before registration.
#[derive(Debug, thiserror::Error)]
#[error("Invalid embedding job: {0}")]
pub struct InvalidEmbeddingJob(String);

/// A mutating request was sent, but its result could not be confirmed.
#[derive(Debug, thiserror::Error)]
#[error("The daemon may have applied the request. Check `xf daemon status` before retrying")]
pub struct UnconfirmedDaemonRequest;

/// Client configuration.
#[derive(Debug, Clone)]
pub struct ClientConfig {
    /// Path to the daemon socket.
    pub socket_path: PathBuf,
    /// Path to the daemon PID file.
    pub pid_path: PathBuf,
    /// Timeout for connecting to the daemon.
    pub connect_timeout: Duration,
    /// Time allowed per connected attempt to write the request and receive its reply.
    pub request_timeout: Duration,
    /// Maximum number of retry attempts.
    pub max_retries: u8,
    /// Whether to auto-spawn the daemon if not running.
    pub auto_spawn: bool,
    /// Time to wait for daemon to start after spawning.
    pub spawn_wait: Duration,
}

impl Default for ClientConfig {
    fn default() -> Self {
        let mut paths = super::DaemonConfig::default();
        if let Some(socket) = super::resource::socket_env(|key| std::env::var_os(key)) {
            paths.set_socket_path(PathBuf::from(socket));
        }
        Self {
            socket_path: paths.socket_path,
            pid_path: paths.pid_path,
            connect_timeout: Duration::from_secs(2),
            request_timeout: Duration::from_secs(30),
            max_retries: 3,
            auto_spawn: true,
            spawn_wait: Duration::from_secs(5),
        }
    }
}

impl ClientConfig {
    /// Load the same socket and PID paths used by daemon startup.
    ///
    /// # Errors
    /// Returns an error if the daemon configuration cannot be read or parsed.
    pub fn load() -> anyhow::Result<Self> {
        let paths = super::DaemonConfig::load(None)?;
        Ok(Self {
            socket_path: paths.socket_path,
            pid_path: paths.pid_path,
            ..Self::default()
        })
    }

    /// Create config with custom socket path.
    #[must_use]
    pub fn with_socket_path(mut self, path: PathBuf) -> Self {
        if self.pid_path == super::DaemonConfig::pid_path_for_socket(&self.socket_path) {
            self.pid_path = super::DaemonConfig::pid_path_for_socket(&path);
        }
        self.socket_path = path;
        self
    }

    /// Disable auto-spawn.
    #[must_use]
    pub const fn without_auto_spawn(mut self) -> Self {
        self.auto_spawn = false;
        self
    }
}

/// Daemon client for sending requests to the model daemon.
pub struct DaemonClient {
    config: ClientConfig,
    /// Whether InferenceMode can replace this client with a local embedder.
    allow_local_fallback: bool,
    /// Next request ID.
    next_id: u64,
}

impl DaemonClient {
    /// Create a new client with default configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(ClientConfig::default())
    }

    /// Create a new client with custom configuration.
    #[must_use]
    pub const fn with_config(config: ClientConfig) -> Self {
        Self {
            config,
            allow_local_fallback: true,
            next_id: 1,
        }
    }

    /// Select the configured endpoint for required or opportunistic inference.
    ///
    /// # Errors
    /// Returns a configuration error when the caller requires daemon inference.
    pub fn for_inference(required: bool) -> anyhow::Result<Option<Self>> {
        match ClientConfig::load() {
            Ok(config) if required => Ok(Some(Self::with_config(config))),
            Ok(config) => {
                let client = Self::with_config(config.without_auto_spawn());
                Ok(client.is_daemon_running().then_some(client))
            }
            Err(error) if required => Err(error),
            Err(error) => {
                tracing::warn!(%error, "Daemon configuration unavailable; using local inference");
                Ok(None)
            }
        }
    }

    /// Create a client with a specific socket path.
    #[must_use]
    pub fn with_socket_path(socket_path: PathBuf) -> Self {
        Self::with_config(ClientConfig::default().with_socket_path(socket_path))
    }

    /// Check if the daemon is running.
    #[cfg(unix)]
    #[must_use]
    pub fn is_daemon_running(&self) -> bool {
        self.config.socket_path.exists()
    }

    #[cfg(not(unix))]
    #[must_use]
    pub fn is_daemon_running(&self) -> bool {
        false
    }

    /// Get the daemon PID if running.
    #[must_use]
    pub fn daemon_pid(&self) -> Option<u32> {
        std::fs::read_to_string(&self.config.pid_path)
            .ok()
            .and_then(|s| s.trim().parse().ok())
    }

    /// Connect to the daemon, optionally spawning it if not running.
    ///
    /// # Errors
    /// Returns an error if connection fails and auto-spawn is disabled or fails.
    #[cfg(unix)]
    pub async fn connect(&self) -> anyhow::Result<UnixStream> {
        // Try to connect directly first
        match tokio::time::timeout(
            self.config.connect_timeout,
            UnixStream::connect(&self.config.socket_path),
        )
        .await
        {
            Ok(Ok(stream)) => return Ok(stream),
            Ok(Err(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                // Socket doesn't exist - daemon not running
                if !self.config.auto_spawn {
                    return Err(
                        anyhow::Error::new(e).context("daemon not running and auto-spawn disabled")
                    );
                }
            }
            Ok(Err(e)) if e.kind() == std::io::ErrorKind::ConnectionRefused => {
                // Stale socket - daemon crashed
                if !self.config.auto_spawn {
                    return Err(anyhow::Error::new(e)
                        .context("daemon not responding and auto-spawn disabled"));
                }
            }
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => anyhow::bail!("connection timeout"),
        }

        // Spawn daemon
        self.spawn_daemon()?;

        // Wait for socket to appear with backoff
        let start = Instant::now();
        let mut delay = Duration::from_millis(50);

        while start.elapsed() < self.config.spawn_wait {
            tokio::time::sleep(delay).await;

            match UnixStream::connect(&self.config.socket_path).await {
                Ok(stream) => return Ok(stream),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    // Socket not ready yet, continue waiting
                    delay = (delay * 2).min(Duration::from_millis(500));
                }
                Err(e) => {
                    tracing::warn!(error = %e, "connect attempt failed");
                    delay = (delay * 2).min(Duration::from_millis(500));
                }
            }
        }

        anyhow::bail!("daemon failed to start within {:?}", self.config.spawn_wait)
    }

    #[cfg(not(unix))]
    pub async fn connect(&self) -> anyhow::Result<()> {
        anyhow::bail!("daemon client not supported on this platform")
    }

    /// Spawn the daemon process.
    fn spawn_daemon(&self) -> anyhow::Result<()> {
        tracing::info!(
            socket = %self.config.socket_path.display(),
            "spawning daemon"
        );

        // Get the path to the current executable
        let exe = std::env::current_exe()?;

        // Spawn the daemon as a background process
        // Pass the socket path to ensure daemon listens on the same socket client expects
        let child = Command::new(&exe)
            .args(["daemon", "start"])
            .env("XF_DAEMON_SOCKET", &self.config.socket_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;

        tracing::info!(pid = child.id(), "daemon process spawned");
        Ok(())
    }

    /// Send a request to the daemon and receive a response.
    ///
    /// # Errors
    /// Returns an error if the request fails after all retries.
    #[cfg(unix)]
    #[allow(clippy::cast_possible_truncation)]
    pub async fn send(&mut self, request: Request) -> anyhow::Result<Response> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let envelope = Envelope::from_request(id, &request)?;
        let version = envelope.version;
        let bytes = rmp_serde::to_vec(&envelope)?;
        drop(envelope);
        anyhow::ensure!(
            bytes.len() <= MAX_FRAME_BYTES,
            "daemon request is {} bytes; maximum frame size is {MAX_FRAME_BYTES}",
            bytes.len()
        );
        let mut last_error = None;
        let mut delay = Duration::from_millis(50);

        for attempt in 0..=self.config.max_retries {
            if attempt > 0 {
                tracing::debug!(attempt, "retrying request");
                tokio::time::sleep(delay).await;
                delay *= 2;
            }

            match self.try_send(&request, id, version, &bytes).await {
                Ok(response) => return Ok(response),
                Err(e) if e.is::<UnconfirmedDaemonRequest>() => return Err(e),
                Err(e) => {
                    tracing::warn!(attempt, error = %e, "request failed");
                    last_error = Some(e);
                }
            }
        }

        Err(last_error.unwrap_or_else(|| anyhow::anyhow!("request failed")))
    }

    #[cfg(not(unix))]
    pub async fn send(&mut self, _request: Request) -> anyhow::Result<Response> {
        anyhow::bail!("daemon client not supported on this platform")
    }

    /// Try to send a request once.
    #[cfg(unix)]
    async fn try_send(
        &self,
        request: &Request,
        id: u64,
        version: u8,
        bytes: &[u8],
    ) -> anyhow::Result<Response> {
        let mut stream = self.connect().await?;
        let len = u32::try_from(bytes.len())?;
        let mut sent = false;
        let reply = tokio::time::timeout(self.config.request_timeout, async {
            stream.write_u32(len).await?;
            stream.write_all(bytes).await?;
            sent = true;
            Self::read_response(&mut stream, id, version).await
        })
        .await
        .unwrap_or_else(|_| Err(anyhow::anyhow!("daemon request timeout")));

        // The daemon dispatches only complete frames. After this write, a lost
        // acknowledgement must not replay a mutation or trigger local fallback.
        if !sent {
            return reply;
        }
        match request {
            Request::SubmitEmbeddingJob { .. }
            | Request::SubmitEmbeddingJobWithDimensions { .. }
            | Request::CancelEmbeddingJob { .. }
            | Request::Shutdown => reply.map_err(|error| error.context(UnconfirmedDaemonRequest)),
            Request::Health
            | Request::Status
            | Request::Embed { .. }
            | Request::Rerank { .. }
            | Request::EmbeddingJobStatus { .. } => reply,
        }
    }

    #[cfg(unix)]
    async fn read_response(
        stream: &mut UnixStream,
        id: u64,
        version: u8,
    ) -> anyhow::Result<Response> {
        let resp_len = stream.read_u32().await? as usize;

        if resp_len > MAX_FRAME_BYTES {
            anyhow::bail!("response too large: {resp_len} bytes");
        }

        let mut resp_buf = vec![0u8; resp_len];
        stream.read_exact(&mut resp_buf).await?;

        // Decode response envelope
        let resp_envelope: Envelope = rmp_serde::from_slice(&resp_buf)?;

        let base_frame = version == super::protocol::DIMENSIONED_JOB_VERSION
            && resp_envelope.version == PROTOCOL_VERSION;
        if resp_envelope.version != version && !base_frame {
            anyhow::bail!(
                "protocol version mismatch: got {}, expected {version}; \
                 stop the daemon with its original xf binary, then start it with the current binary",
                resp_envelope.version
            );
        }
        let response = resp_envelope.to_response()?;
        // A v2 server rejects the v3 frame before decoding the mutation. A
        // saturated server can also reject before it has read any frame.
        anyhow::ensure!(
            !base_frame
                || matches!(
                    response,
                    Response::Error {
                        code: super::protocol::error_codes::VERSION_MISMATCH
                            | super::protocol::error_codes::OVERLOADED,
                        ..
                    }
                ),
            "Unexpected v2 reply to explicit-dimension submission"
        );
        // An overloaded daemon rejects the connection before reading its request ID.
        let rejected_at_accept = resp_envelope.id == 0
            && matches!(
                response,
                Response::Error {
                    code: super::protocol::error_codes::OVERLOADED,
                    ..
                }
            );
        anyhow::ensure!(
            resp_envelope.id == id || rejected_at_accept,
            "response ID mismatch: got {}, expected {id}",
            resp_envelope.id
        );
        Ok(response)
    }

    // High-level API methods

    /// Send a health check request.
    ///
    /// # Errors
    /// Returns an error if the request fails.
    pub async fn health(&mut self) -> anyhow::Result<HealthInfo> {
        match self.send(Request::Health).await? {
            Response::Health {
                uptime_secs,
                models_loaded,
            } => Ok(HealthInfo {
                uptime_secs,
                models_loaded,
            }),
            Response::Error { code, message } => {
                anyhow::bail!("daemon error {code}: {message}")
            }
            other => anyhow::bail!("unexpected response: {other:?}"),
        }
    }

    /// Embed texts using the daemon.
    ///
    /// # Errors
    /// Returns an error if embedding fails.
    pub async fn embed(
        &mut self,
        texts: &[&str],
        model: Option<&str>,
        dims: Option<usize>,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let request = Request::Embed {
            texts: texts.iter().map(|s| (*s).to_string()).collect(),
            model: model.unwrap_or("default").to_string(),
            dims,
        };

        match self.send(request).await? {
            Response::Embeddings { vectors } => Ok(vectors),
            Response::Error { code, message } => {
                anyhow::bail!("embedding error {code}: {message}")
            }
            other => anyhow::bail!("unexpected response: {other:?}"),
        }
    }

    /// Rerank documents using the daemon.
    ///
    /// # Errors
    /// Returns an error if reranking fails.
    pub async fn rerank(
        &mut self,
        query: &str,
        mut documents: &[&str],
        model: Option<&str>,
    ) -> anyhow::Result<Vec<f32>> {
        let model = model.unwrap_or("default");
        let mut all_scores = Vec::with_capacity(documents.len());
        loop {
            let size = rerank_batch_size(query, model, documents);
            let (batch, rest) = documents.split_at(size);
            if let [doc] = batch {
                anyhow::ensure!(
                    query.len().saturating_add(model.len()).saturating_add(doc.len())
                        <= MAX_FRAME_BYTES,
                    "query and document exceed the daemon's {MAX_FRAME_BYTES}-byte frame limit"
                );
            }
            let request = Request::Rerank {
                query: query.to_owned(),
                documents: batch.iter().map(|s| (*s).to_owned()).collect(),
                model: model.to_owned(),
            };
            match self.send(request).await? {
                Response::Scores { scores } => {
                    anyhow::ensure!(
                        scores.len() == size,
                        "reranker returned {} scores, expected {size}",
                        scores.len()
                    );
                    anyhow::ensure!(
                        scores.iter().all(|score| score.is_finite()),
                        "reranker returned non-finite scores"
                    );
                    all_scores.extend(scores);
                }
                Response::Error { code, message } => {
                    anyhow::bail!("rerank error {code}: {message}");
                }
                other => anyhow::bail!("unexpected response: {other:?}"),
            }
            if rest.is_empty() {
                return Ok(all_scores);
            }
            documents = rest;
        }
    }

    /// Get daemon status.
    ///
    /// # Errors
    /// Returns an error if the request fails.
    pub async fn status(&mut self) -> anyhow::Result<StatusInfo> {
        match self.send(Request::Status).await? {
            Response::Status {
                uptime_secs,
                models,
                rss_mb,
                requests_served,
                in_flight,
                queue_len,
            } => Ok(StatusInfo {
                uptime_secs,
                models,
                rss_mb,
                requests_served,
                in_flight,
                queue_len,
            }),
            Response::Error { code, message } => {
                anyhow::bail!("status error {code}: {message}")
            }
            other => anyhow::bail!("unexpected response: {other:?}"),
        }
    }

    /// Request daemon shutdown.
    ///
    /// # Errors
    /// Returns an error if the request fails.
    pub async fn shutdown(&mut self) -> anyhow::Result<bool> {
        match self.send(Request::Shutdown).await? {
            Response::Shutdown { ok } => Ok(ok),
            Response::Error { code, message } => {
                anyhow::bail!("shutdown error {code}: {message}")
            }
            other => {
                Err(anyhow::anyhow!("unexpected response: {other:?}")
                    .context(UnconfirmedDaemonRequest))
            }
        }
    }

    /// Submit a background embedding job.
    ///
    /// # Errors
    /// Returns an error if the request fails.
    pub async fn submit_embedding_job(
        &mut self,
        db_path: &str,
        index_path: &str,
        two_tier: bool,
        fast_model: Option<String>,
        quality_model: Option<String>,
    ) -> anyhow::Result<EmbeddingJobSubmitResult> {
        self.submit_embedding_job_with_dimensions(
            db_path,
            index_path,
            two_tier,
            fast_model,
            quality_model,
            None,
        )
        .await
    }

    /// Submit an embedding job with an optional output width.
    ///
    /// # Errors
    /// Returns an error when the daemon cannot accept or confirm the submission.
    pub async fn submit_embedding_job_with_dimensions(
        &mut self,
        db_path: &str,
        index_path: &str,
        two_tier: bool,
        fast_model: Option<String>,
        quality_model: Option<String>,
        dimensions: Option<usize>,
    ) -> anyhow::Result<EmbeddingJobSubmitResult> {
        let db_path = job_path(db_path)?;
        let index_path = job_path(index_path)?;
        let request = if let Some(dimensions) = dimensions {
            Request::SubmitEmbeddingJobWithDimensions {
                job: super::protocol::EmbeddingJobConfig {
                    db_path: db_path.into(),
                    index_path: index_path.into(),
                    two_tier,
                    fast_model,
                    quality_model,
                },
                dimensions,
            }
        } else {
            Request::SubmitEmbeddingJob {
                db_path,
                index_path,
                model_id: if two_tier { "two_tier" } else { "default" }.to_string(),
                two_tier,
                fast_model,
                quality_model,
            }
        };

        match self.send(request).await? {
            Response::JobSubmitted {
                job_id,
                estimated_docs,
            } => Ok(EmbeddingJobSubmitResult {
                job_id,
                estimated_docs,
            }),
            Response::Error {
                code: super::protocol::error_codes::INVALID_REQUEST,
                message,
            } if dimensions.is_some() => Err(InvalidEmbeddingJob(message).into()),
            Response::Error { code, message } => {
                anyhow::bail!("job submit error {code}: {message}")
            }
            other => {
                Err(anyhow::anyhow!("unexpected response: {other:?}")
                    .context(UnconfirmedDaemonRequest))
            }
        }
    }

    /// Get embedding job status.
    ///
    /// # Errors
    /// Returns an error if the request fails.
    pub async fn embedding_job_status(
        &mut self,
        db_path: Option<&str>,
    ) -> anyhow::Result<Vec<super::protocol::EmbeddingJobInfo>> {
        let request = Request::EmbeddingJobStatus {
            db_path: db_path.map(job_path).transpose()?,
        };

        match self.send(request).await? {
            Response::JobStatus { jobs } => Ok(jobs),
            Response::Error { code, message } => {
                anyhow::bail!("job status error {code}: {message}")
            }
            other => anyhow::bail!("unexpected response: {other:?}"),
        }
    }

    /// Cancel embedding jobs.
    ///
    /// # Errors
    /// Returns an error if the request fails.
    pub async fn cancel_embedding_job(
        &mut self,
        db_path: &str,
        model_id: Option<&str>,
    ) -> anyhow::Result<usize> {
        let request = Request::CancelEmbeddingJob {
            db_path: job_path(db_path)?,
            model_id: model_id.map(str::to_string),
        };

        match self.send(request).await? {
            Response::JobCancelled { cancelled_count } => Ok(cancelled_count),
            Response::Error { code, message } => {
                anyhow::bail!("job cancel error {code}: {message}")
            }
            other => {
                Err(anyhow::anyhow!("unexpected response: {other:?}")
                    .context(UnconfirmedDaemonRequest))
            }
        }
    }
}

/// The envelope's byte array uses at most two wire bytes per payload byte.
fn rerank_batch_size(query: &str, model: &str, docs: &[&str]) -> usize {
    // Reserve the envelope, enum tag, array headers and request ID. A string
    // length header takes at most five payload bytes, as does one f32 score.
    let mut budget = (MAX_FRAME_BYTES / 2 - 64)
        .saturating_sub(query.len())
        .saturating_sub(model.len());
    for (i, doc) in docs.iter().enumerate() {
        let Some(left) = budget.checked_sub(doc.len().saturating_add(5)) else {
            // A lone ASCII document can use almost the entire frame. Let
            // send() check the actual serialized length in that case.
            return i.max(1);
        };
        budget = left;
    }
    docs.len()
}

/// Result of submitting an embedding job.
#[derive(Debug, Clone)]
pub struct EmbeddingJobSubmitResult {
    /// Job ID assigned by the daemon.
    pub job_id: i64,
    /// Estimated number of documents to embed.
    pub estimated_docs: i64,
}

impl Default for DaemonClient {
    fn default() -> Self {
        Self::new()
    }
}

/// Health check response info.
#[derive(Debug, Clone, serde::Serialize)]
pub struct HealthInfo {
    /// Daemon uptime in seconds.
    pub uptime_secs: u64,
    /// Number of models currently loaded.
    pub models_loaded: usize,
}

/// Status response info.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StatusInfo {
    /// Daemon uptime in seconds.
    pub uptime_secs: u64,
    /// Loaded models.
    pub models: Vec<super::protocol::LoadedModelInfo>,
    /// Resident set size in MB.
    pub rss_mb: f64,
    /// Total requests served.
    pub requests_served: u64,
    /// Requests currently in flight.
    pub in_flight: usize,
    /// Requests in queue.
    pub queue_len: usize,
}

/// Inference mode that can fall back from daemon to direct.
pub enum InferenceMode {
    /// Using the daemon for inference.
    Daemon(DaemonClient),
    /// Direct in-process inference (fallback).
    Direct(Box<dyn crate::embedder::Embedder>),
}

impl InferenceMode {
    /// Create a new inference mode, preferring daemon.
    #[must_use]
    pub fn new() -> Self {
        Self::Daemon(DaemonClient::new())
    }

    /// Create daemon-only mode (no fallback).
    #[must_use]
    pub fn daemon_only() -> Self {
        Self::Daemon(DaemonClient {
            allow_local_fallback: false,
            ..DaemonClient::with_config(ClientConfig::default().without_auto_spawn())
        })
    }

    /// Create direct-only mode.
    #[must_use]
    pub fn direct(embedder: Box<dyn crate::embedder::Embedder>) -> Self {
        Self::Direct(embedder)
    }

    /// Embed texts, falling back to direct inference on daemon failure.
    ///
    /// # Errors
    /// Returns daemon errors in daemon-only mode, or a local error if fallback fails.
    pub async fn embed(&mut self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
        match self {
            Self::Daemon(client) => match client.embed(texts, None, None).await {
                Ok(vectors) => Ok(vectors),
                Err(error) if !client.allow_local_fallback => Err(error),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "daemon embed failed, upgrading to direct in-process fallback"
                    );
                    let embedder = crate::model_registry::ModelRegistry::new()
                        .cached_embedder_by_name(super::models::default_embedder_name())
                        .unwrap_or_else(|_| Box::new(crate::hash_embedder::HashEmbedder::default()));
                    let vectors = embedder.embed_batch(texts)?;
                    *self = Self::Direct(embedder);
                    Ok(vectors)
                }
            },
            Self::Direct(embedder) => embedder.embed_batch(texts).map_err(Into::into),
        }
    }
}

impl Default for InferenceMode {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[tokio::test]
    async fn request_timeout_covers_blocked_writes_and_preserves_delivery_state()
    -> anyhow::Result<()> {
        let dir = tempfile::tempdir_in("/tmp")?;
        let socket = dir.path().join("stalled.sock");
        let listener = tokio::net::UnixListener::bind(&socket)?;
        let mut client = DaemonClient::with_config(ClientConfig {
            request_timeout: Duration::from_millis(50),
            max_retries: 0,
            ..ClientConfig::default()
                .with_socket_path(socket)
                .without_auto_spawn()
        });

        // Hold the accepted socket open without draining it. This frame is
        // within the protocol limit but much larger than a Unix socket buffer.
        let request = Request::CancelEmbeddingJob {
            db_path: "x".repeat(4 * 1024 * 1024),
            model_id: None,
        };
        let (accepted, result) = tokio::join!(
            listener.accept(),
            tokio::time::timeout(Duration::from_secs(5), client.send(request)),
        );
        let error = result?.expect_err("blocked frame write must time out");
        assert!(error.to_string().contains("daemon request timeout"));
        assert!(!error.is::<UnconfirmedDaemonRequest>());
        let (mut stream, _) = accepted?;
        let frame_len = stream.read_u32().await? as usize;
        let received = stream.read_to_end(&mut Vec::new()).await?;
        assert!(received < frame_len);

        // A complete mutation with a stalled acknowledgement is ambiguous.
        let (accepted, result) = tokio::join!(listener.accept(), client.shutdown());
        let (mut stream, _) = accepted?;
        let mut frame = vec![0; stream.read_u32().await? as usize];
        stream.read_exact(&mut frame).await?;
        let envelope: Envelope = rmp_serde::from_slice(&frame)?;
        assert!(matches!(envelope.to_request()?, Request::Shutdown));
        assert!(result.unwrap_err().is::<UnconfirmedDaemonRequest>());
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn legacy_daemon_embeddings_are_rejected() -> anyhow::Result<()> {
        let dir = tempfile::tempdir_in("/tmp")?;
        let socket = dir.path().join("legacy-daemon.sock");
        let listener = tokio::net::UnixListener::bind(&socket)?;
        let mut client = DaemonClient::with_config(ClientConfig {
            max_retries: 0,
            request_timeout: Duration::from_secs(1),
            ..ClientConfig::default()
                .with_socket_path(socket)
                .without_auto_spawn()
        });
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await?;
            let mut bytes = vec![0; stream.read_u32().await? as usize];
            stream.read_exact(&mut bytes).await?;
            let request: Envelope = rmp_serde::from_slice(&bytes)?;
            assert_eq!(request.version, PROTOCOL_VERSION);
            assert!(matches!(request.to_request()?, Request::Embed { .. }));

            // Valid dimensions and finite unit vectors cannot establish whether
            // an old backend used the current normalization semantics.
            let mut response = Envelope::from_response(
                request.id,
                &Response::Embeddings {
                    vectors: vec![vec![0.6, 0.8]],
                },
            )?;
            response.version = 1;
            let bytes = rmp_serde::to_vec(&response)?;
            stream.write_u32(u32::try_from(bytes.len())?).await?;
            stream.write_all(&bytes).await?;
            anyhow::Ok(())
        });

        let error = client
            .embed(
                &["search_query: rust"],
                Some("nomic-embed-text-v1.5"),
                Some(2),
            )
            .await
            .expect_err("legacy vectors must not enter the current embedding space");
        assert!(
            error
                .to_string()
                .contains("protocol version mismatch: got 1")
        );
        assert!(error.to_string().contains("original xf binary"));
        server.await??;
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn legacy_daemon_can_definitively_reject_a_dimensioned_submission() -> anyhow::Result<()>
    {
        use super::super::protocol::{DIMENSIONED_JOB_VERSION, error_codes};
        for (reply, accepted) in [
            (
                Response::error(error_codes::VERSION_MISMATCH, "v2 only"),
                true,
            ),
            (
                Response::JobSubmitted {
                    job_id: 7,
                    estimated_docs: 9,
                },
                false,
            ),
        ] {
            // A v2 refusal is conclusive. A v2 success cannot certify that
            // the worker understood the requested width.
            let (mut client, mut server) = UnixStream::pair()?;
            let bytes = rmp_serde::to_vec(&Envelope::from_response(42, &reply)?)?;
            server.write_u32(u32::try_from(bytes.len())?).await?;
            server.write_all(&bytes).await?;
            let result =
                DaemonClient::read_response(&mut client, 42, DIMENSIONED_JOB_VERSION).await;
            if accepted {
                assert!(matches!(
                    result?,
                    Response::Error {
                        code: error_codes::VERSION_MISMATCH,
                        ..
                    }
                ));
            } else {
                assert!(result.is_err());
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn embedding_requests_send_paths_relative_to_the_client() -> anyhow::Result<()> {
        let dir = tempfile::tempdir_in("/tmp")?;
        let socket = dir.path().join("jobs.sock");
        let listener = tokio::net::UnixListener::bind(&socket)?;
        let mut client = DaemonClient::with_config(
            ClientConfig::default()
                .with_socket_path(socket)
                .without_auto_spawn(),
        );
        let server = tokio::spawn(async move {
            let cwd = std::env::current_dir()?;
            let db = cwd.join("example.db");
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().await?;
                let mut bytes = vec![0; stream.read_u32().await? as usize];
                stream.read_exact(&mut bytes).await?;
                let envelope: Envelope = rmp_serde::from_slice(&bytes)?;
                let response = match envelope.to_request()? {
                    Request::SubmitEmbeddingJob {
                        db_path,
                        index_path,
                        ..
                    } => {
                        assert_eq!(PathBuf::from(db_path), db);
                        assert_eq!(PathBuf::from(index_path), cwd.join("index"));
                        Response::JobSubmitted {
                            job_id: 1,
                            estimated_docs: 10,
                        }
                    }
                    Request::EmbeddingJobStatus {
                        db_path: Some(path),
                    } => {
                        assert_eq!(PathBuf::from(path), db);
                        Response::JobStatus { jobs: Vec::new() }
                    }
                    Request::CancelEmbeddingJob { db_path, .. } => {
                        assert_eq!(PathBuf::from(db_path), db);
                        Response::JobCancelled { cancelled_count: 1 }
                    }
                    other => panic!("unexpected job request {other:?}"),
                };
                let bytes = rmp_serde::to_vec(&Envelope::from_response(envelope.id, &response)?)?;
                stream.write_u32(u32::try_from(bytes.len())?).await?;
                stream.write_all(&bytes).await?;
            }
            anyhow::Ok(())
        });
        client
            .submit_embedding_job("example.db", "./index", false, None, None)
            .await?;
        client.embedding_job_status(Some("example.db")).await?;
        client.cancel_embedding_job("example.db", None).await?;
        server.await??;
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn lost_daemon_reply_retries_only_read_requests() -> anyhow::Result<()> {
        let dir = tempfile::tempdir_in("/tmp")?;
        let socket = dir.path().join("lost-reply.sock");
        let listener = tokio::net::UnixListener::bind(&socket)?;
        let mut client = DaemonClient::with_config(
            ClientConfig::default()
                .with_socket_path(socket)
                .without_auto_spawn(),
        );

        let server = tokio::spawn(async move {
            for step in 0..6 {
                let (mut stream, _) = listener.accept().await?;
                let mut bytes = vec![0; stream.read_u32().await? as usize];
                stream.read_exact(&mut bytes).await?;
                let envelope: Envelope = rmp_serde::from_slice(&bytes)?;
                let (id, response) = match (step, envelope.to_request()?) {
                    // Drop the stream after consuming the entire request.
                    (0, Request::SubmitEmbeddingJob { .. })
                    | (1, Request::CancelEmbeddingJob { .. })
                    | (2, Request::Shutdown)
                    | (3, Request::Health) => continue,
                    (4, Request::Health) => (
                        envelope.id,
                        Response::Health {
                            uptime_secs: 42,
                            models_loaded: 0,
                        },
                    ),
                    (5, Request::SubmitEmbeddingJob { .. }) => (
                        0,
                        Response::error(
                            crate::daemon::error_codes::OVERLOADED,
                            "server overloaded",
                        ),
                    ),
                    other => panic!("unexpected request or replay: {other:?}"),
                };
                let bytes = rmp_serde::to_vec(&Envelope::from_response(id, &response)?)?;
                stream.write_u32(u32::try_from(bytes.len())?).await?;
                stream.write_all(&bytes).await?;
            }
            anyhow::Ok(())
        });

        assert!(
            client
                .submit_embedding_job("archive.db", "index", false, None, None)
                .await
                .unwrap_err()
                .is::<UnconfirmedDaemonRequest>()
        );
        assert!(
            client
                .cancel_embedding_job("archive.db", None)
                .await
                .unwrap_err()
                .is::<UnconfirmedDaemonRequest>()
        );
        assert!(
            client
                .shutdown()
                .await
                .unwrap_err()
                .is::<UnconfirmedDaemonRequest>()
        );
        assert_eq!(client.health().await?.uptime_secs, 42);
        let rejected = client
            .submit_embedding_job("archive.db", "index", false, None, None)
            .await
            .unwrap_err();
        assert!(rejected.to_string().contains("server overloaded"));
        assert!(!rejected.is::<UnconfirmedDaemonRequest>());
        server.await??;
        Ok(())
    }

    #[test]
    fn test_default_config() {
        let config = ClientConfig::default();
        assert!(config.socket_path.to_string_lossy().contains("xf-daemon"));
        assert_eq!(config.connect_timeout, Duration::from_secs(2));
        assert_eq!(config.request_timeout, Duration::from_secs(30));
        assert_eq!(config.max_retries, 3);
        assert!(config.auto_spawn);
    }

    #[test]
    fn test_config_builder() {
        let config = ClientConfig::default()
            .with_socket_path(PathBuf::from("/tmp/test.sock"))
            .without_auto_spawn();

        assert_eq!(config.socket_path, PathBuf::from("/tmp/test.sock"));
        assert_eq!(config.pid_path, PathBuf::from("/tmp/test.sock.pid"));
        assert!(!config.auto_spawn);
    }

    #[test]
    fn test_client_new() {
        let client = DaemonClient::new();
        assert!(!client.is_daemon_running());
    }

    #[test]
    fn test_default_paths() {
        let paths = crate::daemon::DaemonConfig::default();
        let socket = paths.socket_path;
        let pid = paths.pid_path;

        assert!(socket.to_string_lossy().contains("xf-daemon"));
        assert!(pid.to_string_lossy().contains("xf-daemon"));
        assert!(socket.to_string_lossy().ends_with(".sock"));
        assert!(pid.to_string_lossy().ends_with(".pid"));
    }

    #[test]
    fn test_with_config() {
        let config = ClientConfig {
            socket_path: PathBuf::from("/custom/test.sock"),
            pid_path: PathBuf::from("/custom/test.pid"),
            connect_timeout: Duration::from_secs(10),
            request_timeout: Duration::from_secs(60),
            max_retries: 5,
            auto_spawn: false,
            spawn_wait: Duration::from_secs(10),
        };
        let client = DaemonClient::with_config(config);
        assert_eq!(
            client.config.socket_path,
            PathBuf::from("/custom/test.sock")
        );
        assert_eq!(client.config.max_retries, 5);
        assert!(!client.config.auto_spawn);
    }

    #[test]
    fn test_client_with_socket_path() {
        let client = DaemonClient::with_socket_path(PathBuf::from("/tmp/custom.sock"));
        assert_eq!(client.config.socket_path, PathBuf::from("/tmp/custom.sock"));
        // Other defaults should still hold
        assert!(client.config.auto_spawn);
        assert_eq!(client.config.max_retries, 3);
    }

    #[test]
    fn test_daemon_pid_no_file() {
        let config = ClientConfig {
            pid_path: PathBuf::from("/tmp/nonexistent-xf-test-pid-file.pid"),
            ..ClientConfig::default()
        };
        let client = DaemonClient::with_config(config);
        assert!(client.daemon_pid().is_none());
    }

    #[test]
    fn test_daemon_pid_with_temp_file() {
        let dir = std::env::temp_dir();
        let pid_path = dir.join("xf-test-daemon-pid-unit.pid");
        std::fs::write(&pid_path, "12345\n").unwrap();

        let config = ClientConfig {
            pid_path: pid_path.clone(),
            ..ClientConfig::default()
        };
        let client = DaemonClient::with_config(config);
        assert_eq!(client.daemon_pid(), Some(12345));

        // Cleanup
        let _ = std::fs::remove_file(&pid_path);
    }

    #[test]
    fn test_daemon_pid_invalid_content() {
        let dir = std::env::temp_dir();
        let pid_path = dir.join("xf-test-daemon-pid-invalid.pid");
        std::fs::write(&pid_path, "not-a-number\n").unwrap();

        let config = ClientConfig {
            pid_path: pid_path.clone(),
            ..ClientConfig::default()
        };
        let client = DaemonClient::with_config(config);
        assert!(client.daemon_pid().is_none());

        let _ = std::fs::remove_file(&pid_path);
    }

    #[test]
    fn test_inference_mode_new() {
        let mode = InferenceMode::new();
        assert!(matches!(mode, InferenceMode::Daemon(_)));
    }

    #[test]
    fn test_inference_mode_daemon_only() {
        let mode = InferenceMode::daemon_only();
        match mode {
            InferenceMode::Daemon(client) => {
                // daemon_only disables auto_spawn
                assert!(!client.config.auto_spawn);
            }
            InferenceMode::Direct(_) => panic!("expected Daemon variant"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn daemon_only_propagates_failure_without_switching_models() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let mut mode = InferenceMode::daemon_only();
        let InferenceMode::Daemon(client) = &mut mode else {
            panic!("expected a daemon client");
        };
        client.config.socket_path = directory.path().join("absent.sock");
        client.config.max_retries = 0;
        for _ in 0..2 {
            let error = mode.embed(&["a query"]).await.expect_err("required daemon");
            assert!(error.to_string().contains("daemon not running"));
            assert!(matches!(mode, InferenceMode::Daemon(_)));
        }
        Ok(())
    }

    #[test]
    fn test_inference_mode_default() {
        let mode = InferenceMode::default();
        assert!(matches!(mode, InferenceMode::Daemon(_)));
    }

    #[test]
    fn test_client_default_impl() {
        let client = DaemonClient::default();
        assert!(client.config.auto_spawn);
        assert_eq!(client.config.connect_timeout, Duration::from_secs(2));
    }

    #[test]
    fn test_config_without_auto_spawn() {
        let config = ClientConfig::default().without_auto_spawn();
        assert!(!config.auto_spawn);
        // Other fields unchanged
        assert_eq!(config.connect_timeout, Duration::from_secs(2));
        assert_eq!(config.max_retries, 3);
    }

    #[tokio::test]
    async fn test_inference_mode_embed_fallback_to_direct() {
        let config = ClientConfig {
            socket_path: PathBuf::from("/tmp/nonexistent-xf-fallback-test.sock"),
            pid_path: PathBuf::from("/tmp/nonexistent-xf-fallback-test.pid"),
            connect_timeout: Duration::from_millis(20),
            request_timeout: Duration::from_millis(50),
            max_retries: 0,
            auto_spawn: false,
            spawn_wait: Duration::from_millis(10),
        };
        let mut mode = InferenceMode::Daemon(DaemonClient::with_config(config));
        let vectors = mode.embed(&["hello fallback world"]).await.unwrap();
        assert_eq!(vectors.len(), 1);
        assert_ne!(vectors[0], Vec::<f32>::new());
        assert!(matches!(mode, InferenceMode::Direct(_)));
    }

    #[tokio::test]
    async fn test_inference_mode_embed_fallback_persists_direct_across_calls() {
        let config = ClientConfig {
            socket_path: PathBuf::from("/tmp/nonexistent-xf-fallback-persist.sock"),
            pid_path: PathBuf::from("/tmp/nonexistent-xf-fallback-persist.pid"),
            connect_timeout: Duration::from_millis(20),
            request_timeout: Duration::from_millis(50),
            max_retries: 0,
            auto_spawn: false,
            spawn_wait: Duration::from_millis(10),
        };
        let mut mode = InferenceMode::Daemon(DaemonClient::with_config(config));
        let first = mode.embed(&["first text"]).await.unwrap();
        assert_eq!(first.len(), 1);
        let dim = first[0].len();
        assert!(dim > 0);
        assert!(matches!(mode, InferenceMode::Direct(_)));

        // Subsequent calls stay in Direct mode and produce consistent dimensions
        let second = mode.embed(&["second text", "third text"]).await.unwrap();
        assert_eq!(second.len(), 2);
        assert_eq!(second[0].len(), dim);
        assert_eq!(second[1].len(), dim);
        assert!(matches!(mode, InferenceMode::Direct(_)));

        // Empty batch is handled cleanly in Direct mode
        let empty = mode.embed(&[]).await.unwrap();
        assert_eq!(empty.len(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_inference_mode_embed_fallback_on_broken_socket() {
        let temp_dir = tempfile::tempdir_in("/tmp").unwrap();
        let sock_path = temp_dir.path().join("broken-daemon.sock");
        let listener = tokio::net::UnixListener::bind(&sock_path).unwrap();

        // Accept one connection and immediately close it without a response
        let server = tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                drop(stream);
            }
        });

        let config = ClientConfig {
            socket_path: sock_path.clone(),
            pid_path: temp_dir.path().join("broken-daemon.pid"),
            connect_timeout: Duration::from_millis(200),
            request_timeout: Duration::from_millis(200),
            max_retries: 0,
            auto_spawn: false,
            spawn_wait: Duration::from_millis(10),
        };
        let mut mode = InferenceMode::Daemon(DaemonClient::with_config(config));
        let vectors = mode.embed(&["broken daemon socket"]).await.unwrap();
        let _ = server.await;

        assert_eq!(vectors.len(), 1);
        assert_ne!(vectors[0], Vec::<f32>::new());
        assert!(matches!(mode, InferenceMode::Direct(_)));
    }
}
