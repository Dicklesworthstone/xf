//! Daemon core with Unix Domain Socket listener and request handling.
//!
//! The daemon keeps embedding and reranking models warm in memory,
//! accepting requests over a Unix Domain Socket with MessagePack protocol.
//!
//! Note: This module is only functional on Unix platforms. On Windows,
//! the daemon types exist but attempting to run will return an error.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(unix)]
use anyhow::Context;
#[cfg(unix)]
use tokio::io::{AsyncReadExt, AsyncWriteExt};
#[cfg(unix)]
use tokio::net::UnixStream;
use tokio::sync::Mutex;
#[cfg(unix)]
use tokio::sync::watch;
#[cfg(unix)]
use tokio::task::JoinSet;

use super::models::ModelManager;
use super::protocol::{
    EmbeddingJobInfo, Envelope, PROTOCOL_VERSION, Request, Response, error_codes,
};
use super::resource::{MemoryMonitor, ResourceConfig, apply_resource_settings, get_process_rss_mb};
use super::worker::{EmbeddingJobConfig, EmbeddingWorker, EmbeddingWorkerHandle};

/// Default maximum number of models to keep loaded.
const DEFAULT_MAX_MODELS: usize = 4;

/// Maximum concurrent in-flight requests before returning overload error.
const MAX_IN_FLIGHT: usize = 64;

/// Bound stalled socket I/O without imposing a deadline on model inference.
#[cfg(unix)]
const CONNECTION_IO_TIMEOUT: Duration = Duration::from_secs(30);

impl From<crate::storage::EmbeddingJob> for EmbeddingJobInfo {
    fn from(job: crate::storage::EmbeddingJob) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let progress_pct = if job.total_docs > 0 {
            (job.completed_docs as f32 / job.total_docs as f32) * 100.0
        } else {
            0.0
        };
        Self {
            id: job.id,
            db_path: job.db_path,
            model_id: job.model_id,
            status: job.status.as_str().to_string(),
            total_docs: job.total_docs,
            completed_docs: job.completed_docs,
            progress_pct,
            created_at: job.created_at.timestamp(),
            started_at: job.started_at.map_or(0, |t| t.timestamp()),
            completed_at: job.completed_at.map_or(0, |t| t.timestamp()),
            error_message: job.error_message,
        }
    }
}

/// Daemon configuration.
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    /// Path to Unix Domain Socket.
    pub socket_path: PathBuf,
    /// Path to PID file.
    pub pid_path: PathBuf,
    /// Idle timeout before auto-shutdown.
    pub idle_timeout: Duration,
    /// Maximum models to keep loaded.
    pub max_models: usize,
    /// Resource management settings.
    pub resources: ResourceConfig,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        let resources = ResourceConfig::default();

        // Use socket path from ResourceConfig if set, otherwise default
        let socket_path = resources
            .socket_path
            .clone()
            .unwrap_or_else(Self::default_socket_path);
        let pid_path = Self::pid_path_for_socket(&socket_path);

        Self {
            socket_path,
            pid_path,
            idle_timeout: resources.idle_timeout,
            max_models: DEFAULT_MAX_MODELS,
            resources,
        }
    }
}

impl DaemonConfig {
    fn default_socket_path() -> PathBuf {
        // Get user identifier for unique socket paths (safe alternative to getuid)
        // Sanitize to prevent path traversal attacks via malicious USER env var
        let user_id = std::env::var("USER")
            .or_else(|_| std::env::var("USERNAME"))
            .unwrap_or_else(|_| "default".to_string())
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
            .take(64) // Limit length to prevent overly long paths
            .collect::<String>();
        let user_id = if user_id.is_empty() {
            "default".to_string()
        } else {
            user_id
        };
        PathBuf::from(format!("/tmp/xf-daemon-{user_id}.sock"))
    }

    /// Return the process file for a socket. The standard per-user endpoint
    /// retains its historical PID path; custom sockets have their own PID files.
    #[must_use]
    pub fn pid_path_for_socket(socket: &std::path::Path) -> PathBuf {
        if socket == Self::default_socket_path() {
            socket.with_extension("pid")
        } else {
            let mut name = socket.as_os_str().to_owned();
            name.push(".pid");
            PathBuf::from(name)
        }
    }

    /// Select another socket and its matching PID path.
    pub fn set_socket_path(&mut self, socket: PathBuf) {
        if self.socket_path != socket {
            self.pid_path = Self::pid_path_for_socket(&socket);
            self.socket_path = socket;
        }
    }

    /// Create config with custom paths.
    #[must_use]
    pub fn with_paths(socket_path: PathBuf, pid_path: PathBuf) -> Self {
        Self {
            socket_path,
            pid_path,
            ..Self::default()
        }
    }

    /// Set idle timeout.
    #[must_use]
    pub const fn with_idle_timeout(mut self, timeout: Duration) -> Self {
        self.idle_timeout = timeout;
        self
    }

    /// Set maximum models.
    #[must_use]
    pub const fn with_max_models(mut self, max: usize) -> Self {
        self.max_models = max;
        self
    }

    /// Set resource configuration.
    #[must_use]
    pub fn with_resources(mut self, resources: ResourceConfig) -> Self {
        // Update paths if ResourceConfig specifies them
        if let Some(socket) = &resources.socket_path {
            self.set_socket_path(socket.clone());
        }
        self.idle_timeout = resources.idle_timeout;
        self.resources = resources;
        self
    }

    /// Load configuration from file and environment.
    ///
    /// # Errors
    /// Returns an error if the config file exists but cannot be parsed.
    pub fn load(config_path: Option<&PathBuf>) -> anyhow::Result<Self> {
        let resources = ResourceConfig::load(config_path)?;
        Ok(Self::default().with_resources(resources))
    }

    /// Load configuration from file and a custom environment lookup.
    ///
    /// # Errors
    /// Returns an error if the config file exists but cannot be parsed.
    pub fn load_with_env<F>(config_path: Option<&PathBuf>, get_env: F) -> anyhow::Result<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        let resources = ResourceConfig::load_with_env(config_path, get_env)?;
        Ok(Self::default().with_resources(resources))
    }
}

/// Atomic counters accessible without holding the daemon state lock.
///
/// Extracted from `DaemonState` so that `InFlightGuard::drop()` can update
/// counters synchronously without spawning an unreliable async task.
struct DaemonCounters {
    requests_served: AtomicU64,
    in_flight: AtomicU64,
}

/// Shared daemon state.
struct DaemonState {
    models: Arc<ModelManager>,
    start_time: Instant,
    last_request: Instant,
    counters: Arc<DaemonCounters>,
    shutdown_signal: Arc<tokio::sync::Notify>,
    /// Stop connections that have not finished receiving a request on shutdown.
    #[cfg(unix)]
    shutdown_readers: watch::Sender<bool>,
    /// Handle to the background embedding worker.
    worker_handle: Option<EmbeddingWorkerHandle>,
    /// System memory pressure monitor.
    memory_monitor: MemoryMonitor,
    /// Configured process RSS memory limit in MB (0 = unlimited).
    memory_limit_mb: u64,
}

impl DaemonState {
    #[cfg(test)]
    fn new(max_models: usize) -> Self {
        Self::with_memory_limit(max_models, ResourceConfig::default().memory_limit_mb)
    }

    fn with_memory_limit(max_models: usize, memory_limit_mb: u64) -> Self {
        let now = Instant::now();
        Self {
            models: Arc::new(ModelManager::new(max_models)),
            start_time: now,
            last_request: now,
            counters: Arc::new(DaemonCounters {
                requests_served: AtomicU64::new(0),
                in_flight: AtomicU64::new(0),
            }),
            shutdown_signal: Arc::new(tokio::sync::Notify::new()),
            #[cfg(unix)]
            shutdown_readers: watch::channel(false).0,
            worker_handle: None,
            memory_monitor: MemoryMonitor::default(),
            memory_limit_mb,
        }
    }

    fn remaining_idle_time(&self, timeout: Duration) -> Option<Duration> {
        let busy = self.counters.in_flight.load(Ordering::Acquire) != 0
            || self
                .worker_handle
                .as_ref()
                .is_some_and(EmbeddingWorkerHandle::has_active_work);
        if busy {
            return Some(timeout);
        }
        timeout
            .checked_sub(self.last_request.elapsed())
            .filter(|left| !left.is_zero())
    }

    fn uptime_secs(&self) -> u64 {
        self.start_time.elapsed().as_secs()
    }

    fn touch(&mut self) {
        self.last_request = Instant::now();
    }

    /// Sample policy under the state lock; model destruction happens after
    /// releasing that lock, together with acquisition on a blocking worker.
    fn memory_pressure(&mut self) -> MemoryPressure {
        MemoryPressure {
            rss_mb: get_process_rss_mb(),
            system_pressure: self.memory_monitor.is_under_pressure(),
            memory_limit_mb: self.memory_limit_mb,
            available_mb: self.memory_monitor.available_mb(),
        }
    }

    #[cfg(test)]
    fn enforce_memory_pressure(&mut self) -> usize {
        self.memory_pressure().evict_idle(&self.models)
    }

    #[cfg(test)]
    fn check_and_evict_under_pressure(&mut self, rss_mb: f64, system_pressure: bool) -> usize {
        MemoryPressure {
            rss_mb,
            system_pressure,
            memory_limit_mb: self.memory_limit_mb,
            available_mb: self.memory_monitor.available_mb(),
        }
        .evict_idle(&self.models)
    }
}

struct MemoryPressure {
    rss_mb: f64,
    system_pressure: bool,
    memory_limit_mb: u64,
    available_mb: u64,
}

impl MemoryPressure {
    /// Preserve active and loading models when enforcing the memory policy.
    #[allow(clippy::cast_precision_loss)]
    fn evict_idle(self, models: &ModelManager) -> usize {
        if models.total_models() == 0 {
            return 0;
        }

        let rss_exceeded = self.memory_limit_mb > 0 && self.rss_mb > self.memory_limit_mb as f64;

        if rss_exceeded || self.system_pressure {
            let evicted = models.evict_idle();
            tracing::warn!(
                rss_mb = self.rss_mb,
                memory_limit_mb = self.memory_limit_mb,
                available_mb = self.available_mb,
                evicted_models = evicted,
                retained_models = models.total_models(),
                "evicting idle daemon models due to memory pressure"
            );
            return evicted;
        }

        0
    }
}

#[cfg(unix)]
mod endpoint {
    use anyhow::{Context, Result, bail, ensure};
    use nix::{errno::Errno, sys::signal::kill, unistd::Pid};
    use std::fs::{self, File, Metadata, OpenOptions};
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::time::Duration;
    use tokio::net::{UnixListener, UnixStream};

    pub(super) struct Ownership {
        // Stable names: unlinking a locked file would let a second process lock another inode.
        _locks: [File; 2],
        owned: Vec<(PathBuf, Metadata)>,
    }

    fn lock_path(path: &Path) -> Result<File> {
        let mut lock_name = path.as_os_str().to_owned();
        lock_name.push(".lock");
        let path = Path::new(&lock_name);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(nix::libc::O_NOFOLLOW | nix::libc::O_NONBLOCK)
            .open(path)
            .with_context(|| format!("Cannot open daemon lock {}", path.display()))?;
        ensure!(
            file.metadata()?.is_file(),
            "Not a regular lock file: {}",
            path.display()
        );
        file.try_lock().with_context(|| {
            format!(
                "Cannot acquire {} (another daemon may be running or draining)",
                path.display()
            )
        })?;
        Ok(file)
    }

    fn remove_same_file(path: &Path, expected: &Metadata) -> std::io::Result<()> {
        match fs::symlink_metadata(path) {
            Ok(current) if (current.dev(), current.ino()) == (expected.dev(), expected.ino()) => {
                fs::remove_file(path)
            }
            Ok(_) => Ok(()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn read_pid(path: &Path) -> Result<Option<(Pid, Metadata)>> {
        let file = match OpenOptions::new()
            .read(true)
            .custom_flags(nix::libc::O_NOFOLLOW | nix::libc::O_NONBLOCK)
            .open(path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let meta = file.metadata()?;
        ensure!(
            meta.is_file() && meta.len() <= 32,
            "Unrecognized PID file {}",
            path.display()
        );
        let mut text = String::new();
        file.take(33).read_to_string(&mut text)?;
        let pid: i32 = text
            .trim()
            .parse()
            .with_context(|| format!("Invalid PID file {}", path.display()))?;
        ensure!(pid > 0, "Invalid PID in {}", path.display());
        Ok(Some((Pid::from_raw(pid), meta)))
    }

    async fn reclaim_stale_socket(path: &Path) -> Result<()> {
        let meta = match fs::symlink_metadata(path) {
            Ok(meta) => meta,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error.into()),
        };
        ensure!(
            meta.file_type().is_socket(),
            "Refusing to replace non-socket {}",
            path.display()
        );
        match tokio::time::timeout(Duration::from_millis(500), UnixStream::connect(path)).await {
            Ok(Err(error)) if error.kind() == ErrorKind::ConnectionRefused => {
                remove_same_file(path, &meta)?;
            }
            Ok(Err(error)) if error.kind() == ErrorKind::NotFound => {}
            Ok(Err(error)) => {
                return Err(error)
                    .with_context(|| format!("Cannot inspect socket {}", path.display()));
            }
            Ok(Ok(_)) | Err(_) => bail!("Socket {} is already in use", path.display()),
        }
        Ok(())
    }

    pub(super) async fn bind(socket: &Path, pid_path: &Path) -> Result<(UnixListener, Ownership)> {
        let mut owner = Ownership {
            _locks: [lock_path(socket)?, lock_path(pid_path)?],
            owned: Vec::with_capacity(2),
        };
        let old_pid = read_pid(pid_path)?;
        if let Some((pid, _)) = &old_pid {
            ensure!(
                kill(*pid, None) == Err(Errno::ESRCH),
                "PID file {} refers to a process that may still be running ({pid})",
                pid_path.display()
            );
        }
        reclaim_stale_socket(socket).await?;
        let listener = UnixListener::bind(socket)?;
        let socket_meta = fs::symlink_metadata(socket)?;
        ensure!(
            socket_meta.file_type().is_socket(),
            "Socket {} was replaced during startup",
            socket.display()
        );
        owner.owned.push((socket.to_owned(), socket_meta));
        fs::set_permissions(socket, fs::Permissions::from_mode(0o600))?;

        let parent = pid_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut pid_file = tempfile::NamedTempFile::new_in(parent)?;
        write!(pid_file, "{}", std::process::id())?;
        let pid_meta = pid_file.as_file().metadata()?;
        if let Some((_, meta)) = old_pid {
            remove_same_file(pid_path, &meta)?;
        }
        pid_file.persist_noclobber(pid_path)?;
        owner.owned.push((pid_path.to_owned(), pid_meta));
        Ok((listener, owner))
    }

    impl Drop for Ownership {
        fn drop(&mut self) {
            for (path, meta) in &self.owned {
                if meta.is_file()
                    && !matches!(read_pid(path), Ok(Some((pid, _))) if pid == Pid::this())
                {
                    continue;
                }
                if let Err(error) = remove_same_file(path, meta) {
                    tracing::warn!(%error, path = %path.display(), "failed to clean up daemon endpoint");
                }
            }
        }
    }
}

/// The model daemon.
pub struct ModelDaemon {
    config: DaemonConfig,
    state: Arc<Mutex<DaemonState>>,
}

impl ModelDaemon {
    /// Create a new daemon with the given configuration.
    ///
    /// Note: The embedding worker is spawned when `run()` is called.
    #[must_use]
    pub fn new(config: DaemonConfig) -> Self {
        let state = Arc::new(Mutex::new(DaemonState::with_memory_limit(
            config.max_models,
            config.resources.memory_limit_mb,
        )));
        Self { config, state }
    }

    /// Initialize and spawn the background embedding worker.
    async fn init_worker(&self) -> tokio::task::JoinHandle<()> {
        let (worker, worker_handle) = EmbeddingWorker::new();

        // Store handle in state
        {
            let mut state = self.state.lock().await;
            state.worker_handle = Some(worker_handle);
        }

        tracing::info!("Embedding worker initialized");
        tokio::spawn(worker.run())
    }

    /// Run the daemon, accepting connections until shutdown.
    ///
    /// # Errors
    /// Returns an error on Windows as Unix Domain Sockets are not supported.
    #[cfg(unix)]
    pub async fn run(&self) -> anyhow::Result<()> {
        // Apply resource settings (nice, ionice, memory limits, thread pools)
        apply_resource_settings(&self.config.resources)?;

        let (listener, ownership) =
            endpoint::bind(&self.config.socket_path, &self.config.pid_path).await?;
        let pid = std::process::id();

        tracing::info!(
            socket = %self.config.socket_path.display(),
            pid = pid,
            "daemon ready"
        );

        let worker = self.init_worker().await;
        let shutdown_signal = Arc::clone(&self.state.lock().await.shutdown_signal);
        let mut connections = JoinSet::new();
        loop {
            let idle_timeout = self
                .state
                .lock()
                .await
                .remaining_idle_time(self.config.idle_timeout);

            let Some(remaining) = idle_timeout else {
                tracing::info!("idle timeout reached, shutting down");
                break;
            };

            tokio::select! {
                result = listener.accept() => {
                    match result {
                        Ok((stream, _addr)) => {
                            self.state.lock().await.touch();
                            let state = Arc::clone(&self.state);
                            connections.spawn(async move {
                                if let Err(e) = handle_connection(stream, state).await {
                                    tracing::warn!(error = %e, "connection error");
                                }
                            });
                        }
                        Err(e) => {
                            tracing::error!(error = %e, "accept error");
                        }
                    }
                }
                completed = connections.join_next(), if !connections.is_empty() => {
                    if let Some(Err(error)) = completed {
                        tracing::warn!(%error, "connection task failed");
                    }
                }
                () = tokio::time::sleep(remaining) => continue,
                () = shutdown_signal.notified() => break,
                _ = tokio::signal::ctrl_c() => {
                    tracing::info!("received SIGINT, shutting down");
                    break;
                }
            }
        }

        // Stop accepting connections. The endpoint locks remain held through the drain.
        drop(listener);
        drain_connections(&self.state, &mut connections).await;
        // Closing the last sender drains accepted jobs before the runtime exits.
        // Accepted requests have finished enqueueing before the sender is dropped.
        drop(self.state.lock().await.worker_handle.take());
        let drained = worker.await;
        let models = Arc::clone(&self.state.lock().await.models);
        models.unload_all();
        drop(ownership);
        drained?;
        Ok(())
    }

    /// Run the daemon, accepting connections until shutdown.
    ///
    /// # Errors
    /// Always returns an error on Windows as Unix Domain Sockets are not supported.
    #[cfg(not(unix))]
    pub async fn run(&self) -> anyhow::Result<()> {
        anyhow::bail!("daemon is not supported on Windows (requires Unix Domain Sockets)")
    }
}

/// Cancel incomplete reads, then wait for accepted requests and their responses.
/// The caller retains endpoint ownership and the worker sender until this completes.
#[cfg(unix)]
async fn drain_connections(state: &Arc<Mutex<DaemonState>>, connections: &mut JoinSet<()>) {
    state.lock().await.shutdown_readers.send_replace(true);
    while let Some(result) = connections.join_next().await {
        if let Err(error) = result {
            tracing::warn!(%error, "connection task failed while shutting down");
        }
    }
}

/// RAII guard for in-flight request counter.
///
/// Holds an `Arc` to shared atomic counters so that `Drop` can decrement
/// synchronously without spawning an async task (which could be lost during shutdown).
struct InFlightGuard {
    counters: Arc<DaemonCounters>,
}

impl InFlightGuard {
    async fn acquire(state: &Arc<Mutex<DaemonState>>) -> Option<Self> {
        let s = state.lock().await;
        let current = s.counters.in_flight.load(Ordering::Relaxed);
        if current >= MAX_IN_FLIGHT as u64 {
            return None;
        }
        s.counters.in_flight.fetch_add(1, Ordering::Relaxed);
        let counters = Arc::clone(&s.counters);
        drop(s);
        Some(Self { counters })
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.counters.in_flight.fetch_sub(1, Ordering::Relaxed);
        self.counters
            .requests_served
            .fetch_add(1, Ordering::Relaxed);
    }
}

/// Handle a single client connection.
#[cfg(unix)]
async fn handle_connection(
    mut stream: UnixStream,
    state: Arc<Mutex<DaemonState>>,
) -> anyhow::Result<()> {
    // Acquire in-flight guard
    let Some(_guard) = InFlightGuard::acquire(&state).await else {
        let response = Response::error(error_codes::OVERLOADED, "server overloaded");
        send_response(&mut stream, 0, PROTOCOL_VERSION, &response).await?;
        return Ok(());
    };

    let buf = {
        let mut shutdown = state.lock().await.shutdown_readers.subscribe();
        let read_request = async {
            let len = usize::try_from(stream.read_u32().await?)?;
            if len > super::protocol::MAX_FRAME_BYTES {
                anyhow::bail!("message too large: {len} bytes");
            }
            let mut buf = vec![0u8; len];
            stream.read_exact(&mut buf).await?;
            Ok::<_, anyhow::Error>(buf)
        };
        tokio::select! {
            // A completed frame wins if shutdown is also ready. Incomplete
            // frames are safe to discard when the connection closes.
            biased;
            result = tokio::time::timeout(CONNECTION_IO_TIMEOUT, read_request) => {
                result.context("timed out reading daemon request")??
            }
            _ = shutdown.wait_for(|stopping| *stopping) => return Ok(()),
        }
    };

    // Decode envelope
    let envelope: Envelope = rmp_serde::from_slice(&buf)?;

    // Validate protocol version
    if !matches!(
        envelope.version,
        PROTOCOL_VERSION | super::protocol::DIMENSIONED_JOB_VERSION
    ) {
        let response = Response::error(
            error_codes::VERSION_MISMATCH,
            format!(
                "protocol version {} not supported, expected {PROTOCOL_VERSION}",
                envelope.version
            ),
        );
        send_response(&mut stream, envelope.id, PROTOCOL_VERSION, &response).await?;
        return Ok(());
    }

    // Decode and handle request
    let request: Request = rmp_serde::from_slice(&envelope.payload)?;
    let response = handle_request(request, &state).await;

    let sent = send_response(&mut stream, envelope.id, envelope.version, &response).await;
    if matches!(response, Response::Shutdown { ok: true }) {
        // Wake the accept loop after attempting the acknowledgement, including
        // when the requesting client disconnected before reading the reply.
        state.lock().await.shutdown_signal.notify_one();
    }
    sent?;
    Ok(())
}

/// Bound writes so a client that stops receiving cannot stall daemon shutdown.
#[cfg(unix)]
async fn send_response(
    stream: &mut UnixStream,
    request_id: u64,
    version: u8,
    response: &Response,
) -> anyhow::Result<()> {
    let mut envelope = Envelope::from_response(request_id, response)?;
    envelope.version = version;
    let bytes = rmp_serde::to_vec(&envelope)?;
    let len = u32::try_from(bytes.len())?;
    tokio::time::timeout(CONNECTION_IO_TIMEOUT, async {
        stream.write_u32(len).await?;
        stream.write_all(&bytes).await
    })
    .await
    .context("timed out sending daemon response")??;
    Ok(())
}

/// Keep inference, database I/O, and SQLite lock waits off the async executor.
/// Once started, an operation finishes even if its client stops waiting. In
/// particular, job registration and queue delivery must remain one operation.
async fn run_blocking_request(
    task: &'static str,
    operation: impl FnOnce() -> Response + Send + 'static,
) -> Response {
    match tokio::task::spawn_blocking(operation).await {
        Ok(response) => response,
        Err(error) => Response::error(
            error_codes::INTERNAL,
            format!("{task} task failed: {error}"),
        ),
    }
}

/// Clone the shared cache and sample memory policy without holding daemon state
/// during model eviction, loading, or inference. Call only on a blocking worker.
fn models_for_inference(state: &Arc<Mutex<DaemonState>>) -> Arc<ModelManager> {
    let (models, pressure) = {
        let mut state = state.blocking_lock();
        state.touch();
        (Arc::clone(&state.models), state.memory_pressure())
    };
    pressure.evict_idle(&models);
    models
}

async fn submit_embedding_job(
    state: &Arc<Mutex<DaemonState>>,
    config: EmbeddingJobConfig,
    dimensions: Option<usize>,
) -> Response {
    if let Err(error) = config.validate(dimensions) {
        return Response::error(error_codes::INVALID_REQUEST, error.to_string());
    }
    let handle = {
        let mut s = state.lock().await;
        s.touch();
        s.worker_handle.clone()
    };
    let Some(handle) = handle else {
        return Response::error(error_codes::INTERNAL, "Embedding worker not available");
    };

    run_blocking_request("Job submission", move || {
        // Reserve before opening SQLite: a saturated worker must reject the
        // request without waiting for an unrelated archive write lock.
        let permit = match handle.try_reserve_submission() {
            Ok(permit) => permit,
            Err(tokio::sync::mpsc::error::TrySendError::Full(())) => {
                return Response::error(error_codes::OVERLOADED, "Embedding queue is full");
            }
            Err(tokio::sync::mpsc::error::TrySendError::Closed(())) => {
                return Response::error(error_codes::JOB_ERROR, "Embedding worker stopped");
            }
        };
        let db_path = &config.db_path;
        let storage = match crate::storage::Storage::open_existing(db_path) {
            Ok(storage) => storage,
            Err(e) => {
                return Response::error(
                    error_codes::DB_NOT_FOUND,
                    format!("Failed to open database: {e}"),
                );
            }
        };
        let doc_count = match storage.embeddable_document_count() {
            Ok(count) => count,
            Err(e) => {
                return Response::error(
                    error_codes::INTERNAL,
                    format!("Failed to count documents: {e}"),
                );
            }
        };
        let slots: &[&str] = if config.two_tier {
            &["fast", "quality"]
        } else {
            &["default"]
        };
        let submission =
            match storage.submit_embedding_jobs(&db_path.to_string_lossy(), slots, doc_count) {
                Ok(ids) => ids,
                Err(e) => {
                    return Response::error(
                        error_codes::JOB_ERROR,
                        format!("Failed to register embedding jobs: {e}"),
                    );
                }
            };
        let Some(&job_id) = submission.job_ids.last() else {
            return Response::error(error_codes::INTERNAL, "Missing registered embedding job");
        };
        // There is no cancellation point between committing the rows and
        // delivering their exact IDs to the already-reserved queue slot.
        handle.enqueue_reserved(permit, config, submission, dimensions);

        Response::JobSubmitted {
            job_id,
            estimated_docs: doc_count,
        }
    })
    .await
}

/// Handle a decoded request.
#[allow(clippy::too_many_lines)]
async fn handle_request(request: Request, state: &Arc<Mutex<DaemonState>>) -> Response {
    match request {
        Request::Health => {
            let mut s = state.lock().await;
            s.touch();
            Response::Health {
                uptime_secs: s.uptime_secs(),
                models_loaded: s.models.total_models(),
            }
        }

        Request::Embed { texts, model, dims } => {
            let state = Arc::clone(state);
            run_blocking_request("Inference", move || {
                let models = models_for_inference(&state);
                let embedder = match models.get_embedder(&model) {
                    Ok(embedder) => embedder,
                    Err(error) => {
                        return Response::error(error_codes::MODEL_LOAD_FAILED, error.to_string());
                    }
                };
                let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
                embed_at_width(embedder.as_ref(), &text_refs, dims)
            })
            .await
        }

        Request::Rerank {
            query,
            documents,
            model,
        } => {
            let state = Arc::clone(state);
            run_blocking_request("Inference", move || {
                let models = models_for_inference(&state);
                let reranker = match models.get_reranker(&model) {
                    Ok(Some(reranker)) => reranker,
                    Ok(None) => {
                        return Response::error(
                            error_codes::UNKNOWN_MODEL,
                            "reranker 'none' selected",
                        );
                    }
                    Err(error) => {
                        return Response::error(error_codes::MODEL_LOAD_FAILED, error.to_string());
                    }
                };
                let doc_refs: Vec<&str> = documents.iter().map(String::as_str).collect();
                match reranker.rerank(&query, &doc_refs) {
                    Ok(scores) => Response::Scores { scores },
                    Err(error) => Response::error(error_codes::RERANK_FAILED, error.to_string()),
                }
            })
            .await
        }

        Request::Status => {
            let mut s = state.lock().await;
            s.touch();

            // Get RSS (resident set size)
            let rss_mb = get_process_rss_mb();

            Response::Status {
                uptime_secs: s.uptime_secs(),
                models: s.models.loaded_models(),
                rss_mb,
                requests_served: s.counters.requests_served.load(Ordering::Relaxed),
                // Safety: in_flight is bounded by MAX_IN_FLIGHT (64), fits in usize
                #[allow(clippy::cast_possible_truncation)]
                in_flight: s.counters.in_flight.load(Ordering::Relaxed) as usize,
                queue_len: 0, // No queue in current implementation
            }
        }

        Request::Shutdown => {
            let mut s = state.lock().await;
            s.touch();
            Response::Shutdown { ok: true }
        }

        Request::SubmitEmbeddingJob {
            db_path,
            index_path,
            model_id: _model_id,
            two_tier,
            fast_model,
            quality_model,
        } => {
            submit_embedding_job(
                state,
                EmbeddingJobConfig {
                    db_path: db_path.into(),
                    index_path: index_path.into(),
                    two_tier,
                    fast_model,
                    quality_model,
                },
                None,
            )
            .await
        }
        Request::SubmitEmbeddingJobWithDimensions { job, dimensions } => {
            submit_embedding_job(state, job, Some(dimensions)).await
        }

        Request::EmbeddingJobStatus { db_path } => {
            state.lock().await.touch();
            run_blocking_request("Job status", move || {
                let jobs = if let Some(path) = db_path {
                    let path = std::path::Path::new(&path);
                    match crate::storage::Storage::embedding_job_history(path) {
                        Ok(jobs) => jobs,
                        Err(error) => {
                            let code = if path.try_exists().is_ok_and(|exists| !exists) {
                                error_codes::DB_NOT_FOUND
                            } else {
                                error_codes::INTERNAL
                            };
                            return Response::error(
                                code,
                                format!("Failed to read job history: {error}"),
                            );
                        }
                    }
                } else {
                    Vec::new()
                };
                let job_infos = jobs.into_iter().map(EmbeddingJobInfo::from).collect();
                Response::JobStatus { jobs: job_infos }
            })
            .await
        }

        Request::CancelEmbeddingJob { db_path, model_id } => {
            state.lock().await.touch();
            run_blocking_request("Job cancellation", move || {
                let storage = match crate::storage::Storage::open_existing(db_path) {
                    Ok(s) => s,
                    Err(e) => {
                        return Response::error(
                            error_codes::DB_NOT_FOUND,
                            format!("Failed to open database: {e}"),
                        );
                    }
                };

                let cancelled = match storage.cancel_archive_embedding_jobs(model_id.as_deref()) {
                    Ok(count) => count,
                    Err(e) => {
                        return Response::error(
                            error_codes::JOB_ERROR,
                            format!("Failed to cancel jobs: {e}"),
                        );
                    }
                };

                Response::JobCancelled {
                    cancelled_count: cancelled,
                }
            })
            .await
        }
    }
}

fn embed_at_width(
    model: &dyn crate::embedder::Embedder,
    texts: &[&str],
    dims: Option<usize>,
) -> Response {
    use crate::embedder::Embedder;

    let width = dims.unwrap_or_else(|| model.dimension());
    let embeddings = if width == model.dimension() {
        model.embed_batch(texts)
    } else if model.model_name() == crate::model_registry::EMBEDDER_HASH_FNV1A_384 {
        // The hash bucket depends on the output width. Hash directly into the
        // same buckets used at index time, including widths above the default.
        if let Err(error) = crate::validate_index_dimensions(width) {
            return Response::error(error_codes::INVALID_REQUEST, error.to_string());
        }
        crate::hash_embedder::HashEmbedder::new(width).embed_batch(texts)
    } else if model.supports_mrl() && (1..model.dimension()).contains(&width) {
        model
            .embed_batch(texts)
            .and_then(|vectors| model.truncate_batch(&vectors, width))
    } else {
        return Response::error(
            error_codes::INVALID_REQUEST,
            format!(
                "model {} does not support {width} dimensions",
                model.model_name()
            ),
        );
    };
    match embeddings {
        Ok(vectors) => Response::Embeddings { vectors },
        Err(error) => Response::error(error_codes::EMBEDDING_FAILED, error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BlockingModel {
        started: tokio::sync::Notify,
        release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
    }

    impl BlockingModel {
        fn wait_for_release(&self) -> Result<(), String> {
            self.started.notify_one();
            self.release
                .lock()
                .map_err(|error| error.to_string())?
                .recv_timeout(Duration::from_secs(5))
                .map_err(|error| error.to_string())
        }
    }

    impl crate::embedder::Embedder for BlockingModel {
        fn embed(&self, _text: &str) -> crate::embedder::EmbedderResult<Vec<f32>> {
            self.wait_for_release()
                .map_err(crate::embedder::EmbedderError::EmbeddingFailed)?;
            Ok(vec![1.0, 0.0])
        }

        fn dimension(&self) -> usize {
            2
        }

        fn id(&self) -> &str {
            "blocking-test"
        }

        fn is_semantic(&self) -> bool {
            false
        }
    }

    impl crate::reranker::Reranker for BlockingModel {
        fn rerank(
            &self,
            _query: &str,
            documents: &[&str],
        ) -> crate::reranker::RerankerResult<Vec<f32>> {
            self.wait_for_release()
                .map_err(crate::reranker::RerankerError::RerankFailed)?;
            Ok(vec![1.0; documents.len()])
        }

        fn model_name(&self) -> &str {
            "blocking-test"
        }

        fn max_length(&self) -> usize {
            512
        }
    }

    async fn check_cold_load_controls(
        state: &Arc<Mutex<DaemonState>>,
        started: &tokio::sync::Notify,
    ) -> anyhow::Result<()> {
        tokio::time::timeout(Duration::from_secs(2), started.notified()).await?;
        let health = tokio::time::timeout(
            Duration::from_secs(1),
            handle_request(Request::Health, state),
        )
        .await?;
        anyhow::ensure!(matches!(
            health,
            Response::Health {
                models_loaded: 0,
                ..
            }
        ));
        let status = tokio::time::timeout(
            Duration::from_secs(1),
            handle_request(Request::Status, state),
        )
        .await?;
        anyhow::ensure!(matches!(status, Response::Status { models, .. } if models.is_empty()));

        // A different model can finish loading and serving a request
        // while the first loader is still explicitly gated.
        let warm = tokio::time::timeout(
            Duration::from_secs(1),
            handle_request(
                Request::Embed {
                    texts: vec!["other query".into()],
                    model: "hash".into(),
                    dims: None,
                },
                state,
            ),
        )
        .await?;
        anyhow::ensure!(matches!(warm, Response::Embeddings { vectors } if vectors.len() == 1));

        let directory = tempfile::tempdir()?;
        let db_path = directory.path().join("archive.db");
        let storage = crate::storage::Storage::open(&db_path)?;
        storage.submit_embedding_jobs("archive.db", &["default"], 1)?;
        let cancelled = tokio::time::timeout(
            Duration::from_secs(1),
            handle_request(
                Request::CancelEmbeddingJob {
                    db_path: db_path.to_string_lossy().into_owned(),
                    model_id: None,
                },
                state,
            ),
        )
        .await?;
        anyhow::ensure!(matches!(
            cancelled,
            Response::JobCancelled { cancelled_count: 1 }
        ));
        let shutdown = tokio::time::timeout(
            Duration::from_secs(1),
            handle_request(Request::Shutdown, state),
        )
        .await?;
        anyhow::ensure!(matches!(shutdown, Response::Shutdown { ok: true }));
        Ok(())
    }

    #[tokio::test]
    async fn cold_model_loading_keeps_controls_and_other_models_responsive() -> anyhow::Result<()> {
        use crate::embedder::{Embedder, EmbedderError};
        use crate::reranker::{HashReranker, Reranker, RerankerError};

        for reranking in [false, true] {
            let (release, receiver) = std::sync::mpsc::channel();
            let gate = Arc::new(BlockingModel {
                started: tokio::sync::Notify::new(),
                release: std::sync::Mutex::new(receiver),
            });
            let embed_gate = Arc::clone(&gate);
            let rerank_gate = Arc::clone(&gate);
            let models = ModelManager::with_loaders(
                4,
                move |name| {
                    if name == "cold-model" {
                        embed_gate
                            .wait_for_release()
                            .map_err(EmbedderError::Unavailable)?;
                    }
                    Ok(Arc::new(crate::hash_embedder::HashEmbedder::default())
                        as Arc<dyn Embedder>)
                },
                move |name| {
                    if name == "cold-model" {
                        rerank_gate
                            .wait_for_release()
                            .map_err(RerankerError::Unavailable)?;
                    }
                    Ok(Some(Arc::new(HashReranker::new()) as Arc<dyn Reranker>))
                },
            );
            let mut initial = DaemonState::with_memory_limit(4, 0);
            initial.memory_monitor = MemoryMonitor::new(0.99);
            initial.models = Arc::new(models);
            let state = Arc::new(Mutex::new(initial));
            let request = if reranking {
                Request::Rerank {
                    query: "archive".into(),
                    documents: vec!["archive message".into()],
                    model: "cold-model".into(),
                }
            } else {
                Request::Embed {
                    texts: vec!["archive message".into()],
                    model: "cold-model".into(),
                    dims: None,
                }
            };
            let inference_state = Arc::clone(&state);
            let inference =
                tokio::spawn(async move { handle_request(request, &inference_state).await });
            let controls = check_cold_load_controls(&state, &gate.started).await;
            let load_still_blocked = !inference.is_finished();
            // Always release the loader, including when a responsiveness check
            // fails, so the test does not leave a blocked runtime worker.
            let _ = release.send(());
            let completed = tokio::time::timeout(Duration::from_secs(2), inference).await;
            controls?;
            anyhow::ensure!(load_still_blocked, "Cold load was released early");
            match completed?? {
                Response::Embeddings { vectors } => assert_eq!(vectors.len(), 1),
                Response::Scores { scores } => assert_eq!(scores.len(), 1),
                response => panic!("Cold load failed after release: {response:?}"),
            }
        }
        Ok(())
    }

    // A current-thread runtime makes executor starvation observable. The
    // explicit gate proves controls finish before inference is released.
    #[tokio::test]
    async fn inference_keeps_controls_responsive_and_survives_cache_eviction() -> anyhow::Result<()>
    {
        for request in [
            Request::Embed {
                texts: vec!["message".to_string()],
                model: "blocking-test".to_string(),
                dims: None,
            },
            Request::Rerank {
                query: "query".to_string(),
                documents: vec!["message".to_string()],
                model: "blocking-test".to_string(),
            },
        ] {
            let (release, receiver) = std::sync::mpsc::channel();
            let model = Arc::new(BlockingModel {
                started: tokio::sync::Notify::new(),
                release: std::sync::Mutex::new(receiver),
            });
            let mut initial = DaemonState::with_memory_limit(4, 0);
            initial.memory_monitor = MemoryMonitor::new(0.99);
            initial
                .models
                .insert_test_models(model.clone(), model.clone());
            let state = Arc::new(Mutex::new(initial));
            let inference_state = Arc::clone(&state);
            let inference =
                tokio::spawn(async move { handle_request(request, &inference_state).await });
            tokio::time::timeout(Duration::from_secs(2), model.started.notified()).await?;

            let health = tokio::time::timeout(
                Duration::from_secs(1),
                handle_request(Request::Health, &state),
            )
            .await?;
            assert!(matches!(
                health,
                Response::Health {
                    models_loaded: 2,
                    ..
                }
            ));
            let status = tokio::time::timeout(
                Duration::from_secs(1),
                handle_request(Request::Status, &state),
            )
            .await?;
            assert!(matches!(status, Response::Status { models, .. } if models.len() == 2));

            let directory = tempfile::tempdir()?;
            let db_path = directory.path().join("archive.db");
            let storage = crate::storage::Storage::open(&db_path)?;
            storage.submit_embedding_jobs("archive.db", &["default"], 1)?;
            let cancelled = tokio::time::timeout(
                Duration::from_secs(1),
                handle_request(
                    Request::CancelEmbeddingJob {
                        db_path: db_path.to_string_lossy().into_owned(),
                        model_id: None,
                    },
                    &state,
                ),
            )
            .await?;
            assert!(matches!(
                cancelled,
                Response::JobCancelled { cancelled_count: 1 }
            ));

            state.lock().await.models.unload_all();
            let other = tokio::time::timeout(
                Duration::from_secs(1),
                handle_request(
                    Request::Embed {
                        texts: vec!["another query".to_string()],
                        model: "hash".to_string(),
                        dims: None,
                    },
                    &state,
                ),
            )
            .await?;
            assert!(matches!(other, Response::Embeddings { .. }));
            assert!(!inference.is_finished());
            release.send(())?;
            let response = tokio::time::timeout(Duration::from_secs(2), inference).await??;
            match response {
                Response::Embeddings { vectors } => assert_eq!(vectors, [vec![1.0, 0.0]]),
                Response::Scores { scores } => assert_eq!(scores, [1.0]),
                other => panic!("inference failed after cache eviction: {other:?}"),
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shutdown_drains_inference_and_cancels_incomplete_requests() -> anyhow::Result<()> {
        let (release, receiver) = std::sync::mpsc::channel();
        let model = Arc::new(BlockingModel {
            started: tokio::sync::Notify::new(),
            release: std::sync::Mutex::new(receiver),
        });
        let mut initial = DaemonState::with_memory_limit(4, 0);
        initial.memory_monitor = MemoryMonitor::new(0.99);
        initial
            .models
            .insert_test_models(model.clone(), model.clone());
        let state = Arc::new(Mutex::new(initial));
        let counters = Arc::clone(&state.lock().await.counters);
        let mut connections = JoinSet::new();
        let (mut inference_client, server) = UnixStream::pair()?;
        let connection_state = Arc::clone(&state);
        connections.spawn(async move {
            handle_connection(server, connection_state).await.unwrap();
        });
        let request = rmp_serde::to_vec(&Envelope::from_request(
            42,
            &Request::Embed {
                texts: vec!["accepted before shutdown".to_string()],
                model: "blocking-test".to_string(),
                dims: None,
            },
        )?)?;
        inference_client
            .write_u32(u32::try_from(request.len())?)
            .await?;
        inference_client.write_all(&request).await?;
        tokio::time::timeout(Duration::from_secs(2), model.started.notified()).await?;

        let mut incomplete_clients = Vec::new();
        for partial_frame in [false, true] {
            let (mut client, server) = UnixStream::pair()?;
            if partial_frame {
                client.write_u32(1024).await?;
                client.write_all(&[0]).await?;
            }
            let connection_state = Arc::clone(&state);
            connections.spawn(async move {
                handle_connection(server, connection_state).await.unwrap();
            });
            incomplete_clients.push(client);
        }

        let drain = tokio::spawn(async move {
            drain_connections(&state, &mut connections).await;
        });
        for client in &mut incomplete_clients {
            let mut byte = [0];
            let read = tokio::time::timeout(Duration::from_secs(1), client.read(&mut byte)).await?;
            match read {
                Ok(0) => {}
                Err(error) if error.kind() == std::io::ErrorKind::ConnectionReset => {}
                other => panic!("shutdown must disconnect incomplete requests: {other:?}"),
            }
        }
        assert!(
            !drain.is_finished(),
            "shutdown must wait for accepted inference"
        );
        assert_eq!(counters.in_flight.load(Ordering::Acquire), 1);

        release.send(())?;
        let envelope = tokio::time::timeout(Duration::from_secs(2), async {
            let mut reply = vec![0; usize::try_from(inference_client.read_u32().await?)?];
            inference_client.read_exact(&mut reply).await?;
            Ok::<Envelope, anyhow::Error>(rmp_serde::from_slice(&reply)?)
        })
        .await??;
        assert_eq!(envelope.id, 42);
        assert!(
            matches!(envelope.to_response()?, Response::Embeddings { vectors }
            if vectors == [vec![1.0, 0.0]])
        );
        tokio::time::timeout(Duration::from_secs(2), drain).await??;
        assert_eq!(counters.in_flight.load(Ordering::Acquire), 0);
        Ok(())
    }

    #[tokio::test]
    async fn inference_panic_becomes_a_protocol_error() {
        let response = run_blocking_request("Inference", || panic!("test inference failure")).await;
        assert!(matches!(response, Response::Error { code, message }
            if code == error_codes::INTERNAL && message.contains("Inference task failed")));
    }

    async fn check_controls_during_database_wait(
        state: &Arc<Mutex<DaemonState>>,
        started: &tokio::sync::Notify,
    ) -> anyhow::Result<()> {
        started.notified().await;
        anyhow::ensure!(matches!(
            handle_request(Request::Health, state).await,
            Response::Health { .. }
        ));
        anyhow::ensure!(matches!(
            handle_request(Request::Status, state).await,
            Response::Status { .. }
        ));
        let inference = handle_request(
            Request::Embed {
                texts: vec!["search another archive".into()],
                model: "hash".into(),
                dims: Some(128),
            },
            state,
        )
        .await;
        anyhow::ensure!(matches!(inference,
            Response::Embeddings { vectors } if vectors.len() == 1 && vectors[0].len() == 128));
        anyhow::ensure!(matches!(
            handle_request(Request::Shutdown, state).await,
            Response::Shutdown { ok: true }
        ));
        Ok(())
    }

    /// A single executor thread exposes synchronous SQLite waits. Use an
    /// exclusive rollback-journal transaction so both reads and writes wait.
    #[tokio::test]
    async fn database_job_requests_keep_daemon_controls_responsive() -> anyhow::Result<()> {
        for operation in ["submit", "cancel", "status"] {
            let dir = tempfile::tempdir()?;
            let db = dir.path().join("archive.db");
            let storage = crate::storage::Storage::open(&db)?;
            storage.upsert_embedding_job(&db.to_string_lossy(), "default", 0)?;
            drop(storage);
            let writer = rusqlite::Connection::open(&db)?;
            writer.execute_batch("PRAGMA journal_mode = DELETE; BEGIN EXCLUSIVE")?;

            let (_worker, handle) = EmbeddingWorker::new();
            let state = Arc::new(Mutex::new(DaemonState::with_memory_limit(4, 0)));
            state.lock().await.worker_handle = Some(handle);
            let request = match operation {
                "submit" => Request::SubmitEmbeddingJob {
                    db_path: db.to_string_lossy().into_owned(),
                    index_path: dir.path().join("index").to_string_lossy().into_owned(),
                    model_id: "default".into(),
                    two_tier: false,
                    fast_model: None,
                    quality_model: Some("hash".into()),
                },
                "cancel" => Request::CancelEmbeddingJob {
                    db_path: db.to_string_lossy().into_owned(),
                    model_id: None,
                },
                _ => Request::EmbeddingJobStatus {
                    db_path: Some(db.to_string_lossy().into_owned()),
                },
            };
            let started = Arc::new(tokio::sync::Notify::new());
            let task_started = Arc::clone(&started);
            let task_state = Arc::clone(&state);
            let task = tokio::spawn(async move {
                task_started.notify_one();
                handle_request(request, &task_state).await
            });
            let controls = tokio::time::timeout(
                Duration::from_secs(1),
                check_controls_during_database_wait(&state, &started),
            )
            .await;
            let still_waiting = !task.is_finished();
            // Release the real database lock even if responsiveness failed.
            writer.execute_batch("ROLLBACK")?;
            let response = tokio::time::timeout(Duration::from_secs(2), task).await;
            controls??;
            anyhow::ensure!(still_waiting, "{operation} stopped waiting before unlock");
            match (operation, response??) {
                (
                    "submit",
                    Response::JobSubmitted {
                        estimated_docs: 0, ..
                    },
                )
                | ("cancel", Response::JobCancelled { cancelled_count: 1 }) => {}
                ("status", Response::JobStatus { jobs }) => {
                    assert_eq!(jobs.len(), 1);
                    assert_eq!(jobs[0].status, "pending");
                }
                (_, response) => anyhow::bail!("{operation} failed after unlock: {response:?}"),
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn abandoned_submission_still_reaches_worker_after_database_unlock() -> anyhow::Result<()>
    {
        let dir = tempfile::tempdir()?;
        let db = dir.path().join("archive.db");
        drop(crate::storage::Storage::open(&db)?);
        let writer = rusqlite::Connection::open(&db)?;
        writer.execute_batch("BEGIN IMMEDIATE")?;
        let (worker, handle) = EmbeddingWorker::new();
        let state = Arc::new(Mutex::new(DaemonState::with_memory_limit(1, 0)));
        state.lock().await.worker_handle = Some(handle);
        let request = Request::SubmitEmbeddingJobWithDimensions {
            job: EmbeddingJobConfig {
                db_path: db.clone(),
                index_path: dir.path().join("index"),
                two_tier: false,
                fast_model: None,
                quality_model: Some("hash".into()),
            },
            dimensions: 128,
        };
        let started = Arc::new(tokio::sync::Notify::new());
        let task_started = Arc::clone(&started);
        let task_state = Arc::clone(&state);
        let task = tokio::spawn(async move {
            task_started.notify_one();
            handle_request(request, &task_state).await
        });
        started.notified().await;
        let waiting = !task.is_finished();
        task.abort();
        let abandoned = task.await;
        writer.execute_batch("ROLLBACK")?;
        anyhow::ensure!(waiting, "Submission did not wait for the archive writer");
        anyhow::ensure!(abandoned.is_err_and(|error| error.is_cancelled()));

        // Simulate shutdown after the caller disappears. The blocking task
        // retains its queue sender through registration and delivery, so the
        // worker cannot exit between those two steps.
        drop(state.lock().await.worker_handle.take());
        tokio::time::timeout(Duration::from_secs(5), worker.run()).await?;
        let jobs = crate::storage::Storage::embedding_job_history(&db)?;
        assert_eq!(jobs.len(), 1);
        assert_eq!(
            jobs[0].status,
            crate::storage::EmbeddingJobStatus::Completed
        );
        assert_eq!(jobs[0].total_docs, 0);
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn duplicate_start_cannot_replace_a_live_or_draining_daemon() -> anyhow::Result<()> {
        use std::os::unix::fs::MetadataExt;

        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("xf.sock");
        let pid = dir.path().join("xf.pid");
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let start = || {
            let (socket, pid, barrier) = (socket.clone(), pid.clone(), barrier.clone());
            tokio::spawn(async move {
                barrier.wait().await;
                endpoint::bind(&socket, &pid).await
            })
        };
        let (first, second) = tokio::try_join!(start(), start())?;
        assert_ne!(first.is_ok(), second.is_ok());
        let (listener, owner) = first.or(second)?;
        let inode = std::fs::symlink_metadata(&socket)?.ino();
        let client = UnixStream::connect(&socket).await?;
        let _accepted = listener.accept().await?;
        drop(client);
        drop(listener);
        assert!(endpoint::bind(&socket, &pid).await.is_err());
        assert!(
            endpoint::bind(&dir.path().join("elsewhere.sock"), &pid)
                .await
                .is_err()
        );
        assert_eq!(std::fs::symlink_metadata(&socket)?.ino(), inode);
        assert_eq!(
            std::fs::read_to_string(&pid)?,
            std::process::id().to_string()
        );
        drop(owner);
        assert!(!socket.exists() && !pid.exists());
        let _restarted = endpoint::bind(&socket, &pid).await?;
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn startup_distinguishes_legacy_live_stale_and_unrelated_paths() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("xf.sock");
        let pid = dir.path().join("xf.pid");
        std::fs::write(&socket, "keep socket-path data")?;
        assert!(endpoint::bind(&socket, &pid).await.is_err());
        assert_eq!(std::fs::read_to_string(&socket)?, "keep socket-path data");
        std::fs::rename(&socket, dir.path().join("saved"))?;
        std::os::unix::fs::symlink(dir.path().join("saved"), &socket)?;
        assert!(endpoint::bind(&socket, &pid).await.is_err());
        assert!(std::fs::symlink_metadata(&socket)?.is_symlink());
        std::fs::rename(&socket, dir.path().join("saved-link"))?;

        let legacy = std::os::unix::net::UnixListener::bind(&socket)?;
        assert!(endpoint::bind(&socket, &pid).await.is_err());
        legacy.set_nonblocking(true)?;
        let _probe = legacy.accept()?;
        drop(legacy);
        std::fs::write(&pid, "keep PID-path data")?;
        assert!(endpoint::bind(&socket, &pid).await.is_err());
        assert_eq!(std::fs::read_to_string(&pid)?, "keep PID-path data");
        let mut child = std::process::Command::new("true").spawn()?;
        let exited_pid = child.id();
        child.wait()?;
        std::fs::write(&pid, exited_pid.to_string())?;
        let (listener, _owner) = endpoint::bind(&socket, &pid).await?;
        let _client = UnixStream::connect(&socket).await?;
        let _accepted = listener.accept().await?;
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shutdown_preserves_replaced_socket_and_rewritten_pid() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let socket = dir.path().join("xf.sock");
        let pid = dir.path().join("xf.pid");
        let (_listener, owner) = endpoint::bind(&socket, &pid).await?;
        std::fs::rename(&socket, dir.path().join("old.sock"))?;
        std::fs::write(&socket, "replacement")?;
        std::fs::write(&pid, "12345678")?;
        drop(owner);
        assert_eq!(std::fs::read_to_string(socket)?, "replacement");
        assert_eq!(std::fs::read_to_string(pid)?, "12345678");
        Ok(())
    }

    #[test]
    fn custom_sockets_have_distinct_pid_paths_and_explicit_paths_are_preserved() {
        let mut config = DaemonConfig::with_paths("custom.sock".into(), "selected.pid".into());
        config.set_socket_path("custom.sock".into());
        assert_eq!(config.pid_path, PathBuf::from("selected.pid"));
        config.set_socket_path("custom.alt".into());
        assert_eq!(config.pid_path, PathBuf::from("custom.alt.pid"));
        let standard = DaemonConfig::default_socket_path();
        assert_eq!(
            DaemonConfig::pid_path_for_socket(&standard),
            standard.with_extension("pid")
        );
    }

    #[test]
    fn test_default_config() {
        let config = DaemonConfig::default();
        assert!(config.socket_path.to_string_lossy().contains("xf-daemon"));
        assert!(config.pid_path.to_string_lossy().contains("xf-daemon"));
        assert_eq!(config.idle_timeout, Duration::from_secs(30 * 60));
        assert_eq!(config.max_models, DEFAULT_MAX_MODELS);
    }

    #[test]
    fn test_config_builder() {
        let config = DaemonConfig::default()
            .with_idle_timeout(Duration::from_secs(60))
            .with_max_models(8);

        assert_eq!(config.idle_timeout, Duration::from_secs(60));
        assert_eq!(config.max_models, 8);
    }

    #[test]
    fn test_daemon_state_new() {
        let state = DaemonState::new(4);
        assert_eq!(state.models.total_models(), 0);
        assert_eq!(state.counters.requests_served.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_daemon_state_touch() {
        let mut state = DaemonState::new(4);
        let before = state.last_request;
        std::thread::sleep(std::time::Duration::from_millis(10));
        state.touch();
        assert!(state.last_request > before);
    }

    #[tokio::test]
    async fn incompatible_quality_dimensions_leave_previous_jobs_running() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let db = dir.path().join("archive.db");
        let storage = crate::storage::Storage::open(&db)?;
        let old = storage.upsert_embedding_job(&db.to_string_lossy(), "fast", 1)?;
        storage.start_embedding_job(old)?;
        let (_worker, handle) = EmbeddingWorker::new();
        let state = Arc::new(Mutex::new(DaemonState::new(1)));
        state.lock().await.worker_handle = Some(handle);
        let request = Request::SubmitEmbeddingJobWithDimensions {
            job: EmbeddingJobConfig {
                db_path: db,
                index_path: dir.path().join("index"),
                two_tier: true,
                fast_model: Some("hash".into()),
                quality_model: Some("all-MiniLM-L6-v2".into()),
            },
            dimensions: 128,
        };
        assert!(matches!(handle_request(request, &state).await,
            Response::Error {code: error_codes::INVALID_REQUEST, message} if message.contains("quality")));
        assert!(storage.embedding_job_is_running(old)?);
        Ok(())
    }

    #[tokio::test]
    async fn invalid_models_preserve_running_jobs_and_published_vectors() -> anyhow::Result<()> {
        use crate::storage::Storage;

        let dir = tempfile::tempdir()?;
        let db = dir.path().join("archive.db");
        let storage = Storage::open(&db)?;
        let slots = ["default", "fast", "quality"];
        let previous = storage.submit_embedding_jobs(&db.to_string_lossy(), &slots, 1)?;
        let mut originals = Vec::new();
        for (&slot, &id) in slots.iter().zip(&previous.job_ids) {
            storage.store_embedding_with_model("published", "like", &[1.0, 0.0], None, slot)?;
            assert!(storage.claim_embedding_job(id, 1, &previous.archive_id)?);
            originals.push((slot, id, storage.get_embedding_generation(slot)?));
        }
        let (_worker, handle) = EmbeddingWorker::new();
        let state = Arc::new(Mutex::new(DaemonState::with_memory_limit(1, 0)));
        state.lock().await.worker_handle = Some(handle.clone());

        for name in [
            "unknown-embedder",
            "flashrank-nano",
            "minishlab/potion-retrieval-32M",
        ] {
            for (slot, two_tier, fast, quality) in [
                ("default", false, None, Some(name)),
                ("default", false, Some(name), None),
                ("fast", true, Some(name), Some("hash")),
                ("quality", true, Some("hash"), Some(name)),
            ] {
                // 512 is the unsupported model's native width: a dimension
                // check alone must not allow that model to replace live work.
                for dimensions in [None, Some(512)] {
                    let config = EmbeddingJobConfig {
                        db_path: db.clone(),
                        index_path: dir.path().join("index"),
                        two_tier,
                        fast_model: fast.map(str::to_owned),
                        quality_model: quality.map(str::to_owned),
                    };
                    let request = if let Some(dimensions) = dimensions {
                        Request::SubmitEmbeddingJobWithDimensions {
                            job: config,
                            dimensions,
                        }
                    } else {
                        Request::SubmitEmbeddingJob {
                            db_path: config.db_path.to_string_lossy().into_owned(),
                            index_path: config.index_path.to_string_lossy().into_owned(),
                            model_id: slot.into(),
                            two_tier,
                            fast_model: config.fast_model,
                            quality_model: config.quality_model,
                        }
                    };
                    let response = handle_request(request, &state).await;
                    assert!(matches!(response,
                        Response::Error { code: error_codes::INVALID_REQUEST, message }
                            if message.contains(name) && message.contains(slot)));
                    assert!(!handle.has_active_work());
                    assert_eq!(storage.get_all_jobs()?.len(), originals.len());
                    for (published_slot, id, generation) in &originals {
                        assert!(storage.embedding_job_is_running(*id)?);
                        assert_eq!(
                            storage.get_embedding_generation(published_slot)?,
                            *generation
                        );
                        assert_eq!(
                            storage.sample_embedding(published_slot)?,
                            Some(vec![1.0, 0.0])
                        );
                    }
                }
            }
        }
        assert!(!dir.path().join("index").exists());
        Ok(())
    }

    #[tokio::test]
    async fn full_queue_preserves_the_current_submission() -> anyhow::Result<()> {
        use crate::storage::Storage;

        let dir = tempfile::tempdir()?;
        let db = dir.path().join("archive.db");
        let storage = Storage::open(&db)?;
        let original = storage.upsert_embedding_job(&db.to_string_lossy(), "default", 1)?;
        let (_worker, handle) = EmbeddingWorker::new();
        let state = Arc::new(Mutex::new(DaemonState::new(1)));
        state.lock().await.worker_handle = Some(handle.clone());
        let mut reservations = Vec::new();
        while let Ok(permit) = handle.try_reserve_submission() {
            reservations.push(permit);
        }
        let response = handle_request(
            Request::SubmitEmbeddingJob {
                db_path: db.to_string_lossy().into_owned(),
                index_path: dir.path().join("index").to_string_lossy().into_owned(),
                model_id: "default".into(),
                two_tier: false,
                fast_model: None,
                quality_model: None,
            },
            &state,
        )
        .await;
        assert!(
            matches!(response, Response::Error { code, .. } if code == error_codes::OVERLOADED)
        );
        assert_eq!(
            storage
                .get_embedding_job(original)?
                .unwrap()
                .status
                .as_str(),
            "pending"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_handle_health_request() {
        let state = Arc::new(Mutex::new(DaemonState::new(4)));
        let response = handle_request(Request::Health, &state).await;

        match response {
            Response::Health {
                uptime_secs,
                models_loaded,
            } => {
                assert!(uptime_secs < 5); // Should be very quick
                assert_eq!(models_loaded, 0);
            }
            _ => panic!("expected Health response"),
        }
    }

    #[tokio::test]
    async fn test_handle_embed_request() {
        let state = Arc::new(Mutex::new(DaemonState::new(4)));

        let response = handle_request(
            Request::Embed {
                texts: vec!["hello world".to_string()],
                model: "hash".to_string(),
                dims: None,
            },
            &state,
        )
        .await;

        match response {
            Response::Embeddings { vectors } => {
                assert_eq!(vectors.len(), 1);
                assert_ne!(vectors[0], Vec::<f32>::new());
            }
            Response::Error { message, .. } => {
                panic!("unexpected error: {message}");
            }
            _ => panic!("expected Embeddings response"),
        }
    }

    #[tokio::test]
    async fn daemon_hash_queries_match_the_indexer_at_every_supported_width() -> anyhow::Result<()>
    {
        use crate::model_registry::{EmbedderConfig, ModelRegistry};

        let state = Arc::new(Mutex::new(DaemonState::new(1)));
        let texts = ["orbital telescope spectroscopy", "world cup football"];
        for width in [128, 256, 384, 512, 768, 1024] {
            let mut config = EmbedderConfig::new("hash");
            config.dimensions = Some(width);
            let expected = ModelRegistry::new()
                .embedder(&config)?
                .embed_queries(&texts)?;
            let response = handle_request(
                Request::Embed {
                    model: "fnv1a".into(),
                    texts: texts.iter().map(ToString::to_string).collect(),
                    dims: Some(width),
                },
                &state,
            )
            .await;
            let Response::Embeddings { vectors } = response else {
                anyhow::bail!("expected hash embeddings at width {width}, got {response:?}");
            };
            assert_eq!(vectors, expected, "hash bucket mismatch at width {width}");
        }
        for width in [0, usize::MAX] {
            let response = handle_request(
                Request::Embed {
                    model: "hash".into(),
                    texts: vec![texts[0].into()],
                    dims: Some(width),
                },
                &state,
            )
            .await;
            assert!(
                matches!(response, Response::Error { code, .. } if code == error_codes::INVALID_REQUEST)
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_handle_status_request() {
        let state = Arc::new(Mutex::new(DaemonState::new(4)));

        // Load a model first
        {
            let s = state.lock().await;
            s.models.get_embedder("hash").unwrap();
        }

        let response = handle_request(Request::Status, &state).await;

        match response {
            Response::Status {
                uptime_secs,
                models,
                in_flight,
                queue_len,
                ..
            } => {
                assert!(uptime_secs < 5);
                assert_eq!(models.len(), 1);
                assert_eq!(in_flight, 0);
                assert_eq!(queue_len, 0);
            }
            _ => panic!("expected Status response"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shutdown_wakes_the_listener_after_acknowledgement() -> anyhow::Result<()> {
        let state = Arc::new(Mutex::new(DaemonState::new(1)));
        let signal = Arc::clone(&state.lock().await.shutdown_signal);
        let (mut client, server) = UnixStream::pair()?;
        let handler = tokio::spawn(handle_connection(server, state));
        let request = rmp_serde::to_vec(&Envelope::from_request(7, &Request::Shutdown)?)?;
        client.write_u32(u32::try_from(request.len())?).await?;
        client.write_all(&request).await?;
        tokio::time::timeout(Duration::from_secs(2), signal.notified()).await?;
        let mut reply = vec![0; client.read_u32().await? as usize];
        client.read_exact(&mut reply).await?;
        let envelope: Envelope = rmp_serde::from_slice(&reply)?;
        assert_eq!(envelope.id, 7);
        assert!(matches!(
            envelope.to_response()?,
            Response::Shutdown { ok: true }
        ));
        handler.await??;
        Ok(())
    }

    #[test]
    fn idle_timeout_preserves_queued_background_work() {
        let mut state = DaemonState::new(1);
        state.last_request = Instant::now() - Duration::from_secs(5);
        let timeout = Duration::from_secs(1);
        assert_eq!(state.remaining_idle_time(timeout), None);
        let (worker, handle) = EmbeddingWorker::new();
        state.worker_handle = Some(handle.clone());
        let config = EmbeddingJobConfig {
            db_path: PathBuf::from("archive.db"),
            index_path: PathBuf::from("index"),
            two_tier: false,
            fast_model: None,
            quality_model: None,
        };
        let storage = crate::storage::Storage::open_memory().unwrap();
        let submission = storage
            .submit_embedding_jobs("archive.db", &["default"], 0)
            .unwrap();
        handle.enqueue_reserved(
            handle.try_reserve_submission().unwrap(),
            config,
            submission,
            None,
        );
        assert_eq!(state.remaining_idle_time(timeout), Some(timeout));
        drop(worker);
        assert_eq!(state.remaining_idle_time(timeout), None);
    }

    #[tokio::test]
    async fn test_handle_unknown_model() {
        let state = Arc::new(Mutex::new(DaemonState::new(4)));

        let response = handle_request(
            Request::Embed {
                texts: vec!["hello".to_string()],
                model: "unknown-xyz".to_string(),
                dims: None,
            },
            &state,
        )
        .await;

        match response {
            Response::Error { code, .. } => {
                assert_eq!(code, error_codes::MODEL_LOAD_FAILED);
            }
            _ => panic!("expected Error response"),
        }
    }

    #[test]
    fn test_get_rss_mb() {
        let rss = get_process_rss_mb();
        // Should return something >= 0
        assert!(rss >= 0.0);
    }

    #[test]
    fn test_with_paths() {
        let config = DaemonConfig::with_paths(
            PathBuf::from("/tmp/custom.sock"),
            PathBuf::from("/tmp/custom.pid"),
        );
        assert_eq!(config.socket_path, PathBuf::from("/tmp/custom.sock"));
        assert_eq!(config.pid_path, PathBuf::from("/tmp/custom.pid"));
        // Other defaults should still hold
        assert_eq!(config.max_models, DEFAULT_MAX_MODELS);
        assert_eq!(config.idle_timeout, Duration::from_secs(30 * 60));
    }

    #[test]
    fn test_with_resources() {
        let resources = ResourceConfig {
            socket_path: Some(PathBuf::from("/tmp/res.sock")),
            idle_timeout: Duration::from_secs(120),
            ..ResourceConfig::default()
        };
        let config = DaemonConfig::default().with_resources(resources);
        assert_eq!(config.socket_path, PathBuf::from("/tmp/res.sock"));
        assert_eq!(config.idle_timeout, Duration::from_secs(120));
    }

    #[test]
    fn test_with_resources_no_socket_override() {
        let resources = ResourceConfig {
            socket_path: None,
            idle_timeout: Duration::from_secs(60),
            ..ResourceConfig::default()
        };
        let default_socket = DaemonConfig::default().socket_path;
        let config = DaemonConfig::default().with_resources(resources);
        // Socket path should stay at default when ResourceConfig has None
        assert_eq!(config.socket_path, default_socket);
        assert_eq!(config.idle_timeout, Duration::from_secs(60));
    }

    #[test]
    fn test_uptime_secs() {
        let state = DaemonState::new(4);
        // Just created, uptime should be 0 or very close
        assert!(state.uptime_secs() < 2);
    }

    #[test]
    fn test_daemon_state_requests_served_starts_zero() {
        let state = DaemonState::new(4);
        assert_eq!(state.counters.requests_served.load(Ordering::Relaxed), 0);
        assert_eq!(state.counters.in_flight.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_model_daemon_new() {
        let config = DaemonConfig::default().with_max_models(2);
        let daemon = ModelDaemon::new(config);
        assert_eq!(daemon.config.max_models, 2);
    }

    #[tokio::test]
    async fn test_handle_rerank_none_model() {
        let state = Arc::new(Mutex::new(DaemonState::new(4)));

        let response = handle_request(
            Request::Rerank {
                query: "test query".to_string(),
                documents: vec!["doc".to_string()],
                model: "none".to_string(),
            },
            &state,
        )
        .await;

        match response {
            Response::Error { code, .. } => {
                assert_eq!(code, error_codes::UNKNOWN_MODEL);
            }
            _ => panic!("expected Error response for 'none' reranker"),
        }
    }

    #[test]
    fn test_enforce_memory_pressure_evicts_when_rss_exceeds_limit() {
        // Set a 1 MB limit so current process RSS is guaranteed to exceed it on Linux/macOS
        let mut state = DaemonState::with_memory_limit(4, 1);
        state.models.get_embedder("hash").unwrap();
        assert_eq!(state.models.total_models(), 1);

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            let evicted = state.enforce_memory_pressure();
            assert_eq!(evicted, 1);
            assert_eq!(state.models.total_models(), 0);
        }
    }

    #[test]
    fn test_enforce_memory_pressure_noop_when_empty() {
        let mut state = DaemonState::with_memory_limit(4, 1);
        assert_eq!(state.enforce_memory_pressure(), 0);
    }

    #[test]
    fn test_enforce_memory_pressure_respects_unlimited_and_high_limit() {
        // memory_limit_mb == 0 disables RSS cap
        let mut unlimited = DaemonState::with_memory_limit(4, 0);
        unlimited.models.get_embedder("hash").unwrap();
        assert_eq!(unlimited.check_and_evict_under_pressure(4096.0, false), 0);
        assert_eq!(unlimited.models.total_models(), 1);

        // RSS within limit does not evict; exceeding limit evicts
        let mut capped = DaemonState::with_memory_limit(4, 1024);
        capped.models.get_embedder("hash").unwrap();
        assert_eq!(capped.check_and_evict_under_pressure(512.0, false), 0);
        assert_eq!(capped.models.total_models(), 1);
        assert_eq!(capped.check_and_evict_under_pressure(1500.0, false), 1);
        assert_eq!(capped.models.total_models(), 0);
    }

    #[test]
    fn test_enforce_memory_pressure_evicts_on_system_pressure() {
        let mut state = DaemonState::with_memory_limit(4, 0);
        state.models.get_embedder("hash").unwrap();
        assert_eq!(state.models.total_models(), 1);

        let system_pressure = state.memory_monitor.evaluate_pressure(1000, 100);
        assert!(system_pressure);
        let evicted = state.check_and_evict_under_pressure(10.0, system_pressure);
        assert_eq!(evicted, 1);
        assert_eq!(state.models.total_models(), 0);
    }

    #[test]
    fn memory_pressure_retains_active_model_handles_without_reloading() {
        let mut state = DaemonState::with_memory_limit(4, 1);
        let active = state.models.get_embedder("hash").unwrap();
        assert_eq!(state.check_and_evict_under_pressure(4096.0, true), 0);
        assert_eq!(state.models.total_models(), 1);
        let cached = state.models.get_embedder("hash").unwrap();
        assert!(Arc::ptr_eq(&active, &cached));
        drop(cached);
        drop(active);
        assert_eq!(state.check_and_evict_under_pressure(4096.0, true), 1);
        assert_eq!(state.models.total_models(), 0);
    }

    #[tokio::test]
    async fn test_handle_request_embed_evicts_under_memory_pressure() {
        let state = Arc::new(Mutex::new(DaemonState::with_memory_limit(4, 1)));
        {
            let s = state.lock().await;
            s.models.get_embedder("hash").unwrap();
            // Second hit bumps requests_served to 2
            s.models.get_embedder("hash").unwrap();
            let loaded = s.models.loaded_models();
            drop(s);
            assert_eq!(loaded.len(), 1);
            assert_eq!(loaded[0].requests_served, 2);
        }

        let response = handle_request(
            Request::Embed {
                texts: vec!["memory pressure eviction check".to_string()],
                model: "hash".to_string(),
                dims: None,
            },
            &state,
        )
        .await;

        match response {
            Response::Embeddings { vectors } => {
                assert_eq!(vectors.len(), 1);
                assert_ne!(vectors[0], Vec::<f32>::new());
            }
            other => panic!("expected Embeddings response, got {other:?}"),
        }

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            // Because RSS exceeds 1 MB, enforce_memory_pressure unloaded the cached model
            // (requests_served=2) before reloading it freshly (requests_served=1).
            let loaded = state.lock().await.models.loaded_models();
            assert_eq!(loaded.len(), 1);
            assert_eq!(loaded[0].requests_served, 1);
        }
    }

    #[tokio::test]
    async fn test_model_daemon_new_propagates_memory_limit_from_config() {
        let resources = ResourceConfig {
            memory_limit_mb: 768,
            ..ResourceConfig::default()
        };
        let config = DaemonConfig::default().with_resources(resources);
        let daemon = ModelDaemon::new(config);
        let s = daemon.state.lock().await;
        assert_eq!(s.memory_limit_mb, 768);
    }
}
