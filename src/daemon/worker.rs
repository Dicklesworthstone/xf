//! Background embedding worker for the daemon.
//!
//! Handles embedding jobs submitted to the daemon, processing them in the background
//! with progress tracking and cancellation support.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use tokio::sync::mpsc;
use tracing::{error, info, warn};

use crate::storage::Storage;

/// Configuration for an embedding job.
#[derive(Debug, Clone)]
pub struct EmbeddingJobConfig {
    /// Path to the SQLite database.
    pub db_path: PathBuf,
    /// Path to the index directory.
    pub index_path: PathBuf,
    /// Whether to use two-tier embedding.
    pub two_tier: bool,
    /// Fast tier model name.
    pub fast_model: Option<String>,
    /// Quality tier model name.
    pub quality_model: Option<String>,
}

/// Message types for the worker channel.
#[derive(Debug)]
pub enum WorkerMessage {
    /// Submit a new embedding job.
    Submit(EmbeddingJobConfig),
    /// Cancel jobs for a database path.
    Cancel {
        db_path: PathBuf,
        model_id: Option<String>,
    },
    /// Shutdown the worker.
    Shutdown,
}

/// Handle to communicate with the embedding worker.
#[derive(Clone)]
pub struct EmbeddingWorkerHandle {
    sender: mpsc::Sender<WorkerMessage>,
}

impl EmbeddingWorkerHandle {
    /// Submit a new embedding job.
    pub async fn submit(
        &self,
        config: EmbeddingJobConfig,
    ) -> Result<(), mpsc::error::SendError<WorkerMessage>> {
        self.sender.send(WorkerMessage::Submit(config)).await
    }

    /// Cancel jobs for a database path.
    pub async fn cancel(
        &self,
        db_path: PathBuf,
        model_id: Option<String>,
    ) -> Result<(), mpsc::error::SendError<WorkerMessage>> {
        self.sender
            .send(WorkerMessage::Cancel { db_path, model_id })
            .await
    }

    /// Request worker shutdown.
    pub async fn shutdown(&self) -> Result<(), mpsc::error::SendError<WorkerMessage>> {
        self.sender.send(WorkerMessage::Shutdown).await
    }
}

/// Background embedding worker.
pub struct EmbeddingWorker {
    receiver: mpsc::Receiver<WorkerMessage>,
    /// Flag to signal cancellation of the current job.
    cancel_flag: Arc<AtomicBool>,
}

impl EmbeddingWorker {
    /// Create a new worker and its handle.
    #[must_use]
    pub fn new() -> (Self, EmbeddingWorkerHandle) {
        let (sender, receiver) = mpsc::channel(32);
        let cancel_flag = Arc::new(AtomicBool::new(false));

        let worker = Self {
            receiver,
            cancel_flag,
        };
        let handle = EmbeddingWorkerHandle { sender };

        (worker, handle)
    }

    /// Run the worker loop.
    pub async fn run(mut self) {
        info!("Embedding worker started");

        // Resume any pending jobs on startup
        if let Err(e) = self.resume_pending_jobs().await {
            error!("Failed to resume pending jobs: {}", e);
        }

        while let Some(msg) = self.receiver.recv().await {
            match msg {
                WorkerMessage::Submit(config) => {
                    self.cancel_flag.store(false, Ordering::SeqCst);
                    if let Err(e) = self.process_job(config).await {
                        error!("Embedding job failed: {}", e);
                    }
                }
                WorkerMessage::Cancel { db_path, model_id } => {
                    self.cancel_flag.store(true, Ordering::SeqCst);
                    if let Err(e) = self.cancel_jobs(&db_path, model_id.as_deref()).await {
                        error!("Failed to cancel jobs: {}", e);
                    }
                }
                WorkerMessage::Shutdown => {
                    info!("Embedding worker shutting down");
                    break;
                }
            }
        }

        info!("Embedding worker stopped");
    }

    /// Resume pending jobs from the database.
    #[allow(clippy::unused_async, clippy::unused_async_trait_impl)]
    async fn resume_pending_jobs(&self) -> anyhow::Result<()> {
        // We need a database to check for pending jobs
        // For now, skip this - the daemon will track jobs per-database
        // and resume them when those databases are accessed
        Ok(())
    }

    /// Cancel jobs for a database path.
    #[allow(clippy::unused_async, clippy::unused_async_trait_impl)]
    async fn cancel_jobs(&self, db_path: &Path, model_id: Option<&str>) -> anyhow::Result<()> {
        let storage = Storage::open(db_path)?;
        let db_path_str = db_path.to_string_lossy();
        let cancelled = storage.cancel_embedding_jobs(&db_path_str, model_id)?;
        info!("Cancelled {} embedding jobs for {}", cancelled, db_path_str);
        Ok(())
    }

    /// Process a single embedding job.
    #[allow(clippy::unused_async, clippy::unused_async_trait_impl)]
    async fn process_job(&self, config: EmbeddingJobConfig) -> anyhow::Result<()> {
        let db_path_str = config.db_path.to_string_lossy().to_string();
        let start = Instant::now();

        info!("Starting embedding job for {}", db_path_str);

        // Determine which passes to run
        let is_semantic_model = |m: &str| {
            !matches!(
                m.to_ascii_lowercase().as_str(),
                "hash" | "fnv1a" | "fnv1a-384" | "hash-fnv1a-384"
            )
        };
        let passes: Vec<(&str, String, bool)> = if config.two_tier {
            let fast = config
                .fast_model
                .clone()
                .unwrap_or_else(|| "hash-fnv1a-384".to_string());
            let quality = config
                .quality_model
                .clone()
                .unwrap_or_else(|| "all-MiniLM-L6-v2".to_string());
            let fast_sem = is_semantic_model(&fast);
            let qual_sem = is_semantic_model(&quality);
            vec![("fast", fast, fast_sem), ("quality", quality, qual_sem)]
        } else {
            let model = config
                .quality_model
                .clone()
                .or_else(|| config.fast_model.clone())
                .unwrap_or_else(|| "hash-fnv1a-384".to_string());
            let use_sem = is_semantic_model(&model);
            vec![("default", model, use_sem)]
        };

        for (model_id, model_name, use_semantic) in passes {
            if self.cancel_flag.load(Ordering::SeqCst) {
                warn!("Embedding job cancelled for {}", db_path_str);
                return Ok(());
            }

            // Open fresh storage connection for this pass
            let storage = Storage::open(&config.db_path)?;
            // Capture the source before deciding that it is empty. An import
            // racing this count must not let us publish an obsolete empty slot.
            let empty_stage = storage.stage_embedding_slot(model_id, false)?;
            let total_docs = storage.embeddable_document_count()?;

            // Create job in database (may already exist from submit)
            let job_id = storage.upsert_embedding_job(&db_path_str, model_id, total_docs)?;
            storage.start_embedding_job(job_id)?;
            if total_docs == 0 {
                let canonical_model =
                    crate::model_registry::ModelRegistry::canonical_name(&model_name)
                        .unwrap_or(&model_name);
                if let Err(error) =
                    storage.publish_embedding_slot(empty_stage, model_id, canonical_model)
                {
                    let _ = storage.fail_embedding_job(job_id, &error.to_string());
                    return Err(error);
                }
                storage.complete_embedding_job(job_id)?;
                continue;
            }
            drop(empty_stage);

            info!(
                "Processing {} pass (model: {}) for {}",
                model_id, model_name, db_path_str
            );

            // Generate embeddings (sync operation)
            let db_path = config.db_path.clone();
            let model_id_owned = model_id.to_string();
            let model_name_owned = model_name;

            match self.generate_embeddings_with_progress_sync(
                &db_path,
                &model_id_owned,
                &model_name_owned,
                use_semantic,
                job_id,
            ) {
                Ok(()) => {
                    // Re-open for completion update
                    let storage = Storage::open(&config.db_path)?;
                    storage.complete_embedding_job(job_id)?;
                    info!("{} pass completed for {}", model_id, db_path_str);
                }
                Err(e) => {
                    let err_msg = e.to_string();
                    // Re-open for failure update
                    if let Ok(storage) = Storage::open(&config.db_path) {
                        let _ = storage.fail_embedding_job(job_id, &err_msg);
                    }
                    error!("{} pass failed for {}: {}", model_id, db_path_str, err_msg);
                    return Err(e);
                }
            }
        }

        // Select the requested slot even for an empty archive; readers must not
        // keep using a previously selected slot's stale vectors.
        self.write_vector_indices_sync(&config)?;

        let elapsed = start.elapsed();
        info!(
            "Embedding job completed for {} in {:.1}s",
            db_path_str,
            elapsed.as_secs_f64()
        );

        Ok(())
    }

    /// Generate embeddings with progress tracking.
    ///
    /// Opens its own Storage connection to avoid Send/Sync issues.
    #[allow(clippy::missing_const_for_fn, clippy::too_many_lines)]
    fn generate_embeddings_with_progress_sync(
        &self,
        db_path: &Path,
        model_id: &str,
        model_name: &str,
        use_semantic: bool,
        job_id: i64,
    ) -> anyhow::Result<()> {
        use crate::canonicalize::{canonicalize_for_embedding, content_hash};
        use crate::embedder::Embedder;
        use crate::hash_embedder::HashEmbedder;
        use crate::model_registry::{EmbedderConfig as RegistryConfig, ModelRegistry};
        use std::collections::{HashMap, HashSet};

        type EmbedRecord = (String, String, Vec<f32>, Option<[u8; 32]>);
        const EMBED_CHUNK_SIZE: usize = 1000;
        const PROGRESS_UPDATE_INTERVAL: usize = 100;

        let storage = Storage::open(db_path)?;

        // Create the embedder
        let registry = ModelRegistry::new();
        let mut cfg = RegistryConfig::new(model_name);
        cfg.show_progress = false;
        let embedder_box: Box<dyn Embedder> = if use_semantic {
            registry.embedder(&cfg)?
        } else {
            // Try to get the model from registry, fall back to hash embedder
            match registry.embedder(&cfg) {
                Ok(e) => e,
                Err(_) => Box::new(HashEmbedder::default()),
            }
        };
        let embedder: &dyn Embedder = embedder_box.as_ref();
        let store_batch_size = if embedder.is_semantic() { 50 } else { 100 };

        let stage = storage.stage_embedding_slot(model_id, true)?;
        let staged_storage = stage.storage();

        // Fetch all documents
        let tweets = storage.get_all_tweets(None)?;
        let likes = storage.get_all_likes(None)?;
        let dms = storage.get_all_dms(None)?;
        let grok_msgs = storage.get_all_grok_messages(None)?;
        let bookmarks = storage.get_all_bookmarks(None)?;

        let capacity = tweets.len() + likes.len() + dms.len() + grok_msgs.len() + bookmarks.len();
        let mut docs: Vec<(String, String, &'static str)> = Vec::with_capacity(capacity);

        for tweet in &tweets {
            docs.push((tweet.id.clone(), tweet.full_text.clone(), "tweet"));
        }
        for like in &likes {
            if let Some(ref text) = like.full_text {
                if !text.is_empty() {
                    docs.push((like.tweet_id.clone(), text.clone(), "like"));
                }
            }
        }
        for dm in &dms {
            if !dm.text.is_empty() {
                docs.push((dm.id.clone(), dm.text.clone(), "dm"));
            }
        }
        for msg in &grok_msgs {
            if !msg.message.is_empty() {
                let doc_id = format!(
                    "{}_{}_{}_{}",
                    msg.chat_id,
                    msg.created_at.timestamp(),
                    msg.created_at.timestamp_subsec_nanos(),
                    msg.sender
                );
                docs.push((doc_id, msg.message.clone(), "grok"));
            }
        }
        for bm in &bookmarks {
            if let Some(ref text) = bm.full_text {
                if !text.is_empty() {
                    docs.push((format!("bm_{}", bm.tweet_id), text.clone(), "bookmark"));
                }
            }
        }

        if docs.is_empty() {
            staged_storage.clear_embeddings()?;
            storage.publish_embedding_slot(stage, model_id, embedder.model_name())?;
            return Ok(());
        }

        let embed_cfg = crate::EmbeddingConfig {
            show_progress: false,
            use_semantic,
            model: Some(model_name.to_string()),
            dimensions: None,
            two_tier: false,
            fast_model: None,
            quality_model: None,
        };
        let target_model_name = crate::target_embedding_model_name(&embed_cfg);
        let model_matches_existing =
            crate::stored_model_matches_target(staged_storage, model_id, &embed_cfg, embedder)?;

        // Load existing hashes for this model only if the stored model matches
        let existing_hashes_by_doc = if model_matches_existing {
            staged_storage.load_embedding_hashes_by_doc_for_model(model_id)?
        } else {
            staged_storage.clear_embeddings()?;
            HashMap::new()
        };
        let mut existing_hashes: HashSet<[u8; 32]> = HashSet::new();
        for by_type in existing_hashes_by_doc.values() {
            for hash_val in by_type.values() {
                existing_hashes.insert(*hash_val);
            }
        }

        let mut completed_docs: i64 = 0;
        let mut last_progress_update = 0;

        for chunk in docs.chunks(EMBED_CHUNK_SIZE) {
            // Check cancellation
            if self.cancel_flag.load(Ordering::SeqCst) {
                return Err(anyhow::anyhow!("Job cancelled"));
            }

            let mut batch: Vec<EmbedRecord> = Vec::new();
            let mut candidates: Vec<(String, &'static str, String, [u8; 32])> = Vec::new();

            for (doc_id, text, doc_type) in chunk {
                if *doc_type == "tweet" {
                    crate::embed_post_chunks(staged_storage, embedder, doc_id, text, model_id)?;
                    completed_docs += 1;
                    continue;
                }
                let canonical = canonicalize_for_embedding(text);
                if canonical.is_empty() {
                    completed_docs += 1;
                    continue;
                }
                let hash = content_hash(&canonical);
                if let Some(existing_hash) = existing_hashes_by_doc
                    .get(doc_id)
                    .and_then(|by_type| by_type.get(*doc_type))
                {
                    if existing_hash == &hash {
                        completed_docs += 1;
                        continue;
                    }
                }
                candidates.push((doc_id.clone(), *doc_type, canonical, hash));
            }

            // Load existing embeddings for reuse
            let mut batch_cache: HashMap<[u8; 32], Vec<f32>> = HashMap::new();
            let mut needed_hashes: Vec<[u8; 32]> = Vec::new();
            let mut needed_hashes_set: HashSet<[u8; 32]> = HashSet::new();
            for (_, _, _, hash) in &candidates {
                if existing_hashes.contains(hash) && needed_hashes_set.insert(*hash) {
                    needed_hashes.push(*hash);
                }
            }

            if !needed_hashes.is_empty() {
                let fetched =
                    staged_storage.load_embeddings_by_hashes_for_model(&needed_hashes, model_id)?;
                for (hash, embedding) in fetched {
                    batch_cache.insert(hash, embedding);
                }
            }

            // Find hashes that need computation
            let mut new_hashes: Vec<(String, String, [u8; 32])> = Vec::new();
            let mut new_hashes_set: HashSet<[u8; 32]> = HashSet::new();
            for (doc_id, _doc_type, canonical, hash) in &candidates {
                if batch_cache.contains_key(hash) {
                    continue;
                }
                if new_hashes_set.insert(*hash) {
                    new_hashes.push((doc_id.clone(), canonical.clone(), *hash));
                }
            }

            // Compute new embeddings
            if !new_hashes.is_empty() {
                let computed_embeddings = crate::embed_hashed_documents(embedder, &new_hashes)?;

                for (hash, embedding) in computed_embeddings {
                    batch_cache.insert(hash, embedding);
                }
            }

            // Build batch for storage
            let mut seen_new_hashes: HashSet<[u8; 32]> = HashSet::new();
            for (doc_id, doc_type, _canonical, hash) in candidates {
                if let Some(existing_embedding) = batch_cache.get(&hash) {
                    batch.push((
                        doc_id,
                        doc_type.to_string(),
                        existing_embedding.clone(),
                        Some(hash),
                    ));
                    if !existing_hashes.contains(&hash) {
                        seen_new_hashes.insert(hash);
                    }
                    // Only count as completed if embedding was successfully obtained
                    completed_docs += 1;
                }
            }

            // Store batch
            if !batch.is_empty() {
                for store_chunk in batch.chunks(store_batch_size) {
                    staged_storage.store_embeddings_batch_with_model(store_chunk, model_id)?;
                }
            }

            // Update existing hashes set
            for hash in seen_new_hashes {
                existing_hashes.insert(hash);
            }

            // Update progress periodically
            #[allow(clippy::cast_possible_wrap)]
            if completed_docs - last_progress_update >= PROGRESS_UPDATE_INTERVAL as i64 {
                storage.update_job_progress(job_id, completed_docs)?;
                last_progress_update = completed_docs;
            }
        }

        if self.cancel_flag.load(Ordering::SeqCst) {
            return Err(anyhow::anyhow!("Job cancelled"));
        }
        storage.publish_embedding_slot(stage, model_id, &target_model_name)?;

        // Final progress update only follows successful publication.
        storage.update_job_progress(job_id, completed_docs)?;

        Ok(())
    }

    /// Write vector indices after embedding generation (sync version).
    #[allow(clippy::unused_self)]
    fn write_vector_indices_sync(&self, config: &EmbeddingJobConfig) -> anyhow::Result<()> {
        use crate::vector::{
            VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME, vector_index_filename,
            write_primary_vector_index, write_vector_index_named,
        };

        let index_path = &config.index_path;
        let storage = Storage::open(&config.db_path)?;

        if config.two_tier {
            write_vector_index_named(
                index_path,
                &storage,
                VECTOR_INDEX_FAST_FILENAME,
                Some("fast"),
            )?;
            info!(
                "Wrote fast vector index to {}",
                index_path.join(VECTOR_INDEX_FAST_FILENAME).display()
            );

            let quality_stats = write_vector_index_named(
                index_path,
                &storage,
                VECTOR_INDEX_QUALITY_FILENAME,
                Some("quality"),
            )?;
            info!(
                "Wrote quality vector index to {}",
                index_path.join(VECTOR_INDEX_QUALITY_FILENAME).display()
            );

            let primary_model_id = if quality_stats.record_count > 0 {
                "quality"
            } else {
                "fast"
            };
            // The selected canonical file was published above.
            storage.set_primary_embedding_model_id(primary_model_id)?;
            info!(
                "Selected primary vector index {}",
                index_path
                    .join(vector_index_filename(primary_model_id)?)
                    .display()
            );
        } else {
            write_primary_vector_index(index_path, &storage, "default")?;
            info!("Selected default vector index in {}", index_path.display());
        }

        Ok(())
    }
}

impl Default for EmbeddingWorker {
    fn default() -> Self {
        Self::new().0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_worker_handle_clone() {
        let (_worker, handle) = EmbeddingWorker::new();
        let _handle2 = handle;
    }

    #[test]
    fn test_job_config() {
        let config = EmbeddingJobConfig {
            db_path: PathBuf::from("/path/to/db"),
            index_path: PathBuf::from("/path/to/index"),
            two_tier: true,
            fast_model: Some("hash".to_string()),
            quality_model: Some("miniLM".to_string()),
        };
        assert!(config.two_tier);
        assert_eq!(config.fast_model, Some("hash".to_string()));
    }

    #[tokio::test]
    async fn empty_jobs_finish_every_submitted_pass() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let db_path = directory.path().join("archive.db");
        let storage = Storage::open(&db_path)?;
        storage.store_embedding_with_model("old-primary", "tweet", &[1.0, 0.0], None, "quality")?;
        storage.set_primary_embedding_model_id("quality")?;
        let (worker, _handle) = EmbeddingWorker::new();
        for two_tier in [false, true] {
            let slots: &[&str] = if two_tier {
                &["fast", "quality"]
            } else {
                &["default"]
            };
            let mut submitted = Vec::new();
            for slot in slots {
                storage.store_embedding_with_model("stale", "tweet", &[1.0, 0.0], None, slot)?;
                submitted.push(storage.upsert_embedding_job(
                    &db_path.to_string_lossy(),
                    slot,
                    0,
                )?);
            }
            worker
                .process_job(EmbeddingJobConfig {
                    db_path: db_path.clone(),
                    index_path: directory.path().join("index"),
                    two_tier,
                    fast_model: None,
                    quality_model: None,
                })
                .await?;
            assert_eq!(
                storage.primary_embedding_model_id()?,
                if two_tier { "fast" } else { "default" }
            );
            for id in submitted {
                let job = storage.get_embedding_job(id)?.unwrap();
                assert_eq!(job.status, crate::storage::EmbeddingJobStatus::Completed);
                assert_eq!((job.completed_docs, job.total_docs), (0, 0));
                assert_eq!(storage.embedding_count_for_model(&job.model_id)?, 0);
            }
        }
        Ok(())
    }

    #[test]
    fn test_worker_publishes_quality_without_overwriting_default() -> anyhow::Result<()> {
        use crate::vector::{VECTOR_INDEX_FILENAME, VectorIndex, write_primary_vector_index};

        let directory = tempfile::tempdir()?;
        let db_path = directory.path().join("archive.db");
        let index_path = directory.path().join("index");
        std::fs::create_dir_all(&index_path)?;
        let storage = Storage::open(&db_path)?;
        storage.store_embedding("shared", "tweet", &[1.0, 0.0], None)?;
        storage.store_embedding_with_model("shared", "tweet", &[0.0, 1.0], None, "fast")?;
        storage.store_embedding_with_model("shared", "tweet", &[-1.0, 0.0], None, "quality")?;
        storage.set_embedding_model("default", "hash-fnv1a-384")?;
        storage.set_embedding_model("quality", "all-MiniLM-L6-v2")?;
        write_primary_vector_index(&index_path, &storage, "default")?;
        let default_bytes = std::fs::read(index_path.join(VECTOR_INDEX_FILENAME))?;

        let (worker, _handle) = EmbeddingWorker::new();
        let mut config = EmbeddingJobConfig {
            db_path,
            index_path,
            two_tier: true,
            fast_model: None,
            quality_model: None,
        };
        worker.write_vector_indices_sync(&config)?;
        assert_eq!(storage.primary_embedding_model_id()?, "quality");
        assert_eq!(
            default_bytes,
            std::fs::read(config.index_path.join(VECTOR_INDEX_FILENAME))?
        );
        assert_eq!(
            storage.get_embedding_model("default")?.as_deref(),
            Some("hash-fnv1a-384")
        );
        let quality = VectorIndex::load_from_file_or_storage(&config.index_path, &storage)?;
        let hits = quality.search_top_k(&[1.0, 0.0], 10, None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].score.to_bits(), (-1.0f32).to_bits());
        drop(quality);

        config.two_tier = false;
        worker.write_vector_indices_sync(&config)?;
        assert_eq!(storage.primary_embedding_model_id()?, "default");
        let default = VectorIndex::load_from_file_or_storage(&config.index_path, &storage)?;
        let hits = default.search_top_k(&[1.0, 0.0], 10, None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].score.to_bits(), 1.0f32.to_bits());
        Ok(())
    }

    #[test]
    fn test_worker_selects_fast_when_quality_is_empty() -> anyhow::Result<()> {
        use crate::vector::{VectorIndex, write_primary_vector_index};

        let directory = tempfile::tempdir()?;
        let db_path = directory.path().join("archive.db");
        let index_path = directory.path().join("index");
        std::fs::create_dir_all(&index_path)?;
        let storage = Storage::open(&db_path)?;
        storage.store_embedding("default-doc", "tweet", &[-1.0, 0.0], None)?;
        storage.store_embedding_with_model("fast-doc", "tweet", &[1.0, 0.0], None, "fast")?;
        write_primary_vector_index(&index_path, &storage, "default")?;
        let (worker, _handle) = EmbeddingWorker::new();
        let config = EmbeddingJobConfig {
            db_path,
            index_path,
            two_tier: true,
            fast_model: None,
            quality_model: None,
        };
        worker.write_vector_indices_sync(&config)?;
        assert_eq!(storage.primary_embedding_model_id()?, "fast");
        let index = VectorIndex::load_from_file_or_storage(&config.index_path, &storage)?;
        let hits = index.search_top_k(&[1.0, 0.0], 10, None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "fast-doc");
        Ok(())
    }
}
