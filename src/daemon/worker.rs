//! Background embedding worker for the daemon.
//!
//! Handles embedding jobs submitted to the daemon, processing them in the background
//! with progress tracking and cancellation support.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use tokio::sync::mpsc;
use tracing::{error, info};

use crate::storage::{EmbeddingSourceChanged, EmbeddingStage, EmbeddingSubmission, Storage};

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
    /// Process the immutable job IDs created by one submission, in pass order.
    SubmitRegistered {
        config: EmbeddingJobConfig,
        submission: EmbeddingSubmission,
        activity: EmbeddingJobActivity,
    },
    /// Shutdown the worker.
    Shutdown,
}

/// Keeps queued or running work visible to the daemon's idle timer.
#[derive(Debug)]
pub struct EmbeddingJobActivity(Arc<AtomicUsize>);

impl Drop for EmbeddingJobActivity {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Handle to communicate with the embedding worker.
#[derive(Clone)]
pub struct EmbeddingWorkerHandle {
    sender: mpsc::Sender<WorkerMessage>,
    active_jobs: Arc<AtomicUsize>,
}

impl EmbeddingWorkerHandle {
    /// Reserve a queue slot before replacing any database jobs.
    pub(crate) fn try_reserve_submission(
        &self,
    ) -> Result<mpsc::Permit<'_, WorkerMessage>, mpsc::error::TrySendError<()>> {
        self.sender.try_reserve()
    }

    /// Whether a submission is queued or running.
    #[must_use]
    pub fn has_active_work(&self) -> bool {
        self.active_jobs.load(Ordering::Acquire) > 0
    }

    /// Enqueue without waiting after the database submission commits.
    pub(crate) fn enqueue_reserved(
        &self,
        permit: mpsc::Permit<'_, WorkerMessage>,
        config: EmbeddingJobConfig,
        submission: EmbeddingSubmission,
    ) {
        permit.send(self.registered_message(config, submission));
    }

    fn registered_message(
        &self,
        config: EmbeddingJobConfig,
        submission: EmbeddingSubmission,
    ) -> WorkerMessage {
        self.active_jobs.fetch_add(1, Ordering::AcqRel);
        WorkerMessage::SubmitRegistered {
            config,
            submission,
            activity: EmbeddingJobActivity(Arc::clone(&self.active_jobs)),
        }
    }

    /// Register a new job and queue exactly the IDs returned by storage.
    pub async fn submit(&self, config: EmbeddingJobConfig) -> anyhow::Result<()> {
        let permit = self.sender.clone().reserve_owned().await?;
        let handle = self.clone();
        // Keep registration and delivery in the same blocking task. Dropping
        // the submit future after registration cannot strand a pending row.
        tokio::task::spawn_blocking(move || {
            let storage = Storage::open_existing(&config.db_path)?;
            let slots: &[&str] = if config.two_tier {
                &["fast", "quality"]
            } else {
                &["default"]
            };
            let submission = storage.submit_embedding_jobs(
                &config.db_path.to_string_lossy(),
                slots,
                storage.embeddable_document_count()?,
            )?;
            permit.send(handle.registered_message(config, submission));
            Ok(())
        })
        .await?
    }

    /// Persist cancellation immediately, including for jobs waiting in the queue.
    pub async fn cancel(&self, db_path: PathBuf, model_id: Option<String>) -> anyhow::Result<()> {
        tokio::task::spawn_blocking(move || {
            Storage::open_existing(&db_path)?.cancel_archive_embedding_jobs(model_id.as_deref())
        })
        .await??;
        Ok(())
    }

    /// Request worker shutdown.
    pub async fn shutdown(&self) -> Result<(), mpsc::error::SendError<WorkerMessage>> {
        self.sender.send(WorkerMessage::Shutdown).await
    }
}

/// Background embedding worker.
pub struct EmbeddingWorker {
    receiver: mpsc::Receiver<WorkerMessage>,
}

impl EmbeddingWorker {
    /// Create a new worker and its handle.
    #[must_use]
    pub fn new() -> (Self, EmbeddingWorkerHandle) {
        let (sender, receiver) = mpsc::channel(32);
        let worker = Self { receiver };
        let handle = EmbeddingWorkerHandle {
            sender,
            active_jobs: Arc::new(AtomicUsize::new(0)),
        };
        (worker, handle)
    }

    /// Run the worker loop.
    pub async fn run(mut self) {
        info!("Embedding worker started");

        while let Some(msg) = self.receiver.recv().await {
            match msg {
                WorkerMessage::SubmitRegistered {
                    config,
                    submission,
                    activity,
                } => {
                    let db_path = config.db_path.clone();
                    let attempt = submission.clone();
                    let result =
                        tokio::task::spawn_blocking(move || Self::process_job(&config, &attempt))
                            .await
                            .map_err(anyhow::Error::from)
                            .flatten();
                    if let Err(error) = result {
                        error!("Embedding job failed: {error}");
                        if let Ok(Some(storage)) = open_submission_db(&db_path, &submission) {
                            let message = error.to_string();
                            for id in submission.job_ids {
                                if let Err(err) = storage.fail_submitted_embedding_job(
                                    id,
                                    &message,
                                    &submission.archive_id,
                                ) {
                                    error!("Cannot mark embedding job {id} failed: {err}");
                                }
                            }
                        }
                    }
                    drop(activity);
                }
                WorkerMessage::Shutdown => {
                    info!("Closing the worker queue and draining accepted jobs");
                    self.receiver.close();
                }
            }
        }

        info!("Embedding worker stopped");
    }

    /// Process only jobs registered by this submission. A fresh submission
    /// atomically retires interrupted attempts and supplies fresh IDs.
    fn process_job(
        config: &EmbeddingJobConfig,
        submission: &EmbeddingSubmission,
    ) -> anyhow::Result<()> {
        let job_ids = &submission.job_ids;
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

        anyhow::ensure!(job_ids.len() == passes.len(), "Missing embedding pass IDs");
        for ((model_id, model_name, use_semantic), &job_id) in passes.into_iter().zip(job_ids) {
            let Some(storage) = open_submission_db(&config.db_path, submission)? else {
                return Ok(());
            };
            let count = storage.embeddable_document_count()?;
            if !storage.claim_embedding_job(job_id, count, &submission.archive_id)? {
                continue;
            }
            // Only fall back to the fast slot populated by this submission.
            let fast_ready = model_id == "quality"
                && storage
                    .get_embedding_job(job_ids[0])?
                    .is_some_and(|job| job.status == crate::storage::EmbeddingJobStatus::Completed);
            info!("Processing {model_id} pass (model: {model_name}) for {db_path_str}");
            let pass = EmbeddingPass {
                storage: &storage,
                config,
                model_id,
                job_id,
                archive_id: &submission.archive_id,
                fast_ready,
            };
            // A different connection can update an unrelated slot while this
            // stage is open. Re-read the archive once if this attempt still owns the slot.
            for retry in [false, true] {
                if !storage.embedding_job_is_running(job_id)? {
                    break;
                }
                match pass.generate_embeddings_with_progress_sync(&model_name, use_semantic) {
                    Err(err) if !retry && err.is::<EmbeddingSourceChanged>() => continue,
                    result => {
                        result?;
                        break;
                    }
                }
            }
        }

        let elapsed = start.elapsed();
        info!(
            "Embedding job completed for {} in {:.1}s",
            db_path_str,
            elapsed.as_secs_f64()
        );

        Ok(())
    }
}

/// Inspect identity without running migrations on a replacement at the same path.
fn open_submission_db(
    path: &Path,
    submission: &EmbeddingSubmission,
) -> anyhow::Result<Option<Storage>> {
    if Storage::embedding_db_id_at(path)?.as_deref() != Some(submission.archive_id.as_str()) {
        return Ok(None);
    }
    Storage::open_existing(path).map(Some)
}

struct EmbeddingPass<'a> {
    storage: &'a Storage,
    config: &'a EmbeddingJobConfig,
    model_id: &'a str,
    job_id: i64,
    archive_id: &'a str,
    fast_ready: bool,
}

impl EmbeddingPass<'_> {
    /// Generate embeddings with progress tracking.
    ///
    /// All inference and staging run on the blocking worker thread.
    #[allow(clippy::too_many_lines)]
    fn generate_embeddings_with_progress_sync(
        &self,
        model_name: &str,
        use_semantic: bool,
    ) -> anyhow::Result<()> {
        use crate::canonicalize::{canonicalize_for_embedding, content_hash};
        use crate::embedder::Embedder;
        use crate::hash_embedder::HashEmbedder;
        use crate::model_registry::{EmbedderConfig as RegistryConfig, ModelRegistry};
        use std::collections::{HashMap, HashSet};

        type EmbedRecord = (String, String, Vec<f32>, Option<[u8; 32]>);
        const EMBED_CHUNK_SIZE: usize = 1000;
        const PROGRESS_UPDATE_INTERVAL: usize = 100;

        let Self {
            storage,
            model_id,
            job_id,
            ..
        } = *self;
        let stage = storage.stage_embedding_slot(model_id, true)?;
        if storage.embeddable_document_count()? == 0 {
            stage.storage().clear_embeddings()?;
            let model_name = ModelRegistry::canonical_name(model_name).unwrap_or(model_name);
            return self.publish_index(stage, model_name);
        }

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
            return self.publish_index(stage, embedder.model_name());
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
            if !storage.embedding_job_is_running(job_id)? {
                return Ok(());
            }

            let mut batch: Vec<EmbedRecord> = Vec::new();
            let mut candidates: Vec<(String, &'static str, String, [u8; 32])> = Vec::new();

            for (idx, (doc_id, text, doc_type)) in chunk.iter().enumerate() {
                if idx % store_batch_size == 0 && !storage.embedding_job_is_running(job_id)? {
                    return Ok(());
                }
                if crate::document_needs_chunks(embedder, doc_id, doc_type, text)? {
                    crate::embed_document_chunks(
                        staged_storage,
                        embedder,
                        doc_id,
                        doc_type,
                        text,
                        model_id,
                    )?;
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
            for documents in new_hashes.chunks(store_batch_size) {
                if !storage.embedding_job_is_running(job_id)? {
                    return Ok(());
                }
                let computed_embeddings = crate::embed_hashed_documents(embedder, documents)?;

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

        self.publish_index(stage, &target_model_name)
    }

    /// Build the cache privately, then install the finished file and select
    /// its slot while SQLite holds the job ownership and generation checks.
    fn publish_index(&self, stage: EmbeddingStage<'_>, model_name: &str) -> anyhow::Result<()> {
        let Self {
            storage,
            model_id,
            job_id,
            fast_ready,
            ..
        } = *self;
        let index_path = &self.config.index_path;
        if !storage.embedding_job_is_running(job_id)? {
            return Ok(());
        }
        std::fs::create_dir_all(index_path)?;
        let temporary = tempfile::tempdir_in(index_path)?;
        let filename = crate::vector::vector_index_filename(model_id)?;
        let stats = crate::vector::write_vector_index_named(
            temporary.path(),
            stage.storage(),
            filename,
            Some(model_id),
        )?;
        storage.publish_embedding_job_slot(stage, model_id, model_name, job_id, || {
            let current_archive_id = Storage::embedding_db_id_at(&self.config.db_path)?;
            anyhow::ensure!(
                current_archive_id.as_deref() == Some(self.archive_id),
                "Archive database was replaced while generating embeddings"
            );
            let primary = if fast_ready && stats.record_count == 0 {
                "fast"
            } else {
                model_id
            };
            storage.set_primary_embedding_model_id(primary)?;
            if stats.record_count > 0 {
                std::fs::rename(temporary.path().join(filename), index_path.join(filename))?;
            }
            Ok(())
        })?;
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

    #[test]
    fn empty_jobs_finish_every_submitted_pass() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let db_path = directory.path().join("archive.db");
        let storage = Storage::open(&db_path)?;
        storage.store_embedding_with_model("old-primary", "tweet", &[1.0, 0.0], None, "quality")?;
        storage.set_primary_embedding_model_id("quality")?;
        for two_tier in [false, true] {
            let slots: &[&str] = if two_tier {
                &["fast", "quality"]
            } else {
                &["default"]
            };
            for slot in slots {
                storage.store_embedding_with_model("stale", "tweet", &[1.0, 0.0], None, slot)?;
            }
            let submitted = storage.submit_embedding_jobs(&db_path.to_string_lossy(), slots, 0)?;
            EmbeddingWorker::process_job(
                &EmbeddingJobConfig {
                    db_path: db_path.clone(),
                    index_path: directory.path().join("index"),
                    two_tier,
                    fast_model: None,
                    quality_model: None,
                },
                &submitted,
            )?;
            assert_eq!(
                storage.primary_embedding_model_id()?,
                if two_tier { "fast" } else { "default" }
            );
            for id in submitted.job_ids {
                let job = storage.get_embedding_job(id)?.unwrap();
                assert_eq!(job.status, crate::storage::EmbeddingJobStatus::Completed);
                assert_eq!((job.completed_docs, job.total_docs), (0, 0));
                assert_eq!(storage.embedding_count_for_model(&job.model_id)?, 0);
            }
        }
        Ok(())
    }

    #[test]
    fn worker_chunks_long_non_post_documents_in_each_slot() -> anyhow::Result<()> {
        use crate::embedder::Embedder;
        use crate::hash_embedder::HashEmbedder;
        use crate::model::{GrokMessage, Like};
        use crate::storage::EmbeddingJobStatus;
        use crate::vector::{VectorIndex, vector_index_filename};

        let directory = tempfile::tempdir()?;
        let db_path = directory.path().join("archive.db");
        let mut storage = Storage::open(&db_path)?;
        let tail = "orbital telescope spectroscopy";
        let text = format!(
            "{} {}",
            "ordinary introduction ".repeat(200),
            format!("{tail} ").repeat(12)
        );
        storage.store_grok_messages(&[GrokMessage {
            chat_id: "chat_with_underscores".to_string(),
            message: text.clone(),
            sender: "grok_assistant".to_string(),
            created_at: chrono::DateTime::UNIX_EPOCH,
            grok_mode: None,
        }])?;
        storage.store_likes(&[Like {
            tweet_id: "short-like".to_string(),
            full_text: Some("ordinary short document".to_string()),
            expanded_url: None,
        }])?;
        let embedder = HashEmbedder::default();
        let query = embedder.embed(tail)?;
        let legacy = embedder.embed(&crate::canonicalize::canonicalize_for_embedding(&text))?;
        let legacy_score = crate::embedder::dot_product(&query, &legacy);

        for two_tier in [false, true] {
            let slots: &[&str] = if two_tier {
                &["fast", "quality"]
            } else {
                &["default"]
            };
            let config = EmbeddingJobConfig {
                db_path: db_path.clone(),
                index_path: directory.path().join("index"),
                two_tier,
                fast_model: Some("hash".to_string()),
                quality_model: Some("hash".to_string()),
            };
            let submitted = storage.submit_embedding_jobs(&db_path.to_string_lossy(), slots, 2)?;
            EmbeddingWorker::process_job(&config, &submitted)?;
            for job_id in submitted.job_ids {
                let job = storage.get_embedding_job(job_id)?.unwrap();
                assert_eq!(job.status, EmbeddingJobStatus::Completed);
                assert_eq!((job.completed_docs, job.total_docs), (2, 2));
                assert!(storage.embedding_count_for_model(&job.model_id)? > 2);
                let vectors = VectorIndex::load_named(
                    &config.index_path,
                    vector_index_filename(&job.model_id)?,
                )?
                .unwrap();
                let hits = vectors.search_top_k(&query, 10, Some(&["grok"]));
                assert_eq!(hits.len(), 1);
                assert_eq!(hits[0].doc_id, "chat_with_underscores_0_0_grok_assistant");
                assert!(hits[0].score > legacy_score);
            }
        }
        Ok(())
    }

    fn publish_fixture_slots(storage: &Storage, config: &EmbeddingJobConfig) -> anyhow::Result<()> {
        let slots: &[&str] = if config.two_tier {
            &["fast", "quality"]
        } else {
            &["default"]
        };
        let submitted =
            storage.submit_embedding_jobs(&config.db_path.to_string_lossy(), slots, 1)?;
        for (&slot, id) in slots.iter().zip(submitted.job_ids) {
            assert!(storage.claim_embedding_job(id, 1, &submitted.archive_id)?);
            let stage = storage.stage_embedding_slot(slot, true)?;
            let name = storage
                .get_embedding_model(slot)?
                .unwrap_or_else(|| "hash-fnv1a-384".into());
            EmbeddingPass {
                storage,
                config,
                model_id: slot,
                job_id: id,
                archive_id: &submitted.archive_id,
                fast_ready: slot == "quality",
            }
            .publish_index(stage, &name)?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn queued_cancellation_preserves_replacement_and_activity() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let db_path = directory.path().join("archive.db");
        let storage = Storage::open(&db_path)?;
        let config = EmbeddingJobConfig {
            db_path: db_path.clone(),
            index_path: directory.path().join("index"),
            two_tier: false,
            fast_model: None,
            quality_model: None,
        };
        let (worker, handle) = EmbeddingWorker::new();
        handle.submit(config.clone()).await?;
        let cancelled = storage.get_job_status(&db_path.to_string_lossy())?[0].id;
        handle.cancel(db_path.clone(), None).await?;
        // A submission accepted just behind the shutdown message still drains.
        handle.shutdown().await?;
        handle.submit(config).await?;
        let replacement = storage
            .get_job_status(&db_path.to_string_lossy())?
            .into_iter()
            .find(|job| job.id != cancelled)
            .unwrap()
            .id;
        assert!(handle.has_active_work());
        worker.run().await;
        assert!(!handle.has_active_work());
        assert_eq!(
            storage.get_embedding_job(replacement)?.unwrap().status,
            crate::storage::EmbeddingJobStatus::Completed
        );
        // The replaced job ID cannot claim or alter the current attempt.
        let archive_id = Storage::embedding_db_id_at(&db_path)?.unwrap();
        assert!(!storage.claim_embedding_job(cancelled, 0, &archive_id)?);
        Ok(())
    }

    #[tokio::test]
    async fn queued_job_cannot_claim_identical_id_in_rebuilt_archive() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let db_path = directory.path().join("archive.db");
        let storage = Storage::open(&db_path)?;
        let config = EmbeddingJobConfig {
            db_path: db_path.clone(),
            index_path: directory.path().join("index"),
            two_tier: false,
            fast_model: None,
            quality_model: None,
        };
        let (worker, handle) = EmbeddingWorker::new();
        handle.submit(config.clone()).await?;
        let old_id = storage.get_job_status(&db_path.to_string_lossy())?[0].id;
        drop(storage);
        std::fs::rename(&db_path, directory.path().join("retired.db"))?;

        let replacement = Storage::open(&db_path)?;
        let new = replacement.submit_embedding_jobs(&db_path.to_string_lossy(), &["default"], 0)?;
        assert_eq!(new.job_ids[0], old_id);
        handle.shutdown().await?;
        worker.run().await;
        let untouched = replacement.get_embedding_job(old_id)?.unwrap();
        assert_eq!(
            untouched.status,
            crate::storage::EmbeddingJobStatus::Pending
        );
        assert!(!config.index_path.exists());

        EmbeddingWorker::process_job(&config, &new)?;
        let finished = replacement.get_embedding_job(old_id)?.unwrap();
        assert_eq!(
            finished.status,
            crate::storage::EmbeddingJobStatus::Completed
        );
        Ok(())
    }

    #[test]
    fn detached_worker_rolls_back_before_installing_vector_file() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let old_path = dir.path().join("detached.db");
        let old = Storage::open(&old_path)?;
        let job = old.submit_embedding_jobs(&old_path.to_string_lossy(), &["default"], 1)?;
        let id = job.job_ids[0];
        assert!(old.claim_embedding_job(id, 1, &job.archive_id)?);
        let stage = old.stage_embedding_slot("default", false)?;
        stage
            .storage()
            .store_embedding("stale", "tweet", &[1.0, 0.0], None)?;

        // Keep the worker's open connection while its configured path names
        // another database, as it would after an on-disk replacement.
        let config = EmbeddingJobConfig {
            db_path: dir.path().join("archive.db"),
            index_path: dir.path().join("index"),
            two_tier: false,
            fast_model: None,
            quality_model: None,
        };
        let replacement = Storage::open(&config.db_path)?;
        replacement.submit_embedding_jobs(&config.db_path.to_string_lossy(), &["default"], 1)?;
        let pass = EmbeddingPass {
            storage: &old,
            config: &config,
            model_id: "default",
            job_id: id,
            archive_id: &job.archive_id,
            fast_ready: false,
        };
        assert!(pass.publish_index(stage, "hash-fnv1a-384").is_err());
        assert!(
            !config
                .index_path
                .join(crate::vector::VECTOR_INDEX_FILENAME)
                .exists()
        );
        assert_eq!(old.embedding_count_for_model("default")?, 0);
        assert!(old.embedding_job_is_running(id)?);
        Ok(())
    }

    #[test]
    fn empty_quality_does_not_promote_cancelled_fast_pass() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let db_path = directory.path().join("archive.db");
        let storage = Storage::open(&db_path)?;
        storage.store_embedding_with_model("stale", "tweet", &[1.0, 0.0], None, "fast")?;
        let ids =
            storage.submit_embedding_jobs(&db_path.to_string_lossy(), &["fast", "quality"], 0)?;
        storage.cancel_embedding_jobs(&db_path.to_string_lossy(), Some("fast"))?;
        let config = EmbeddingJobConfig {
            db_path,
            index_path: directory.path().join("index"),
            two_tier: true,
            fast_model: None,
            quality_model: None,
        };
        EmbeddingWorker::process_job(&config, &ids)?;
        assert_eq!(storage.primary_embedding_model_id()?, "quality");
        assert_eq!(storage.embedding_count_for_model("quality")?, 0);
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

        let mut config = EmbeddingJobConfig {
            db_path,
            index_path,
            two_tier: true,
            fast_model: None,
            quality_model: None,
        };
        publish_fixture_slots(&storage, &config)?;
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
        publish_fixture_slots(&storage, &config)?;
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
        let config = EmbeddingJobConfig {
            db_path,
            index_path,
            two_tier: true,
            fast_model: None,
            quality_model: None,
        };
        publish_fixture_slots(&storage, &config)?;
        assert_eq!(storage.primary_embedding_model_id()?, "fast");
        let index = VectorIndex::load_from_file_or_storage(&config.index_path, &storage)?;
        let hits = index.search_top_k(&[1.0, 0.0], 10, None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "fast-doc");
        Ok(())
    }
}
