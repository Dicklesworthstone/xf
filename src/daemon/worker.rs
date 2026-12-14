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

pub use super::protocol::EmbeddingJobConfig;

impl EmbeddingJobConfig {
    fn passes(&self) -> Vec<(&'static str, &str)> {
        use crate::model_registry::{EMBEDDER_HASH_FNV1A_384, EMBEDDER_MINILM_L6_V2};
        if self.two_tier {
            vec![
                (
                    "fast",
                    self.fast_model
                        .as_deref()
                        .unwrap_or(EMBEDDER_HASH_FNV1A_384),
                ),
                (
                    "quality",
                    self.quality_model
                        .as_deref()
                        .unwrap_or(EMBEDDER_MINILM_L6_V2),
                ),
            ]
        } else {
            vec![(
                "default",
                self.quality_model
                    .as_deref()
                    .or(self.fast_model.as_deref())
                    .unwrap_or(EMBEDDER_HASH_FNV1A_384),
            )]
        }
    }

    /// Check every selected pass before replacing the previous submission.
    /// Validation uses metadata only; model loading remains with the worker.
    pub(crate) fn validate(&self, dimensions: Option<usize>) -> anyhow::Result<()> {
        for (slot, name) in self.passes() {
            crate::validate_embedding_model(slot, name, dimensions)?;
        }
        Ok(())
    }
}

/// Message types for the worker channel.
#[derive(Debug)]
pub enum WorkerMessage {
    /// Process the immutable job IDs created by one submission, in pass order.
    SubmitRegistered {
        config: EmbeddingJobConfig,
        submission: EmbeddingSubmission,
        dimensions: Option<usize>,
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
        dimensions: Option<usize>,
    ) {
        permit.send(self.registered_message(config, submission, dimensions));
    }

    fn registered_message(
        &self,
        config: EmbeddingJobConfig,
        submission: EmbeddingSubmission,
        dimensions: Option<usize>,
    ) -> WorkerMessage {
        self.active_jobs.fetch_add(1, Ordering::AcqRel);
        WorkerMessage::SubmitRegistered {
            config,
            submission,
            dimensions,
            activity: EmbeddingJobActivity(Arc::clone(&self.active_jobs)),
        }
    }

    /// Register a new job and queue exactly the IDs returned by storage.
    pub async fn submit(&self, config: EmbeddingJobConfig) -> anyhow::Result<()> {
        config.validate(None)?;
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
            permit.send(handle.registered_message(config, submission, None));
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
                    dimensions,
                    activity,
                } => {
                    let db_path = config.db_path.clone();
                    let attempt = submission.clone();
                    let result = tokio::task::spawn_blocking(move || {
                        Self::process_job(&config, &attempt, dimensions)
                    })
                    .await
                    .map_err(anyhow::Error::from)
                    .flatten();
                    if let Err(error) = result {
                        error!("Embedding job failed: {error}");
                        // Failure persistence can wait behind an archive writer
                        // just like normal publication. Keep it off the async
                        // executor while retaining this submission's activity.
                        let persistence = tokio::task::spawn_blocking(move || {
                            let Some(storage) = open_submission_db(&db_path, &submission)? else {
                                return Ok::<_, anyhow::Error>(());
                            };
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
                            Ok(())
                        })
                        .await
                        .map_err(anyhow::Error::from)
                        .and_then(std::convert::identity);
                        if let Err(error) = persistence {
                            error!("Cannot persist embedding job failure: {error}");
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
        dimensions: Option<usize>,
    ) -> anyhow::Result<()> {
        let job_ids = &submission.job_ids;
        let db_path_str = config.db_path.to_string_lossy().to_string();
        let start = Instant::now();

        info!("Starting embedding job for {}", db_path_str);

        let passes = config.passes();
        let mut first_pass_error = None;
        anyhow::ensure!(job_ids.len() == passes.len(), "Missing embedding pass IDs");
        for ((model_id, model_name), &job_id) in passes.into_iter().zip(job_ids) {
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
                match pass.generate_embeddings_with_progress_sync(model_name, dimensions) {
                    Err(err) if !retry && err.is::<EmbeddingSourceChanged>() => continue,
                    Err(error) => {
                        // The other tier uses its own model, job and staged
                        // index. A failure here must not retire that pass.
                        storage.fail_submitted_embedding_job(
                            job_id,
                            &error.to_string(),
                            &submission.archive_id,
                        )?;
                        error!(job_id, model_id, %error, "Embedding pass failed");
                        first_pass_error.get_or_insert(error);
                        break;
                    }
                    Ok(()) => break,
                }
            }
        }

        if let Some(error) = first_pass_error {
            return Err(error);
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
        dimensions: Option<usize>,
    ) -> anyhow::Result<()> {
        use crate::embedder::Embedder;
        use crate::model_registry::ModelRegistry;

        const PROGRESS_UPDATE_INTERVAL: usize = 100;

        let Self {
            storage,
            model_id,
            job_id,
            ..
        } = *self;
        let model_name = ModelRegistry::canonical_name(model_name).unwrap_or(model_name);
        let width = crate::indexing_dimensions(model_name, dimensions)?;
        if let Some(complete) =
            storage.reusable_embedding_slot(model_id, model_name, width, Some(job_id))?
        {
            return self.reuse_index(&complete);
        }
        if !storage.embedding_job_is_running(job_id)? {
            return Ok(());
        }
        let stage = storage.stage_embedding_slot(model_id, true)?;
        if storage.embeddable_document_count()? == 0 {
            stage.storage().clear_embeddings()?;
            let stage = stage.finish_scan(storage.embedding_documents(), width)?;
            return self.publish_index(stage, model_name);
        }

        let embed_cfg = crate::EmbeddingConfig {
            show_progress: false,
            use_semantic: ModelRegistry::canonical_name(model_name)
                != Some(crate::model_registry::EMBEDDER_HASH_FNV1A_384),
            model: Some(model_name.to_string()),
            dimensions,
            two_tier: false,
            fast_model: None,
            quality_model: None,
        };
        let embedder_box = crate::indexing_embedder(&embed_cfg)?;
        let embedder: &dyn Embedder = embedder_box.as_ref();
        let store_batch_size = if embedder.is_semantic() { 50 } else { 100 };
        let staged_storage = stage.storage();
        let target_model_name = crate::target_embedding_model_name(&embed_cfg);
        let model_matches_existing =
            crate::stored_model_matches_target(staged_storage, model_id, &embed_cfg, embedder)?;

        if !model_matches_existing {
            staged_storage.clear_embeddings()?;
        }

        let mut completed_docs: i64 = 0;
        let mut last_progress_update = 0;

        let mut documents = storage.embedding_documents();
        while let Some(chunk) = documents.next_batch()? {
            // Check cancellation
            if !storage.embedding_job_is_running(job_id)? {
                return Ok(());
            }

            let mut candidates: Vec<(String, &'static str, String, [u8; 32])> = Vec::new();
            let mut retained = Vec::with_capacity(chunk.len());

            for (idx, (doc_id, text, doc_type)) in chunk.iter().enumerate() {
                if idx % store_batch_size == 0 && !storage.embedding_job_is_running(job_id)? {
                    return Ok(());
                }
                if crate::document_needs_chunks(embedder, doc_id, doc_type, text)? {
                    retained.push((doc_id.as_str(), *doc_type, true));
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
                if text.trim().is_empty() {
                    completed_docs += 1;
                    continue;
                }
                retained.push((doc_id.as_str(), *doc_type, false));
                let hash = crate::embedding_content_hash(embedder, text);
                if stage.whole_document_matches(doc_id, doc_type, &hash)? {
                    completed_docs += 1;
                    continue;
                }
                candidates.push((doc_id.clone(), *doc_type, text.clone(), hash));
            }

            stage.record_documents(&retained)?;

            let mut page = crate::EmbeddingPage::prepare(staged_storage, model_id, candidates)?;
            for documents in page.missing.chunks(store_batch_size) {
                if !storage.embedding_job_is_running(job_id)? {
                    return Ok(());
                }
                page.vectors
                    .extend(crate::embed_hashed_documents(embedder, documents)?);
            }
            completed_docs +=
                i64::try_from(page.store(staged_storage, model_id, store_batch_size)?)?;

            // Update progress periodically
            #[allow(clippy::cast_possible_wrap)]
            if completed_docs - last_progress_update >= PROGRESS_UPDATE_INTERVAL as i64 {
                storage.update_job_progress(job_id, completed_docs)?;
                last_progress_update = completed_docs;
            }
        }

        let stage = stage.finish_scan(documents, embedder.dimension())?;
        self.publish_index(stage, &target_model_name)
    }

    /// Reuse a complete slot even if the file was lost. Build a replacement
    /// privately and let the job transaction authorize its installation.
    fn reuse_index(&self, complete: &crate::storage::CompleteEmbeddingSlot) -> anyhow::Result<()> {
        let index_path = &self.config.index_path;
        let existing =
            crate::vector::current_vector_index_stats(index_path, self.storage, self.model_id);
        let (temporary, stats) = if let Some(stats) = existing {
            (None, stats)
        } else {
            std::fs::create_dir_all(index_path)?;
            let directory = tempfile::tempdir_in(index_path)?;
            let stats = crate::vector::write_vector_index_named(
                directory.path(),
                self.storage,
                crate::vector::vector_index_filename(self.model_id)?,
                Some(self.model_id),
            )?;
            (Some(directory), stats)
        };
        self.storage
            .complete_reused_embedding_job(self.model_id, self.job_id, complete, || {
                self.install_cache(temporary.as_ref(), stats.record_count)
            })
    }

    fn install_cache(
        &self,
        directory: Option<&tempfile::TempDir>,
        count: usize,
    ) -> anyhow::Result<()> {
        let current_archive_id = Storage::embedding_db_id_at(&self.config.db_path)?;
        anyhow::ensure!(
            current_archive_id.as_deref() == Some(self.archive_id),
            "Archive database was replaced while generating embeddings"
        );
        let primary = if self.fast_ready && count == 0 {
            "fast"
        } else {
            self.model_id
        };
        self.storage.set_primary_embedding_model_id(primary)?;
        if let Some(directory) = directory
            && count > 0
        {
            let filename = crate::vector::vector_index_filename(self.model_id)?;
            std::fs::rename(
                directory.path().join(filename),
                self.config.index_path.join(filename),
            )?;
        }
        Ok(())
    }

    /// Build the cache privately, then install the finished file and select
    /// its slot while SQLite holds the job ownership and generation checks.
    fn publish_index(&self, stage: EmbeddingStage<'_>, model_name: &str) -> anyhow::Result<()> {
        let Self {
            storage,
            model_id,
            job_id,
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
            self.install_cache(Some(&temporary), stats.record_count)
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
    fn failed_fast_publication_preserves_its_slot_and_still_builds_quality() -> anyhow::Result<()> {
        use crate::storage::EmbeddingJobStatus;
        use crate::vector::{VectorIndex, vector_index_filename};

        let dir = tempfile::tempdir()?;
        let db_path = dir.path().join("archive.db");
        let index_path = dir.path().join("index");
        let mut storage = Storage::open(&db_path)?;
        storage.store_likes(&[crate::model::Like {
            tweet_id: "current".into(),
            full_text: Some("orbital telescope spectroscopy".into()),
            expanded_url: None,
        }])?;
        storage.store_embedding_with_model("previous", "like", &[0.0, 1.0], None, "fast")?;
        let generation = storage.get_embedding_generation("fast")?;
        // Only the fast file cannot be installed. Its transaction must roll
        // back while the quality model can still publish to its own file.
        std::fs::create_dir_all(index_path.join(vector_index_filename("fast")?))?;
        let submitted =
            storage.submit_embedding_jobs(&db_path.to_string_lossy(), &["fast", "quality"], 1)?;
        let config = EmbeddingJobConfig {
            db_path,
            index_path,
            two_tier: true,
            fast_model: Some("hash".into()),
            quality_model: Some("hash".into()),
        };
        assert!(EmbeddingWorker::process_job(&config, &submitted, None).is_err());
        let fast = storage.get_embedding_job(submitted.job_ids[0])?.unwrap();
        let quality = storage.get_embedding_job(submitted.job_ids[1])?.unwrap();
        assert_eq!(fast.status, EmbeddingJobStatus::Failed);
        assert!(fast.error_message.is_some());
        assert_eq!(storage.get_embedding_generation("fast")?, generation);
        assert_eq!(storage.sample_embedding("fast")?.unwrap(), vec![0.0, 1.0]);
        assert_eq!(quality.status, EmbeddingJobStatus::Completed);
        assert_eq!((quality.completed_docs, quality.total_docs), (1, 1));
        assert_eq!(storage.primary_embedding_model_id()?, "quality");
        let index = VectorIndex::load_named(&config.index_path, vector_index_filename("quality")?)?
            .unwrap();
        let query = storage.sample_embedding("quality")?.unwrap();
        assert_eq!(
            index.search_top_k(&query, 1, Some(&["like"]))[0].doc_id,
            "current"
        );
        Ok(())
    }

    #[test]
    fn complete_worker_pass_repairs_cache_without_republishing_vectors() -> anyhow::Result<()> {
        use crate::storage::EmbeddingJobStatus;
        use crate::vector::{VECTOR_INDEX_FILENAME, current_vector_index_stats};

        let dir = tempfile::tempdir()?;
        let config = EmbeddingJobConfig {
            db_path: dir.path().join("archive.db"),
            index_path: dir.path().join("index"),
            two_tier: false,
            fast_model: Some("fnv1a".into()),
            quality_model: None,
        };
        let mut storage = Storage::open(&config.db_path)?;
        storage.store_likes(&[crate::Like {
            tweet_id: "document".into(),
            full_text: Some("an existing document".into()),
            expanded_url: None,
        }])?;
        crate::generate_embeddings(&storage, false)?;
        let generation = storage.get_embedding_generation("default")?;
        storage.connection().execute_batch(
            "CREATE TRIGGER reject_replacement BEFORE DELETE ON embeddings
             BEGIN SELECT RAISE(ABORT, 'unexpected vector replacement'); END;",
        )?;
        let path = config.index_path.join(VECTOR_INDEX_FILENAME);
        for attempt in 0..3 {
            if attempt == 1 {
                std::fs::write(&path, b"broken")?;
            }
            assert_eq!(
                current_vector_index_stats(&config.index_path, &storage, "default").is_some(),
                attempt == 2
            );
            let submission = storage.submit_embedding_jobs(
                &config.db_path.to_string_lossy(),
                &["default"],
                1,
            )?;
            EmbeddingWorker::process_job(&config, &submission, None)?;
            let job = storage.get_embedding_job(submission.job_ids[0])?.unwrap();
            assert_eq!(job.status, EmbeddingJobStatus::Completed);
            assert_eq!(job.completed_docs, 1);
            assert_eq!(storage.primary_embedding_model_id()?, "default");
            assert_eq!(storage.get_embedding_generation("default")?, generation);
            let stats =
                current_vector_index_stats(&config.index_path, &storage, "default").unwrap();
            assert_eq!(stats.record_count, 1);
            assert_eq!(stats.file_size, path.metadata()?.len());
        }
        Ok(())
    }

    #[test]
    fn reused_worker_pass_rechecks_ownership_and_input_before_install() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("archive.db");
        let mut storage = Storage::open(&path)?;
        crate::generate_embeddings(&storage, false)?;
        let slot = "default";
        let proof = storage
            .reusable_embedding_slot(
                slot,
                crate::model_registry::EMBEDDER_HASH_FNV1A_384,
                crate::hash_embedder::DEFAULT_DIMENSION,
                None,
            )?
            .unwrap();
        let job = storage.submit_embedding_jobs(&path.to_string_lossy(), &[slot], 0)?;
        let id = job.job_ids[0];
        assert!(storage.claim_embedding_job(id, 0, &job.archive_id)?);
        storage.store_likes(&[crate::Like {
            tweet_id: "new record".into(),
            full_text: Some("a concurrent import".into()),
            expanded_url: None,
        }])?;
        let result = storage
            .complete_reused_embedding_job(slot, id, &proof, || panic!("obsolete cache installed"));
        assert!(result.unwrap_err().is::<EmbeddingSourceChanged>());
        assert!(storage.embedding_job_is_running(id)?);
        storage.cancel_embedding_jobs(&path.to_string_lossy(), Some(slot))?;
        storage.complete_reused_embedding_job(slot, id, &proof, || {
            panic!("cancelled job published")
        })?;
        Ok(())
    }

    #[test]
    fn background_reindex_replaces_vectors_with_the_requested_width() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let db = dir.path().join("archive.db");
        let mut storage = Storage::open(&db)?;
        storage.store_likes(&[crate::model::Like {
            tweet_id: "42".into(),
            full_text: Some("semantic retrieval".into()),
            expanded_url: None,
        }])?;
        let mut config = EmbeddingJobConfig {
            db_path: db.clone(),
            index_path: dir.path().join("index"),
            two_tier: true,
            fast_model: Some("hash".into()),
            quality_model: Some("hash".into()),
        };
        let slots = ["fast", "quality"];
        for dimensions in [None, Some(128), Some(256)] {
            let jobs = storage.submit_embedding_jobs(&db.to_string_lossy(), &slots, 1)?;
            EmbeddingWorker::process_job(&config, &jobs, dimensions)?;
            for slot in slots {
                let expected = dimensions.unwrap_or(crate::hash_embedder::DEFAULT_DIMENSION);
                assert_eq!(storage.sample_embedding(slot)?.unwrap().len(), expected);
                let index = crate::vector::VectorIndex::load_named(
                    &config.index_path,
                    crate::vector::vector_index_filename(slot)?,
                )?
                .unwrap();
                assert_eq!(index.dimension(), expected);
            }
        }
        config.quality_model = Some("all-MiniLM-L6-v2".into());
        assert!(config.validate(Some(128)).is_err());
        Ok(())
    }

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
    fn validation_preserves_aliases_native_dimensions_and_unused_fields() -> anyhow::Result<()> {
        let mut config = EmbeddingJobConfig {
            db_path: PathBuf::from("unused.db"),
            index_path: PathBuf::from("unused-index"),
            two_tier: false,
            fast_model: Some("unused-unknown-model".into()),
            quality_model: Some("FNV1A".into()),
        };
        config.validate(None)?;
        config.validate(Some(128))?;
        assert!(config.validate(Some(0)).is_err());

        // A single pass uses quality when provided, then falls back to fast.
        config.fast_model = Some("fnv1a-384".into());
        config.quality_model = None;
        config.validate(None)?;
        config.validate(Some(256))?;

        // Each selected model retains its own native width without an override.
        config.two_tier = true;
        config.fast_model = Some("minishlab/potion-multilingual-128M".into());
        config.quality_model = Some("sentence-transformers/all-MiniLM-L6-v2".into());
        config.validate(None)?;
        assert!(config.validate(Some(256)).is_err());

        config.two_tier = false;
        config.quality_model = None;
        config.validate(Some(256))?;
        config.two_tier = true;
        config.fast_model = Some("hash".into());
        config.quality_model = Some("sentence-transformers/static-retrieval-mrl-en-v1".into());
        config.validate(Some(128))?;
        config.validate(Some(1024))?;
        Ok(())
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
                None,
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
    fn worker_preserves_short_code_and_link_inputs_in_each_slot() -> anyhow::Result<()> {
        use crate::embedder::Embedder;
        use crate::hash_embedder::HashEmbedder;
        use crate::model::{GrokMessage, Like};
        use crate::storage::EmbeddingJobStatus;
        use crate::vector::{VectorIndex, vector_index_filename};

        let directory = tempfile::tempdir()?;
        let db_path = directory.path().join("archive.db");
        let mut storage = Storage::open(&db_path)?;
        let text = format!(
            "```txt\n{}quasarneedle\n{}```\n[report](https://example.test/orbitaltarget)",
            "x\n".repeat(20),
            "y\n".repeat(10)
        );
        storage.store_grok_messages(&[GrokMessage {
            chat_id: "chat".into(),
            message: text.clone(),
            sender: "user".into(),
            created_at: chrono::DateTime::UNIX_EPOCH,
            grok_mode: None,
        }])?;
        storage.store_likes(&[Like {
            tweet_id: "blank".into(),
            full_text: Some(" \n\t ".into()),
            expanded_url: None,
        }])?;
        let embedder = HashEmbedder::default();
        assert!(!crate::document_needs_chunks(&embedder, "chat", "grok", &text)?);
        let query = embedder.embed("quasarneedle orbitaltarget")?;
        let legacy = embedder.embed(&crate::canonicalize::canonicalize_for_embedding(&text))?;
        let legacy_score = crate::embedder::dot_product(&query, &legacy);
        let expected_hash = crate::embedding_content_hash(&embedder, &text);
        for two_tier in [false, true] {
            let slots: &[&str] = if two_tier { &["fast", "quality"] } else { &["default"] };
            let config = EmbeddingJobConfig {
                db_path: db_path.clone(),
                index_path: directory.path().join("index"),
                two_tier,
                fast_model: Some("hash".into()),
                quality_model: Some("hash".into()),
            };
            let submission = storage.submit_embedding_jobs(&db_path.to_string_lossy(), slots, 2)?;
            EmbeddingWorker::process_job(&config, &submission, None)?;
            for job_id in submission.job_ids {
                let job = storage.get_embedding_job(job_id)?.unwrap();
                assert_eq!(job.status, EmbeddingJobStatus::Completed);
                assert_eq!((job.completed_docs, job.total_docs), (2, 2));
                assert_eq!(storage.embedding_count_for_model(&job.model_id)?, 1);
                let index = VectorIndex::load_named(
                    &config.index_path, vector_index_filename(&job.model_id)?,
                )?.unwrap();
                let hits = index.search_top_k(&query, 10, Some(&["grok"]));
                assert_eq!(hits.len(), 1);
                assert_eq!(hits[0].doc_id, "chat_0_0_user");
                assert!(hits[0].score > legacy_score);
                let hashes = storage.load_embedding_hashes_by_doc_for_model(&job.model_id)?;
                assert_eq!(hashes[&hits[0].doc_id]["grok"], expected_hash);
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
            EmbeddingWorker::process_job(&config, &submitted, None)?;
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
                assert_eq!(hits[0].doc_id, "chat_with_underscores_0_0_grok%5Fassistant");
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
    async fn invalid_submissions_preserve_queued_work_until_it_completes() -> anyhow::Result<()> {
        use crate::storage::EmbeddingJobStatus;

        let directory = tempfile::tempdir()?;
        let db_path = directory.path().join("archive.db");
        let mut storage = Storage::open(&db_path)?;
        storage.store_likes(&[crate::model::Like {
            tweet_id: "current".into(),
            full_text: Some("semantic retrieval".into()),
            expanded_url: None,
        }])?;
        let config = EmbeddingJobConfig {
            db_path: db_path.clone(),
            index_path: directory.path().join("index"),
            two_tier: true,
            fast_model: Some("fnv1a".into()),
            quality_model: Some("HASH-FNV1A-384".into()),
        };
        let mut generations = Vec::new();
        for slot in ["fast", "quality"] {
            storage.store_embedding_with_model("published", "like", &[1.0, 0.0], None, slot)?;
            generations.push((slot, storage.get_embedding_generation(slot)?));
        }
        let (worker, handle) = EmbeddingWorker::new();
        handle.submit(config.clone()).await?;
        let original_jobs = storage.get_all_jobs()?;
        assert_eq!(original_jobs.len(), 2);

        for name in ["unknown-embedder", "minishlab/potion-retrieval-32M"] {
            for (two_tier, fast, quality) in [
                (false, None, Some(name)),
                (false, Some(name), None),
                (true, Some(name), Some("hash")),
                (true, Some("hash"), Some(name)),
            ] {
                let invalid = EmbeddingJobConfig {
                    two_tier,
                    fast_model: fast.map(str::to_owned),
                    quality_model: quality.map(str::to_owned),
                    ..config.clone()
                };
                let error = handle.submit(invalid).await.unwrap_err();
                assert!(error.to_string().contains(name));
                assert!(handle.has_active_work());
                assert_eq!(storage.get_all_jobs()?.len(), original_jobs.len());
                for job in &original_jobs {
                    assert_eq!(
                        storage.get_embedding_job(job.id)?.unwrap().status,
                        EmbeddingJobStatus::Pending
                    );
                }
                for (slot, generation) in &generations {
                    assert_eq!(storage.get_embedding_generation(slot)?, *generation);
                }
            }
        }

        handle.shutdown().await?;
        worker.run().await;
        assert!(!handle.has_active_work());
        for job in original_jobs {
            let finished = storage.get_embedding_job(job.id)?.unwrap();
            assert_eq!(finished.status, EmbeddingJobStatus::Completed);
            assert_eq!((finished.completed_docs, finished.total_docs), (1, 1));
            assert_eq!(
                storage.sample_embedding(&job.model_id)?.unwrap().len(),
                crate::hash_embedder::DEFAULT_DIMENSION
            );
        }
        for (slot, generation) in generations {
            assert_ne!(storage.get_embedding_generation(slot)?, generation);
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

        EmbeddingWorker::process_job(&config, &new, None)?;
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
        EmbeddingWorker::process_job(&config, &ids, None)?;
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
