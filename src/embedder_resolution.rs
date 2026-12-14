//! Search-time resolution of query embedders for each stored embedding pass.
//!
//! `xf index` records which embedder produced the stored document embeddings
//! (meta key `embedding_model.<model_id>`). At search time, when the user has
//! not explicitly named a model (via `--model`, `XF_MODEL`, or the config
//! file), the query embedder MUST live in the same vector space as the stored
//! document embeddings — otherwise cosine similarity degenerates to noise.
//!
//! Historically the index path loaded MiniLM through the model registry
//! (`fastembed`, which caches under `.fastembed_cache/`) while the search path
//! probed xf-specific model directories that `xf index --semantic` never
//! populates. The result: `xf index --semantic` succeeded, then `xf search
//! --mode semantic` silently fell back to the hash embedder and scored
//! nDCG@10 = 0 (GitHub issue #9). This module fixes that by resolving the
//! query embedder from what the index was actually built with:
//!
//! 1. The embedder recorded at index time (authoritative, written by every
//!    indexing pass since this module was introduced).
//! 2. For legacy databases without the recorded key: an xf-layout model
//!    directory for the default pass if one exists (preserves previous
//!    behavior), otherwise that pass's stored embeddings are inspected —
//!    hash embeddings of short texts are mostly exact zeros, transformer
//!    embeddings are fully dense.
//! 3. The hash embedder, as an explicit, *loud* last resort.
//!
//! The `default`, `fast`, and `quality` passes are independent vector spaces.
//! A model recorded for one pass must never determine another pass's query
//! embedder, even when their vectors have the same dimension.

use crate::embedder::{Embedder, EmbedderError, EmbedderResult, EmbeddingPurpose, embedding_input};
use crate::fastembed_embedder::FastEmbedder;
use crate::hash_embedder::HashEmbedder;
use crate::model_registry::{
    EMBEDDER_E5_SMALL, EMBEDDER_HASH_FNV1A_384, EMBEDDER_MINILM_L6_V2, EMBEDDER_NOMIC_V15,
    EMBEDDER_STATIC_MRL_EN_V1, EmbedderConfig, ModelRegistry,
};
use crate::storage::Storage;
use anyhow::Context as _;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A usable quality tier can recover from a missing or failed fast inference
/// engine. Incompatible models, invalid data and changed generations remain
/// errors. Required daemon calls must report their own failures.
#[must_use]
pub fn can_retry_with_quality(error: &anyhow::Error, require_daemon: bool) -> bool {
    !require_daemon && matches!(
        error.downcast_ref::<EmbedderError>(),
        Some(EmbedderError::Unavailable(_) | EmbedderError::EmbeddingFailed(_))
    )
}

/// Successful embeddings shared by the sources of one federated search.
#[derive(Default)]
pub struct QueryVectorCache {
    vectors: parking_lot::Mutex<HashMap<QueryVectorKey, Vec<f32>>>,
}

#[derive(Hash, PartialEq, Eq)]
struct QueryVectorKey {
    model: String,
    dimensions: Option<usize>,
    cache_dir: Option<std::path::PathBuf>,
    query: String,
    prefer_daemon: bool,
    require_daemon: bool,
}

impl QueryVectorKey {
    fn new(
        config: &EmbedderConfig,
        query: &str,
        prefer_daemon: bool,
        require_daemon: bool,
    ) -> Self {
        Self {
            model: ModelRegistry::canonical_name(&config.model)
                .unwrap_or(&config.model)
                .to_owned(),
            dimensions: config.dimensions,
            cache_dir: config.cache_dir.clone(),
            query: query.to_owned(),
            prefer_daemon,
            require_daemon,
        }
    }
}

impl QueryVectorCache {
    fn get_or_compute(
        &self,
        key: QueryVectorKey,
        compute: impl FnOnce() -> anyhow::Result<Vec<f32>>,
    ) -> anyhow::Result<Vec<f32>> {
        if let Some(vector) = self.vectors.lock().get(&key).cloned() {
            return Ok(vector);
        }
        let vector = compute()?;
        Ok(self.vectors.lock().entry(key).or_insert(vector).clone())
    }
}

/// Maximum distinct local query models retained or loading in one service.
const QUERY_MODEL_CACHE_CAPACITY: usize = 3;

/// Bounded local-model reuse across requests and independently indexed archives.
///
/// Entries contain model configuration and weights, never query text or result
/// vectors. Callers still resolve each archive's model and validate its embedding
/// generations. A warm daemon is attempted before leasing or locking any local
/// model. Different local models load and infer without holding the cache lock.
#[derive(Default)]
pub struct QueryInferenceCache {
    entries: parking_lot::Mutex<Vec<CachedQueryInference>>,
}

struct CachedQueryInference {
    key: QueryModelKey,
    inference: Arc<parking_lot::Mutex<QueryInference>>,
}

#[derive(PartialEq, Eq)]
struct QueryModelKey {
    model: String,
    dimensions: Option<usize>,
    cache_dir: Option<std::path::PathBuf>,
    show_progress: bool,
}

impl QueryModelKey {
    fn new(config: &EmbedderConfig) -> Self {
        Self {
            model: ModelRegistry::canonical_name(&config.model)
                .unwrap_or(&config.model)
                .to_owned(),
            dimensions: config.dimensions,
            cache_dir: config.cache_dir.clone(),
            show_progress: config.show_progress,
        }
    }
}

impl QueryInferenceCache {
    /// Embed with reusable local weights and optional request-scoped vectors.
    ///
    /// At most three distinct local models may be retained or loading. When all
    /// entries are leased, another model returns an availability error instead
    /// of starting an unbounded cold load. Only idle entries may be evicted.
    ///
    /// # Errors
    ///
    /// Returns required-daemon failures, invalid vectors, local loading or
    /// inference failures, or an error when every local model slot is in use.
    pub fn embed(
        &self,
        config: &EmbedderConfig,
        text: &str,
        prefer_daemon: bool,
        require_daemon: bool,
        vectors: Option<&QueryVectorCache>,
    ) -> anyhow::Result<Vec<f32>> {
        self.embed_with_loader(
            config,
            text,
            prefer_daemon,
            require_daemon,
            vectors,
            |config| ModelRegistry::new().cached_embedder(config),
        )
    }

    fn embed_with_loader(
        &self,
        config: &EmbedderConfig,
        text: &str,
        prefer_daemon: bool,
        require_daemon: bool,
        vectors: Option<&QueryVectorCache>,
        load: impl FnOnce(&EmbedderConfig) -> EmbedderResult<Box<dyn Embedder>>,
    ) -> anyhow::Result<Vec<f32>> {
        let compute = || {
            if let Some(vector) = daemon_query(config, text, prefer_daemon, require_daemon)? {
                return Ok(vector);
            }
            let model = self.lease(config)?;
            let mut inference = model.lock();
            inference.embed_locally(text, load)
        };
        match vectors {
            Some(vectors) => vectors.get_or_compute(
                QueryVectorKey::new(config, text, prefer_daemon, require_daemon),
                compute,
            ),
            None => compute(),
        }
    }

    fn lease(
        &self,
        config: &EmbedderConfig,
    ) -> anyhow::Result<Arc<parking_lot::Mutex<QueryInference>>> {
        let key = QueryModelKey::new(config);
        let mut entries = self.entries.lock();
        if let Some(position) = entries.iter().position(|entry| entry.key == key) {
            let entry = entries.remove(position);
            let inference = Arc::clone(&entry.inference);
            entries.push(entry);
            return Ok(inference);
        }

        // Only the map owns an idle entry. Waiters hold their own Arc before
        // acquiring its model lock, so loading, running and queued inference all
        // prevent eviction and count toward the fixed capacity.
        let evicted = if entries.len() == QUERY_MODEL_CACHE_CAPACITY {
            let position = entries
                .iter()
                .position(|entry| Arc::strong_count(&entry.inference) == 1)
                .ok_or_else(|| {
                    EmbedderError::Unavailable(
                        "All local query model slots are in use; retry the search".to_owned(),
                    )
                })?;
            Some(entries.remove(position))
        } else {
            None
        };
        let inference = Arc::new(parking_lot::Mutex::new(QueryInference::new(config.clone())));
        // Publish the replacement as busy until its predecessor has released
        // its weights. Another request must not cold-load this entry while the
        // evicted native model is still being destroyed.
        let replacing = inference.lock();
        entries.push(CachedQueryInference {
            key,
            inference: Arc::clone(&inference),
        });
        drop(entries);
        // Releasing large model weights must not hold the map lock either.
        drop(evicted);
        drop(replacing);
        Ok(inference)
    }
}

/// Inference for a resolved query model. Local weights are loaded on demand and
/// reused until the caller replaces this handle when the index generation changes.
pub struct QueryInference {
    config: EmbedderConfig,
    pub(crate) local: Option<Box<dyn Embedder>>,
}

impl QueryInference {
    #[must_use]
    pub const fn new(config: EmbedderConfig) -> Self {
        Self {
            config,
            local: None,
        }
    }

    pub(crate) fn has_config(&self, config: &EmbedderConfig) -> bool {
        self.config.model == config.model
            && self.config.dimensions == config.dimensions
            && self.config.cache_dir == config.cache_dir
            && self.config.show_progress == config.show_progress
    }

    /// Reuse a successful embedding across archives with the same query model.
    /// A miss runs inference without holding the cache lock. An unfinished
    /// optional-quality worker therefore cannot stall another source's deadline.
    ///
    /// # Errors
    ///
    /// Returns the underlying inference error on a miss. Errors are never cached.
    pub fn embed_with_cache(
        &mut self,
        text: &str,
        prefer_daemon: bool,
        require_daemon: bool,
        cache: Option<&QueryVectorCache>,
    ) -> anyhow::Result<Vec<f32>> {
        let Some(cache) = cache else {
            return self.embed(text, prefer_daemon, require_daemon);
        };
        let key = QueryVectorKey::new(&self.config, text, prefer_daemon, require_daemon);
        cache.get_or_compute(key, || self.embed(text, prefer_daemon, require_daemon))
    }

    /// Embed a single canonical query, optionally using the model daemon.
    ///
    /// # Errors
    ///
    /// Returns an error if required daemon inference fails, local inference is
    /// unavailable, or the resulting vector is invalid for the selected index.
    pub fn embed(
        &mut self,
        text: &str,
        prefer_daemon: bool,
        require_daemon: bool,
    ) -> anyhow::Result<Vec<f32>> {
        if let Some(vector) = daemon_query(&self.config, text, prefer_daemon, require_daemon)? {
            return Ok(vector);
        }
        self.embed_locally(text, |config| ModelRegistry::new().cached_embedder(config))
    }

    fn embed_locally(
        &mut self,
        text: &str,
        load: impl FnOnce(&EmbedderConfig) -> EmbedderResult<Box<dyn Embedder>>,
    ) -> anyhow::Result<Vec<f32>> {
        let dimension = self
            .config
            .dimensions
            .context("Missing query embedding dimension")?;
        let local = match &mut self.local {
            Some(embedder) => embedder,
            slot @ None => slot.insert(load(&self.config)?),
        };
        let embedding = local.embed_query(text)?;
        validate_query_embedding(&embedding, dimension)?;
        Ok(embedding)
    }
}

/// Try a warm or required daemon before taking any local-model cache locks.
fn daemon_query(
    config: &EmbedderConfig,
    text: &str,
    prefer_daemon: bool,
    require_daemon: bool,
) -> anyhow::Result<Option<Vec<f32>>> {
    let dimension = config
        .dimensions
        .context("Missing query embedding dimension")?;
    let is_semantic =
        ModelRegistry::canonical_name(&config.model) != Some(EMBEDDER_HASH_FNV1A_384);
    if !(require_daemon || (prefer_daemon && is_semantic)) {
        return Ok(None);
    }
    let Some(mut client) = crate::daemon::DaemonClient::for_inference(require_daemon)? else {
        return Ok(None);
    };
    let attempt = (|| -> anyhow::Result<Vec<f32>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        // The daemon's generic Embed request accepts raw model inputs. Send the
        // same query instruction as local inference exactly once.
        let input = embedding_input(&config.model, text, EmbeddingPurpose::Query);
        let mut vectors = rt.block_on(client.embed(
            &[input.as_ref()],
            Some(&config.model),
            Some(dimension),
        ))?;
        anyhow::ensure!(
            vectors.len() == 1,
            "Daemon returned {} query embeddings, expected 1",
            vectors.len()
        );
        let embedding = vectors.swap_remove(0);
        validate_query_embedding(&embedding, dimension)?;
        Ok(embedding)
    })();
    match attempt {
        Ok(vector) => Ok(Some(vector)),
        Err(error) if require_daemon => {
            Err(error.context("Required daemon query embedding failed"))
        }
        Err(error) => {
            tracing::warn!(
                "Daemon query embedding unavailable ({error}); trying the local model"
            );
            Ok(None)
        }
    }
}

fn validate_query_embedding(embedding: &[f32], dimension: usize) -> anyhow::Result<()> {
    anyhow::ensure!(
        embedding.len() == dimension,
        "Query embedding dimension mismatch: got {}, expected {dimension}",
        embedding.len()
    );
    anyhow::ensure!(
        embedding.iter().all(|value| value.is_finite()),
        "Query embedding contains non-finite values"
    );
    Ok(())
}

/// An owned quality query that can run without borrowing a caller's SQLite
/// connection. Index loading and model inference both happen inside the worker,
/// so the refinement deadline covers the complete quality stage.
#[derive(Clone)]
pub struct QualityQuery {
    pub db_path: std::path::PathBuf,
    pub index_path: Option<std::path::PathBuf>,
    pub query: String,
    pub model: Option<String>,
    pub shared_model: Option<String>,
    pub dimensions: Option<usize>,
    pub doc_types: Option<Vec<&'static str>>,
    pub doc_ids: Option<Arc<HashSet<String>>>,
    pub candidates: usize,
    pub prefer_daemon: bool,
    pub require_daemon: bool,
    pub generation: Option<String>,
}

/// Reusable quality resources for one caller.
///
/// The caller may retain this behind a mutex across deadline-bounded workers.
/// `SQLite` connections remain local to each request. Unfinished work cannot
/// publish a result through this cache.
#[derive(Default)]
pub struct QualityQueryCache {
    resources: Option<QualityResources>,
    query_vectors: Option<Arc<QueryVectorCache>>,
    query_models: Option<Arc<QueryInferenceCache>>,
    vector_snapshots: Arc<crate::vector::VectorSnapshotCache>,
}

struct QualityResources {
    db_path: std::path::PathBuf,
    index_path: Option<std::path::PathBuf>,
    generation: Option<String>,
    snapshot: Arc<crate::vector::VectorSnapshot>,
    inference: QueryInference,
}

impl QualityQuery {
    /// Retrieve quality hits from the exact generation selected by the caller.
    ///
    /// # Errors
    ///
    /// Returns an error if the slot changes, its index or model is unavailable,
    /// or inference cannot produce a valid query vector.
    pub fn run(self) -> anyhow::Result<Vec<crate::vector::VectorSearchResult>> {
        self.run_with_query_vectors(None)
    }

    /// Run one archive's quality phase with shared successful query vectors.
    /// Its vector index, generation checks and candidate scores stay source-specific.
    ///
    /// # Errors
    ///
    /// Returns errors under the same conditions as [`Self::run`].
    pub fn run_with_query_vectors(
        self,
        vectors: Option<Arc<QueryVectorCache>>,
    ) -> anyhow::Result<Vec<crate::vector::VectorSearchResult>> {
        self.run_with_resources(vectors, None, None)
    }

    /// Run a quality phase with request-local vectors and reusable service models.
    ///
    /// Model weights and immutable vector snapshots may be reused. Each source
    /// retains its own snapshot and validates its generation for this request.
    ///
    /// # Errors
    ///
    /// Returns errors under the same conditions as [`Self::run`], including
    /// bounded-cache availability errors when all retained resources are in use.
    pub fn run_with_resources(
        self,
        vectors: Option<Arc<QueryVectorCache>>,
        models: Option<Arc<QueryInferenceCache>>,
        snapshots: Option<Arc<crate::vector::VectorSnapshotCache>>,
    ) -> anyhow::Result<Vec<crate::vector::VectorSearchResult>> {
        self.run_with_cache(&mut QualityQueryCache {
            resources: None,
            query_vectors: vectors,
            query_models: models,
            vector_snapshots: snapshots.unwrap_or_default(),
        })
    }

    /// Retrieve quality hits while reusing the exact slot's index and query
    /// model.
    ///
    /// Successful work remains reusable even if its caller stopped waiting.
    /// Every request revalidates its model and dimensions.
    ///
    /// # Errors
    ///
    /// Returns an error if the slot changes, configuration does not match the
    /// index, or loading and inference fail. Changed generations discard all
    /// previously loaded resources before another request can use them.
    pub fn run_with_cache(
        &self,
        cache: &mut QualityQueryCache,
    ) -> anyhow::Result<Vec<crate::vector::VectorSearchResult>> {
        if cache.resources.as_ref().is_some_and(|resources| {
            resources.db_path != self.db_path
                || resources.index_path != self.index_path
                || resources.generation != self.generation
        }) {
            cache.resources = None;
        }
        let storage = Storage::open_existing(&self.db_path)?;
        self.ensure_current(&storage)
            .inspect_err(|_| cache.resources = None)?;
        if storage.embedding_count_for_model("quality")? == 0 {
            cache.resources = None;
            anyhow::bail!("Quality vector index unavailable during refinement");
        }
        let result = self.search_with_cache(&storage, cache);
        // Check even after an inference error: retaining resources from a slot
        // replaced during that failed request would keep an obsolete model warm.
        self.ensure_current(&storage)
            .inspect_err(|_| cache.resources = None)?;
        result
    }

    fn search_with_cache(
        &self,
        storage: &Storage,
        cache: &mut QualityQueryCache,
    ) -> anyhow::Result<Vec<crate::vector::VectorSearchResult>> {
        let loaded = if cache.resources.is_none() {
            Some(
                cache
                    .vector_snapshots
                    .load(storage, self.index_path.as_deref(), "quality")?,
            )
        } else {
            None
        };
        self.ensure_current(storage)?;
        let snapshot = loaded
            .as_ref()
            .or_else(|| {
                cache
                    .resources
                    .as_ref()
                    .map(|resources| &resources.snapshot)
            })
            .context("Quality vector index unavailable during refinement")?;
        snapshot.ensure_current(storage)?;
        let index = snapshot.index();
        let dimension = index.dimension();
        anyhow::ensure!(
            self.dimensions
                .is_none_or(|requested| requested == dimension),
            "Requested dimensions do not match the quality index dimension ({dimension})"
        );
        let config = tier_query_config(
            storage,
            "quality",
            self.model.as_deref(),
            self.shared_model.as_deref(),
            dimension,
        )?;
        if let Some(snapshot) = loaded {
            cache.resources = Some(QualityResources {
                db_path: self.db_path.clone(),
                index_path: self.index_path.clone(),
                generation: self.generation.clone(),
                snapshot,
                inference: QueryInference::new(config),
            });
        } else if let Some(resources) = &mut cache.resources
            && !resources.inference.has_config(&config)
        {
            resources.inference = QueryInference::new(config);
        }
        let resources = cache
            .resources
            .as_mut()
            .context("Quality resources unavailable")?;
        if resources.snapshot.index().is_empty() || self.query.is_empty() {
            return Ok(Vec::new());
        }
        let query = if let Some(models) = &cache.query_models {
            models.embed(
                &resources.inference.config,
                &self.query,
                self.prefer_daemon,
                self.require_daemon,
                cache.query_vectors.as_deref(),
            )?
        } else {
            resources.inference.embed_with_cache(
                &self.query,
                self.prefer_daemon,
                self.require_daemon,
                cache.query_vectors.as_deref(),
            )?
        };
        self.ensure_current(storage)?;
        resources.snapshot.ensure_current(storage)?;
        let hits = resources.snapshot.index().search_top_k_in_ids(
            &query,
            self.candidates,
            self.doc_types.as_deref(),
            self.doc_ids.as_deref(),
        );
        resources.snapshot.ensure_current(storage)?;
        Ok(hits)
    }

    fn ensure_current(&self, storage: &Storage) -> anyhow::Result<()> {
        anyhow::ensure!(
            storage.get_embedding_generation("quality")? == self.generation,
            "Quality embeddings changed during refinement; retry the search"
        );
        Ok(())
    }
}

/// Model id used for single-pass (non two-tier) embeddings.
pub const DEFAULT_MODEL_ID: &str = "default";

/// Fraction of exactly-zero components above which a stored embedding is
/// considered hash-based.
///
/// FNV-1a feature hashing leaves most of its 384 buckets untouched for short
/// texts (tweets/DMs), while transformer embeddings (MiniLM et al.) are fully
/// dense — even after f16 quantization exact zeros are vanishingly rare.
pub const HASH_ZERO_FRACTION_THRESHOLD: f32 = 0.25;

/// How a query embedder should be obtained.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryEmbedderPlan {
    /// Load this registry model — the same loader the index path uses.
    LoadModel { model: String, source: PlanSource },
    /// Use the hash embedder: the index itself was built with hash
    /// embeddings, so the hash embedder is the *correct* query embedder.
    HashIndex {
        /// Whether this was recorded at index time (vs inferred).
        recorded: bool,
    },
    /// A legacy xf-layout model directory exists; load MiniLM from it.
    LegacyXfLayout,
    /// Stored embeddings look semantic but the model cannot be determined
    /// (unknown dimension, nothing recorded). Only loud hash fallback is
    /// possible.
    UnknownSemanticIndex { dimension: usize },
}

/// Where a [`QueryEmbedderPlan::LoadModel`] decision came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanSource {
    /// The embedder model recorded in the database at index time.
    RecordedMeta,
    /// Inferred from the stored embeddings of a legacy database.
    InferredFromStoredEmbeddings,
}

/// Outcome of resolving a query embedder.
pub struct ResolvedQueryEmbedder {
    /// The embedder to use for query embedding.
    pub embedder: Box<dyn Embedder>,
    /// Human-readable description of how (and why) it was chosen.
    pub detail: String,
    /// True when the expected semantic embedder cannot be used. Callers MUST
    /// surface `detail` loudly. Model-loading failures may use a hash fallback;
    /// incompatible stored pipelines instead return an embedder that refuses
    /// inference so invalid vector comparisons cannot proceed.
    pub degraded: bool,
    /// True when the index itself was built with hash embeddings (so hash
    /// query embedding is correct, but no true semantic search is possible).
    pub hash_index: bool,
}

impl std::fmt::Debug for ResolvedQueryEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedQueryEmbedder")
            .field("embedder_id", &self.embedder.id())
            .field("detail", &self.detail)
            .field("degraded", &self.degraded)
            .field("hash_index", &self.hash_index)
            .finish()
    }
}

/// Preserve the legacy resolver's return type without allowing a failed
/// compatibility check to substitute hash vectors for a semantic index.
struct UnavailableQueryEmbedder {
    model: String,
    dimension: usize,
    reason: String,
}

impl Embedder for UnavailableQueryEmbedder {
    fn embed(&self, _text: &str) -> EmbedderResult<Vec<f32>> {
        Err(EmbedderError::Unavailable(self.reason.clone()))
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn id(&self) -> &str {
        &self.model
    }

    fn is_semantic(&self) -> bool {
        true
    }
}

/// Heuristic: does a stored embedding look like the FNV-1a hash embedder's
/// output (mostly exact zeros) rather than a dense transformer embedding?
///
/// Besides the sparse common case, the hash embedder emits a *uniform*
/// L2-normalized all-ones vector for token-less input (emoji-only tweets,
/// punctuation) — zero exact zeros, so the sparsity test alone would
/// misclassify it as a dense transformer embedding and silently pick the
/// wrong query embedder (the exact failure GH#9 removed). Every component
/// of that vector is bit-identical (also after f16 round-trip), which no
/// real transformer embedding produces, so all-components-equal is treated
/// as hash output too.
#[must_use]
pub fn looks_like_hash_embedding(embedding: &[f32]) -> bool {
    if embedding.is_empty() {
        return true;
    }
    // Bit-identical on purpose (not an epsilon comparison): the fallback
    // writes the exact same f32 into every slot, and the f16 round-trip
    // preserves that property.
    if embedding
        .iter()
        .all(|v| v.to_bits() == embedding[0].to_bits())
    {
        // HashEmbedder::uniform_fallback: normalized all-ones vector.
        return true;
    }
    #[allow(clippy::cast_precision_loss)]
    let zero_fraction =
        embedding.iter().filter(|v| **v == 0.0).count() as f32 / embedding.len() as f32;
    zero_fraction > HASH_ZERO_FRACTION_THRESHOLD
}

/// Decide how the default query embedder should be obtained, without loading
/// any model.
///
/// `legacy_xf_layout_present` reports whether an xf-layout MiniLM directory
/// exists (see [`FastEmbedder::try_load`]); it is injected so the decision
/// logic stays deterministic and testable.
#[must_use]
pub fn plan_query_embedder(storage: &Storage, legacy_xf_layout_present: bool) -> QueryEmbedderPlan {
    plan_query_embedder_for_model(storage, DEFAULT_MODEL_ID, legacy_xf_layout_present)
}

/// Decide how to obtain the query embedder for a specific stored model pass.
///
/// `model_id` identifies the storage slot (`default`, `fast`, or `quality`),
/// not a registry model name. Only that slot's metadata and embedding sample
/// are consulted. Legacy xf-directory probing and MiniLM dimension inference
/// apply exclusively to the default pass: tier dimensions alone cannot
/// distinguish different semantic models.
#[must_use]
pub fn plan_query_embedder_for_model(
    storage: &Storage,
    model_id: &str,
    legacy_xf_layout_present: bool,
) -> QueryEmbedderPlan {
    // 1. Authoritative: the embedder recorded when the index was built.
    if let Ok(Some(recorded)) = storage.get_embedding_model(model_id) {
        let canonical = ModelRegistry::canonical_name(&recorded);
        if canonical == Some(EMBEDDER_HASH_FNV1A_384) {
            return QueryEmbedderPlan::HashIndex { recorded: true };
        }
        return QueryEmbedderPlan::LoadModel {
            model: recorded,
            source: PlanSource::RecordedMeta,
        };
    }

    // 2. Legacy xf-layout model directory (preserves pre-existing behavior
    //    for users who provisioned models manually).
    if model_id == DEFAULT_MODEL_ID && legacy_xf_layout_present {
        return QueryEmbedderPlan::LegacyXfLayout;
    }

    // 3. Legacy database: infer the embedder family from the embeddings
    //    themselves.
    if let Ok(Some(sample)) = storage.sample_embedding(model_id) {
        if !looks_like_hash_embedding(&sample) {
            if model_id == DEFAULT_MODEL_ID && sample.len() == 384 {
                // Dense 384-dim vectors from the default pipeline can only
                // come from `xf index --semantic` (MiniLM).
                return QueryEmbedderPlan::LoadModel {
                    model: EMBEDDER_MINILM_L6_V2.to_string(),
                    source: PlanSource::InferredFromStoredEmbeddings,
                };
            }
            return QueryEmbedderPlan::UnknownSemanticIndex {
                dimension: sample.len(),
            };
        }
    }

    QueryEmbedderPlan::HashIndex { recorded: false }
}

/// Only these models changed document instructions or MRL processing. Legacy
/// indexes from unaffected models retain their existing query behavior.
/// Retrieval v3 preserves additional document text but shares v2's query
/// instructions and vector geometry. Such indexes can still be searched while
/// a later indexing pass repairs their document inputs.
fn ensure_current_embedding_pipeline(
    storage: &Storage,
    model_id: &str,
    model: &str,
) -> anyhow::Result<()> {
    let canonical = ModelRegistry::canonical_embedder_name(model);
    if !matches!(
        canonical,
        Some(EMBEDDER_E5_SMALL | EMBEDDER_NOMIC_V15 | EMBEDDER_STATIC_MRL_EN_V1)
    ) {
        return Ok(());
    }
    let revision = storage.get_embedding_pipeline_revision(model_id)?;
    anyhow::ensure!(
        matches!(revision.as_deref(), Some("retrieval-v2" | "retrieval-v3")),
        "The {model_id} index for '{}' uses an incompatible embedding pipeline ({}); \
         rerun 'xf index <archive>' with the same model, dimensions, and tier options \
         before semantic search",
        canonical.unwrap_or(model),
        revision.as_deref().unwrap_or("unversioned"),
    );
    Ok(())
}

/// Resolve a tier's query model and dimension without loading model weights.
///
/// Daemon clients use this plan before attempting inference, so a warm daemon
/// does not require a second copy of the model in the searching process.
///
/// # Errors
///
/// Returns an error if the configured model differs from the recorded model,
/// the tier's model cannot be determined, its embedding pipeline needs a
/// rebuild, or the metadata query fails.
pub fn tier_query_config(
    storage: &Storage,
    model_id: &str,
    configured: Option<&str>,
    shared_fallback: Option<&str>,
    dimension: usize,
) -> anyhow::Result<EmbedderConfig> {
    anyhow::ensure!(dimension > 0, "Query embedding dimension must be positive");
    let recorded = storage.get_embedding_model(model_id)?;
    if let (Some(model), Some(index_model)) = (configured, recorded.as_deref()) {
        anyhow::ensure!(
            ModelRegistry::canonical_name(model).unwrap_or(model)
                == ModelRegistry::canonical_name(index_model).unwrap_or(index_model),
            "Configured model '{model}' differs from the {model_id} index model '{index_model}'"
        );
    }
    let model = if let Some(model) = configured.or(recorded.as_deref()).or(shared_fallback) {
        model.to_owned()
    } else {
        match plan_query_embedder_for_model(storage, model_id, false) {
            QueryEmbedderPlan::HashIndex { .. } => EMBEDDER_HASH_FNV1A_384.to_owned(),
            QueryEmbedderPlan::LoadModel { model, .. } => model,
            _ => anyhow::bail!(
                "Cannot determine the model for the {model_id} index; configure its query model or re-index"
            ),
        }
    };
    let canonical = ModelRegistry::canonical_name(&model)
        .ok_or_else(|| anyhow::anyhow!("unknown embedder: {model}"))?;
    ensure_current_embedding_pipeline(storage, model_id, canonical)?;
    let mut cfg = EmbedderConfig::new(canonical);
    cfg.dimensions = Some(dimension);
    cfg.show_progress = false;
    Ok(cfg)
}

/// Load the query embedder for a particular tier, at the dimension actually
/// stored in its vector file. Never score a tier with another model's vectors.
///
/// # Errors
///
/// Returns an error if the tier's model cannot be resolved or loaded locally.
pub fn tier_query_embedder(
    storage: &Storage,
    model_id: &str,
    configured: Option<&str>,
    shared_fallback: Option<&str>,
    dimension: usize,
) -> anyhow::Result<Box<dyn Embedder>> {
    let cfg = tier_query_config(storage, model_id, configured, shared_fallback, dimension)?;
    Ok(ModelRegistry::new().cached_embedder(&cfg)?)
}

/// Resolve the default query embedder for search.
///
/// Never fails: model-loading errors return a hash fallback marked `degraded`.
/// Incompatible stored pipelines return an unavailable embedder instead, so
/// callers cannot compare query vectors with obsolete document vectors.
#[must_use]
pub fn resolve_query_embedder(storage: &Storage) -> ResolvedQueryEmbedder {
    resolve_query_embedder_for_model(storage, DEFAULT_MODEL_ID)
}

/// Resolve a query embedder from the model recorded for one storage slot.
///
/// Resolving `fast` or `quality` never consults the default slot or its legacy
/// model directory. As with [`resolve_query_embedder`], a failed semantic
/// model load returns a fallback marked `degraded` for the caller to surface.
#[must_use]
pub fn resolve_query_embedder_for_model(
    storage: &Storage,
    model_id: &str,
) -> ResolvedQueryEmbedder {
    let legacy_present = model_id == DEFAULT_MODEL_ID && FastEmbedder::is_available();
    let plan = plan_query_embedder_for_model(storage, model_id, legacy_present);
    resolve_plan(storage, model_id, plan)
}

fn resolve_plan(
    storage: &Storage,
    model_id: &str,
    plan: QueryEmbedderPlan,
) -> ResolvedQueryEmbedder {
    match plan {
        QueryEmbedderPlan::LoadModel { model, source } => {
            if let Err(error) = ensure_current_embedding_pipeline(storage, model_id, &model) {
                let detail = error.to_string();
                let dimension = storage
                    .sample_embedding(model_id)
                    .ok()
                    .flatten()
                    .map_or(0, |embedding| embedding.len());
                return ResolvedQueryEmbedder {
                    embedder: Box::new(UnavailableQueryEmbedder {
                        model,
                        dimension,
                        reason: detail.clone(),
                    }),
                    detail,
                    degraded: true,
                    hash_index: false,
                };
            }
            let registry = ModelRegistry::new();
            let mut cfg = EmbedderConfig::new(&model);
            cfg.show_progress = false;
            match registry.cached_embedder(&cfg) {
                Ok(embedder) => {
                    let how = match source {
                        PlanSource::RecordedMeta => "recorded at index time",
                        PlanSource::InferredFromStoredEmbeddings => {
                            "inferred from stored embeddings"
                        }
                    };
                    ResolvedQueryEmbedder {
                        embedder,
                        detail: format!("using semantic model '{model}' ({how})"),
                        degraded: false,
                        hash_index: false,
                    }
                }
                Err(e) => ResolvedQueryEmbedder {
                    embedder: Box::new(HashEmbedder::default()),
                    detail: format!(
                        "the index was built with semantic model '{model}' but it could not \
                         be loaded: {e}"
                    ),
                    degraded: true,
                    hash_index: false,
                },
            }
        }
        QueryEmbedderPlan::LegacyXfLayout => FastEmbedder::try_load().map_or_else(
            // The directory probe passed but the actual load failed; fall
            // back to the remaining plan steps (meta was already absent).
            |_| {
                resolve_plan(
                    storage,
                    model_id,
                    plan_query_embedder_for_model(storage, model_id, false),
                )
            },
            |embedder| ResolvedQueryEmbedder {
                embedder: Box::new(embedder),
                detail: "using MiniLM from xf model directory".to_string(),
                degraded: false,
                hash_index: false,
            },
        ),
        QueryEmbedderPlan::HashIndex { recorded } => ResolvedQueryEmbedder {
            embedder: Box::new(HashEmbedder::default()),
            detail: if recorded {
                "index was built with hash embeddings (recorded at index time)".to_string()
            } else {
                "index appears to contain hash embeddings".to_string()
            },
            degraded: false,
            hash_index: true,
        },
        QueryEmbedderPlan::UnknownSemanticIndex { dimension } => ResolvedQueryEmbedder {
            embedder: Box::new(HashEmbedder::default()),
            detail: format!(
                "the index holds dense {dimension}-dim semantic embeddings but the model that \
                 produced them is unknown; pass --model (or set XF_MODEL) to the model used at \
                 index time"
            ),
            degraded: true,
            hash_index: false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query_cache_config(dimension: usize) -> EmbedderConfig {
        let mut config = EmbedderConfig::new("hash");
        config.dimensions = Some(dimension);
        config
    }

    fn counted_cache_query(
        cache: &QueryInferenceCache,
        config: &EmbedderConfig,
        query: &str,
        vectors: Option<&QueryVectorCache>,
        loads: &std::sync::atomic::AtomicUsize,
        calls: &Arc<std::sync::atomic::AtomicUsize>,
    ) -> anyhow::Result<Vec<f32>> {
        cache.embed_with_loader(config, query, false, false, vectors, |config| {
            loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Box::new(CountingQualityEmbedder {
                calls: Arc::clone(calls),
                inner: HashEmbedder::new(config.dimensions.unwrap()),
            }))
        })
    }

    #[test]
    fn model_cache_reuses_aliases_without_retaining_request_vectors() -> anyhow::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = QueryInferenceCache::default();
        let loads = AtomicUsize::new(0);
        let calls = Arc::new(AtomicUsize::new(0));
        let mut config = query_cache_config(16);
        let first = counted_cache_query(&cache, &config, "first", None, &loads, &calls)?;
        let second = counted_cache_query(&cache, &config, "second", None, &loads, &calls)?;
        assert_ne!(first, second);
        config.model = "fnv1a".into();
        assert_eq!(
            counted_cache_query(&cache, &config, "first", None, &loads, &calls)?,
            first
        );
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        let vectors = QueryVectorCache::default();
        for _ in 0..2 {
            counted_cache_query(&cache, &config, "private query", Some(&vectors), &loads, &calls)?;
        }
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        drop(vectors);
        let next_request = QueryVectorCache::default();
        counted_cache_query(
            &cache, &config, "private query", Some(&next_request), &loads, &calls,
        )?;
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 5);
        assert_eq!(cache.entries.lock().len(), 1);
        Ok(())
    }

    #[test]
    fn model_cache_keys_configuration_and_evicts_idle_models_in_lru_order() -> anyhow::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = QueryInferenceCache::default();
        let loads = AtomicUsize::new(0);
        let calls = Arc::new(AtomicUsize::new(0));
        let query = |config: &EmbedderConfig| {
            counted_cache_query(&cache, config, "query", None, &loads, &calls)
        };
        for dimension in [8, 16, 32, 8, 64, 32] {
            assert_eq!(query(&query_cache_config(dimension))?.len(), dimension);
        }
        assert_eq!(loads.load(Ordering::SeqCst), 4);
        // Dimension 16 was the least recently used idle model.
        query(&query_cache_config(16))?;
        assert_eq!(loads.load(Ordering::SeqCst), 5);

        let mut config = query_cache_config(16);
        config.cache_dir = Some("separate-model-directory".into());
        query(&config)?;
        assert_eq!(loads.load(Ordering::SeqCst), 6);
        config.model = "fnv1a".into();
        query(&config)?;
        assert_eq!(loads.load(Ordering::SeqCst), 6);
        config.show_progress = !config.show_progress;
        query(&config)?;
        assert_eq!(loads.load(Ordering::SeqCst), 7);
        assert_eq!(cache.entries.lock().len(), QUERY_MODEL_CACHE_CAPACITY);
        Ok(())
    }

    #[test]
    fn model_cache_never_evicts_leased_models_or_loads_beyond_capacity() -> anyhow::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = QueryInferenceCache::default();
        let loads = AtomicUsize::new(0);
        let calls = Arc::new(AtomicUsize::new(0));
        let mut leases = Vec::new();
        for dimension in [8, 16, 32] {
            leases.push(cache.lease(&query_cache_config(dimension))?);
        }
        let error = counted_cache_query(
            &cache, &query_cache_config(64), "query", None, &loads, &calls,
        ).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<EmbedderError>(),
            Some(EmbedderError::Unavailable(reason)) if reason.contains("slots are in use")
        ));
        assert_eq!(loads.load(Ordering::SeqCst), 0);

        // A requested model already present in the cache remains usable.
        counted_cache_query(&cache, &query_cache_config(8), "query", None, &loads, &calls)?;
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        drop(leases.pop());
        counted_cache_query(&cache, &query_cache_config(64), "query", None, &loads, &calls)?;
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert_eq!(cache.entries.lock().len(), QUERY_MODEL_CACHE_CAPACITY);
        Ok(())
    }

    #[test]
    fn model_cache_retries_failed_loads_and_rejects_invalid_vectors() -> anyhow::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = QueryInferenceCache::default();
        let config = query_cache_config(16);
        let vectors = QueryVectorCache::default();
        let error = cache.embed_with_loader(
            &config,
            "query",
            false,
            false,
            Some(&vectors),
            |_| Err(EmbedderError::Unavailable("weights not installed".into())),
        ).unwrap_err();
        assert!(error.to_string().contains("weights not installed"));
        assert!(vectors.vectors.lock().is_empty());
        assert!(cache.lease(&config)?.lock().local.is_none());
        let loads = AtomicUsize::new(0);
        let calls = Arc::new(AtomicUsize::new(0));
        counted_cache_query(&cache, &config, "query", Some(&vectors), &loads, &calls)?;
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        let other = query_cache_config(32);
        let error = cache.embed_with_loader(
            &other,
            "query",
            false,
            false,
            Some(&vectors),
            |_| Ok(Box::new(HashEmbedder::new(8))),
        ).unwrap_err();
        assert!(error.to_string().contains("dimension mismatch"));
        assert_eq!(vectors.vectors.lock().len(), 1);
        Ok(())
    }

    #[test]
    fn model_cache_deduplicates_cold_loads_without_blocking_another_model() -> anyhow::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        let cache = QueryInferenceCache::default();
        let loads = AtomicUsize::new(0);
        let calls = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| -> anyhow::Result<()> {
            let (started, entered) = mpsc::channel();
            let (release, wait) = mpsc::channel();
            let (finished, independent) = mpsc::channel();
            let cache = &cache;
            let loads = &loads;
            let first_calls = Arc::clone(&calls);
            let slow = scope.spawn(move || {
                cache.embed_with_loader(
                    &query_cache_config(8),
                    "first",
                    false,
                    false,
                    None,
                    |config| {
                        loads.fetch_add(1, Ordering::SeqCst);
                        started.send(()).unwrap();
                        wait.recv_timeout(Duration::from_secs(5)).unwrap();
                        Ok(Box::new(CountingQualityEmbedder {
                            calls: first_calls,
                            inner: HashEmbedder::new(config.dimensions.unwrap()),
                        }))
                    },
                )
            });
            entered.recv_timeout(Duration::from_secs(5))?;
            let same_calls = Arc::clone(&calls);
            let same_model = scope.spawn(move || {
                counted_cache_query(
                    cache, &query_cache_config(8), "second", None, loads, &same_calls,
                )
            });
            let other_calls = Arc::clone(&calls);
            scope.spawn(move || {
                let result = counted_cache_query(
                    cache, &query_cache_config(16), "third", None, loads, &other_calls,
                );
                let _ = finished.send(result);
            });
            let other_result = independent.recv_timeout(Duration::from_secs(2));
            // Always release the blocked loader before asserting on the other
            // model, so a regression cannot strand scoped worker threads.
            release.send(())?;
            assert_eq!(other_result??.len(), 16);
            assert_eq!(slow.join().unwrap()?.len(), 8);
            assert_eq!(same_model.join().unwrap()?.len(), 8);
            Ok(())
        })?;
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        Ok(())
    }

    #[test]
    fn model_retirement_releases_the_map_but_blocks_replacement_loading() -> anyhow::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        struct RetiringEmbedder {
            inner: HashEmbedder,
            retiring: mpsc::Sender<()>,
            release: parking_lot::Mutex<mpsc::Receiver<()>>,
        }

        impl Embedder for RetiringEmbedder {
            fn embed(&self, text: &str) -> EmbedderResult<Vec<f32>> {
                self.inner.embed(text)
            }

            fn dimension(&self) -> usize {
                self.inner.dimension()
            }

            fn id(&self) -> &str {
                self.inner.id()
            }

            fn is_semantic(&self) -> bool {
                false
            }
        }

        impl Drop for RetiringEmbedder {
            fn drop(&mut self) {
                let _ = self.retiring.send(());
                let _ = self.release.lock().recv_timeout(Duration::from_secs(5));
            }
        }

        let cache = QueryInferenceCache::default();
        let (retiring, entered) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        cache.embed_with_loader(
            &query_cache_config(8), "query", false, false, None,
            |_| Ok(Box::new(RetiringEmbedder {
                inner: HashEmbedder::new(8),
                retiring,
                release: parking_lot::Mutex::new(wait),
            })),
        )?;
        for dimension in [16, 32] {
            cache.embed(&query_cache_config(dimension), "query", false, false, None)?;
        }
        let loads = AtomicUsize::new(0);
        let calls = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| -> anyhow::Result<()> {
            let cache = &cache;
            let loads = &loads;
            let first_calls = Arc::clone(&calls);
            let replacement = scope.spawn(move || {
                counted_cache_query(
                    cache, &query_cache_config(64), "first", None, loads, &first_calls,
                )
            });
            entered.recv_timeout(Duration::from_secs(5))?;
            let (independent, completed) = mpsc::channel();
            scope.spawn(move || {
                let result = cache.embed(&query_cache_config(32), "query", false, false, None);
                let _ = independent.send(result);
            });
            let independent_result = completed.recv_timeout(Duration::from_secs(2));
            let (started, waiting) = mpsc::channel();
            let (finished, answer) = mpsc::channel();
            let next_calls = Arc::clone(&calls);
            scope.spawn(move || {
                let _ = started.send(());
                let result = counted_cache_query(
                    cache, &query_cache_config(64), "second", None, loads, &next_calls,
                );
                let _ = finished.send(result);
            });
            waiting.recv_timeout(Duration::from_secs(2))?;
            let premature = answer.recv_timeout(Duration::from_millis(25));
            release.send(())?;
            assert_eq!(independent_result??.len(), 32);
            assert!(matches!(premature, Err(mpsc::RecvTimeoutError::Timeout)));
            assert_eq!(replacement.join().unwrap()?.len(), 64);
            assert_eq!(answer.recv_timeout(Duration::from_secs(5))??.len(), 64);
            Ok(())
        })?;
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[test]
    fn shared_query_vectors_cache_only_success_and_separate_inference_policies() -> anyhow::Result<()> {
        let shared = QueryVectorCache::default();
        let mut config = EmbedderConfig::new("hash");
        config.dimensions = Some(16);
        let mut inference = QueryInference::new(config);
        inference.local = Some(Box::new(HashEmbedder::new(8)));
        assert!(inference.embed_with_cache("query", false, false, Some(&shared)).is_err());

        inference.local = None;
        let expected = inference.embed_with_cache("query", false, false, Some(&shared))?;
        inference.config.model = "fnv1a".into();
        inference.local = Some(Box::new(HashEmbedder::new(8)));
        assert_eq!(inference.embed_with_cache("query", false, false, Some(&shared))?, expected);
        assert!(inference.embed_with_cache("different", false, false, Some(&shared)).is_err());
        assert!(inference.embed_with_cache("query", true, false, Some(&shared)).is_err());
        inference.config.cache_dir = Some("another-cache".into());
        assert!(inference.embed_with_cache("query", false, false, Some(&shared)).is_err());
        Ok(())
    }

    #[test]
    fn local_query_inference_uses_the_models_query_instruction_once() -> anyhow::Result<()> {
        use std::sync::{Arc, Mutex};

        struct RecordingEmbedder {
            model: &'static str,
            inputs: Arc<Mutex<Vec<String>>>,
        }

        impl Embedder for RecordingEmbedder {
            fn embed(&self, text: &str) -> crate::embedder::EmbedderResult<Vec<f32>> {
                self.inputs.lock().unwrap().push(text.to_string());
                Ok(vec![1.0, 0.0])
            }

            fn dimension(&self) -> usize {
                2
            }

            fn id(&self) -> &str {
                self.model
            }

            fn is_semantic(&self) -> bool {
                true
            }
        }

        for (model, expected) in [
            ("multilingual-e5-small", "query: vélo 自転車 🦀"),
            ("intfloat/multilingual-e5-small", "query: vélo 自転車 🦀"),
            ("nomic-embed-text-v1.5", "search_query: vélo 自転車 🦀"),
            (
                "nomic-ai/nomic-embed-text-v1.5",
                "search_query: vélo 自転車 🦀",
            ),
            (
                "embeddinggemma-300m",
                "task: search result | query: vélo 自転車 🦀",
            ),
            (
                "google/embeddinggemma-300m",
                "task: search result | query: vélo 自転車 🦀",
            ),
            ("all-MiniLM-L6-v2", "vélo 自転車 🦀"),
        ] {
            let inputs = Arc::new(Mutex::new(Vec::new()));
            let mut config = EmbedderConfig::new(model);
            config.dimensions = Some(2);
            let mut inference = QueryInference {
                config,
                local: Some(Box::new(RecordingEmbedder {
                    model,
                    inputs: Arc::clone(&inputs),
                })),
            };
            assert_eq!(inference.embed("vélo 自転車 🦀", false, false)?, [1.0, 0.0]);
            assert_eq!(*inputs.lock().unwrap(), [expected]);
        }
        Ok(())
    }

    fn temp_storage() -> (tempfile::TempDir, Storage) {
        let dir = tempfile::tempdir().expect("create tempdir");
        let storage = Storage::open(dir.path().join("test.db")).expect("open storage");
        (dir, storage)
    }

    fn quality_query_fixture() -> anyhow::Result<(tempfile::TempDir, Storage, QualityQuery)> {
        let (dir, storage) = temp_storage();
        let embedding = HashEmbedder::new(16).embed("needle")?;
        let opposite: Vec<_> = embedding.iter().map(|value| -*value).collect();
        for (id, kind, vector) in [
            ("shared", "tweet", &embedding),
            ("shared", "dm", &opposite),
            ("dm-match", "dm", &embedding),
        ] {
            storage.store_embedding_with_model(id, kind, vector, None, "quality")?;
        }
        storage.set_embedding_model("quality", "hash")?;
        // Neither the primary slot nor the shared fallback identifies this
        // quality index, despite all of them being available to the caller.
        storage.set_embedding_model("default", "unknown-default-model")?;
        storage.set_primary_embedding_model_id("default")?;
        let request = QualityQuery {
            db_path: dir.path().join("test.db"),
            index_path: Some(dir.path().join("missing-vector-cache")),
            query: "needle".to_string(),
            model: None,
            shared_model: Some(EMBEDDER_MINILM_L6_V2.to_string()),
            dimensions: Some(16),
            doc_types: Some(vec!["dm"]),
            doc_ids: None,
            candidates: 1,
            prefer_daemon: false,
            require_daemon: false,
            generation: storage.get_embedding_generation("quality")?,
        };
        Ok((dir, storage, request))
    }

    #[test]
    fn quality_queries_share_model_weights_but_recheck_archive_generations() -> anyhow::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (_dir, storage, mut request) = quality_query_fixture()?;
        let models = Arc::new(QueryInferenceCache::default());
        let snapshots = Arc::new(crate::vector::VectorSnapshotCache::default());
        let loads = AtomicUsize::new(0);
        let calls = Arc::new(AtomicUsize::new(0));
        counted_cache_query(
            &models,
            &query_cache_config(16),
            "warmup",
            None,
            &loads,
            &calls,
        )?;
        for _ in 0..2 {
            let hits = request.clone().run_with_resources(
                None,
                Some(Arc::clone(&models)),
                Some(Arc::clone(&snapshots)),
            )?;
            assert_eq!(hits[0].doc_id, "dm-match");
        }
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        let vector = HashEmbedder::new(16).embed("needle")?;
        let opposite: Vec<_> = vector.iter().map(|value| -*value).collect();
        storage.store_embedding_with_model("dm-match", "dm", &opposite, None, "quality")?;
        storage.store_embedding_with_model("shared", "dm", &vector, None, "quality")?;
        let error = request
            .clone()
            .run_with_resources(
                None,
                Some(Arc::clone(&models)),
                Some(Arc::clone(&snapshots)),
            )
            .unwrap_err();
        assert!(error.to_string().contains("Quality embeddings changed"));
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        // Archive contents changed, but the query model remains valid. Its
        // weights can stay warm while the new request loads the new vectors.
        request.generation = storage.get_embedding_generation("quality")?;
        let hits = request.clone().run_with_resources(
            None,
            Some(Arc::clone(&models)),
            Some(Arc::clone(&snapshots)),
        )?;
        assert_eq!(hits[0].doc_id, "shared");
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        request.dimensions = Some(8);
        let error = request
            .run_with_resources(None, Some(models), Some(snapshots))
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("do not match the quality index dimension")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        Ok(())
    }

    #[test]
    fn quality_callers_share_vector_snapshots_without_sharing_query_filters() -> anyhow::Result<()>
    {
        let (_dir, storage, mut request) = quality_query_fixture()?;
        let snapshots = Arc::new(crate::vector::VectorSnapshotCache::default());
        let mut first = QualityQueryCache {
            vector_snapshots: Arc::clone(&snapshots),
            ..QualityQueryCache::default()
        };
        let mut second = QualityQueryCache {
            vector_snapshots: snapshots,
            ..QualityQueryCache::default()
        };
        assert_eq!(request.run_with_cache(&mut first)?[0].doc_id, "dm-match");
        let mut restricted = request.clone();
        restricted.doc_ids = Some(Arc::new(HashSet::from(["shared".to_owned()])));
        let restricted_hits = restricted.run_with_cache(&mut second)?;
        assert_eq!(restricted_hits[0].doc_id, "shared");
        assert_eq!(restricted_hits[0].doc_type, "dm");
        assert!(Arc::ptr_eq(
            &first.resources.as_ref().unwrap().snapshot,
            &second.resources.as_ref().unwrap().snapshot,
        ));

        let old = Arc::clone(&second.resources.as_ref().unwrap().snapshot);
        let vector = HashEmbedder::new(16).embed("needle")?;
        storage.store_embedding_with_model("shared", "dm", &vector, None, "quality")?;
        assert!(request.run_with_cache(&mut first).is_err());
        assert!(first.resources.is_none());
        assert!(old.ensure_current(&storage).is_err());
        request.generation = storage.get_embedding_generation("quality")?;
        request.run_with_cache(&mut first)?;
        assert!(!Arc::ptr_eq(
            &old,
            &first.resources.as_ref().unwrap().snapshot
        ));
        Ok(())
    }

    #[test]
    fn quality_query_uses_its_stored_model_and_typed_filter() -> anyhow::Result<()> {
        let (_dir, _storage, mut request) = quality_query_fixture()?;
        let mut cache = QualityQueryCache::default();
        let results = request.run_with_cache(&mut cache)?;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].doc_id, "dm-match");
        assert_eq!(results[0].doc_type, "dm");
        assert!(results[0].score > 0.99);

        // Changing conversations reuses the warm index but ranks only this
        // request's message IDs, excluding the matching tweet with the same ID.
        request.doc_ids = Some(Arc::new(HashSet::from(["shared".to_owned()])));
        let results = request.run_with_cache(&mut cache)?;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].doc_id, "shared");
        assert_eq!(results[0].doc_type, "dm");
        assert!(results[0].score < -0.99);
        Ok(())
    }

    #[test]
    fn quality_query_rejects_changed_generation_before_inference() -> anyhow::Result<()> {
        let (_dir, storage, mut request) = quality_query_fixture()?;
        request.model = Some("unknown-query-model".to_string());
        storage.store_embedding_with_model(
            "later-post",
            "tweet",
            &HashEmbedder::new(16).embed("needle")?,
            None,
            "quality",
        )?;
        let error = request.run().unwrap_err();
        assert!(error.to_string().contains("Quality embeddings changed"));
        Ok(())
    }

    #[test]
    fn quality_query_rejects_wrong_models_and_dimensions() -> anyhow::Result<()> {
        for wrong_model in [true, false] {
            let (_dir, _storage, mut request) = quality_query_fixture()?;
            request.index_path = None;
            let expected = if wrong_model {
                request.model = Some(EMBEDDER_MINILM_L6_V2.to_string());
                "differs from the quality index model"
            } else {
                request.dimensions = Some(8);
                "do not match the quality index dimension"
            };
            let error = request.run().unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
        Ok(())
    }

    struct CountingQualityEmbedder {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        inner: HashEmbedder,
    }

    impl Embedder for CountingQualityEmbedder {
        fn embed(&self, text: &str) -> EmbedderResult<Vec<f32>> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.embed(text)
        }

        fn dimension(&self) -> usize {
            self.inner.dimension()
        }

        fn id(&self) -> &str {
            self.inner.id()
        }

        fn model_name(&self) -> &str {
            self.inner.model_name()
        }

        fn is_semantic(&self) -> bool {
            false
        }
    }

    fn count_quality_inference(
        cache: &mut QualityQueryCache,
    ) -> std::sync::Arc<std::sync::atomic::AtomicUsize> {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let resources = cache.resources.as_mut().unwrap();
        resources.inference.local = Some(Box::new(CountingQualityEmbedder {
            calls: std::sync::Arc::clone(&calls),
            inner: HashEmbedder::new(resources.snapshot.index().dimension()),
        }));
        calls
    }

    #[test]
    fn quality_cache_reuses_warm_model_and_revalidates_each_request() -> anyhow::Result<()> {
        use std::sync::atomic::Ordering;

        let (_dir, _storage, mut request) = quality_query_fixture()?;
        let mut cache = QualityQueryCache::default();
        assert_eq!(request.run_with_cache(&mut cache)?[0].doc_id, "dm-match");
        assert!(cache.resources.as_ref().unwrap().inference.local.is_some());
        let calls = count_quality_inference(&mut cache);

        // Equivalent aliases and changing result filters do not reload the
        // model. The retained local instance serves each actual query.
        request.model = Some(EMBEDDER_HASH_FNV1A_384.into());
        request.doc_types = None;
        request.candidates = 3;
        assert_eq!(request.run_with_cache(&mut cache)?.len(), 3);
        request.doc_types = Some(vec!["tweet"]);
        assert_eq!(request.run_with_cache(&mut cache)?[0].doc_type, "tweet");
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        request.model = Some(EMBEDDER_MINILM_L6_V2.into());
        let error = request.run_with_cache(&mut cache).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("differs from the quality index model")
        );
        request.model = None;
        request.dimensions = Some(8);
        let error = request.run_with_cache(&mut cache).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("do not match the quality index dimension")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        request.dimensions = Some(16);
        request.run_with_cache(&mut cache)?;
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        Ok(())
    }

    #[test]
    fn quality_cache_discards_replaced_slots_and_changed_paths() -> anyhow::Result<()> {
        use std::sync::atomic::Ordering;

        let (dir, storage, mut request) = quality_query_fixture()?;
        let mut cache = QualityQueryCache::default();
        request.run_with_cache(&mut cache)?;
        let calls = count_quality_inference(&mut cache);
        let vector = HashEmbedder::new(16).embed("needle")?;
        let opposite: Vec<_> = vector.iter().map(|value| -value).collect();
        storage.store_embedding_with_model("dm-match", "dm", &opposite, None, "quality")?;
        storage.store_embedding_with_model("shared", "dm", &vector, None, "quality")?;
        let error = request.run_with_cache(&mut cache).unwrap_err();
        assert!(error.to_string().contains("Quality embeddings changed"));
        assert!(cache.resources.is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        request.generation = storage.get_embedding_generation("quality")?;
        assert_eq!(request.run_with_cache(&mut cache)?[0].doc_id, "shared");
        let calls = count_quality_inference(&mut cache);
        request.index_path = None;
        assert_eq!(request.run_with_cache(&mut cache)?[0].doc_id, "shared");
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(cache.resources.as_ref().unwrap().index_path.is_none());

        // A model switch must release the previous successful model even when
        // its replacement cannot be resolved or loaded.
        storage.set_embedding_model("quality", "unavailable-new-quality-model")?;
        request.generation = storage.get_embedding_generation("quality")?;
        assert!(request.run_with_cache(&mut cache).is_err());
        assert!(cache.resources.is_none());
        storage.set_embedding_model("quality", "hash")?;
        request.generation = storage.get_embedding_generation("quality")?;
        request.run_with_cache(&mut cache)?;
        request.db_path = dir.path().join("missing-archive.db");
        assert!(request.run_with_cache(&mut cache).is_err());
        assert!(cache.resources.is_none());
        Ok(())
    }

    #[test]
    fn timed_out_quality_work_warms_resources_for_the_next_query() -> anyhow::Result<()> {
        use crate::quality_deadline::{QualityOutcome, QualityPolicy, QualityRefiner};
        use std::sync::{Arc, Mutex, mpsc};
        use std::time::Duration;

        let (_dir, _storage, request) = quality_query_fixture()?;
        let cache = Arc::new(Mutex::new(QualityQueryCache::default()));
        let worker_cache = Arc::clone(&cache);
        let worker_request = request.clone();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let (finished_tx, finished_rx) = mpsc::sync_channel(1);
        let refiner = QualityRefiner::default();
        let outcome = refiner.refine(
            QualityPolicy::Optional {
                timeout: Duration::from_millis(1),
                fallback_on_error: true,
            },
            move || {
                entered_tx.send(())?;
                release_rx.recv_timeout(Duration::from_secs(5))?;
                let result = worker_request.run_with_cache(&mut worker_cache.lock().unwrap());
                finished_tx.send(())?;
                result
            },
            || {
                entered_rx.recv_timeout(Duration::from_secs(5))?;
                Ok(())
            },
        )?;
        assert!(matches!(outcome, QualityOutcome::TimedOut));
        assert!(cache.lock().unwrap().resources.is_none());
        release_tx.send(())?;
        finished_rx.recv_timeout(Duration::from_secs(5))?;
        let mut cache = cache.lock().unwrap();
        assert!(cache.resources.as_ref().unwrap().inference.local.is_some());
        let calls = count_quality_inference(&mut cache);
        assert_eq!(request.run_with_cache(&mut cache)?[0].doc_id, "dm-match");
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn test_hash_embedding_detected_as_hash() {
        let embedder = HashEmbedder::default();
        let embedding = embedder
            .embed("tips for haggling with overseas factories")
            .unwrap();
        assert!(
            looks_like_hash_embedding(&embedding),
            "hash embedder output should be recognized as hash-based"
        );
    }

    #[test]
    fn test_dense_embedding_detected_as_semantic() {
        // Simulate a transformer embedding: fully dense unit vector.
        let mut dense = vec![0.03f32; 384];
        dense[0] = -0.5;
        assert!(!looks_like_hash_embedding(&dense));
    }

    #[test]
    fn test_empty_embedding_treated_as_hash() {
        assert!(looks_like_hash_embedding(&[]));
    }

    #[test]
    fn test_uniform_fallback_embedding_detected_as_hash() {
        // Token-less input (emoji-only tweets, bare punctuation) makes the
        // hash embedder emit its uniform L2-normalized all-ones fallback:
        // zero exact zeros, so the sparsity test alone would misclassify it
        // as a dense transformer embedding.
        let embedder = HashEmbedder::default();
        let embedding = embedder.embed("🔥🔥🔥").unwrap();
        assert!(
            embedding.iter().all(|v| *v != 0.0),
            "fallback vector should be fully dense (test precondition)"
        );
        assert!(
            looks_like_hash_embedding(&embedding),
            "uniform token-less fallback must be recognized as hash-based"
        );
    }

    #[test]
    fn test_plan_prefers_recorded_semantic_model() {
        let (_dir, storage) = temp_storage();
        storage
            .set_embedding_model(DEFAULT_MODEL_ID, EMBEDDER_MINILM_L6_V2)
            .unwrap();
        let plan = plan_query_embedder(&storage, false);
        assert_eq!(
            plan,
            QueryEmbedderPlan::LoadModel {
                model: EMBEDDER_MINILM_L6_V2.to_string(),
                source: PlanSource::RecordedMeta,
            }
        );
    }

    #[test]
    fn test_plan_recorded_meta_wins_over_legacy_layout() {
        let (_dir, storage) = temp_storage();
        storage
            .set_embedding_model(DEFAULT_MODEL_ID, EMBEDDER_HASH_FNV1A_384)
            .unwrap();
        let plan = plan_query_embedder(&storage, true);
        assert_eq!(plan, QueryEmbedderPlan::HashIndex { recorded: true });
    }

    #[test]
    fn test_plan_recorded_hash_model() {
        let (_dir, storage) = temp_storage();
        storage
            .set_embedding_model(DEFAULT_MODEL_ID, EMBEDDER_HASH_FNV1A_384)
            .unwrap();
        let plan = plan_query_embedder(&storage, false);
        assert_eq!(plan, QueryEmbedderPlan::HashIndex { recorded: true });
    }

    #[test]
    fn tier_model_must_match_its_own_record_even_when_dimensions_match() {
        let (_dir, storage) = temp_storage();
        storage
            .set_embedding_model(DEFAULT_MODEL_ID, EMBEDDER_MINILM_L6_V2)
            .unwrap();
        storage
            .set_embedding_model("fast", EMBEDDER_HASH_FNV1A_384)
            .unwrap();
        storage
            .set_embedding_model("quality", EMBEDDER_MINILM_L6_V2)
            .unwrap();
        assert_eq!(
            tier_query_embedder(&storage, "fast", None, Some(EMBEDDER_MINILM_L6_V2), 384)
                .unwrap()
                .id(),
            "fnv1a-384"
        );
        assert!(tier_query_embedder(&storage, "fast", Some("hash"), None, 384).is_ok());
        let error = tier_query_embedder(&storage, "quality", Some("hash"), None, 384)
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("differs from the quality index model")
        );
    }

    #[test]
    fn tier_query_planning_does_not_load_weights() {
        let (_dir, storage) = temp_storage();
        // Planning needs only recorded model metadata. Local inference with an
        // empty cache is covered by the offline model-loading integration test.
        storage
            .set_embedding_model("quality", "embeddinggemma-300m")
            .unwrap();
        let config = tier_query_config(&storage, "quality", None, Some("hash"), 768).unwrap();
        assert_eq!(config.model, "embeddinggemma-300m");
        assert_eq!(config.dimensions, Some(768));
        assert!(tier_query_config(&storage, "quality", Some("hash"), None, 768).is_err());
        assert!(tier_query_config(&storage, "quality", None, None, 0).is_err());
    }

    #[test]
    fn tier_query_planning_canonicalizes_aliases() {
        let (_dir, storage) = temp_storage();
        storage.set_embedding_model("fast", "hash").unwrap();
        let config = tier_query_config(&storage, "fast", Some("fnv1a"), None, 256).unwrap();
        assert_eq!(config.model, EMBEDDER_HASH_FNV1A_384);
        assert_eq!(config.dimensions, Some(256));
    }

    #[test]
    fn affected_indexes_require_compatible_publication_before_query_inference() -> anyhow::Result<()> {
        for model_id in ["default", "fast", "quality"] {
            for (model, canonical) in [
                (EMBEDDER_E5_SMALL, EMBEDDER_E5_SMALL),
                ("INTFLOAT/MULTILINGUAL-E5-SMALL", EMBEDDER_E5_SMALL),
                (EMBEDDER_NOMIC_V15, EMBEDDER_NOMIC_V15),
                ("nomic-ai/nomic-embed-text-v1.5", EMBEDDER_NOMIC_V15),
                (EMBEDDER_STATIC_MRL_EN_V1, EMBEDDER_STATIC_MRL_EN_V1),
                (
                    "sentence-transformers/static-retrieval-mrl-en-v1",
                    EMBEDDER_STATIC_MRL_EN_V1,
                ),
            ] {
                let storage = Storage::open_memory()?;
                // An explicit model cannot bypass the guard for old metadata.
                assert!(tier_query_config(&storage, model_id, Some(model), None, 2).is_err());
                storage.store_embedding_with_model("post", "tweet", &[0.6, 0.8], None, model_id)?;
                storage.set_embedding_model(model_id, model)?;
                let error = tier_query_config(&storage, model_id, None, None, 2)
                    .unwrap_err()
                    .to_string();
                assert!(error.contains(model_id), "{error}");
                assert!(error.contains(canonical), "{error}");
                assert!(error.contains("xf index"), "{error}");

                for revision in ["legacy-v1", "retrieval-v1", "retrieval-v4", "unknown"] {
                    storage.set_meta(&format!("embedding_pipeline.{model_id}"), revision)?;
                    assert!(tier_query_config(&storage, model_id, None, None, 2).is_err());
                }

                // The document-fidelity upgrade does not change query geometry.
                storage.set_meta(&format!("embedding_pipeline.{model_id}"), "retrieval-v2")?;
                let config = tier_query_config(&storage, model_id, None, None, 2)?;
                assert_eq!(config.model, canonical);
                assert_eq!(config.dimensions, Some(2));

                let stage = storage.stage_embedding_slot(model_id, false)?;
                stage.storage().store_embedding_with_model(
                    "post",
                    "tweet",
                    &[0.8, 0.6],
                    None,
                    model_id,
                )?;
                storage.publish_embedding_slot(stage, model_id, model)?;
                let config = tier_query_config(&storage, model_id, None, None, 2)?;
                assert_eq!(config.model, canonical);
                assert_eq!(config.dimensions, Some(2));
            }
        }
        Ok(())
    }

    #[test]
    fn unchanged_models_keep_legacy_query_planning_without_revision_metadata() -> anyhow::Result<()>
    {
        for model_id in ["default", "fast", "quality"] {
            for model in [
                "hash",
                EMBEDDER_MINILM_L6_V2,
                "bge-small-en-v1.5",
                "potion-retrieval-32M",
                "potion-multilingual-128M",
                "embeddinggemma-300m",
            ] {
                let storage = Storage::open_memory()?;
                storage.set_embedding_model(model_id, model)?;
                assert_eq!(storage.get_embedding_pipeline_revision(model_id)?, None);
                let config = tier_query_config(&storage, model_id, None, None, 384)?;
                assert_eq!(
                    Some(config.model.as_str()),
                    ModelRegistry::canonical_name(model)
                );
            }
        }
        // A future/custom model is not presumed to have changed its vector
        // space; normal model-resolution validation still applies separately.
        ensure_current_embedding_pipeline(&Storage::open_memory()?, "default", "custom-model")?;
        Ok(())
    }

    #[test]
    fn legacy_resolver_cannot_return_hash_vectors_for_obsolete_semantic_indexes()
    -> anyhow::Result<()> {
        for model_id in ["default", "fast", "quality"] {
            for model in [
                EMBEDDER_E5_SMALL,
                EMBEDDER_NOMIC_V15,
                EMBEDDER_STATIC_MRL_EN_V1,
            ] {
                let storage = Storage::open_memory()?;
                storage.store_embedding_with_model("post", "tweet", &[0.6, 0.8], None, model_id)?;
                storage.set_embedding_model(model_id, model)?;
                let resolved = resolve_query_embedder_for_model(&storage, model_id);
                assert!(resolved.degraded);
                assert!(!resolved.hash_index);
                assert_eq!(resolved.embedder.model_name(), model);
                assert_eq!(resolved.embedder.dimension(), 2);
                assert!(resolved.detail.contains("xf index"));
                assert!(resolved.embedder.embed_query("rust").is_err());
                assert!(resolved.embedder.embed_batch(&["rust"]).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn test_plan_legacy_layout_when_no_meta() {
        let (_dir, storage) = temp_storage();
        let plan = plan_query_embedder(&storage, true);
        assert_eq!(plan, QueryEmbedderPlan::LegacyXfLayout);
    }

    #[test]
    fn test_plan_infers_semantic_from_dense_stored_embedding() {
        // Regression test for issue #9: a database indexed by `xf index
        // --semantic` (before the model was recorded in meta) must resolve to
        // the MiniLM loader, not the hash embedder.
        let (_dir, storage) = temp_storage();
        // Non-uniform on purpose: a bit-identical all-equal vector is the
        // hash embedder's token-less fallback signature, not a transformer
        // embedding (real MiniLM output always varies per component).
        let mut dense = vec![0.05f32; 384];
        dense[0] = -0.5;
        storage
            .store_embedding("doc1", "tweet", &dense, None)
            .unwrap();
        let plan = plan_query_embedder(&storage, false);
        assert_eq!(
            plan,
            QueryEmbedderPlan::LoadModel {
                model: EMBEDDER_MINILM_L6_V2.to_string(),
                source: PlanSource::InferredFromStoredEmbeddings,
            }
        );
    }

    #[test]
    fn test_plan_infers_hash_from_sparse_stored_embedding() {
        let (_dir, storage) = temp_storage();
        let embedder = HashEmbedder::default();
        let embedding = embedder.embed("a short tweet about rust").unwrap();
        storage
            .store_embedding("doc1", "tweet", &embedding, None)
            .unwrap();
        let plan = plan_query_embedder(&storage, false);
        assert_eq!(plan, QueryEmbedderPlan::HashIndex { recorded: false });
    }

    #[test]
    fn test_plan_infers_hash_from_uniform_fallback_stored_embedding() {
        // A legacy hash-built index whose sampled row happens to be the
        // token-less uniform fallback (emoji-only tweet) must NOT be inferred
        // as MiniLM: that would silently embed queries with the wrong model —
        // the exact failure mode GH#9 removed.
        let (_dir, storage) = temp_storage();
        let embedder = HashEmbedder::default();
        let embedding = embedder.embed("🔥🔥🔥").unwrap();
        storage
            .store_embedding("doc1", "tweet", &embedding, None)
            .unwrap();
        let plan = plan_query_embedder(&storage, false);
        assert_eq!(plan, QueryEmbedderPlan::HashIndex { recorded: false });
    }

    #[test]
    fn test_plan_unknown_dense_dimension() {
        let (_dir, storage) = temp_storage();
        let mut dense = vec![0.05f32; 768];
        dense[0] = -0.5; // non-uniform: all-equal is the hash fallback signature
        storage
            .store_embedding("doc1", "tweet", &dense, None)
            .unwrap();
        let plan = plan_query_embedder(&storage, false);
        assert_eq!(
            plan,
            QueryEmbedderPlan::UnknownSemanticIndex { dimension: 768 }
        );
    }

    #[test]
    fn test_plan_empty_database_defaults_to_hash() {
        let (_dir, storage) = temp_storage();
        let plan = plan_query_embedder(&storage, false);
        assert_eq!(plan, QueryEmbedderPlan::HashIndex { recorded: false });
    }

    #[test]
    fn test_model_slots_use_their_own_recorded_models() {
        let (_dir, storage) = temp_storage();
        storage
            .set_embedding_model(DEFAULT_MODEL_ID, EMBEDDER_HASH_FNV1A_384)
            .unwrap();
        storage
            .set_embedding_model("fast", "potion-retrieval-32M")
            .unwrap();
        storage
            .set_embedding_model("quality", EMBEDDER_MINILM_L6_V2)
            .unwrap();

        assert_eq!(
            plan_query_embedder(&storage, true),
            QueryEmbedderPlan::HashIndex { recorded: true }
        );
        for (model_id, model) in [
            ("fast", "potion-retrieval-32M"),
            ("quality", EMBEDDER_MINILM_L6_V2),
        ] {
            assert_eq!(
                plan_query_embedder_for_model(&storage, model_id, true),
                QueryEmbedderPlan::LoadModel {
                    model: model.to_string(),
                    source: PlanSource::RecordedMeta,
                },
                "the {model_id} pass must use its own recorded model"
            );
        }
    }

    #[test]
    fn test_model_slots_sample_only_their_own_embeddings() {
        let (_dir, storage) = temp_storage();
        let mut default_embedding = vec![0.05f32; 384];
        default_embedding[0] = -0.5;
        let hash_embedding = HashEmbedder::default().embed("a short tweet").unwrap();
        let mut quality_embedding = vec![0.05f32; 256];
        quality_embedding[0] = -0.5;
        for (model_id, embedding) in [
            (DEFAULT_MODEL_ID, &default_embedding),
            ("fast", &hash_embedding),
            ("quality", &quality_embedding),
        ] {
            storage
                .store_embedding_with_model("same-doc", "tweet", embedding, None, model_id)
                .unwrap();
        }

        assert_eq!(
            plan_query_embedder(&storage, false),
            QueryEmbedderPlan::LoadModel {
                model: EMBEDDER_MINILM_L6_V2.to_string(),
                source: PlanSource::InferredFromStoredEmbeddings,
            }
        );
        assert_eq!(
            plan_query_embedder_for_model(&storage, "fast", false),
            QueryEmbedderPlan::HashIndex { recorded: false }
        );
        assert_eq!(
            plan_query_embedder_for_model(&storage, "quality", false),
            QueryEmbedderPlan::UnknownSemanticIndex { dimension: 256 }
        );
    }

    #[test]
    fn test_default_metadata_and_legacy_layout_cannot_contaminate_tiers() {
        let (_dir, storage) = temp_storage();
        storage
            .set_embedding_model(DEFAULT_MODEL_ID, EMBEDDER_MINILM_L6_V2)
            .unwrap();
        let hash_embedding = HashEmbedder::default().embed("a short tweet").unwrap();
        let mut dense = vec![0.05f32; 384];
        dense[0] = -0.5;
        storage
            .store_embedding_with_model("doc1", "tweet", &hash_embedding, None, "fast")
            .unwrap();
        storage
            .store_embedding_with_model("doc1", "tweet", &dense, None, "quality")
            .unwrap();

        assert_eq!(
            plan_query_embedder_for_model(&storage, "fast", true),
            QueryEmbedderPlan::HashIndex { recorded: false }
        );
        assert_eq!(
            plan_query_embedder_for_model(&storage, "quality", true),
            QueryEmbedderPlan::UnknownSemanticIndex { dimension: 384 },
            "matching dimensions do not establish matching semantic models"
        );

        // Both resolutions stay local. The unrelated default MiniLM model
        // must never be loaded while resolving either tier.
        let fast = resolve_query_embedder_for_model(&storage, "fast");
        assert!(fast.hash_index);
        assert!(!fast.degraded);
        let quality = resolve_query_embedder_for_model(&storage, "quality");
        assert!(quality.degraded);
        assert!(!quality.hash_index);
        assert!(quality.detail.contains("384"));
    }

    #[test]
    fn test_resolve_hash_index_is_not_degraded() {
        let (_dir, storage) = temp_storage();
        storage
            .set_embedding_model(DEFAULT_MODEL_ID, EMBEDDER_HASH_FNV1A_384)
            .unwrap();
        let resolved = resolve_query_embedder(&storage);
        assert!(!resolved.degraded);
        assert!(resolved.hash_index);
        assert_eq!(resolved.embedder.id(), "fnv1a-384");
    }

    #[test]
    fn test_resolve_unknown_semantic_index_is_degraded() {
        let (_dir, storage) = temp_storage();
        let mut dense = vec![0.05f32; 768];
        dense[0] = -0.5; // non-uniform: all-equal is the hash fallback signature
        storage
            .store_embedding("doc1", "tweet", &dense, None)
            .unwrap();
        let resolved = resolve_plan(
            &storage,
            DEFAULT_MODEL_ID,
            plan_query_embedder(&storage, false),
        );
        assert!(resolved.degraded);
        assert!(resolved.detail.contains("768"));
    }
}
