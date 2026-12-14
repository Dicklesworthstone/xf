//! Reranking step for search pipeline.
//!
//! Provides a second-pass reranking using cross-encoder models to improve
//! relevance ordering of initial retrieval results.
//!
//! # Example
//!
//! ```rust,ignore
//! let rerank_step = RerankStep::new(&registry, "flashrank-nano")?;
//! rerank_step.rerank("what is rust?", &mut candidates)?;
//! ```

use crate::model::SearchResult;
use crate::model_registry::ModelRegistry;
use crate::reranker::{Reranker, RerankerError, RerankerResult};
use std::sync::Arc;

/// Default number of candidates to rerank.
const DEFAULT_TOP_K_RERANK: usize = 100;

/// Minimum candidates required before reranking is performed.
const DEFAULT_MIN_CANDIDATES: usize = 5;

/// The supported enabled rerankers fit within one bounded local cache.
const RERANKER_CACHE_CAPACITY: usize = 3;

type RerankerHandle = Arc<parking_lot::Mutex<Option<Box<dyn Reranker>>>>;

struct CachedReranker {
    model: String,
    handle: RerankerHandle,
}

/// Reuse local reranker weights across searches and archives.
///
/// Entries retain models only. Query text, document bodies, scores and candidate
/// limits belong to each request. A model loads once while concurrent requests
/// wait on its handle. Loading and inference never hold the cache lock.
#[derive(Default)]
pub struct QueryRerankerCache {
    entries: parking_lot::Mutex<Vec<CachedReranker>>,
}

impl QueryRerankerCache {
    fn lease(&self, model: &str) -> RerankerResult<RerankerHandle> {
        let model = ModelRegistry::canonical_reranker_name(model).unwrap_or(model);
        let mut entries = self.entries.lock();
        if let Some(position) = entries.iter().position(|entry| entry.model == model) {
            let entry = entries.remove(position);
            let handle = Arc::clone(&entry.handle);
            entries.push(entry);
            return Ok(handle);
        }

        // Loading, running and waiting callers all keep a lease. Evicting only
        // idle handles keeps accepted requests valid and bounds native models.
        let evicted = if entries.len() == RERANKER_CACHE_CAPACITY {
            let position = entries
                .iter()
                .position(|entry| Arc::strong_count(&entry.handle) == 1)
                .ok_or_else(|| {
                    RerankerError::Unavailable(
                        "All local reranker slots are in use; retry the search".to_owned(),
                    )
                })?;
            Some(entries.remove(position))
        } else {
            None
        };
        let handle = Arc::new(parking_lot::Mutex::new(None));
        // Another caller may find this handle as soon as the map lock is
        // released. Its load must wait for the retired model to release memory.
        let replacing = handle.lock();
        entries.push(CachedReranker {
            model: model.to_owned(),
            handle: Arc::clone(&handle),
        });
        drop(entries);
        drop(evicted);
        drop(replacing);
        Ok(handle)
    }

    fn load_with(
        &self,
        model: &str,
        load: impl FnOnce(&str) -> RerankerResult<Option<Box<dyn Reranker>>>,
    ) -> RerankerResult<RerankerHandle> {
        let handle = self.lease(model)?;
        let mut local = handle.lock();
        if local.is_none() {
            // Do not retain a failed load or a hash fallback. The next request
            // can use newly installed weights without restarting the service.
            *local = load(ModelRegistry::canonical_reranker_name(model).unwrap_or(model))?;
        }
        drop(local);
        Ok(handle)
    }

    fn score_with_loader(
        &self,
        model: &str,
        query: &str,
        documents: &[&str],
        load: impl FnOnce(&str) -> RerankerResult<Option<Box<dyn Reranker>>>,
    ) -> RerankerResult<Vec<f32>> {
        let handle = match self.load_with(model, load) {
            Ok(handle) => handle,
            Err(RerankerError::Unavailable(reason)) => {
                tracing::warn!(model, %reason, "Using deterministic hash reranking");
                return RerankStep::score(&crate::reranker::HashReranker::new(), query, documents);
            }
            Err(error) => return Err(error),
        };
        let local = handle.lock();
        local.as_deref().map_or_else(
            || RerankStep::score(&crate::reranker::HashReranker::new(), query, documents),
            |reranker| RerankStep::score(reranker, query, documents),
        )
    }
}

/// Query-time reranking shared by CLI searches and interactive sessions.
/// Prefer a warm daemon and retain a successfully loaded local model across queries.
pub struct QueryReranker {
    model: String,
    top_k: usize,
    cache: Arc<QueryRerankerCache>,
}

impl QueryReranker {
    /// Resolve the candidate bound and model without loading any weights.
    #[must_use]
    pub fn configured(
        config: &crate::config::SemanticConfig,
        enable: bool,
        model: Option<&str>,
        top_k: Option<usize>,
    ) -> Option<Self> {
        let name = config
            .effective_reranker(model)
            .unwrap_or(crate::model_registry::RERANKER_FLASHRANK_NANO);
        if !(config.is_rerank_enabled(enable) || model.is_some())
            || name.eq_ignore_ascii_case("none")
            || name.eq_ignore_ascii_case("off")
        {
            return None;
        }
        let top_k = top_k.unwrap_or(if config.rerank_top > 0 {
            config.rerank_top
        } else {
            DEFAULT_TOP_K_RERANK
        });
        (top_k > 0).then(|| Self {
            model: name.into(),
            top_k,
            cache: Arc::new(QueryRerankerCache::default()),
        })
    }

    /// Share local weights with other requests while keeping this request's
    /// candidate bound and inference policy independent.
    #[must_use]
    pub fn with_cache(mut self, cache: Arc<QueryRerankerCache>) -> Self {
        self.cache = cache;
        self
    }

    #[must_use]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    /// Rerank the selected prefix. Validate every score before changing the ranking.
    ///
    /// # Errors
    ///
    /// Returns failures from required daemon inference or an unusable local model.
    pub fn rerank(
        &mut self,
        query: &str,
        rows: &mut [SearchResult],
        prefer_daemon: bool,
        require_daemon: bool,
    ) -> anyhow::Result<()> {
        self.rerank_with_local_scorer(query, rows, prefer_daemon, require_daemon, |documents| {
            // Resolve user input before cache admission. A full cache must
            // never turn an unknown model into a successful hash fallback.
            let model = ModelRegistry::canonical_reranker_name(&self.model).ok_or_else(|| {
                RerankerError::InvalidInput(format!("unknown reranker: {}", self.model))
            })?;
            self.cache
                .score_with_loader(model, query, documents, |name| {
                    ModelRegistry::new().reranker_by_name(name)
                })
        })
    }

    #[cfg(test)]
    fn rerank_with_loader(
        &self,
        query: &str,
        rows: &mut [SearchResult],
        prefer_daemon: bool,
        require_daemon: bool,
        load: impl FnOnce(&str) -> RerankerResult<Option<Box<dyn Reranker>>>,
    ) -> anyhow::Result<()> {
        self.rerank_with_local_scorer(query, rows, prefer_daemon, require_daemon, |documents| {
            self.cache
                .score_with_loader(&self.model, query, documents, load)
        })
    }

    fn rerank_with_local_scorer(
        &self,
        query: &str,
        rows: &mut [SearchResult],
        prefer_daemon: bool,
        require_daemon: bool,
        score: impl FnOnce(&[&str]) -> RerankerResult<Vec<f32>>,
    ) -> anyhow::Result<()> {
        let count = self.top_k.min(rows.len());
        if count == 0 {
            return Ok(());
        }
        if (prefer_daemon || require_daemon)
            && let Some(mut client) = crate::daemon::DaemonClient::for_inference(require_daemon)?
        {
            let attempt = (|| -> anyhow::Result<()> {
                let texts: Vec<&str> = rows[..count].iter().map(|row| row.text.as_str()).collect();
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                let scores = rt.block_on(client.rerank(query, &texts, Some(&self.model)))?;
                Ok(RerankStep::apply_scores(rows, count, &scores)?)
            })();
            match attempt {
                Ok(()) => return Ok(()),
                Err(error) if require_daemon => {
                    return Err(error.context("Required daemon reranking failed"));
                }
                Err(error) => tracing::warn!(
                    "Daemon reranking unavailable ({error}); trying the local reranker"
                ),
            }
        }
        let texts: Vec<&str> = rows[..count].iter().map(|row| row.text.as_str()).collect();
        let scores = score(&texts)?;
        Ok(RerankStep::apply_scores(rows, count, &scores)?)
    }
}

/// Reranking step for search pipeline integration.
///
/// Receives top-N candidates from initial retrieval and re-scores them
/// using a cross-encoder model for better relevance ordering.
pub struct RerankStep {
    reranker: Box<dyn Reranker>,
    top_k_rerank: usize,
    min_candidates: usize,
}

impl RerankStep {
    /// Create a new rerank step with the specified reranker model.
    ///
    /// # Arguments
    ///
    /// * `registry` - Model registry for loading reranker
    /// * `reranker_name` - Name of the reranker model to use
    ///
    /// # Errors
    ///
    /// Returns an error if the reranker model cannot be loaded.
    pub fn new(registry: &ModelRegistry, reranker_name: &str) -> RerankerResult<Option<Self>> {
        let reranker = registry.reranker_by_name(reranker_name)?;

        Ok(reranker.map(|r| Self {
            reranker: r,
            top_k_rerank: DEFAULT_TOP_K_RERANK,
            min_candidates: DEFAULT_MIN_CANDIDATES,
        }))
    }

    /// Create a rerank step with a pre-loaded reranker.
    ///
    /// Useful for daemon mode where the reranker is already instantiated.
    #[must_use]
    pub fn with_reranker(reranker: Box<dyn Reranker>) -> Self {
        Self {
            reranker,
            top_k_rerank: DEFAULT_TOP_K_RERANK,
            min_candidates: DEFAULT_MIN_CANDIDATES,
        }
    }

    /// Set the maximum number of candidates to rerank.
    #[must_use]
    pub const fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k_rerank = top_k;
        self
    }

    /// Set the minimum candidates threshold.
    ///
    /// Reranking is skipped if fewer candidates are provided.
    #[must_use]
    pub const fn with_min_candidates(mut self, min: usize) -> Self {
        self.min_candidates = min;
        self
    }

    /// Get the name of the reranker model being used.
    #[must_use]
    pub fn model_name(&self) -> &str {
        self.reranker.model_name()
    }

    /// Rerank the candidates in place.
    ///
    /// Modifies the candidate list by:
    /// 1. Setting `rerank_score` on reranked candidates
    /// 2. Re-sorting by rerank score (descending), with original score as tiebreaker
    ///
    /// If there are fewer candidates than `min_candidates`, reranking is skipped.
    /// Only the top `top_k_rerank` candidates are reranked; the rest remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error if the reranker fails to score the candidates.
    pub fn rerank(&self, query: &str, candidates: &mut [SearchResult]) -> RerankerResult<()> {
        if candidates.len() < self.min_candidates {
            tracing::debug!(
                count = candidates.len(),
                min = self.min_candidates,
                "Skipping rerank: too few candidates"
            );
            return Ok(());
        }

        // Only rerank top-K candidates
        let rerank_count = candidates.len().min(self.top_k_rerank);
        let texts: Vec<&str> = candidates[..rerank_count]
            .iter()
            .map(|r| r.text.as_str())
            .collect();
        let scores = Self::score(self.reranker.as_ref(), query, &texts)?;
        Self::apply_scores(candidates, rerank_count, &scores)
    }

    fn score(reranker: &dyn Reranker, query: &str, texts: &[&str]) -> RerankerResult<Vec<f32>> {
        tracing::info!(
            query = query,
            candidates = texts.len(),
            model = reranker.model_name(),
            "Reranking candidates"
        );

        let start = std::time::Instant::now();
        let scores = reranker.rerank(query, texts)?;
        let elapsed = start.elapsed();

        // Calculate score statistics for logging
        let (top_score, bottom_score) = scores
            .iter()
            .fold((f32::NEG_INFINITY, f32::INFINITY), |(max, min), &s| {
                (max.max(s), min.min(s))
            });

        tracing::info!(
            elapsed_ms = elapsed.as_millis(),
            top_score = %top_score,
            bottom_score = %bottom_score,
            "Reranking complete"
        );

        Ok(scores)
    }

    /// Apply pre-computed reranker scores (e.g. from daemon) and sort the top `rerank_count` candidates.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid counts or non-finite scores before updating any candidate.
    pub fn apply_scores(
        candidates: &mut [SearchResult],
        rerank_count: usize,
        scores: &[f32],
    ) -> RerankerResult<()> {
        if rerank_count > candidates.len() {
            return Err(RerankerError::Internal(
                "rerank prefix exceeds candidate count".into(),
            ));
        }
        if scores.iter().any(|score| !score.is_finite()) {
            return Err(RerankerError::Internal(
                "reranker returned non-finite scores".into(),
            ));
        }
        if scores.len() != rerank_count {
            return Err(RerankerError::Internal(format!(
                "reranker returned {} scores, expected {}",
                scores.len(),
                rerank_count
            )));
        }

        for (i, score) in scores.iter().enumerate() {
            candidates[i].rerank_score = Some(*score);
        }

        // Stable sort: by rerank_score descending, then original score for ties (NaN-safe total_cmp)
        candidates[..rerank_count].sort_by(|a, b| {
            let ra = a.rerank_score.unwrap_or(f32::NEG_INFINITY);
            let rb = b.rerank_score.unwrap_or(f32::NEG_INFINITY);
            rb.total_cmp(&ra).then_with(|| b.score.total_cmp(&a.score))
        });

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::SearchResultType;
    use chrono::Utc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Mock reranker for testing that returns predetermined scores.
    struct MockReranker {
        scores: Mutex<Vec<f32>>,
        name: String,
    }

    impl MockReranker {
        fn with_scores(scores: Vec<f32>) -> Self {
            Self {
                scores: Mutex::new(scores),
                name: "mock-reranker".to_string(),
            }
        }

        fn failing() -> Self {
            Self {
                scores: Mutex::new(vec![]),
                name: "failing-reranker".to_string(),
            }
        }
    }

    impl Reranker for MockReranker {
        fn rerank(&self, _query: &str, documents: &[&str]) -> RerankerResult<Vec<f32>> {
            let scores = self.scores.lock().unwrap();
            if scores.is_empty() && !documents.is_empty() {
                return Err(RerankerError::RerankFailed("mock failure".into()));
            }
            Ok(scores.iter().take(documents.len()).copied().collect())
        }

        fn model_name(&self) -> &str {
            &self.name
        }

        fn max_length(&self) -> usize {
            512
        }
    }

    fn make_result(id: &str, text: &str, score: f32) -> SearchResult {
        SearchResult {
            result_type: SearchResultType::Tweet,
            id: id.to_string(),
            text: text.to_string(),
            created_at: Utc::now(),
            score,
            highlights: vec![],
            metadata: serde_json::Value::Null,
            rerank_score: None,
        }
    }

    fn query_reranker(cache: &Arc<QueryRerankerCache>, model: &str, top_k: usize) -> QueryReranker {
        QueryReranker::configured(
            &crate::config::SemanticConfig::default(),
            true,
            Some(model),
            Some(top_k),
        )
        .unwrap()
        .with_cache(Arc::clone(cache))
    }

    fn sample_rows() -> Vec<SearchResult> {
        vec![
            make_result("weather", "weather forecast", 0.9),
            make_result("rust", "rust programming", 0.8),
            make_result("memory", "memory safety", 0.7),
        ]
    }

    fn counted_query(
        cache: &Arc<QueryRerankerCache>,
        model: &str,
        loads: &AtomicUsize,
    ) -> anyhow::Result<Vec<SearchResult>> {
        let reranker = query_reranker(cache, model, 3);
        let mut rows = sample_rows();
        reranker.rerank_with_loader("rust", &mut rows, false, false, |_| {
            loads.fetch_add(1, Ordering::SeqCst);
            Ok(Some(Box::new(crate::reranker::HashReranker::new())))
        })?;
        assert_eq!(rows[0].id, "rust");
        Ok(rows)
    }

    #[test]
    fn shared_rerankers_reuse_aliases_with_fresh_queries_documents_and_limits() -> anyhow::Result<()>
    {
        let cache = Arc::new(QueryRerankerCache::default());
        let loads = AtomicUsize::new(0);
        for (model, query, top_k, winner) in [
            ("hash", "rust", 2, "rust"),
            ("lexical", "weather", 3, "weather"),
            ("HASH-RERANKER", "memory", 3, "memory"),
        ] {
            let reranker = query_reranker(&cache, model, top_k);
            let mut rows = sample_rows();
            reranker.rerank_with_loader(query, &mut rows, false, false, |name| {
                assert_eq!(name, "hash-reranker");
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(Some(Box::new(crate::reranker::HashReranker::new())))
            })?;
            assert_eq!(rows[0].id, winner);
            assert_eq!(
                rows.iter().filter(|row| row.rerank_score.is_some()).count(),
                top_k
            );
        }
        let reranker = query_reranker(&cache, "hash", 2);
        let mut rows = vec![
            make_result("same-id", "weather forecast", 0.9),
            make_result("same-id", "rust programming", 0.8),
        ];
        rows[1].result_type = SearchResultType::Like;
        reranker.rerank_with_loader("rust", &mut rows, false, false, |_| {
            panic!("warm alias should reuse its model")
        })?;
        assert_eq!(rows[0].result_type, SearchResultType::Like);
        // A new archive or updated record may reuse an ID with different text.
        rows[0].text = "weather report".to_owned();
        rows[1].text = "rust compiler".to_owned();
        reranker.rerank_with_loader("rust", &mut rows, false, false, |_| {
            panic!("document changes must not reload weights")
        })?;
        assert_eq!(rows[0].result_type, SearchResultType::Tweet);
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn shared_rerankers_retry_load_failures_without_caching_fallbacks() -> anyhow::Result<()> {
        let cache = Arc::new(QueryRerankerCache::default());
        let reranker = query_reranker(&cache, "flashrank", 3);
        let mut rows = sample_rows();
        reranker.rerank_with_loader("rust", &mut rows, false, false, |_| {
            Err(RerankerError::Unavailable("not installed yet".into()))
        })?;
        assert_eq!(rows[0].id, "rust");
        rows = sample_rows();
        let original = serde_json::to_value(&rows)?;
        let error = reranker.rerank_with_loader("rust", &mut rows, false, false, |_| {
            Err(RerankerError::Internal("invalid model data".into()))
        });
        assert!(error.is_err());
        assert_eq!(serde_json::to_value(&rows)?, original);
        let loads = AtomicUsize::new(0);
        counted_query(&cache, "flashrank-nano", &loads)?;
        counted_query(&cache, "flashrank/ms-marco-nano", &loads)?;
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        let empty = query_reranker(&cache, "unavailable-model", 10);
        empty.rerank_with_loader("rust", &mut [], false, false, |_| {
            panic!("empty results must not initialize a reranker")
        })?;
        Ok(())
    }

    #[test]
    fn unknown_reranker_stays_an_error_when_every_cache_slot_is_in_use() -> anyhow::Result<()> {
        let cache = Arc::new(QueryRerankerCache::default());
        let _leases = ["hash", "flashrank", "mxbai-rerank-xsmall"]
            .into_iter()
            .map(|model| cache.lease(model))
            .collect::<RerankerResult<Vec<_>>>()?;
        let mut reranker = query_reranker(&cache, "flashrank-typo", 3);
        let mut rows = sample_rows();
        let original = serde_json::to_value(&rows)?;
        let error = reranker
            .rerank("rust", &mut rows, false, false)
            .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<RerankerError>(),
            Some(RerankerError::InvalidInput(message))
                if message == "unknown reranker: flashrank-typo"
        ));
        assert_eq!(serde_json::to_value(&rows)?, original);
        Ok(())
    }

    #[test]
    fn shared_rerankers_reject_invalid_scores_before_mutating_rows() -> anyhow::Result<()> {
        for scores in [
            vec![],
            vec![0.5],
            vec![0.5, f32::NAN],
            vec![0.5, f32::INFINITY],
        ] {
            let cache = Arc::new(QueryRerankerCache::default());
            let reranker = query_reranker(&cache, "hash", 2);
            let mut rows = sample_rows();
            let original = serde_json::to_value(&rows)?;
            let result = reranker.rerank_with_loader("rust", &mut rows, false, false, |_| {
                Ok(Some(Box::new(MockReranker::with_scores(scores))))
            });
            assert!(result.is_err());
            assert_eq!(serde_json::to_value(&rows)?, original);
        }
        Ok(())
    }

    #[test]
    fn shared_rerankers_load_once_while_other_models_progress() -> anyhow::Result<()> {
        use std::sync::mpsc;
        use std::time::Duration;

        let cache = Arc::new(QueryRerankerCache::default());
        let loads = AtomicUsize::new(0);
        let (started, entered) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let (finished, independent) = mpsc::channel();
        std::thread::scope(|scope| -> anyhow::Result<()> {
            let cache = &cache;
            let loads = &loads;
            let first = scope.spawn(move || -> anyhow::Result<_> {
                let reranker = query_reranker(cache, "flashrank", 3);
                let mut rows = sample_rows();
                reranker.rerank_with_loader("rust", &mut rows, false, false, |_| {
                    loads.fetch_add(1, Ordering::SeqCst);
                    let _ = started.send(());
                    wait.recv_timeout(Duration::from_secs(5))
                        .map_err(|e| RerankerError::Internal(e.to_string()))?;
                    Ok(Some(Box::new(crate::reranker::HashReranker::new())))
                })?;
                Ok(rows)
            });
            entered.recv_timeout(Duration::from_secs(5))?;
            let same = scope.spawn(move || counted_query(cache, "flashrank-nano", loads));
            scope.spawn(move || {
                let _ = finished.send(counted_query(cache, "hash", loads));
            });
            let other = independent.recv_timeout(Duration::from_secs(2));
            // Release the loader before asserting so a failure cannot strand
            // scoped threads. Every wait is bounded even during unwinding.
            release.send(())?;
            assert_eq!(other??[0].id, "rust");
            assert_eq!(first.join().unwrap()?[0].id, "rust");
            assert_eq!(same.join().unwrap()?[0].id, "rust");
            Ok(())
        })?;
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[test]
    fn shared_rerankers_bound_loading_and_evict_only_idle_models() -> anyhow::Result<()> {
        use std::sync::mpsc;
        use std::time::Duration;

        let cache = Arc::new(QueryRerankerCache::default());
        let loads = AtomicUsize::new(0);
        let names = ["hash", "flashrank", "mxbai-rerank-xsmall"];
        let (started, entered) = mpsc::channel();
        std::thread::scope(|scope| -> anyhow::Result<()> {
            let mut releases = Vec::new();
            let mut pending = Vec::new();
            for name in names {
                let cache = &cache;
                let loads = &loads;
                let started = started.clone();
                let (release, wait) = mpsc::channel();
                releases.push(release);
                pending.push(scope.spawn(move || -> anyhow::Result<_> {
                    let reranker = query_reranker(cache, name, 3);
                    let mut rows = sample_rows();
                    reranker.rerank_with_loader("rust", &mut rows, false, false, |_| {
                        loads.fetch_add(1, Ordering::SeqCst);
                        let _ = started.send(());
                        wait.recv_timeout(Duration::from_secs(5))
                            .map_err(|e| RerankerError::Internal(e.to_string()))?;
                        Ok(Some(Box::new(crate::reranker::HashReranker::new())))
                    })?;
                    Ok(rows)
                }));
            }
            for _ in names {
                entered.recv_timeout(Duration::from_secs(5))?;
            }
            let overflow = query_reranker(&cache, "additional-model", 3);
            let mut rows = sample_rows();
            let result = overflow.rerank_with_loader("rust", &mut rows, false, false, |_| {
                panic!("a fourth concurrent load must not exceed capacity")
            });
            for release in releases {
                let _ = release.send(());
            }
            result?;
            assert_eq!(
                rows[0].id, "rust",
                "unavailable local capacity uses hash fallback"
            );
            for request in pending {
                assert_eq!(request.join().unwrap()?[0].id, "rust");
            }
            Ok(())
        })?;
        // Refresh in a known order, then retire the least recently used idle
        // model. Queries for the other models continue using their warm weights.
        for name in names {
            counted_query(&cache, name, &loads)?;
        }
        assert_eq!(loads.load(Ordering::SeqCst), 3);
        counted_query(&cache, "additional-model", &loads)?;
        counted_query(&cache, "mxbai-rerank-xsmall", &loads)?;
        assert_eq!(loads.load(Ordering::SeqCst), 4);
        counted_query(&cache, "hash", &loads)?;
        assert_eq!(loads.load(Ordering::SeqCst), 5);
        Ok(())
    }

    #[test]
    fn retiring_reranker_releases_the_cache_before_replacement_loads() -> anyhow::Result<()> {
        use std::sync::mpsc;
        use std::time::Duration;

        struct RetiringReranker {
            inner: crate::reranker::HashReranker,
            started: mpsc::Sender<()>,
            release: Mutex<mpsc::Receiver<()>>,
        }

        impl Reranker for RetiringReranker {
            fn rerank(&self, query: &str, documents: &[&str]) -> RerankerResult<Vec<f32>> {
                self.inner.rerank(query, documents)
            }

            fn model_name(&self) -> &str {
                self.inner.model_name()
            }

            fn max_length(&self) -> usize {
                self.inner.max_length()
            }
        }

        impl Drop for RetiringReranker {
            fn drop(&mut self) {
                let _ = self.started.send(());
                let _ = self
                    .release
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5));
            }
        }

        let cache = Arc::new(QueryRerankerCache::default());
        let loads = AtomicUsize::new(0);
        let (retiring, entered) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        query_reranker(&cache, "hash", 3).rerank_with_loader(
            "rust",
            &mut sample_rows(),
            false,
            false,
            |_| {
                Ok(Some(Box::new(RetiringReranker {
                    inner: crate::reranker::HashReranker::new(),
                    started: retiring,
                    release: Mutex::new(wait),
                })))
            },
        )?;
        for name in ["flashrank", "mxbai-rerank-xsmall"] {
            counted_query(&cache, name, &loads)?;
        }
        std::thread::scope(|scope| -> anyhow::Result<()> {
            let cache = &cache;
            let loads = &loads;
            let replacing = scope.spawn(move || counted_query(cache, "replacement-model", loads));
            entered.recv_timeout(Duration::from_secs(5))?;
            let (done, independent) = mpsc::channel();
            scope.spawn(move || {
                let _ = done.send(counted_query(cache, "flashrank", loads));
            });
            let (started, waiting) = mpsc::channel();
            let (finished, answer) = mpsc::channel();
            scope.spawn(move || {
                let _ = started.send(());
                let _ = finished.send(counted_query(cache, "replacement-model", loads));
            });
            waiting.recv_timeout(Duration::from_secs(2))?;
            let other = independent.recv_timeout(Duration::from_secs(2));
            let premature = answer.recv_timeout(Duration::from_millis(25));
            release.send(())?;
            assert_eq!(other??[0].id, "rust");
            assert!(matches!(premature, Err(mpsc::RecvTimeoutError::Timeout)));
            assert_eq!(replacing.join().unwrap()?[0].id, "rust");
            assert_eq!(answer.recv_timeout(Duration::from_secs(5))??[0].id, "rust");
            Ok(())
        })?;
        assert_eq!(loads.load(Ordering::SeqCst), 3);
        Ok(())
    }

    #[test]
    fn test_rerank_reorders_candidates() {
        let reranker = MockReranker::with_scores(vec![0.3, 0.9, 0.5]);
        let step = RerankStep::with_reranker(Box::new(reranker)).with_min_candidates(2);

        let mut candidates = vec![
            make_result("A", "Text A", 0.9),
            make_result("B", "Text B", 0.8),
            make_result("C", "Text C", 0.7),
        ];

        step.rerank("query", &mut candidates).unwrap();

        // B should be first (0.9 rerank score)
        assert_eq!(candidates[0].id, "B");
        assert_eq!(candidates[0].rerank_score, Some(0.9));

        // C should be second (0.5 rerank score)
        assert_eq!(candidates[1].id, "C");
        assert_eq!(candidates[1].rerank_score, Some(0.5));

        // A should be third (0.3 rerank score)
        assert_eq!(candidates[2].id, "A");
        assert_eq!(candidates[2].rerank_score, Some(0.3));
    }

    #[test]
    fn test_rerank_skips_for_few_candidates() {
        let reranker = MockReranker::with_scores(vec![0.9, 0.8]);
        let step = RerankStep::with_reranker(Box::new(reranker)).with_min_candidates(5);

        let mut candidates = vec![
            make_result("A", "Text A", 0.9),
            make_result("B", "Text B", 0.8),
        ];

        step.rerank("query", &mut candidates).unwrap();

        // Should not have been reranked
        assert!(candidates[0].rerank_score.is_none());
        assert!(candidates[1].rerank_score.is_none());
    }

    #[test]
    fn test_rerank_only_top_k() {
        let reranker = MockReranker::with_scores(vec![0.5, 0.9]);
        let step = RerankStep::with_reranker(Box::new(reranker))
            .with_top_k(2)
            .with_min_candidates(1);

        let mut candidates = vec![
            make_result("A", "Text A", 0.9),
            make_result("B", "Text B", 0.8),
            make_result("C", "Text C", 0.7),
        ];

        step.rerank("query", &mut candidates).unwrap();

        // Only first two should have rerank scores
        assert!(candidates[0].rerank_score.is_some());
        assert!(candidates[1].rerank_score.is_some());
        // Third item should not be reranked
        assert!(candidates[2].rerank_score.is_none());
    }

    #[test]
    fn test_rerank_stable_sort_on_tie() {
        // When rerank scores are equal, original score breaks ties
        let reranker = MockReranker::with_scores(vec![0.5, 0.5]);
        let step = RerankStep::with_reranker(Box::new(reranker)).with_min_candidates(1);

        let mut candidates = vec![
            make_result("Higher", "Higher original", 0.9),
            make_result("Lower", "Lower original", 0.7),
        ];

        step.rerank("query", &mut candidates).unwrap();

        // Higher original score wins tie
        assert_eq!(candidates[0].id, "Higher");
    }

    #[test]
    fn test_rerank_error_propagates() {
        let reranker = MockReranker::failing();
        let step = RerankStep::with_reranker(Box::new(reranker)).with_min_candidates(1);

        let mut candidates = vec![
            make_result("A", "Text A", 0.9),
            make_result("B", "Text B", 0.8),
        ];

        assert!(step.rerank("query", &mut candidates).is_err());
    }

    #[test]
    fn test_model_name() {
        let reranker = MockReranker::with_scores(vec![]);
        let step = RerankStep::with_reranker(Box::new(reranker));

        assert_eq!(step.model_name(), "mock-reranker");
    }

    #[test]
    fn test_empty_candidates() {
        let reranker = MockReranker::with_scores(vec![]);
        let step = RerankStep::with_reranker(Box::new(reranker)).with_min_candidates(1);

        let mut candidates: Vec<SearchResult> = vec![];
        step.rerank("query", &mut candidates).unwrap();

        assert!(candidates.is_empty());
    }
}
