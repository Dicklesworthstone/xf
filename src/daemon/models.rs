//! Model manager for lazy loading and LRU eviction.
//!
//! Manages embedders and rerankers, loading them on first use and evicting
//! least-recently-used models when the maximum is exceeded.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::embedder::{Embedder, EmbedderError};
use crate::model_registry::{EmbedderConfig, ModelRegistry, RerankerConfig};
use crate::reranker::{Reranker, RerankerError};

use super::protocol::LoadedModelInfo;

/// Use installed MiniLM weights when available, otherwise use the built-in
/// embedder. Both the protocol default and local fallback use this selection.
pub(super) fn default_embedder_name() -> &'static str {
    if crate::fastembed_embedder::fastembed_model_downloaded(
        &fastembed::EmbeddingModel::AllMiniLML6V2,
    ) {
        crate::model_registry::EMBEDDER_MINILM_L6_V2
    } else {
        crate::model_registry::EMBEDDER_HASH_FNV1A_384
    }
}

/// A completed load and the time its model became available.
struct LoadedModel<T: ?Sized> {
    model: Arc<T>,
    loaded_at: u64,
}

impl<T: ?Sized> LoadedModel<T> {
    fn new(model: Arc<T>) -> Self {
        Self {
            model,
            loaded_at: unix_time(),
        }
    }
}

/// Only callers for this particular model wait for its initialization.
struct LoadSlot<T: ?Sized, E> {
    result: OnceLock<Result<Option<LoadedModel<T>>, E>>,
}

struct CacheEntry<T: ?Sized, E> {
    slot: Arc<LoadSlot<T, E>>,
    last_used: Instant,
    requests_served: u64,
}

impl<T: ?Sized, E> CacheEntry<T, E> {
    fn new() -> Self {
        Self {
            slot: Arc::new(LoadSlot {
                result: OnceLock::new(),
            }),
            last_used: Instant::now(),
            requests_served: 0,
        }
    }

    fn acquire(&mut self) -> Arc<LoadSlot<T, E>> {
        self.last_used = Instant::now();
        self.requests_served = self.requests_served.saturating_add(1);
        Arc::clone(&self.slot)
    }

    fn loaded(&self) -> Option<&LoadedModel<T>> {
        self.slot.result.get()?.as_ref().ok()?.as_ref()
    }

    fn is_idle(&self) -> bool {
        // A caller holding the slot may still be loading or acquiring its
        // model handle. Keep that reservation even before the handle exists.
        Arc::strong_count(&self.slot) == 1
            && self.slot.result.get().is_some_and(|result| match result {
                Ok(Some(loaded)) => Arc::strong_count(&loaded.model) == 1,
                Ok(None) | Err(_) => true,
            })
    }

    fn info(&self, name: &str, model_type: &str, now: u64) -> Option<LoadedModelInfo> {
        let loaded = self.loaded()?;
        Some(LoadedModelInfo {
            name: name.to_string(),
            model_type: model_type.to_string(),
            loaded_at: loaded.loaded_at,
            requests_served: self.requests_served,
            last_used: now.saturating_sub(self.last_used.elapsed().as_secs()),
        })
    }

    #[cfg(test)]
    fn ready(model: Arc<T>) -> Self {
        Self {
            slot: Arc::new(LoadSlot {
                result: OnceLock::from(Ok(Some(LoadedModel::new(model)))),
            }),
            last_used: Instant::now(),
            requests_served: 0,
        }
    }
}

type EmbedderEntry = CacheEntry<dyn Embedder, EmbedderError>;
type RerankerEntry = CacheEntry<dyn Reranker, RerankerError>;
type RetiredModel = (Option<EmbedderEntry>, Option<RerankerEntry>);
type EmbedderLoader = dyn Fn(&str) -> Result<Arc<dyn Embedder>, EmbedderError> + Send + Sync;
type RerankerLoader =
    dyn Fn(&str) -> Result<Option<Arc<dyn Reranker>>, RerankerError> + Send + Sync;

#[derive(Default)]
struct ModelCache {
    embedders: HashMap<String, EmbedderEntry>,
    rerankers: HashMap<String, RerankerEntry>,
}

impl ModelCache {
    fn reserved_models(&self) -> usize {
        self.embedders.len() + self.rerankers.len()
    }

    /// Return ownership so native destructors run after the metadata unlocks.
    fn evict_lru(&mut self) -> Option<RetiredModel> {
        let embedder = self
            .embedders
            .iter()
            .filter(|(_, entry)| entry.is_idle())
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, entry)| (key.clone(), entry.last_used));
        let reranker = self
            .rerankers
            .iter()
            .filter(|(_, entry)| entry.is_idle())
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, entry)| (key.clone(), entry.last_used));
        match (embedder, reranker) {
            (Some((_, used)), Some((reranker, reranker_used))) if used >= reranker_used => {
                tracing::info!(model = %reranker, "evicting LRU reranker");
                Some((None, self.rerankers.remove(&reranker)))
            }
            (Some((key, _)), _) => {
                tracing::info!(model = %key, "evicting LRU embedder");
                Some((self.embedders.remove(&key), None))
            }
            (None, Some((key, _))) => {
                tracing::info!(model = %key, "evicting LRU reranker");
                Some((None, self.rerankers.remove(&key)))
            }
            (None, None) => None,
        }
    }
}

/// Manages model loading, caching, and eviction.
///
/// The metadata lock never covers model initialization, waiting for another
/// initializer, inference, or destruction of an evicted native model.
pub struct ModelManager {
    cache: Mutex<ModelCache>,
    embedder_loader: Box<EmbedderLoader>,
    reranker_loader: Box<RerankerLoader>,
    max_models: usize,
}

impl ModelManager {
    /// Create a new model manager.
    ///
    /// # Arguments
    /// * `max_models` - Maximum number of models to keep loaded. When exceeded,
    ///   the least recently used model is evicted.
    #[must_use]
    pub fn new(max_models: usize) -> Self {
        Self {
            cache: Mutex::new(ModelCache::default()),
            embedder_loader: Box::new(|name| {
                let config = EmbedderConfig::new(name);
                let model: Arc<dyn Embedder> =
                    ModelRegistry::new().cached_embedder(&config)?.into();
                Ok(model)
            }),
            reranker_loader: Box::new(|name| {
                let config = RerankerConfig::new(name);
                Ok(ModelRegistry::new().reranker(&config)?.map(Arc::from))
            }),
            max_models: max_models.max(1),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_loaders(
        max_models: usize,
        embedder_loader: impl Fn(&str) -> Result<Arc<dyn Embedder>, EmbedderError>
        + Send
        + Sync
        + 'static,
        reranker_loader: impl Fn(&str) -> Result<Option<Arc<dyn Reranker>>, RerankerError>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            cache: Mutex::new(ModelCache::default()),
            embedder_loader: Box::new(embedder_loader),
            reranker_loader: Box::new(reranker_loader),
            max_models: max_models.max(1),
        }
    }

    fn cache(&self) -> MutexGuard<'_, ModelCache> {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Get or load an embedder by name.
    ///
    /// Models are loaded from local files on first access and cached. Inference
    /// never downloads a missing model. If loading would exceed `max_models`,
    /// the least recently used model is evicted first.
    ///
    /// The returned handle keeps an in-flight inference alive if the cache
    /// subsequently evicts the model. Callers need not hold the manager lock
    /// while running inference.
    pub fn get_embedder(&self, name: &str) -> Result<Arc<dyn Embedder>, EmbedderError> {
        let name = if name == "default" {
            default_embedder_name()
        } else {
            ModelRegistry::canonical_embedder_name(name).unwrap_or(name)
        };
        let (slot, retired) = {
            let mut cache = self.cache();
            if let Some(entry) = cache.embedders.get_mut(name) {
                (entry.acquire(), None)
            } else {
                let retired = if cache.reserved_models() >= self.max_models {
                    Some(cache.evict_lru().ok_or_else(|| {
                        EmbedderError::Unavailable(
                            "all daemon model slots are loading or in use; retry after current work completes"
                                .to_string(),
                        )
                    })?)
                } else {
                    None
                };
                let mut entry = CacheEntry::new();
                let slot = entry.acquire();
                cache.embedders.insert(name.to_string(), entry);
                drop(cache);
                (slot, retired)
            }
        };
        drop(retired);
        let result = slot.result.get_or_init(|| {
            load_without_unwinding(|| (self.embedder_loader)(name), EmbedderError::Internal)
                .map(|model| Some(LoadedModel::new(model)))
        });
        let result = match result {
            Ok(Some(loaded)) => Ok(Arc::clone(&loaded.model)),
            Ok(None) => Err(EmbedderError::Internal(
                "Missing loaded embedder".to_string(),
            )),
            Err(error) => Err(copy_embedder_error(error)),
        };
        if result.is_err() {
            let retired = {
                let mut cache = self.cache();
                if cache
                    .embedders
                    .get(name)
                    .is_some_and(|entry| Arc::ptr_eq(&entry.slot, &slot))
                {
                    cache.embedders.remove(name)
                } else {
                    None
                }
            };
            drop(retired);
        }
        result
    }

    /// Get or load a reranker by name.
    ///
    /// Returns `None` for the "none" reranker.
    ///
    /// The returned handle remains valid after cache eviction, allowing
    /// inference to run without holding the manager lock.
    pub fn get_reranker(&self, name: &str) -> Result<Option<Arc<dyn Reranker>>, RerankerError> {
        let name = if name == "default" {
            if crate::flashrank_reranker::FlashRankReranker::is_available() {
                crate::model_registry::RERANKER_FLASHRANK_NANO
            } else {
                crate::model_registry::RERANKER_HASH
            }
        } else {
            ModelRegistry::canonical_reranker_name(name).unwrap_or(name)
        };
        // Handle "none" case
        if name == "none" || name.is_empty() {
            return Ok(None);
        }
        let (slot, retired) = {
            let mut cache = self.cache();
            if let Some(entry) = cache.rerankers.get_mut(name) {
                (entry.acquire(), None)
            } else {
                let retired = if cache.reserved_models() >= self.max_models {
                    Some(cache.evict_lru().ok_or_else(|| {
                        RerankerError::Unavailable(
                            "all daemon model slots are loading or in use; retry after current work completes"
                                .to_string(),
                        )
                    })?)
                } else {
                    None
                };
                let mut entry = CacheEntry::new();
                let slot = entry.acquire();
                cache.rerankers.insert(name.to_string(), entry);
                drop(cache);
                (slot, retired)
            }
        };
        drop(retired);
        let result = slot.result.get_or_init(|| {
            load_without_unwinding(|| (self.reranker_loader)(name), RerankerError::Internal)
                .map(|model| model.map(LoadedModel::new))
        });
        let result = result
            .as_ref()
            .map(|loaded| loaded.as_ref().map(|loaded| Arc::clone(&loaded.model)))
            .map_err(copy_reranker_error);
        if !matches!(&result, Ok(Some(_))) {
            let retired = {
                let mut cache = self.cache();
                if cache
                    .rerankers
                    .get(name)
                    .is_some_and(|entry| Arc::ptr_eq(&entry.slot, &slot))
                {
                    cache.rerankers.remove(name)
                } else {
                    None
                }
            };
            drop(retired);
        }
        result
    }

    /// Total number of loaded models.
    #[must_use]
    pub fn total_models(&self) -> usize {
        let cache = self.cache();
        cache
            .embedders
            .values()
            .filter(|entry| entry.loaded().is_some())
            .count()
            + cache
                .rerankers
                .values()
                .filter(|entry| entry.loaded().is_some())
                .count()
    }

    /// Get information about all loaded models.
    #[must_use]
    pub fn loaded_models(&self) -> Vec<LoadedModelInfo> {
        let now = unix_time();
        let cache = self.cache();
        cache
            .embedders
            .iter()
            .filter_map(|(name, entry)| entry.info(name, "embedder", now))
            .chain(
                cache
                    .rerankers
                    .iter()
                    .filter_map(|(name, entry)| entry.info(name, "reranker", now)),
            )
            .collect()
    }

    /// Evict the least recently used idle model. Active handles remain
    /// discoverable so another request cannot load a duplicate allocation.
    #[cfg(test)]
    fn evict_lru(&self) -> bool {
        let retired = self.cache().evict_lru();
        let evicted = retired.is_some();
        drop(retired);
        evicted
    }

    /// Release idle cache entries under memory pressure without making
    /// still-running models invisible to subsequent requests.
    pub fn evict_idle(&self) -> usize {
        let retired = {
            let mut cache = self.cache();
            let mut embedders = Vec::new();
            cache.embedders.retain(|_, entry| {
                let idle = entry.is_idle();
                if idle {
                    // Keep the allocation alive until after the metadata lock
                    // is released, even though its cache entry is removed now.
                    embedders.push(Arc::clone(&entry.slot));
                }
                !idle
            });
            let mut rerankers = Vec::new();
            cache.rerankers.retain(|_, entry| {
                let idle = entry.is_idle();
                if idle {
                    rerankers.push(Arc::clone(&entry.slot));
                }
                !idle
            });
            drop(cache);
            (embedders, rerankers)
        };
        let count = retired.0.len() + retired.1.len();
        drop(retired);
        count
    }

    /// Unload all models.
    pub fn unload_all(&self) {
        let retired = std::mem::take(&mut *self.cache());
        drop(retired);
        tracing::info!("unloaded all models");
    }

    #[cfg(test)]
    pub(super) fn insert_test_models(
        &self,
        embedder: Arc<dyn Embedder>,
        reranker: Arc<dyn Reranker>,
    ) {
        let retired = {
            let mut cache = self.cache();
            (
                cache
                    .embedders
                    .insert("blocking-test".to_string(), CacheEntry::ready(embedder)),
                cache
                    .rerankers
                    .insert("blocking-test".to_string(), CacheEntry::ready(reranker)),
            )
        };
        drop(retired);
    }
}

fn unix_time() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

/// Always complete the slot, including on a loader panic. Leaving an empty
/// OnceLock behind would strand capacity or let coalesced waiters start again.
fn load_without_unwinding<T, E>(
    load: impl FnOnce() -> Result<T, E>,
    panic_error: impl FnOnce(String) -> E,
) -> Result<T, E> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(load)) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic payload");
            Err(panic_error(format!("Model loader panicked: {message}")))
        }
    }
}

fn copy_embedder_error(error: &EmbedderError) -> EmbedderError {
    match error {
        EmbedderError::Unavailable(message) => EmbedderError::Unavailable(message.clone()),
        EmbedderError::EmbeddingFailed(message) => EmbedderError::EmbeddingFailed(message.clone()),
        EmbedderError::InvalidInput(message) => EmbedderError::InvalidInput(message.clone()),
        EmbedderError::Internal(message) => EmbedderError::Internal(message.clone()),
    }
}

fn copy_reranker_error(error: &RerankerError) -> RerankerError {
    match error {
        RerankerError::Unavailable(message) => RerankerError::Unavailable(message.clone()),
        RerankerError::RerankFailed(message) => RerankerError::RerankFailed(message.clone()),
        RerankerError::InvalidInput(message) => RerankerError::InvalidInput(message.clone()),
        RerankerError::Internal(message) => RerankerError::Internal(message.clone()),
    }
}

#[cfg(test)]
mod loading_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    const TEST_WAIT: Duration = Duration::from_secs(5);

    struct LoadGate {
        entered: mpsc::SyncSender<()>,
        release: Mutex<mpsc::Receiver<()>>,
    }

    impl LoadGate {
        fn wait(&self) -> Result<(), String> {
            self.entered.send(()).map_err(|error| error.to_string())?;
            self.release
                .lock()
                .unwrap()
                .recv_timeout(TEST_WAIT)
                .map_err(|error| error.to_string())
        }
    }

    #[derive(Default)]
    struct TestModel {
        drop_gate: Option<LoadGate>,
    }

    impl Embedder for TestModel {
        fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedderError> {
            Ok(vec![1.0, 0.0])
        }

        fn dimension(&self) -> usize {
            2
        }

        fn id(&self) -> &'static str {
            "controlled-model"
        }

        fn model_name(&self) -> &'static str {
            "controlled-model"
        }

        fn is_semantic(&self) -> bool {
            false
        }
    }

    impl Reranker for TestModel {
        fn rerank(&self, _query: &str, documents: &[&str]) -> Result<Vec<f32>, RerankerError> {
            Ok(vec![1.0; documents.len()])
        }

        fn model_name(&self) -> &'static str {
            "controlled-model"
        }

        fn max_length(&self) -> usize {
            512
        }
    }

    impl Drop for TestModel {
        fn drop(&mut self) {
            if let Some(gate) = &self.drop_gate {
                let _ = gate.entered.send(());
                let _ = gate.release.lock().unwrap().recv_timeout(TEST_WAIT * 2);
            }
        }
    }

    fn embedder() -> Arc<dyn Embedder> {
        Arc::new(TestModel::default())
    }

    fn reranker() -> Arc<dyn Reranker> {
        Arc::new(TestModel::default())
    }

    /// Observe a registration, not a guessed delay, before releasing a loader.
    fn wait_for_acquisitions(
        manager: &ModelManager,
        name: &str,
        reranking: bool,
        count: u64,
    ) -> anyhow::Result<()> {
        let deadline = Instant::now() + TEST_WAIT;
        loop {
            let registered = {
                let cache = manager.cache();
                if reranking {
                    cache.rerankers.get(name).map(|entry| entry.requests_served)
                } else {
                    cache.embedders.get(name).map(|entry| entry.requests_served)
                }
            };
            if registered == Some(count) {
                return Ok(());
            }
            anyhow::ensure!(
                Instant::now() < deadline,
                "Caller did not acquire load slot"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn protocol_defaults_share_the_named_model_cache_entries() -> anyhow::Result<()> {
        let manager = ModelManager::with_loaders(2, |_| Ok(embedder()), |_| Ok(Some(reranker())));
        let default_embedder = manager.get_embedder("default")?;
        let default_reranker = manager.get_reranker("default")?.unwrap();
        let models = manager.loaded_models();
        let embedding = models.iter().find(|m| m.model_type == "embedder").unwrap();
        let ranking = models.iter().find(|m| m.model_type == "reranker").unwrap();
        assert!(matches!(
            embedding.name.as_str(),
            crate::model_registry::EMBEDDER_HASH_FNV1A_384
                | crate::model_registry::EMBEDDER_MINILM_L6_V2
        ));
        assert!(matches!(
            ranking.name.as_str(),
            crate::model_registry::RERANKER_HASH | crate::model_registry::RERANKER_FLASHRANK_NANO
        ));
        let named_embedder = manager.get_embedder(&embedding.name)?;
        let named_reranker = manager.get_reranker(&ranking.name)?.unwrap();
        assert!(Arc::ptr_eq(&default_embedder, &named_embedder));
        assert!(Arc::ptr_eq(&default_reranker, &named_reranker));
        assert_eq!(manager.total_models(), 2);
        Ok(())
    }

    #[test]
    fn cold_embedder_aliases_share_one_load_without_blocking_warm_models() -> anyhow::Result<()> {
        let (entered, observed) = mpsc::sync_channel(1);
        let (release, receiver) = mpsc::sync_channel(1);
        let gate = LoadGate {
            entered,
            release: Mutex::new(receiver),
        };
        let loads = Arc::new(AtomicUsize::new(0));
        let counted_loads = Arc::clone(&loads);
        let manager = Arc::new(ModelManager::with_loaders(
            2,
            move |name| {
                if name == crate::model_registry::EMBEDDER_NOMIC_V15 {
                    counted_loads.fetch_add(1, Ordering::SeqCst);
                    gate.wait().map_err(EmbedderError::Internal)?;
                }
                Ok(embedder())
            },
            |_| Ok(Some(reranker())),
        ));
        let warm = manager.get_embedder("already-warm")?;
        let first_manager = Arc::clone(&manager);
        let first = std::thread::spawn(move || {
            first_manager.get_embedder("nomic-ai/nomic-embed-text-v1.5")
        });
        observed.recv_timeout(TEST_WAIT)?;
        let second_manager = Arc::clone(&manager);
        let second =
            std::thread::spawn(move || second_manager.get_embedder("nomic-embed-text-v1.5"));
        wait_for_acquisitions(
            &manager,
            crate::model_registry::EMBEDDER_NOMIC_V15,
            false,
            2,
        )?;

        assert_eq!(
            manager.total_models(),
            1,
            "a reservation is not a loaded model"
        );
        assert_eq!(manager.loaded_models()[0].name, "already-warm");
        assert!(Arc::ptr_eq(&warm, &manager.get_embedder("already-warm")?));
        assert_eq!(manager.evict_idle(), 0);
        assert!(matches!(
            manager.get_embedder("another-model"),
            Err(EmbedderError::Unavailable(_))
        ));
        assert!(matches!(
            manager.get_reranker("hash"),
            Err(RerankerError::Unavailable(_))
        ));
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        release.send(())?;
        let first = first.join().expect("loader thread panicked")?;
        let second = second.join().expect("waiting thread panicked")?;
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(manager.total_models(), 2);
        let info = manager
            .loaded_models()
            .into_iter()
            .find(|model| model.name == crate::model_registry::EMBEDDER_NOMIC_V15)
            .unwrap();
        assert_eq!(info.requests_served, 2);
        assert!(info.loaded_at > 0);
        Ok(())
    }

    #[test]
    fn cold_reranker_aliases_share_capacity_and_preserve_active_handles() -> anyhow::Result<()> {
        let (entered, observed) = mpsc::sync_channel(1);
        let (release, receiver) = mpsc::sync_channel(1);
        let gate = LoadGate {
            entered,
            release: Mutex::new(receiver),
        };
        let loads = Arc::new(AtomicUsize::new(0));
        let counted_loads = Arc::clone(&loads);
        let manager = Arc::new(ModelManager::with_loaders(
            1,
            |_| Ok(embedder()),
            move |name| {
                assert_eq!(name, crate::model_registry::RERANKER_FLASHRANK_NANO);
                counted_loads.fetch_add(1, Ordering::SeqCst);
                gate.wait().map_err(RerankerError::Internal)?;
                Ok(Some(reranker()))
            },
        ));
        let first_manager = Arc::clone(&manager);
        let first = std::thread::spawn(move || first_manager.get_reranker("flashrank"));
        observed.recv_timeout(TEST_WAIT)?;
        let second_manager = Arc::clone(&manager);
        let second =
            std::thread::spawn(move || second_manager.get_reranker("flashrank/ms-marco-nano"));
        wait_for_acquisitions(
            &manager,
            crate::model_registry::RERANKER_FLASHRANK_NANO,
            true,
            2,
        )?;
        assert_eq!(manager.total_models(), 0);
        assert!(manager.loaded_models().is_empty());
        assert_eq!(manager.evict_idle(), 0);
        assert!(manager.get_embedder("hash").is_err());
        assert!(manager.get_reranker("off")?.is_none());
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        release.send(())?;
        let first = first.join().expect("loader thread panicked")?.unwrap();
        let second = second.join().expect("waiting thread panicked")?.unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(manager.evict_idle(), 0);
        assert!(manager.get_embedder("hash").is_err());
        drop(first);
        drop(second);
        assert_eq!(manager.evict_idle(), 1);
        assert!(manager.get_embedder("hash").is_ok());
        Ok(())
    }

    #[test]
    fn shared_load_errors_and_panics_release_capacity_for_retry() -> anyhow::Result<()> {
        let (entered, observed) = mpsc::sync_channel(1);
        let (release, receiver) = mpsc::sync_channel(1);
        let gate = LoadGate {
            entered,
            release: Mutex::new(receiver),
        };
        let loads = Arc::new(AtomicUsize::new(0));
        let counted_loads = Arc::clone(&loads);
        let manager = Arc::new(ModelManager::with_loaders(
            1,
            move |_| match counted_loads.fetch_add(1, Ordering::SeqCst) {
                0 => {
                    gate.wait().map_err(EmbedderError::Internal)?;
                    Err(EmbedderError::Unavailable(
                        "weights temporarily missing".into(),
                    ))
                }
                1 => panic!("controlled initialization panic"),
                _ => Ok(embedder()),
            },
            |_| Ok(Some(reranker())),
        ));
        let first_manager = Arc::clone(&manager);
        let first = std::thread::spawn(move || first_manager.get_embedder("hash"));
        observed.recv_timeout(TEST_WAIT)?;
        let second_manager = Arc::clone(&manager);
        let second = std::thread::spawn(move || second_manager.get_embedder("fnv1a"));
        wait_for_acquisitions(
            &manager,
            crate::model_registry::EMBEDDER_HASH_FNV1A_384,
            false,
            2,
        )?;
        release.send(())?;
        for result in [
            first.join().expect("loader thread panicked"),
            second.join().expect("waiting thread panicked"),
        ] {
            assert!(
                matches!(result, Err(EmbedderError::Unavailable(message)) if message == "weights temporarily missing")
            );
        }
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(manager.cache().reserved_models(), 0);

        assert!(
            matches!(manager.get_embedder("hash"), Err(EmbedderError::Internal(message)) if message.contains("controlled initialization panic"))
        );
        assert_eq!(manager.cache().reserved_models(), 0);
        assert!(manager.get_embedder("hash").is_ok());
        assert_eq!(loads.load(Ordering::SeqCst), 3);
        assert_eq!(manager.total_models(), 1);
        Ok(())
    }

    #[test]
    fn empty_and_failed_reranker_loads_release_their_reservations() -> anyhow::Result<()> {
        let loads = AtomicUsize::new(0);
        let manager = ModelManager::with_loaders(
            1,
            |_| Ok(embedder()),
            move |_| match loads.fetch_add(1, Ordering::SeqCst) {
                0 => Ok(None),
                1 => Err(RerankerError::Unavailable("model not installed".into())),
                _ => Ok(Some(reranker())),
            },
        );
        assert!(manager.get_reranker("retry-model")?.is_none());
        assert_eq!(manager.cache().reserved_models(), 0);
        assert!(
            matches!(manager.get_reranker("retry-model"), Err(RerankerError::Unavailable(message)) if message == "model not installed")
        );
        assert_eq!(manager.cache().reserved_models(), 0);
        let model = manager.get_reranker("retry-model")?.unwrap();
        assert_eq!(manager.total_models(), 1);
        assert_eq!(model.rerank("query", &["document"])?, [1.0]);
        Ok(())
    }

    #[test]
    fn detached_failed_load_cannot_remove_its_replacement() -> anyhow::Result<()> {
        let (entered, observed) = mpsc::sync_channel(1);
        let (release, receiver) = mpsc::sync_channel(1);
        let gate = LoadGate {
            entered,
            release: Mutex::new(receiver),
        };
        let loads = AtomicUsize::new(0);
        let manager = Arc::new(ModelManager::with_loaders(
            1,
            move |_| {
                if loads.fetch_add(1, Ordering::SeqCst) == 0 {
                    gate.wait().map_err(EmbedderError::Internal)?;
                    return Err(EmbedderError::Unavailable("detached attempt".into()));
                }
                Ok(embedder())
            },
            |_| Ok(Some(reranker())),
        ));
        let loading_manager = Arc::clone(&manager);
        let loading = std::thread::spawn(move || loading_manager.get_embedder("hash"));
        observed.recv_timeout(TEST_WAIT)?;
        manager.unload_all();
        let replacement = manager.get_embedder("hash")?;
        release.send(())?;
        assert!(loading.join().expect("loader thread panicked").is_err());
        assert_eq!(manager.total_models(), 1);
        assert!(Arc::ptr_eq(&replacement, &manager.get_embedder("hash")?));
        Ok(())
    }

    #[test]
    fn eviction_and_unload_drop_native_resources_outside_metadata_lock() -> anyhow::Result<()> {
        for operation in ["capacity", "pressure", "unload"] {
            let (entered, observed) = mpsc::sync_channel(1);
            let (release, receiver) = mpsc::sync_channel(1);
            let gate = Mutex::new(Some(LoadGate {
                entered,
                release: Mutex::new(receiver),
            }));
            let manager = Arc::new(ModelManager::with_loaders(
                1,
                move |name| {
                    if name == "retire-model" {
                        Ok(Arc::new(TestModel {
                            drop_gate: gate.lock().unwrap().take(),
                        }))
                    } else {
                        Ok(embedder())
                    }
                },
                |_| Ok(Some(reranker())),
            ));
            manager.get_embedder("retire-model")?;
            let retiring_manager = Arc::clone(&manager);
            let retiring = std::thread::spawn(move || -> Result<(), EmbedderError> {
                match operation {
                    "capacity" => {
                        retiring_manager.get_embedder("replacement")?;
                    }
                    "pressure" => assert_eq!(retiring_manager.evict_idle(), 1),
                    _ => retiring_manager.unload_all(),
                }
                Ok(())
            });
            observed.recv_timeout(TEST_WAIT)?;
            let (reported, report) = mpsc::sync_channel(1);
            let reporting_manager = Arc::clone(&manager);
            let reporting = std::thread::spawn(move || {
                let _ = reported.send((
                    reporting_manager.total_models(),
                    reporting_manager.loaded_models(),
                ));
            });
            let observation = report.recv_timeout(TEST_WAIT);
            let destructor_still_blocked = !retiring.is_finished();
            let _ = release.send(());
            retiring.join().expect("eviction thread panicked")?;
            reporting.join().expect("reporting thread panicked");
            let (loaded, models) = observation?;
            assert!(
                destructor_still_blocked,
                "{operation} finished before release"
            );
            assert_eq!(loaded, 0);
            assert!(models.is_empty());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_manager_new() {
        let manager = ModelManager::new(5);
        assert_eq!(manager.total_models(), 0);
        assert_eq!(manager.max_models, 5);
    }

    #[test]
    fn test_get_hash_embedder() {
        let manager = ModelManager::new(5);

        // Hash embedder should always be available
        let result = manager.get_embedder("hash");
        assert!(result.is_ok());

        // Should now be loaded
        assert_eq!(manager.total_models(), 1);

        // Getting again should reuse cached
        let result2 = manager.get_embedder("hash");
        assert!(result2.is_ok());
        assert_eq!(manager.total_models(), 1);
    }

    #[test]
    fn test_loaded_models_info() {
        let manager = ModelManager::new(5);

        manager.get_embedder("hash").unwrap();

        let models = manager.loaded_models();
        assert_eq!(models.len(), 1);
        assert_eq!(
            models[0].name,
            crate::model_registry::EMBEDDER_HASH_FNV1A_384
        );
        assert_eq!(models[0].model_type, "embedder");
        assert!(models[0].requests_served >= 1);
    }

    #[test]
    fn test_unknown_embedder() {
        let manager = ModelManager::new(5);
        let result = manager.get_embedder("unknown-model-xyz");
        assert!(result.is_err());
    }

    #[test]
    fn test_none_reranker() {
        let manager = ModelManager::new(5);
        let result = manager.get_reranker("none");
        assert!(result.is_ok());
        assert!(result.unwrap().is_none());
        assert_eq!(manager.total_models(), 0);
    }

    #[test]
    fn test_eviction() {
        let manager = ModelManager::new(1);

        // Load first embedder
        manager.get_embedder("hash").unwrap();
        assert_eq!(manager.total_models(), 1);

        // Wait a tiny bit so timestamps differ
        std::thread::sleep(std::time::Duration::from_millis(10));

        // Loading a second should evict the first
        // Note: This would fail if hash is the only available embedder
        // In practice, we'd need a second available model
        // For now, just verify eviction logic works
        manager.evict_lru();
        assert_eq!(manager.total_models(), 0);
    }

    #[test]
    fn test_unload_all() {
        let manager = ModelManager::new(5);

        manager.get_embedder("hash").unwrap();
        assert_eq!(manager.total_models(), 1);

        manager.unload_all();
        assert_eq!(manager.total_models(), 0);
    }

    #[test]
    fn active_model_handles_survive_eviction_and_cached_handles_are_shared() {
        let manager = ModelManager::new(2);
        let embedder = manager.get_embedder("hash").unwrap();
        let cached = manager.get_embedder("hash").unwrap();
        assert!(Arc::ptr_eq(&embedder, &cached));
        let expected = embedder.embed("archived message").unwrap();

        let reranker = manager.get_reranker("hash-reranker").unwrap().unwrap();
        let cached_reranker = manager.get_reranker("hash-reranker").unwrap().unwrap();
        assert!(Arc::ptr_eq(&reranker, &cached_reranker));
        let documents = ["archived message", "different words"];
        let expected_scores = reranker.rerank("archived", &documents).unwrap();

        manager.unload_all();
        assert_eq!(manager.total_models(), 0);
        assert_eq!(embedder.embed("archived message").unwrap(), expected);
        assert_eq!(
            reranker.rerank("archived", &documents).unwrap(),
            expected_scores
        );
        let reloaded = manager.get_embedder("hash").unwrap();
        assert!(!Arc::ptr_eq(&embedder, &reloaded));
    }

    #[test]
    fn pressure_and_capacity_preserve_active_models_without_loading_duplicates() {
        let manager = ModelManager::new(1);
        let active = manager.get_embedder("hash").unwrap();
        assert_eq!(manager.evict_idle(), 0);
        assert!(Arc::ptr_eq(&active, &manager.get_embedder("hash").unwrap()));
        assert!(manager.get_reranker("hash-reranker").is_err());
        assert_eq!(manager.total_models(), 1);
        drop(active);

        let reranker = manager.get_reranker("hash-reranker").unwrap().unwrap();
        assert_eq!(manager.total_models(), 1);
        assert_eq!(manager.evict_idle(), 0);
        assert!(manager.get_embedder("hash").is_err());
        assert!(Arc::ptr_eq(
            &reranker,
            &manager.get_reranker("hash-reranker").unwrap().unwrap()
        ));
        drop(reranker);
        assert_eq!(manager.evict_idle(), 1);
        assert_eq!(manager.total_models(), 0);
        assert!(manager.get_embedder("hash").is_ok());
    }
}
