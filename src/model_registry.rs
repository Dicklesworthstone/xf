//! Model registry for embedders and rerankers.
//!
//! Provides a single place to map model names to concrete backends and
//! enforces shared validation rules (MRL dimensions, availability).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::embedder::FrankensearchEmbedderAdapter;
use crate::embedder::{Embedder, EmbedderError, EmbedderResult, ModelCategory};
use crate::fastembed_embedder::FastEmbedModelEmbedder;
use crate::flashrank_reranker::FlashRankReranker;
use crate::hash_embedder::{DEFAULT_DIMENSION as HASH_DEFAULT_DIM, HashEmbedder};
use crate::model2vec_embedder::Model2VecEmbedder;
use crate::mxbai_reranker::MxbaiReranker;
use crate::reranker::FrankensearchRerankerAdapter;
use crate::reranker::{HashReranker, Reranker, RerankerError, RerankerResult};
use crate::static_mrl_embedder::StaticMrlEmbedder;

use fastembed::EmbeddingModel;

/// Canonical embedder model keys.
pub const EMBEDDER_HASH_FNV1A_384: &str = "hash-fnv1a-384";
pub const EMBEDDER_MINILM_L6_V2: &str = "all-MiniLM-L6-v2";
pub const EMBEDDER_BGE_SMALL_EN_V15: &str = "bge-small-en-v1.5";
pub const EMBEDDER_NOMIC_V15: &str = "nomic-embed-text-v1.5";
pub const EMBEDDER_E5_SMALL: &str = "multilingual-e5-small";
pub const EMBEDDER_STATIC_MRL_EN_V1: &str = "static-retrieval-mrl-en-v1";
pub const EMBEDDER_POTION_RETRIEVAL_32M: &str = "potion-retrieval-32M";
pub const EMBEDDER_POTION_MULTI_128M: &str = "potion-multilingual-128M";
pub const EMBEDDER_EMBEDDINGGEMMA_300M: &str = "embeddinggemma-300m";

/// Canonical reranker model keys.
pub const RERANKER_NONE: &str = "none";
pub const RERANKER_HASH: &str = "hash-reranker";
pub const RERANKER_FLASHRANK_NANO: &str = "flashrank-nano";
pub const RERANKER_MXBAI_XSMALL_V1: &str = "mxbai-rerank-xsmall-v1";

/// Model categories shown by the registry, including scoring-only rerankers.
/// Embedding and benchmark categories remain separate from this inventory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelInfoCategory {
    StaticEmbedder,
    TransformerEmbedder,
    Reranker,
}

impl std::fmt::Display for ModelInfoCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StaticEmbedder => write!(f, "static"),
            Self::TransformerEmbedder => write!(f, "transformer"),
            Self::Reranker => write!(f, "reranker"),
        }
    }
}

/// Information about a model in the registry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Canonical model name (registry key).
    pub name: String,
    /// Registry category; rerankers do not produce document embeddings.
    pub category: ModelInfoCategory,
    /// Backend type (e.g., "hash", "fastembed", "model2vec").
    pub backend: String,
    /// Whether this model supports MRL truncation.
    pub supports_mrl: bool,
    /// Native embedding dimensions, or zero for rerankers.
    pub native_dims: usize,
    /// Approximate model size in MB (None if not downloaded or unknown).
    pub size_mb: Option<f64>,
    /// Whether complete local model files are present, or the model is built in.
    pub downloaded: bool,
    /// Whether this build supports the model and local files are complete enough
    /// to attempt offline loading.
    /// Listing models never initializes inference or validates native weights.
    pub available: bool,
}

/// Result of explicitly installing a model for offline use.
#[derive(Debug, Clone, Serialize)]
pub struct ModelDownload {
    pub name: String,
    pub kind: String,
    pub status: String,
    pub path: Option<PathBuf>,
    pub files: usize,
    pub size_bytes: u64,
    pub revision: Option<String>,
}

/// Embedder configuration.
#[derive(Debug, Clone)]
pub struct EmbedderConfig {
    pub model: String,
    pub dimensions: Option<usize>,
    pub show_progress: bool,
    pub cache_dir: Option<PathBuf>,
}

impl EmbedderConfig {
    #[must_use]
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            dimensions: None,
            show_progress: false,
            cache_dir: None,
        }
    }
}

/// Reranker configuration.
#[derive(Debug, Clone)]
pub struct RerankerConfig {
    pub model: String,
    pub show_progress: bool,
    pub cache_dir: Option<PathBuf>,
}

impl RerankerConfig {
    #[must_use]
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            show_progress: false,
            cache_dir: None,
        }
    }
}

/// Registry for embedding and reranker backends.
#[derive(Debug, Clone, Default)]
pub struct ModelRegistry;

impl ModelRegistry {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Return a list of available embedder names.
    #[must_use]
    pub fn embedder_names(&self) -> Vec<&'static str> {
        vec![
            EMBEDDER_HASH_FNV1A_384,
            EMBEDDER_MINILM_L6_V2,
            EMBEDDER_BGE_SMALL_EN_V15,
            EMBEDDER_NOMIC_V15,
            EMBEDDER_E5_SMALL,
            EMBEDDER_STATIC_MRL_EN_V1,
            EMBEDDER_POTION_RETRIEVAL_32M,
            EMBEDDER_POTION_MULTI_128M,
            EMBEDDER_EMBEDDINGGEMMA_300M,
        ]
    }

    /// Return a list of available reranker names.
    #[must_use]
    pub fn reranker_names(&self) -> Vec<&'static str> {
        vec![
            RERANKER_NONE,
            RERANKER_HASH,
            RERANKER_FLASHRANK_NANO,
            RERANKER_MXBAI_XSMALL_V1,
        ]
    }

    /// Whether an embedder name is known to the registry.
    #[must_use]
    pub fn has_embedder(&self, name: &str) -> bool {
        Self::canonical_embedder_name(name).is_some()
    }

    /// Resolve any accepted alias to the canonical registry key
    /// (e.g. `sentence-transformers/all-MiniLM-L6-v2` → `all-MiniLM-L6-v2`).
    #[must_use]
    pub fn canonical_name(name: &str) -> Option<&'static str> {
        Self::canonical_embedder_name(name)
    }

    /// Whether a reranker name is known to the registry.
    #[must_use]
    pub fn has_reranker(&self, name: &str) -> bool {
        Self::canonical_reranker_name(name).is_some()
    }

    /// Download and verify all files needed to use a model offline.
    ///
    /// Downloads are staged away from inference caches. Only a complete,
    /// checksum-verified installation becomes visible to cached loaders.
    /// A previously verified installation is reused without network access.
    pub fn download_model(&self, name: &str, show_progress: bool) -> anyhow::Result<ModelDownload> {
        installation::download(name, show_progress)
    }

    /// Convenience method to create an embedder by name.
    ///
    /// Uses default configuration (no MRL truncation, no progress bar).
    pub fn embedder_by_name(&self, name: &str) -> EmbedderResult<Box<dyn Embedder>> {
        self.embedder(&EmbedderConfig::new(name))
    }

    /// Load an installed embedder by name without accessing the network.
    pub fn cached_embedder_by_name(&self, name: &str) -> EmbedderResult<Box<dyn Embedder>> {
        self.cached_embedder(&EmbedderConfig::new(name))
    }

    /// Create a frankensearch-compatible embedder adapter by name.
    pub fn frankensearch_embedder_by_name(
        &self,
        name: &str,
    ) -> EmbedderResult<FrankensearchEmbedderAdapter> {
        self.embedder_by_name(name)
            .map(FrankensearchEmbedderAdapter::new)
    }

    /// Convenience method to create a reranker by name.
    ///
    /// Uses default configuration (no progress bar).
    pub fn reranker_by_name(&self, name: &str) -> RerankerResult<Option<Box<dyn Reranker>>> {
        self.reranker(&RerankerConfig::new(name))
    }

    /// Create a frankensearch-compatible reranker adapter by name.
    pub fn frankensearch_reranker_by_name(
        &self,
        name: &str,
    ) -> RerankerResult<Option<FrankensearchRerankerAdapter>> {
        self.reranker_by_name(name)
            .map(|reranker| reranker.map(FrankensearchRerankerAdapter::new))
    }

    /// List all known models with their metadata.
    ///
    /// Returns information about each model including category, backend,
    /// dimensions, MRL support, and availability status.
    #[must_use]
    pub fn list_models(&self) -> Vec<ModelInfo> {
        self.embedder_names()
            .into_iter()
            .chain(self.reranker_names())
            .filter_map(|name| self.model_info(name))
            .collect()
    }

    /// Inspect a model or accepted alias without loading weights or downloading.
    ///
    /// The shared `hash` alias selects the embedder, as it does for downloads.
    /// Use `hash-reranker` or `lexical` to inspect the built-in reranker.
    #[must_use]
    pub fn model_info(&self, name: &str) -> Option<ModelInfo> {
        use crate::fastembed_embedder::fastembed_model_downloaded;
        use ModelInfoCategory::{Reranker, StaticEmbedder, TransformerEmbedder};

        let name =
            Self::canonical_embedder_name(name).or_else(|| Self::canonical_reranker_name(name))?;
        let (category, backend, native_dims, supports_mrl, size_mb) = match name {
            EMBEDDER_HASH_FNV1A_384 => (StaticEmbedder, "hash", HASH_DEFAULT_DIM, false, Some(0.0)),
            EMBEDDER_MINILM_L6_V2 => (TransformerEmbedder, "fastembed", 384, false, Some(80.0)),
            EMBEDDER_BGE_SMALL_EN_V15 => {
                (TransformerEmbedder, "fastembed", 384, false, Some(130.0))
            }
            EMBEDDER_NOMIC_V15 => (TransformerEmbedder, "fastembed", 768, true, Some(560.0)),
            EMBEDDER_E5_SMALL => (TransformerEmbedder, "fastembed", 384, false, Some(470.0)),
            EMBEDDER_STATIC_MRL_EN_V1 => (StaticEmbedder, "onnx", 1024, true, Some(100.0)),
            EMBEDDER_POTION_RETRIEVAL_32M => (StaticEmbedder, "model2vec", 512, false, Some(32.0)),
            EMBEDDER_POTION_MULTI_128M => (StaticEmbedder, "model2vec", 256, false, Some(128.0)),
            EMBEDDER_EMBEDDINGGEMMA_300M => {
                (TransformerEmbedder, "fastembed", 768, true, Some(1230.0))
            }
            RERANKER_NONE => (Reranker, "none", 0, false, Some(0.0)),
            RERANKER_HASH => (Reranker, "hash", 0, false, Some(0.0)),
            RERANKER_FLASHRANK_NANO | RERANKER_MXBAI_XSMALL_V1 => {
                (Reranker, "onnx", 0, false, None)
            }
            _ => return None,
        };
        let downloaded = match name {
            EMBEDDER_HASH_FNV1A_384 | RERANKER_NONE | RERANKER_HASH => true,
            EMBEDDER_MINILM_L6_V2 => fastembed_model_downloaded(&EmbeddingModel::AllMiniLML6V2),
            EMBEDDER_BGE_SMALL_EN_V15 => fastembed_model_downloaded(&EmbeddingModel::BGESmallENV15),
            EMBEDDER_NOMIC_V15 => fastembed_model_downloaded(&EmbeddingModel::NomicEmbedTextV15),
            EMBEDDER_E5_SMALL => fastembed_model_downloaded(&EmbeddingModel::MultilingualE5Small),
            EMBEDDER_EMBEDDINGGEMMA_300M => {
                fastembed_model_downloaded(&EmbeddingModel::EmbeddingGemma300M)
            }
            EMBEDDER_STATIC_MRL_EN_V1 => StaticMrlEmbedder::is_available(),
            EMBEDDER_POTION_RETRIEVAL_32M | EMBEDDER_POTION_MULTI_128M => {
                Model2VecEmbedder::is_downloaded(name)
            }
            RERANKER_FLASHRANK_NANO => FlashRankReranker::is_available(),
            RERANKER_MXBAI_XSMALL_V1 => MxbaiReranker::is_available(),
            _ => return None,
        };
        let available = downloaded && Model2VecEmbedder::unsupported_model_reason(name).is_none();
        Some(ModelInfo {
            name: name.to_string(),
            category,
            backend: backend.to_string(),
            supports_mrl,
            native_dims,
            size_mb,
            downloaded,
            available,
        })
    }

    /// Build an embedder, allowing model downloads for explicit indexing/setup.
    pub fn embedder(&self, config: &EmbedderConfig) -> EmbedderResult<Box<dyn Embedder>> {
        Self::build_embedder(config, true)
    }

    /// Load an installed embedder without downloading or checking remote files.
    /// Search, the REPL, and daemon inference must use this entry point.
    ///
    /// Missing or incomplete model caches return an actionable availability error.
    pub fn cached_embedder(&self, config: &EmbedderConfig) -> EmbedderResult<Box<dyn Embedder>> {
        Self::build_embedder(config, false)
    }

    fn build_embedder(
        config: &EmbedderConfig,
        allow_download: bool,
    ) -> EmbedderResult<Box<dyn Embedder>> {
        let name = Self::canonical_embedder_name(&config.model).ok_or_else(|| {
            EmbedderError::InvalidInput(format!("unknown embedder: {}", config.model))
        })?;

        // Use a stable cache dir for fastembed models unless the caller
        // supplied one, so that index-time downloads and search-time loads
        // resolve the same location regardless of the current directory.
        let fastembed_cache = || {
            Some(
                config
                    .cache_dir
                    .clone()
                    .unwrap_or_else(crate::fastembed_embedder::default_fastembed_cache_dir),
            )
        };
        let load_transformer = |model, supports_mrl| {
            if allow_download {
                FastEmbedModelEmbedder::load_or_download(
                    model,
                    name,
                    fastembed_cache(),
                    config.show_progress,
                    supports_mrl,
                )
            } else {
                FastEmbedModelEmbedder::load_cached(model, name, fastembed_cache(), supports_mrl)
            }
        };

        let mut embedder: Box<dyn Embedder> = match name {
            EMBEDDER_HASH_FNV1A_384 => {
                let dim = config.dimensions.unwrap_or(HASH_DEFAULT_DIM);
                if dim == 0 {
                    return Err(EmbedderError::InvalidInput(
                        "hash embedding dimension must be positive".to_string(),
                    ));
                }
                Box::new(HashEmbedder::new(dim))
            }
            EMBEDDER_MINILM_L6_V2 => {
                Box::new(load_transformer(EmbeddingModel::AllMiniLML6V2, false)?)
            }
            EMBEDDER_BGE_SMALL_EN_V15 => {
                Box::new(load_transformer(EmbeddingModel::BGESmallENV15, false)?)
            }
            EMBEDDER_NOMIC_V15 => {
                Box::new(load_transformer(EmbeddingModel::NomicEmbedTextV15, true)?)
            }
            EMBEDDER_E5_SMALL => Box::new(load_transformer(
                EmbeddingModel::MultilingualE5Small,
                false,
            )?),
            EMBEDDER_STATIC_MRL_EN_V1 => {
                let dims = config.dimensions;
                Box::new(
                    StaticMrlEmbedder::try_load_with_dims(dims)
                        .map_err(|e| EmbedderError::Unavailable(format!("{e}")))?,
                )
            }
            EMBEDDER_POTION_RETRIEVAL_32M => Box::new(
                Model2VecEmbedder::try_load(EMBEDDER_POTION_RETRIEVAL_32M)
                    .map_err(|e| EmbedderError::Unavailable(format!("{e}")))?,
            ),
            EMBEDDER_POTION_MULTI_128M => Box::new(
                Model2VecEmbedder::try_load(EMBEDDER_POTION_MULTI_128M)
                    .map_err(|e| EmbedderError::Unavailable(format!("{e}")))?,
            ),
            EMBEDDER_EMBEDDINGGEMMA_300M => {
                Box::new(load_transformer(EmbeddingModel::EmbeddingGemma300M, true)?)
            }
            _ => {
                return Err(EmbedderError::InvalidInput(format!(
                    "unsupported embedder: {name}"
                )));
            }
        };

        if let Some(target_dim) = config.dimensions {
            if target_dim != embedder.dimension() {
                if embedder.supports_mrl() {
                    embedder = Box::new(TruncateEmbedder::new(embedder, target_dim)?);
                } else {
                    return Err(EmbedderError::InvalidInput(format!(
                        "model {} does not support MRL truncation",
                        embedder.model_name()
                    )));
                }
            }
        }

        Ok(embedder)
    }

    /// Build a reranker from configuration.
    pub fn reranker(&self, config: &RerankerConfig) -> RerankerResult<Option<Box<dyn Reranker>>> {
        let name = Self::canonical_reranker_name(&config.model).ok_or_else(|| {
            RerankerError::InvalidInput(format!("unknown reranker: {}", config.model))
        })?;

        match name {
            RERANKER_NONE => Ok(None),
            RERANKER_HASH => Ok(Some(Box::new(HashReranker::new()))),
            RERANKER_FLASHRANK_NANO => {
                let reranker = FlashRankReranker::load()?;
                Ok(Some(Box::new(reranker)))
            }
            RERANKER_MXBAI_XSMALL_V1 => {
                let reranker = MxbaiReranker::load()?;
                Ok(Some(Box::new(reranker)))
            }
            _ => Err(RerankerError::InvalidInput(format!(
                "unsupported reranker: {name}"
            ))),
        }
    }

    #[must_use]
    pub fn canonical_embedder_name(name: &str) -> Option<&'static str> {
        let lower = name.to_lowercase();
        match lower.as_str() {
            "hash" | "fnv1a" | "fnv1a-384" | "hash-fnv1a-384" => Some(EMBEDDER_HASH_FNV1A_384),
            "all-minilm-l6-v2" | "sentence-transformers/all-minilm-l6-v2" => {
                Some(EMBEDDER_MINILM_L6_V2)
            }
            "bge-small-en-v1.5" | "baai/bge-small-en-v1.5" => Some(EMBEDDER_BGE_SMALL_EN_V15),
            "nomic-embed-text-v1.5" | "nomic-ai/nomic-embed-text-v1.5" => Some(EMBEDDER_NOMIC_V15),
            "multilingual-e5-small" | "intfloat/multilingual-e5-small" => Some(EMBEDDER_E5_SMALL),
            "static-retrieval-mrl-en-v1" | "sentence-transformers/static-retrieval-mrl-en-v1" => {
                Some(EMBEDDER_STATIC_MRL_EN_V1)
            }
            "potion-retrieval-32m" | "minishlab/potion-retrieval-32m" => {
                Some(EMBEDDER_POTION_RETRIEVAL_32M)
            }
            "potion-multilingual-128m" | "minishlab/potion-multilingual-128m" => {
                Some(EMBEDDER_POTION_MULTI_128M)
            }
            "embeddinggemma-300m" | "google/embeddinggemma-300m" => {
                Some(EMBEDDER_EMBEDDINGGEMMA_300M)
            }
            _ => None,
        }
    }

    /// Resolve a reranker alias to its canonical registry key.
    #[must_use]
    pub fn canonical_reranker_name(name: &str) -> Option<&'static str> {
        let lower = name.to_lowercase();
        match lower.as_str() {
            "none" | "off" => Some(RERANKER_NONE),
            "hash" | "hash-reranker" | "lexical" => Some(RERANKER_HASH),
            "flashrank" | "flashrank-nano" | "flashrank/ms-marco-nano" => {
                Some(RERANKER_FLASHRANK_NANO)
            }
            "mxbai-rerank-xsmall"
            | "mxbai-rerank-xsmall-v1"
            | "mixedbread-ai/mxbai-rerank-xsmall-v1" => Some(RERANKER_MXBAI_XSMALL_V1),
            _ => None,
        }
    }
}

/// Explicit setup only: inference paths never construct this HTTP client.
mod installation {
    use std::collections::HashMap;
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::path::{Component, Path, PathBuf};

    use anyhow::{Context, Result, ensure};
    use frankensearch_embed::model_manifest::{ModelArtifactManifestV1, ModelManifest};
    use hf_hub::api::sync::{ApiBuilder, ApiError};
    use hf_hub::{Repo, RepoType};
    use ring::digest::{Context as DigestContext, SHA1_FOR_LEGACY_USE_ONLY, SHA256};
    use serde::{Deserialize, Serialize};

    use super::{
        EMBEDDER_BGE_SMALL_EN_V15, EMBEDDER_E5_SMALL, EMBEDDER_EMBEDDINGGEMMA_300M,
        EMBEDDER_HASH_FNV1A_384, EMBEDDER_MINILM_L6_V2, EMBEDDER_NOMIC_V15,
        EMBEDDER_POTION_MULTI_128M, EMBEDDER_STATIC_MRL_EN_V1, RERANKER_FLASHRANK_NANO,
        RERANKER_HASH, RERANKER_MXBAI_XSMALL_V1, RERANKER_NONE,
    };
    use super::{EmbeddingModel, Model2VecEmbedder, ModelDownload, ModelRegistry};

    const MANIFEST: &str = "xf-installation.json";

    #[derive(Debug)]
    struct Artifact {
        remote: String,
        local: String,
        archive_member: Option<String>,
    }

    impl Artifact {
        fn file(remote: &str, local: &str) -> Self {
            Self {
                remote: remote.into(),
                local: local.into(),
                archive_member: None,
            }
        }
    }

    struct Spec {
        name: &'static str,
        kind: &'static str,
        repository: String,
        // A flat model directory, or an HF repository containing snapshots/refs.
        destination: PathBuf,
        hub_layout: bool,
        artifacts: Vec<Artifact>,
    }

    impl Spec {
        fn native_manifest(&self) -> Option<ModelManifest> {
            (self.name == EMBEDDER_POTION_MULTI_128M).then(ModelManifest::potion_128m)
        }

        fn verify_native_files(&self, directory: &Path, revision: &str) -> Result<()> {
            let Some(manifest) = self.native_manifest() else {
                return Ok(());
            };
            ensure!(
                self.repository == manifest.repo && revision == manifest.revision,
                "model {} does not match this build's pinned native revision",
                self.name
            );
            // Use the loader's public admission contract, including rejection
            // of extra semantic artifacts such as an incompatible config.json.
            ModelArtifactManifestV1::potion_128m_native()
                .context("cannot construct pinned native model manifest")?
                .verify_dir(directory)
                .context("pinned native model artifact is invalid")?;
            Ok(())
        }
    }

    #[derive(Serialize, Deserialize)]
    struct Manifest {
        name: String,
        repository: String,
        revision: String,
        files: Vec<InstalledFile>,
    }

    #[derive(Serialize, Deserialize)]
    struct InstalledFile {
        path: String,
        size: u64,
        sha256: String,
    }

    struct DownloadedFile {
        path: PathBuf,
        size: u64,
        etag: String,
    }

    pub(super) fn download(name: &str, show_progress: bool) -> Result<ModelDownload> {
        let canonical = ModelRegistry::canonical_embedder_name(name)
            .or_else(|| ModelRegistry::canonical_reranker_name(name))
            .ok_or_else(|| anyhow::anyhow!("unknown model '{name}'; run 'xf models list'"))?;
        if let Some(reason) = Model2VecEmbedder::unsupported_model_reason(canonical) {
            anyhow::bail!("{reason}");
        }
        let kind = if ModelRegistry::canonical_embedder_name(name).is_some() {
            "embedder"
        } else {
            "reranker"
        };
        if matches!(
            canonical,
            EMBEDDER_HASH_FNV1A_384 | RERANKER_HASH | RERANKER_NONE
        ) {
            return Ok(ModelDownload {
                name: canonical.into(),
                kind: kind.into(),
                status: "builtin".into(),
                path: None,
                files: 0,
                size_bytes: 0,
                revision: None,
            });
        }
        let spec = model_spec(canonical, kind)?;
        // Hold the same permanent lock inode through revalidation, download,
        // and publication. Concurrent aliases coalesce into a verified reuse.
        let _lock = install_lock(&spec.destination)?;
        if let Some(result) = installed(&spec) {
            return Ok(result);
        }

        let parent = spec
            .destination
            .parent()
            .context("model cache has no parent")?;
        fs::create_dir_all(parent)
            .with_context(|| format!("cannot create model cache {}", parent.display()))?;
        let staging = tempfile::Builder::new()
            .prefix(".xf-download-")
            .tempdir_in(parent)?;
        let mut builder = ApiBuilder::from_env()
            .with_cache_dir(staging.path().join("hub"))
            .with_progress(show_progress)
            .with_user_agent("xf", env!("CARGO_PKG_VERSION"));
        if let Ok(token) = std::env::var("HF_TOKEN") {
            if !token.trim().is_empty() {
                builder = builder.with_token(Some(token));
            }
        }
        let api = builder.build().map_err(|error| hub_error(&spec, error))?;
        let native = spec.native_manifest();
        let source = native.as_ref().map_or_else(
            || api.model(spec.repository.clone()),
            |manifest| {
                api.repo(Repo::with_revision(
                    manifest.repo.clone(),
                    RepoType::Model,
                    manifest.revision.clone(),
                ))
            },
        );
        let info = source.info().map_err(|error| hub_error(&spec, error))?;
        if let Some(manifest) = &native {
            ensure!(
                info.sha == manifest.revision,
                "model {} resolved outside this build's pinned native revision",
                spec.name
            );
        }
        ensure!(
            info.sha.len() == 40 && info.sha.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "invalid repository revision returned for {}",
            spec.repository
        );
        // Pin every file to the same immutable revision, even if main moves
        // while a large model is downloading.
        let repo = api.repo(Repo::with_revision(
            spec.repository.clone(),
            RepoType::Model,
            info.sha.clone(),
        ));
        install(&spec, &info.sha, staging.path(), |filename| {
            let metadata = api
                .metadata(&repo.url(filename))
                .map_err(|error| hub_error(&spec, error))?;
            ensure!(
                metadata.commit_hash() == info.sha,
                "model file {filename} resolved to a different repository revision"
            );
            let path = repo
                .get(filename)
                .map_err(|error| hub_error(&spec, error))?;
            Ok(DownloadedFile {
                path,
                size: u64::try_from(metadata.size())?,
                etag: metadata.etag().to_owned(),
            })
        })
    }

    fn open_install_lock(destination: &Path) -> Result<File> {
        let parent = destination.parent().context("model cache has no parent")?;
        fs::create_dir_all(parent)?;
        let mut name = destination
            .file_name()
            .context("model cache has no name")?
            .to_os_string();
        name.push(".install.lock");
        let path = parent.join(name);
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .with_context(|| format!("cannot open model installation lock {}", path.display()))?;
        ensure!(
            lock.metadata()?.is_file(),
            "model installation lock is not a regular file"
        );
        Ok(lock)
    }

    #[allow(clippy::incompatible_msrv)] // xf requires the pinned nightly, as does daemon ownership.
    fn install_lock(destination: &Path) -> Result<File> {
        let lock = open_install_lock(destination)?;
        lock.lock()
            .context("cannot acquire model installation lock")?;
        Ok(lock)
    }

    fn hub_error(spec: &Spec, error: ApiError) -> anyhow::Error {
        let details = error.to_string();
        if details.contains("401") || details.contains("403") {
            anyhow::anyhow!(
                "cannot download {} from {}: {details}. Accept the model's access/license \
                 terms on Hugging Face, then set HF_TOKEN or log in with the Hugging Face CLI",
                spec.name,
                spec.repository
            )
        } else {
            anyhow::anyhow!(
                "cannot download {} from {}: {details}",
                spec.name,
                spec.repository
            )
        }
    }

    #[allow(clippy::too_many_lines)] // The artifact mapping is kept together for loader parity.
    fn model_spec(name: &'static str, kind: &'static str) -> Result<Spec> {
        let transformer = match name {
            EMBEDDER_MINILM_L6_V2 => Some(EmbeddingModel::AllMiniLML6V2),
            EMBEDDER_BGE_SMALL_EN_V15 => Some(EmbeddingModel::BGESmallENV15),
            EMBEDDER_NOMIC_V15 => Some(EmbeddingModel::NomicEmbedTextV15),
            EMBEDDER_E5_SMALL => Some(EmbeddingModel::MultilingualE5Small),
            EMBEDDER_EMBEDDINGGEMMA_300M => Some(EmbeddingModel::EmbeddingGemma300M),
            _ => None,
        };
        if let Some(model) = transformer {
            let info = fastembed::TextEmbedding::get_model_info(&model)?;
            // Match FastEmbed and cached_model_snapshot, including HF_HOME's
            // precedence over FASTEMBED_CACHE_DIR and its lack of /hub suffix.
            let cache = std::env::var("HF_HOME").map_or_else(
                |_| crate::fastembed_embedder::default_fastembed_cache_dir(),
                PathBuf::from,
            );
            let artifacts = std::iter::once(info.model_file.as_str())
                .chain(info.additional_files.iter().map(String::as_str))
                .chain([
                    "tokenizer.json",
                    "config.json",
                    "special_tokens_map.json",
                    "tokenizer_config.json",
                ])
                .map(|file| Artifact::file(file, file))
                .collect();
            return Ok(Spec {
                name,
                kind,
                destination: cache.join(format!("models--{}", info.model_code.replace('/', "--"))),
                repository: info.model_code.clone(),
                hub_layout: true,
                artifacts,
            });
        }

        let (repository, directory, artifacts) = match name {
            EMBEDDER_STATIC_MRL_EN_V1 => (
                "sentence-transformers/static-retrieval-mrl-en-v1".to_string(),
                name,
                vec![
                    Artifact::file("onnx/model.onnx", "model.onnx"),
                    Artifact::file("0_StaticEmbedding/tokenizer.json", "tokenizer.json"),
                ],
            ),
            EMBEDDER_POTION_MULTI_128M => {
                let manifest = ModelManifest::potion_128m();
                let artifacts = manifest
                    .files
                    .iter()
                    .map(|file| Artifact::file(&file.name, &file.name))
                    .collect();
                (manifest.repo, name, artifacts)
            }
            RERANKER_MXBAI_XSMALL_V1 => (
                "mixedbread-ai/mxbai-rerank-xsmall-v1".to_string(),
                "mxbai-rerank-xsmall",
                vec![
                    Artifact::file("onnx/model.onnx", "model.onnx"),
                    Artifact::file("tokenizer.json", "tokenizer.json"),
                ],
            ),
            RERANKER_FLASHRANK_NANO => (
                "prithivida/flashrank".to_string(),
                name,
                [
                    ("flashrank-TinyBERT-L-2-v2.onnx", "model.onnx"),
                    ("tokenizer.json", "tokenizer.json"),
                ]
                .into_iter()
                .map(|(member, local)| Artifact {
                    remote: "ms-marco-TinyBERT-L-2-v2.zip".into(),
                    local: local.into(),
                    archive_member: Some(format!("ms-marco-TinyBERT-L-2-v2/{member}")),
                })
                .collect(),
            ),
            _ => anyhow::bail!("no downloadable artifacts for model '{name}'"),
        };
        let cache = if kind == "reranker" {
            // These two existing loaders use HOME/.cache, including on systems
            // with XDG_CACHE_HOME set. Install exactly where they look.
            dirs::home_dir()
                .context("cannot determine home directory")?
                .join(".cache")
        } else {
            dirs::cache_dir().context("cannot determine model cache directory")?
        };
        Ok(Spec {
            name,
            kind,
            repository,
            destination: cache.join("xf").join("models").join(directory),
            hub_layout: false,
            artifacts,
        })
    }

    fn installed(spec: &Spec) -> Option<ModelDownload> {
        let path = if spec.hub_layout {
            let revision = fs::read_to_string(spec.destination.join("refs/main")).ok()?;
            safe_relative_path(revision.trim()).ok()?;
            spec.destination.join("snapshots").join(revision.trim())
        } else {
            spec.destination.clone()
        };
        let manifest: Manifest =
            serde_json::from_reader(File::open(path.join(MANIFEST)).ok()?).ok()?;
        if manifest.name != spec.name
            || manifest.repository != spec.repository
            || manifest.files.len() != spec.artifacts.len()
        {
            return None;
        }
        spec.verify_native_files(&path, &manifest.revision).ok()?;
        for artifact in &spec.artifacts {
            let file = manifest
                .files
                .iter()
                .find(|file| file.path == artifact.local)?;
            verify_file(&path.join(&artifact.local), file.size, &file.sha256).ok()?;
        }
        Some(report(spec, &manifest, path, "already_installed"))
    }

    fn safe_relative_path(path: &str) -> Result<()> {
        ensure!(
            !path.is_empty()
                && Path::new(path)
                    .components()
                    .all(|part| matches!(part, Component::Normal(_))),
            "invalid relative model path: {path}"
        );
        Ok(())
    }

    fn install(
        spec: &Spec,
        revision: &str,
        staging: &Path,
        mut fetch: impl FnMut(&str) -> Result<DownloadedFile>,
    ) -> Result<ModelDownload> {
        let prepared = staging.join("prepared");
        fs::create_dir(&prepared)?;
        let mut downloads: HashMap<&str, PathBuf> = HashMap::new();
        let mut files = Vec::with_capacity(spec.artifacts.len());
        for artifact in &spec.artifacts {
            safe_relative_path(&artifact.local)?;
            let source = if let Some(path) = downloads.get(artifact.remote.as_str()) {
                path.clone()
            } else {
                let downloaded = fetch(&artifact.remote)
                    .with_context(|| format!("failed to retrieve {}", artifact.remote))?;
                verify_file(&downloaded.path, downloaded.size, &downloaded.etag)
                    .with_context(|| format!("integrity check failed for {}", artifact.remote))?;
                downloads.insert(&artifact.remote, downloaded.path.clone());
                downloaded.path
            };
            let target = prepared.join(&artifact.local);
            fs::create_dir_all(target.parent().context("model file has no parent")?)?;
            if let Some(member) = &artifact.archive_member {
                // Extract only the two fixed, expected files. Never unpack
                // arbitrary paths, symlinks, or auxiliary scripts from the ZIP.
                let mut zip = zip::ZipArchive::new(File::open(&source)?)?;
                let mut entry = zip
                    .by_name(member)
                    .with_context(|| format!("model archive is missing {member}"))?;
                ensure!(
                    entry.is_file(),
                    "model archive member is not a file: {member}"
                );
                let mut output = File::create(&target)?;
                std::io::copy(&mut entry, &mut output)?;
                output.sync_all()?;
            } else {
                let mut input = File::open(&source)?;
                let mut output = File::create(&target)?;
                std::io::copy(&mut input, &mut output)?;
                // Flush the writable handle; Windows cannot flush a read-only one.
                output.sync_all()?;
            }
            let size = fs::metadata(&target)?.len();
            ensure!(size > 0, "model artifact is empty: {}", artifact.local);
            if target.extension().is_some_and(|ext| ext == "json") {
                let _: serde_json::Value = serde_json::from_reader(File::open(&target)?)
                    .with_context(|| format!("invalid model JSON: {}", artifact.local))?;
            }
            files.push(InstalledFile {
                path: artifact.local.clone(),
                size,
                sha256: checksum(&target, false)?,
            });
        }
        spec.verify_native_files(&prepared, revision)?;
        tokenizers::Tokenizer::from_file(prepared.join("tokenizer.json"))
            .map_err(|error| anyhow::anyhow!("downloaded tokenizer is invalid: {error}"))?;
        let manifest = Manifest {
            name: spec.name.into(),
            repository: spec.repository.clone(),
            revision: revision.into(),
            files,
        };
        let mut manifest_file = File::create(prepared.join(MANIFEST))?;
        serde_json::to_writer_pretty(&mut manifest_file, &manifest)?;
        manifest_file.sync_all()?;
        drop(manifest_file);

        let destination = if spec.hub_layout {
            safe_relative_path(revision)?;
            spec.destination.join("snapshots").join(revision)
        } else {
            spec.destination.clone()
        };
        fs::create_dir_all(
            destination
                .parent()
                .context("model directory has no parent")?,
        )?;
        publish_directory(&prepared, &destination)?;
        if spec.hub_layout {
            let refs = spec.destination.join("refs");
            fs::create_dir_all(&refs)?;
            let mut reference = tempfile::NamedTempFile::new_in(&refs)?;
            reference.write_all(revision.as_bytes())?;
            reference.as_file().sync_all()?;
            // Existing readers continue using their captured old revision until
            // every new file has passed validation and this ref is replaced.
            reference.persist(refs.join("main"))?;
        }
        Ok(report(spec, &manifest, destination, "installed"))
    }

    fn publish_directory(prepared: &Path, destination: &Path) -> Result<()> {
        let had_previous = destination.exists();
        let backup = tempfile::Builder::new()
            .prefix(".xf-previous-")
            .tempdir_in(
                destination
                    .parent()
                    .context("model directory has no parent")?,
            )?;
        let previous = backup.path().join("model");
        if had_previous {
            fs::rename(destination, &previous)
                .context("cannot preserve existing model installation")?;
        }
        if let Err(error) = fs::rename(prepared, destination) {
            if had_previous {
                if let Err(restore) = fs::rename(&previous, destination) {
                    let preserved = backup.keep().join("model");
                    anyhow::bail!(
                        "model publication failed ({error}); restore failed ({restore}); \
                         previous files are preserved at {}",
                        preserved.display()
                    );
                }
            }
            return Err(error).context("cannot publish downloaded model");
        }
        Ok(())
    }

    fn verify_file(path: &Path, size: u64, etag: &str) -> Result<()> {
        let metadata = fs::metadata(path)?;
        ensure!(
            metadata.is_file() && metadata.len() == size && size > 0,
            "model file size mismatch"
        );
        ensure!(
            matches!(etag.len(), 40 | 64) && etag.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "model source did not provide a supported content checksum"
        );
        let actual = checksum(path, etag.len() == 40)?;
        ensure!(
            actual.eq_ignore_ascii_case(etag),
            "model file checksum mismatch"
        );
        Ok(())
    }

    fn checksum(path: &Path, git_blob: bool) -> Result<String> {
        let mut file = File::open(path)?;
        let mut digest = DigestContext::new(if git_blob {
            &SHA1_FOR_LEGACY_USE_ONLY
        } else {
            &SHA256
        });
        if git_blob {
            digest.update(format!("blob {}\0", file.metadata()?.len()).as_bytes());
        }
        let mut buffer = vec![0u8; 64 * 1024];
        loop {
            let read = file.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            digest.update(&buffer[..read]);
        }
        use std::fmt::Write as _;
        let digest = digest.finish();
        let mut hex = String::with_capacity(digest.as_ref().len() * 2);
        for byte in digest.as_ref() {
            write!(hex, "{byte:02x}")?;
        }
        Ok(hex)
    }

    fn report(spec: &Spec, manifest: &Manifest, path: PathBuf, status: &str) -> ModelDownload {
        ModelDownload {
            name: spec.name.into(),
            kind: spec.kind.into(),
            status: status.into(),
            path: Some(path),
            files: manifest.files.len(),
            size_bytes: manifest.files.iter().map(|file| file.size).sum(),
            revision: Some(manifest.revision.clone()),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::super::EMBEDDER_POTION_RETRIEVAL_32M;
        use super::*;

        const TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1},"unk_token":"[UNK]"}}"#;
        const REVISION_ONE: &str = "1111111111111111111111111111111111111111";
        const REVISION_TWO: &str = "2222222222222222222222222222222222222222";

        fn fixture_spec(root: &Path, hub_layout: bool) -> Spec {
            Spec {
                name: "fixture-model",
                kind: "embedder",
                repository: "fixtures/model".into(),
                destination: root.join("installed"),
                hub_layout,
                artifacts: vec![
                    Artifact::file("model.onnx", "model.onnx"),
                    Artifact::file("tokenizer.json", "tokenizer.json"),
                ],
            }
        }

        fn fixture_source(root: &Path) -> PathBuf {
            let source = root.join("source");
            fs::create_dir(&source).unwrap();
            fs::write(source.join("model.onnx"), b"weight file fixture").unwrap();
            fs::write(source.join("tokenizer.json"), TOKENIZER).unwrap();
            source
        }

        fn local_download(path: PathBuf) -> Result<DownloadedFile> {
            Ok(DownloadedFile {
                size: fs::metadata(&path)?.len(),
                etag: checksum(&path, false)?,
                path,
            })
        }

        fn install_fixture(spec: &Spec, source: &Path, revision: &str) -> Result<ModelDownload> {
            let staging = tempfile::tempdir_in(spec.destination.parent().unwrap())?;
            install(spec, revision, staging.path(), |name| {
                local_download(source.join(name))
            })
        }

        #[test]
        fn builtin_downloads_resolve_aliases_without_model_files() {
            for (alias, canonical, kind) in [
                ("fnv1a", EMBEDDER_HASH_FNV1A_384, "embedder"),
                ("lexical", RERANKER_HASH, "reranker"),
                ("off", RERANKER_NONE, "reranker"),
            ] {
                let result = download(alias, false).unwrap();
                assert_eq!(result.name, canonical);
                assert_eq!(result.kind, kind);
                assert_eq!(result.status, "builtin");
                assert!(result.path.is_none());
                assert_eq!(result.files, 0);
            }
            assert!(download("unknown-model", false).is_err());
        }

        #[test]
        fn every_supported_weighted_model_has_a_complete_artifact_contract() {
            let registry = ModelRegistry::new();
            for (names, kind) in [
                (registry.embedder_names(), "embedder"),
                (registry.reranker_names(), "reranker"),
            ] {
                for name in names {
                    if matches!(
                        name,
                        EMBEDDER_HASH_FNV1A_384 | RERANKER_HASH | RERANKER_NONE
                    ) {
                        continue;
                    }
                    if Model2VecEmbedder::unsupported_model_reason(name).is_some() {
                        assert!(model_spec(name, kind).is_err());
                        continue;
                    }
                    let spec = model_spec(name, kind).unwrap();
                    assert!(
                        spec.artifacts
                            .iter()
                            .any(|file| file.local == "tokenizer.json")
                    );
                    assert!(spec.artifacts.len() >= 2);
                    for artifact in &spec.artifacts {
                        safe_relative_path(&artifact.local).unwrap();
                    }
                }
            }
            let static_mrl = model_spec(EMBEDDER_STATIC_MRL_EN_V1, "embedder").unwrap();
            assert_eq!(
                static_mrl.artifacts[1].remote,
                "0_StaticEmbedding/tokenizer.json"
            );
            let mxbai = model_spec(RERANKER_MXBAI_XSMALL_V1, "reranker").unwrap();
            assert!(mxbai.destination.ends_with("mxbai-rerank-xsmall"));
            let gemma = model_spec(EMBEDDER_EMBEDDINGGEMMA_300M, "embedder").unwrap();
            let info =
                fastembed::TextEmbedding::get_model_info(&EmbeddingModel::EmbeddingGemma300M)
                    .unwrap();
            for external in &info.additional_files {
                assert!(
                    gemma
                        .artifacts
                        .iter()
                        .any(|artifact| &artifact.local == external)
                );
            }
            assert!(gemma.hub_layout);
        }

        #[test]
        fn unsupported_potion32_download_fails_before_cache_or_hub_setup() {
            let registry = ModelRegistry::new();
            for alias in [
                EMBEDDER_POTION_RETRIEVAL_32M,
                "MINISHLAB/POTION-RETRIEVAL-32M",
            ] {
                let reason = Model2VecEmbedder::unsupported_model_reason(alias).unwrap();
                assert_eq!(download(alias, false).unwrap_err().to_string(), reason);
                let info = registry.model_info(alias).unwrap();
                assert_eq!(info.name, EMBEDDER_POTION_RETRIEVAL_32M);
                assert_eq!(info.native_dims, 512);
                assert!(!info.available);
            }
        }

        #[test]
        fn potion128_contract_comes_from_the_admitted_native_manifest() {
            let spec = model_spec(EMBEDDER_POTION_MULTI_128M, "embedder").unwrap();
            let native = ModelManifest::potion_128m();
            assert_eq!(spec.repository, native.repo);
            assert_eq!(spec.native_manifest().as_ref(), Some(&native));
            assert_ne!(native.revision, "main");
            assert_eq!(spec.artifacts.len(), native.files.len());
            for (artifact, file) in spec.artifacts.iter().zip(&native.files) {
                assert_eq!(artifact.remote, file.name);
                assert_eq!(artifact.local, file.name);
                assert!(artifact.archive_member.is_none());
                assert!(file.has_verified_checksum());
            }
        }

        #[test]
        fn potion128_rejects_unadmitted_downloads_and_self_recorded_cache_hashes() {
            let root = tempfile::tempdir().unwrap();
            let source = fixture_source(root.path());
            fs::write(source.join("model.safetensors"), b"fixture weights").unwrap();
            let mut spec = model_spec(EMBEDDER_POTION_MULTI_128M, "embedder").unwrap();
            spec.destination = root.path().join("installed");
            let native = spec.native_manifest().unwrap();
            let wrong_revision = spec.verify_native_files(&source, "main").unwrap_err();
            assert!(
                wrong_revision
                    .to_string()
                    .contains("pinned native revision")
            );

            // Valid transfer checksums alone cannot admit different model bytes.
            let error = install_fixture(&spec, &source, &native.revision).unwrap_err();
            assert!(error.to_string().contains("pinned native model artifact"));
            assert!(!spec.destination.exists());

            // Simulate a cache written before the native admission contract was
            // enforced. Its self-recorded hashes match its files, but they are
            // not the registered Potion weights/tokenizer and cannot be reused.
            spec.name = "fixture-model";
            install_fixture(&spec, &source, &native.revision).unwrap();
            let path = spec.destination.join(MANIFEST);
            let mut recorded: Manifest =
                serde_json::from_reader(File::open(&path).unwrap()).unwrap();
            recorded.name = EMBEDDER_POTION_MULTI_128M.into();
            fs::write(&path, serde_json::to_vec(&recorded).unwrap()).unwrap();
            spec.name = EMBEDDER_POTION_MULTI_128M;
            assert!(installed(&spec).is_none());
        }

        #[test]
        fn verifies_sha256_and_git_blob_checksums_and_rejects_corruption() {
            let root = tempfile::tempdir().unwrap();
            let file = root.path().join("artifact");
            fs::write(&file, b"abc").unwrap();
            let sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
            let git_blob = "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f";
            verify_file(&file, 3, sha256).unwrap();
            verify_file(&file, 3, git_blob).unwrap();
            assert!(verify_file(&file, 4, sha256).is_err());
            fs::write(&file, b"abd").unwrap();
            assert!(verify_file(&file, 3, sha256).is_err());
            assert!(verify_file(&file, 3, git_blob).is_err());
        }

        #[test]
        fn complete_install_is_reusable_and_detects_changed_files() {
            let root = tempfile::tempdir().unwrap();
            let source = fixture_source(root.path());
            let spec = fixture_spec(root.path(), false);
            let result = install_fixture(&spec, &source, REVISION_ONE).unwrap();
            assert_eq!(result.status, "installed");
            assert_eq!(result.path.as_ref(), Some(&spec.destination));
            assert_eq!(result.files, 2);
            assert_eq!(installed(&spec).unwrap().status, "already_installed");
            fs::write(spec.destination.join("model.onnx"), b"changed weight data").unwrap();
            assert!(installed(&spec).is_none());
            install_fixture(&spec, &source, REVISION_ONE).unwrap();
            assert_eq!(
                installed(&spec).unwrap().revision.as_deref(),
                Some(REVISION_ONE)
            );
        }

        #[test]
        fn incomplete_or_invalid_download_preserves_previous_installation() {
            let root = tempfile::tempdir().unwrap();
            let source = fixture_source(root.path());
            let spec = fixture_spec(root.path(), false);
            install_fixture(&spec, &source, REVISION_ONE).unwrap();

            let incomplete = root.path().join("incomplete");
            fs::create_dir(&incomplete).unwrap();
            fs::write(incomplete.join("model.onnx"), b"new weight file").unwrap();
            assert!(install_fixture(&spec, &incomplete, REVISION_TWO).is_err());
            assert_eq!(
                fs::read(spec.destination.join("model.onnx")).unwrap(),
                b"weight file fixture"
            );
            assert_eq!(
                installed(&spec).unwrap().revision.as_deref(),
                Some(REVISION_ONE)
            );

            fs::write(incomplete.join("tokenizer.json"), "{}").unwrap();
            assert!(install_fixture(&spec, &incomplete, REVISION_TWO).is_err());
            assert_eq!(
                installed(&spec).unwrap().revision.as_deref(),
                Some(REVISION_ONE)
            );
            let fresh = Spec {
                destination: root.path().join("fresh"),
                ..spec
            };
            assert!(install_fixture(&fresh, &incomplete, REVISION_TWO).is_err());
            assert!(!fresh.destination.exists());
        }

        #[test]
        fn failed_integrity_check_never_publishes_downloaded_files() {
            let root = tempfile::tempdir().unwrap();
            let source = fixture_source(root.path());
            let spec = fixture_spec(root.path(), false);
            let staging = tempfile::tempdir_in(root.path()).unwrap();
            let result = install(&spec, REVISION_ONE, staging.path(), |name| {
                let mut file = local_download(source.join(name))?;
                file.etag = "0".repeat(64);
                Ok(file)
            });
            assert!(format!("{:#}", result.unwrap_err()).contains("checksum mismatch"));
            assert!(!spec.destination.exists());
            assert!(installed(&spec).is_none());
        }

        #[test]
        fn hub_reference_changes_only_after_the_complete_snapshot_is_ready() {
            let root = tempfile::tempdir().unwrap();
            let source = fixture_source(root.path());
            let spec = fixture_spec(root.path(), true);
            install_fixture(&spec, &source, REVISION_ONE).unwrap();
            let reference = spec.destination.join("refs/main");
            assert_eq!(fs::read_to_string(&reference).unwrap(), REVISION_ONE);
            let staging = tempfile::tempdir_in(root.path()).unwrap();
            let result = install(&spec, REVISION_TWO, staging.path(), |name| {
                if name == "tokenizer.json" {
                    anyhow::bail!("connection interrupted");
                }
                local_download(source.join(name))
            });
            assert!(result.is_err());
            assert_eq!(fs::read_to_string(&reference).unwrap(), REVISION_ONE);
            assert!(
                !spec
                    .destination
                    .join("snapshots")
                    .join(REVISION_TWO)
                    .exists()
            );
            install_fixture(&spec, &source, REVISION_TWO).unwrap();
            assert_eq!(fs::read_to_string(reference).unwrap(), REVISION_TWO);
            assert!(
                spec.destination
                    .join("snapshots")
                    .join(REVISION_ONE)
                    .join("model.onnx")
                    .is_file()
            );
            assert_eq!(
                installed(&spec).unwrap().revision.as_deref(),
                Some(REVISION_TWO)
            );
        }

        #[test]
        fn flashrank_archive_installs_only_expected_members() {
            let root = tempfile::tempdir().unwrap();
            let archive = root.path().join("model.zip");
            let mut zip = zip::ZipWriter::new(File::create(&archive).unwrap());
            for (member, data) in [
                (
                    "ms-marco-TinyBERT-L-2-v2/flashrank-TinyBERT-L-2-v2.onnx",
                    "fixture weights",
                ),
                ("ms-marco-TinyBERT-L-2-v2/tokenizer.json", TOKENIZER),
                ("../unexpected", "not a model file"),
            ] {
                zip.start_file(member, zip::write::SimpleFileOptions::default())
                    .unwrap();
                zip.write_all(data.as_bytes()).unwrap();
            }
            zip.finish().unwrap();
            let mut spec = model_spec(RERANKER_FLASHRANK_NANO, "reranker").unwrap();
            spec.destination = root.path().join("installed");
            let staging = tempfile::tempdir_in(root.path()).unwrap();
            let mut fetched = 0;
            let result = install(&spec, REVISION_ONE, staging.path(), |_| {
                fetched += 1;
                local_download(archive.clone())
            })
            .unwrap();
            assert_eq!(fetched, 1);
            assert_eq!(result.files, 2);
            assert_eq!(
                fs::read(spec.destination.join("model.onnx")).unwrap(),
                b"fixture weights"
            );
            assert!(!root.path().join("unexpected").exists());
            assert_eq!(fs::read_dir(&spec.destination).unwrap().count(), 3);
        }

        #[test]
        fn failed_publication_restores_the_previous_directory() {
            let root = tempfile::tempdir().unwrap();
            let previous = root.path().join("installed");
            fs::create_dir(&previous).unwrap();
            fs::write(previous.join("model.onnx"), b"previous model").unwrap();
            assert!(publish_directory(&root.path().join("missing-prepared"), &previous).is_err());
            assert_eq!(
                fs::read(previous.join("model.onnx")).unwrap(),
                b"previous model"
            );
        }

        #[test]
        #[allow(clippy::incompatible_msrv)] // Exercises the same pinned-nightly lock API.
        fn concurrent_installer_waits_then_reuses_the_complete_installation() {
            let root = tempfile::tempdir().unwrap();
            let source = fixture_source(root.path());
            let spec = fixture_spec(root.path(), false);
            let first_lock = install_lock(&spec.destination).unwrap();
            let waiting_spec = fixture_spec(root.path(), false);
            let (blocked_tx, blocked_rx) = std::sync::mpsc::channel();
            let waiter = std::thread::spawn(move || {
                let lock = open_install_lock(&waiting_spec.destination).unwrap();
                assert!(lock.try_lock().is_err());
                blocked_tx.send(()).unwrap();
                lock.lock().unwrap();
                installed(&waiting_spec).expect("first installer published a complete model")
            });
            blocked_rx.recv().unwrap();
            install_fixture(&spec, &source, REVISION_ONE).unwrap();
            drop(first_lock);
            assert_eq!(waiter.join().unwrap().status, "already_installed");
        }
    }
}

/// Embedder wrapper that truncates embeddings to a target dimension.
struct TruncateEmbedder {
    inner: Box<dyn Embedder>,
    target_dim: usize,
}

impl TruncateEmbedder {
    fn new(inner: Box<dyn Embedder>, target_dim: usize) -> EmbedderResult<Self> {
        if !inner.supports_mrl() {
            return Err(EmbedderError::InvalidInput(
                "model does not support MRL truncation".to_string(),
            ));
        }
        if target_dim == 0 || target_dim > inner.dimension() {
            return Err(EmbedderError::InvalidInput(format!(
                "target dimension {target_dim} must be between 1 and {} (native dimension)",
                inner.dimension()
            )));
        }
        Ok(Self { inner, target_dim })
    }
}

impl Embedder for TruncateEmbedder {
    fn document_chunks(&self, text: &str) -> EmbedderResult<Vec<std::ops::Range<usize>>> {
        self.inner.document_chunks(text)
    }

    fn truncate_embedding(&self, embedding: &[f32], target_dim: usize) -> EmbedderResult<Vec<f32>> {
        self.inner.truncate_embedding(embedding, target_dim)
    }

    fn embed(&self, text: &str) -> EmbedderResult<Vec<f32>> {
        let embedding = self.inner.embed(text)?;
        self.inner.truncate_embedding(&embedding, self.target_dim)
    }

    fn embed_batch(&self, texts: &[&str]) -> EmbedderResult<Vec<Vec<f32>>> {
        let embeddings = self.inner.embed_batch(texts)?;
        self.inner.truncate_batch(&embeddings, self.target_dim)
    }

    fn dimension(&self) -> usize {
        self.target_dim
    }

    fn id(&self) -> &str {
        self.inner.id()
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn is_semantic(&self) -> bool {
        self.inner.is_semantic()
    }

    fn supports_mrl(&self) -> bool {
        self.inner.supports_mrl()
    }

    fn category(&self) -> ModelCategory {
        self.inner.category()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canonical_embedder_names() {
        assert_eq!(
            ModelRegistry::canonical_embedder_name("sentence-transformers/all-MiniLM-L6-v2"),
            Some(EMBEDDER_MINILM_L6_V2)
        );
        assert_eq!(
            ModelRegistry::canonical_embedder_name("minishlab/potion-retrieval-32M"),
            Some(EMBEDDER_POTION_RETRIEVAL_32M)
        );
    }

    #[test]
    fn test_canonical_reranker_names() {
        assert_eq!(
            ModelRegistry::canonical_reranker_name("flashrank/ms-marco-nano"),
            Some(RERANKER_FLASHRANK_NANO)
        );
        assert_eq!(
            ModelRegistry::canonical_reranker_name("none"),
            Some(RERANKER_NONE)
        );
    }

    #[test]
    fn test_list_models() {
        let registry = ModelRegistry::new();
        let models = registry.list_models();

        let expected: std::collections::HashSet<_> = registry
            .embedder_names()
            .into_iter()
            .chain(registry.reranker_names())
            .collect();
        let listed: std::collections::HashSet<_> =
            models.iter().map(|model| model.name.as_str()).collect();
        assert_eq!(listed, expected);
        assert_eq!(
            models.len(),
            expected.len(),
            "models must not be duplicated"
        );

        // Hash embedder should always be available
        let hash = models.iter().find(|m| m.name == EMBEDDER_HASH_FNV1A_384);
        assert!(hash.is_some());
        let hash = hash.unwrap();
        assert!(hash.available);
        assert!(hash.downloaded);
        assert_eq!(hash.category, ModelInfoCategory::StaticEmbedder);
        assert_eq!(hash.backend, "hash");

        // MiniLM should be a transformer
        let minilm = models.iter().find(|m| m.name == EMBEDDER_MINILM_L6_V2);
        assert!(minilm.is_some());
        let minilm = minilm.unwrap();
        assert_eq!(minilm.category, ModelInfoCategory::TransformerEmbedder);
        assert_eq!(minilm.backend, "fastembed");

        for name in registry.reranker_names() {
            let model = models.iter().find(|model| model.name == name).unwrap();
            assert_eq!(model.category, ModelInfoCategory::Reranker);
            assert_eq!(model.native_dims, 0);
            assert!(!model.supports_mrl);
            if matches!(name, RERANKER_NONE | RERANKER_HASH) {
                assert!(model.available && model.downloaded);
            } else {
                assert_eq!(model.size_mb, None);
            }
        }
        for model in &models {
            if model.name == EMBEDDER_POTION_RETRIEVAL_32M {
                assert!(
                    !model.available,
                    "recognized model lacks a compatible native backend"
                );
            } else {
                assert_eq!(model.available, model.downloaded);
            }
        }
    }

    #[test]
    fn metadata_resolves_all_registered_aliases_without_loading_models() {
        let registry = ModelRegistry::new();
        let aliases: &[(&str, &[&str])] = &[
            (EMBEDDER_HASH_FNV1A_384, &["hash", "fnv1a", "fnv1a-384"]),
            (
                EMBEDDER_MINILM_L6_V2,
                &["sentence-transformers/all-minilm-l6-v2"],
            ),
            (EMBEDDER_BGE_SMALL_EN_V15, &["baai/bge-small-en-v1.5"]),
            (EMBEDDER_NOMIC_V15, &["nomic-ai/nomic-embed-text-v1.5"]),
            (EMBEDDER_E5_SMALL, &["intfloat/multilingual-e5-small"]),
            (
                EMBEDDER_STATIC_MRL_EN_V1,
                &["sentence-transformers/static-retrieval-mrl-en-v1"],
            ),
            (
                EMBEDDER_POTION_RETRIEVAL_32M,
                &["minishlab/potion-retrieval-32m"],
            ),
            (
                EMBEDDER_POTION_MULTI_128M,
                &["minishlab/potion-multilingual-128m"],
            ),
            (
                EMBEDDER_EMBEDDINGGEMMA_300M,
                &["google/embeddinggemma-300m"],
            ),
            (RERANKER_NONE, &["off"]),
            (RERANKER_HASH, &["lexical"]),
            (
                RERANKER_FLASHRANK_NANO,
                &["flashrank", "flashrank/ms-marco-nano"],
            ),
            (
                RERANKER_MXBAI_XSMALL_V1,
                &[
                    "mxbai-rerank-xsmall",
                    "mixedbread-ai/mxbai-rerank-xsmall-v1",
                ],
            ),
        ];
        for &(canonical, aliases) in aliases {
            for alias in std::iter::once(canonical).chain(aliases.iter().copied()) {
                let model = registry.model_info(alias).expect("registered alias");
                assert_eq!(model.name, canonical, "alias {alias}");
                assert_eq!(
                    registry.model_info(&alias.to_uppercase()).unwrap().name,
                    canonical
                );
            }
        }
        assert!(registry.model_info("unknown-model").is_none());
    }

    #[test]
    fn inventory_serialization_preserves_existing_fields_and_embedding_categories() {
        let registry = ModelRegistry::new();
        for (name, category) in [
            (EMBEDDER_HASH_FNV1A_384, "StaticEmbedder"),
            (EMBEDDER_MINILM_L6_V2, "TransformerEmbedder"),
            (RERANKER_HASH, "Reranker"),
        ] {
            let value = serde_json::to_value(registry.model_info(name).unwrap()).unwrap();
            let keys: std::collections::HashSet<_> = value
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(
                keys,
                std::collections::HashSet::from([
                    "name",
                    "category",
                    "backend",
                    "supports_mrl",
                    "native_dims",
                    "size_mb",
                    "downloaded",
                    "available",
                ])
            );
            assert_eq!(value["category"], category);
            let decoded: ModelInfo = serde_json::from_value(value).unwrap();
            assert_eq!(decoded.name, name);
        }
    }

    #[test]
    fn test_embedder_by_name() {
        let registry = ModelRegistry::new();

        // Hash embedder should work
        let embedder = registry.embedder_by_name("hash");
        assert!(embedder.is_ok());
        let embedder = embedder.unwrap();
        assert_eq!(embedder.category(), ModelCategory::StaticEmbedder);

        // Unknown embedder should fail
        let unknown = registry.embedder_by_name("unknown-model-xyz");
        assert!(unknown.is_err());
    }

    #[test]
    fn test_reranker_by_name() {
        let registry = ModelRegistry::new();

        // "none" reranker should return None (no reranker)
        let none_reranker = registry.reranker_by_name("none");
        assert!(none_reranker.is_ok());
        assert!(none_reranker.unwrap().is_none());

        // Unknown reranker should fail
        let unknown = registry.reranker_by_name("unknown-reranker-xyz");
        assert!(unknown.is_err());
    }

    #[test]
    fn test_model_category_display() {
        assert_eq!(format!("{}", ModelCategory::StaticEmbedder), "static");
        assert_eq!(
            format!("{}", ModelCategory::TransformerEmbedder),
            "transformer"
        );
    }

    /// Test-only embedder that reports MRL support for validation testing.
    struct MockMrlEmbedder {
        dim: usize,
    }

    impl Embedder for MockMrlEmbedder {
        fn embed(&self, _text: &str) -> EmbedderResult<Vec<f32>> {
            Ok(vec![0.0; self.dim])
        }

        fn dimension(&self) -> usize {
            self.dim
        }

        fn id(&self) -> &'static str {
            "mock-mrl"
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn supports_mrl(&self) -> bool {
            true
        }
    }

    /// A bounded model that fails instead of silently truncating its input.
    struct WindowedMrlEmbedder;

    impl Embedder for WindowedMrlEmbedder {
        fn document_chunks(&self, text: &str) -> EmbedderResult<Vec<std::ops::Range<usize>>> {
            if text == "chunk-error" {
                return Err(EmbedderError::InvalidInput(
                    "fixture chunk error".to_string(),
                ));
            }
            crate::embedder::overlapping_chunks(text, |chunk| Ok(chunk.chars().count() <= 8))
        }

        fn embed(&self, text: &str) -> EmbedderResult<Vec<f32>> {
            if text.chars().count() > 8 {
                return Err(EmbedderError::InvalidInput(
                    "fixture token limit exceeded".to_string(),
                ));
            }
            let signal = if text.contains('Ω') { 1.0 } else { 0.0 };
            let mut vector = vec![signal, 1.0, 1.0, 1.0];
            crate::embedder::l2_normalize(&mut vector);
            Ok(vector)
        }

        fn dimension(&self) -> usize {
            4
        }

        fn id(&self) -> &'static str {
            "windowed-mrl"
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn supports_mrl(&self) -> bool {
            true
        }
    }

    #[test]
    fn mrl_truncation_keeps_single_and_batch_vectors_normalized() {
        let model = TruncateEmbedder::new(Box::new(WindowedMrlEmbedder), 2).unwrap();
        let texts = ["plain", "tail Ω"];
        let batch = model.embed_batch(&texts).unwrap();
        for (text, vector) in texts.into_iter().zip(batch) {
            assert_eq!(vector, model.embed(text).unwrap());
            assert_eq!(vector.len(), 2);
            assert!((crate::embedder::dot_product(&vector, &vector) - 1.0).abs() < 1e-6);
        }
        assert_eq!(model.embed("plain").unwrap(), vec![0.0, 1.0]);
        let truncated_zero = model.inner.truncate_embedding(&[0.0; 4], 2).unwrap();
        assert_eq!(truncated_zero, vec![0.0; 2]);
        assert!(model.inner.truncate_embedding(&[0.6, 0.8], 3).is_err());
    }

    #[test]
    fn mrl_document_indexing_preserves_model_windows_and_searchable_tails() -> anyhow::Result<()> {
        let storage = crate::Storage::open_memory()?;
        let model = TruncateEmbedder::new(Box::new(WindowedMrlEmbedder), 2)?;
        let text = format!("{}tail Ω", "α🦀 middle ".repeat(12));
        for kind in ["tweet", "dm"] {
            assert!(crate::document_needs_chunks(&model, "long", kind, &text)?);
            let count =
                crate::embed_document_chunks(&storage, &model, "long", kind, &text, "default")?;
            assert!(count > 1);
            crate::embed_document_chunks(&storage, &model, "plain", kind, "plain", "default")?;
        }
        let index = crate::vector::InMemoryVectorIndex::load_from_storage(&storage)?;
        let query = model.embed("Ω")?;
        for kind in ["tweet", "dm"] {
            let hits = index.search_top_k(&query, 2, Some(&[kind]));
            assert_eq!(hits.len(), 2);
            assert_eq!(hits[0].doc_id, "long");
            assert_eq!(hits[1].doc_id, "plain");
            assert!(hits[0].score > hits[1].score);
        }
        assert!(model.document_chunks("chunk-error").is_err());
        Ok(())
    }

    #[test]
    fn test_truncate_embedder_rejects_oversized_dimension() {
        let inner: Box<dyn Embedder> = Box::new(MockMrlEmbedder { dim: 384 });
        let result = TruncateEmbedder::new(inner, 999);
        let err = result.err().expect("should fail for oversized dimension");
        assert!(
            err.to_string().contains("target dimension 999"),
            "error should mention the invalid dimension: {err}"
        );
    }

    #[test]
    fn test_truncate_embedder_rejects_zero_dimension() {
        let inner: Box<dyn Embedder> = Box::new(MockMrlEmbedder { dim: 384 });
        let result = TruncateEmbedder::new(inner, 0);
        assert!(result.is_err());
    }

    #[test]
    fn test_truncate_embedder_accepts_valid_dimension() {
        let inner: Box<dyn Embedder> = Box::new(MockMrlEmbedder { dim: 384 });
        let result = TruncateEmbedder::new(inner, 128);
        assert!(result.is_ok());
        assert_eq!(result.unwrap().dimension(), 128);
    }

    #[test]
    fn test_truncate_embedder_accepts_native_dimension() {
        // target_dim == native_dim is handled by the registry (skips TruncateEmbedder),
        // but TruncateEmbedder::new should still accept it as valid.
        let inner: Box<dyn Embedder> = Box::new(MockMrlEmbedder { dim: 384 });
        let result = TruncateEmbedder::new(inner, 384);
        assert!(result.is_ok());
    }

    #[test]
    fn test_truncate_embedder_rejects_non_mrl_model() {
        use crate::hash_embedder::HashEmbedder;
        let inner: Box<dyn Embedder> = Box::new(HashEmbedder::new(384));
        let result = TruncateEmbedder::new(inner, 128);
        let err = result.err().expect("should fail for non-MRL model");
        assert!(err.to_string().contains("MRL"));
    }
}
