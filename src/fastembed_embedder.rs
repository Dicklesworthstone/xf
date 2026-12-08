//! ML-based semantic embedder using FastEmbed (MiniLM).
//!
//! This embedder uses the `all-MiniLM-L6-v2` sentence transformer model
//! to generate true semantic embeddings. Unlike the hash embedder,
//! semantically similar texts (e.g., "happy" and "joyful") will have
//! similar embedding vectors.
//!
//! # Model Requirements
//!
//! The model directory must contain:
//! - `model.onnx` - The ONNX model file
//! - `tokenizer.json` - Tokenizer configuration
//! - `config.json` - Model configuration
//! - `special_tokens_map.json` - Special tokens mapping
//! - `tokenizer_config.json` - Tokenizer settings
//!
//! # Performance
//!
//! - ~5ms per embedding on CPU
//! - Batching provides ~3x throughput improvement
//! - Thread-safe via internal Mutex

use std::borrow::Cow;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use fastembed::{
    EmbeddingModel, InitOptions, InitOptionsUserDefined, TextEmbedding, TokenizerFiles,
    UserDefinedEmbeddingModel,
};

use crate::embedder::{Embedder, EmbedderError, EmbedderResult, normalize_embedding};
use asupersync::Cx;
use asupersync::runtime::{Runtime, RuntimeBuilder};
use frankensearch_core::Embedder as FrankensearchEmbedder;
use frankensearch_embed::FastEmbedEmbedder as FsFastEmbedder;

/// Format an archive document for the selected model's retrieval task.
#[must_use]
pub fn prepare_document_text<'a>(model_name: &str, text: &'a str) -> Cow<'a, str> {
    crate::embedder::embedding_input(
        model_name,
        text,
        crate::embedder::EmbeddingPurpose::Document,
    )
}

/// Format a search query for the selected model's retrieval task.
#[must_use]
pub fn prepare_query_text<'a>(model_name: &str, text: &'a str) -> Cow<'a, str> {
    crate::embedder::embedding_input(model_name, text, crate::embedder::EmbeddingPurpose::Query)
}

fn truncate_transformer(
    _model_name: &str,
    supports_mrl: bool,
    vector: &[f32],
    dimension: usize,
) -> EmbedderResult<Vec<f32>> {
    // Full outputs already received their model-specific normalization. Every
    // MRL model needs the retained coordinates normalized again after slicing.
    crate::embedder::truncate_mrl_prefix(supports_mrl, vector, dimension)
}

/// Directory name where model files are stored.
const MODEL_DIR_NAME: &str = "all-MiniLM-L6-v2";

/// Unique identifier for this embedder.
const EMBEDDER_ID: &str = "minilm-384";

/// Output dimension of MiniLM embeddings.
pub const EMBEDDING_DIMENSION: usize = 384;

/// Required model files for validation.
const REQUIRED_FILES: &[&str] = &[
    "model.onnx",
    "tokenizer.json",
    "config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
];

/// Resolve the cache directory used for fastembed model downloads.
///
/// fastembed's own default is `.fastembed_cache` relative to the *current
/// working directory*, which means a model downloaded by `xf index --semantic`
/// in one directory is invisible to an `xf search` run elsewhere (and every
/// new cwd triggers a fresh ~90MB download). To keep index-time downloads and
/// search-time loads pointed at the same place:
///
/// 1. An explicit `FASTEMBED_CACHE_DIR` env var is respected as-is.
/// 2. An existing `.fastembed_cache` in the cwd is reused (back-compat with
///    caches downloaded by earlier xf versions).
/// 3. Otherwise a stable per-user location is used: `<cache_dir>/xf/fastembed`
///    (e.g. `~/.cache/xf/fastembed` on Linux).
#[must_use]
pub fn default_fastembed_cache_dir() -> std::path::PathBuf {
    if let Ok(dir) = std::env::var("FASTEMBED_CACHE_DIR") {
        if !dir.is_empty() {
            return std::path::PathBuf::from(dir);
        }
    }

    let local = std::path::Path::new(".fastembed_cache");
    if local.is_dir() {
        return local.to_path_buf();
    }

    dirs::cache_dir().map_or_else(
        || std::path::PathBuf::from(".fastembed_cache"),
        |p| p.join("xf").join("fastembed"),
    )
}

/// Whether a complete local installation is available for offline inference.
///
/// fastembed stores models in hf-hub layout: `models--<org>--<repo>` derived
/// from the model code (e.g. `Qdrant/all-MiniLM-L6-v2-onnx` →
/// `models--Qdrant--all-MiniLM-L6-v2-onnx`).
#[must_use]
pub fn fastembed_model_downloaded(model: &EmbeddingModel) -> bool {
    offline_model_directory(model, &effective_fastembed_cache_dir(None), minilm_roots()).is_ok()
}

fn minilm_roots() -> impl Iterator<Item = PathBuf> {
    [
        dirs::data_local_dir().map(|p| p.join("xf").join("models")),
        dirs::cache_dir().map(|p| p.join("fastembed")),
        Some(PathBuf::from("/usr/local/share/xf/models")),
    ]
    .into_iter()
    .flatten()
}

fn complete_minilm_directory(root: PathBuf) -> Option<PathBuf> {
    let directory = root.join(MODEL_DIR_NAME);
    REQUIRED_FILES
        .iter()
        .all(|file| {
            directory
                .join(file)
                .metadata()
                .is_ok_and(|meta| meta.is_file() && meta.len() > 0)
        })
        .then_some(directory)
}

/// Older MiniLM installations contain the same model and tokenizer files in
/// one flat directory. Never use them to satisfy a different model's request.
fn offline_model_directory(
    model: &EmbeddingModel,
    cache_dir: &Path,
    mut legacy_roots: impl Iterator<Item = PathBuf>,
) -> anyhow::Result<PathBuf> {
    match cached_model_snapshot(model, cache_dir) {
        Err(error) if matches!(model, EmbeddingModel::AllMiniLML6V2) => {
            legacy_roots.find_map(complete_minilm_directory).ok_or(error)
        }
        result => result,
    }
}

/// Match FastEmbed's `pull_from_hf`: HF_HOME overrides even an explicit cache
/// directory and names the cache itself, without an additional `hub` component.
fn effective_fastembed_cache_dir(cache_dir: Option<PathBuf>) -> PathBuf {
    std::env::var("HF_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| cache_dir.unwrap_or_else(default_fastembed_cache_dir))
}

/// Resolve one complete local Hugging Face snapshot. Capturing the reference
/// once prevents mixing tokenizer/model files if another process updates it.
/// No API client is constructed and incomplete downloads are never repaired here.
fn cached_model_snapshot(model: &EmbeddingModel, cache_dir: &Path) -> anyhow::Result<PathBuf> {
    let info = TextEmbedding::get_model_info(model)?;
    let repo = cache_dir.join(format!("models--{}", info.model_code.replace('/', "--")));
    let reference = repo.join("refs/main");
    let revision = std::fs::read_to_string(&reference)
        .map_err(|err| anyhow::anyhow!("cannot read {}: {err}", reference.display()))?;
    let revision = revision.trim();
    let mut components = Path::new(revision).components();
    anyhow::ensure!(
        matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none(),
        "invalid cached model revision in {}",
        reference.display()
    );
    let snapshot = repo.join("snapshots").join(revision);
    for filename in std::iter::once(info.model_file.as_str())
        .chain(info.additional_files.iter().map(String::as_str))
        .chain([
            "tokenizer.json",
            "config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ])
    {
        let path = snapshot.join(filename);
        anyhow::ensure!(
            path.metadata()
                .is_ok_and(|meta| meta.is_file() && meta.len() > 0),
            "cached model file is missing or empty: {}",
            path.display()
        );
    }
    Ok(snapshot)
}

fn cached_model_definition(
    model: &EmbeddingModel,
    cache_dir: &Path,
) -> anyhow::Result<UserDefinedEmbeddingModel> {
    let snapshot = offline_model_directory(model, cache_dir, minilm_roots())?;
    let info = TextEmbedding::get_model_info(model)?;
    let read = |filename: &str| {
        let path = snapshot.join(filename);
        std::fs::read(&path).map_err(|err| anyhow::anyhow!("cannot read {}: {err}", path.display()))
    };
    let tokenizer_files = TokenizerFiles {
        tokenizer_file: read("tokenizer.json")?,
        config_file: read("config.json")?,
        special_tokens_map_file: read("special_tokens_map.json")?,
        tokenizer_config_file: read("tokenizer_config.json")?,
    };
    let mut definition = UserDefinedEmbeddingModel::new(read(&info.model_file)?, tokenizer_files);
    // These must match TextEmbedding::try_new exactly: BGE uses CLS pooling,
    // MiniLM/E5/Nomic use mean pooling, and output selection is model-specific.
    definition.pooling = TextEmbedding::get_default_pooling_method(model);
    definition.quantization = TextEmbedding::get_quantization_mode(model);
    definition.output_key.clone_from(&info.output_key);
    let model_parent = Path::new(&info.model_file)
        .parent()
        .unwrap_or_else(|| Path::new(""));
    for filename in &info.additional_files {
        let relative = Path::new(filename).strip_prefix(model_parent)?;
        definition = definition
            .with_external_initializer(relative.to_string_lossy().into_owned(), read(filename)?);
    }
    Ok(definition)
}

/// ML-based semantic embedder using MiniLM.
pub struct FastEmbedder {
    backend: FastEmbedBackend,
    id: String,
    dimension: usize,
}

enum FastEmbedBackend {
    Frankensearch {
        runtime: Runtime,
        delegate: FsFastEmbedder,
    },
}

fn map_fs_error(context: &str, err: impl std::fmt::Display) -> EmbedderError {
    EmbedderError::EmbeddingFailed(format!("frankensearch fastembed {context} failed: {err}"))
}

/// Generic FastEmbed-based embedder for multiple models.
pub struct FastEmbedModelEmbedder {
    model: Mutex<TextEmbedding>,
    id: String,
    model_name: String,
    dimension: usize,
    supports_mrl: bool,
}

impl FastEmbedModelEmbedder {
    /// Load a complete cached model without any network access.
    ///
    /// Reads the same Hugging Face snapshot used by explicit model downloads.
    /// Missing, incomplete, or invalid model files fail without downloading.
    pub fn load_cached(
        model: EmbeddingModel,
        model_name: &str,
        cache_dir: Option<PathBuf>,
        supports_mrl: bool,
    ) -> EmbedderResult<Self> {
        let cache_dir = effective_fastembed_cache_dir(cache_dir);
        let unavailable = |err| {
            EmbedderError::Unavailable(format!(
                "Cached model '{model_name}' is unavailable: {err}. \
                 Search does not download models. Run \
                 'xf index <archive_path> --model {model_name} --sync-embeddings' \
                 to install it, or use '--mode lexical'."
            ))
        };
        let definition = cached_model_definition(&model, &cache_dir).map_err(unavailable)?;
        let embedding = TextEmbedding::try_new_from_user_defined(
            definition,
            InitOptionsUserDefined::from(InitOptions::new(model)),
        )
        .map_err(unavailable)?;
        Self::from_model(embedding, model_name, supports_mrl)
    }

    /// Load or download the specified FastEmbed model.
    ///
    /// # Errors
    ///
    /// Returns an error if the model cannot be loaded or downloaded.
    pub fn load_or_download(
        model: EmbeddingModel,
        model_name: &str,
        cache_dir: Option<std::path::PathBuf>,
        show_progress: bool,
        supports_mrl: bool,
    ) -> EmbedderResult<Self> {
        let mut init = InitOptions::new(model).with_show_download_progress(show_progress);
        if let Some(dir) = cache_dir {
            init = init.with_cache_dir(dir);
        }

        let embedding = TextEmbedding::try_new(init)
            .map_err(|e| EmbedderError::Internal(format!("failed to load FastEmbed model: {e}")))?;

        Self::from_model(embedding, model_name, supports_mrl)
    }

    fn from_model(
        mut embedding: TextEmbedding,
        model_name: &str,
        supports_mrl: bool,
    ) -> EmbedderResult<Self> {
        let dim = {
            // Probe a single embedding to derive dimension. fastembed 5.x
            // tightened embed() to take &mut self, so both the probe below
            // and the per-instance embed calls in embed()/embed_batch()
            // need mutable bindings.
            let probe = embedding
                .embed(vec!["dimension probe"], None)
                .map_err(|e| EmbedderError::EmbeddingFailed(format!("probe failed: {e}")))?;
            probe.first().map_or(0, Vec::len)
        };

        if dim == 0 {
            return Err(EmbedderError::Internal(
                "failed to determine embedding dimension".to_string(),
            ));
        }

        Ok(Self {
            model: Mutex::new(embedding),
            id: format!("fastembed-{model_name}"),
            model_name: model_name.to_string(),
            dimension: dim,
            supports_mrl,
        })
    }
}

impl FastEmbedder {
    /// Load the embedder from a model directory.
    ///
    /// The model directory should be a parent that contains a subdirectory
    /// named `all-MiniLM-L6-v2` with the required model files.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The model directory doesn't exist
    /// - Required files are missing
    /// - Model initialization fails
    pub fn load_from_dir(model_dir: &Path) -> EmbedderResult<Self> {
        let delegate = FsFastEmbedder::load_with_name(model_dir, MODEL_DIR_NAME)
            .map_err(|e| EmbedderError::Unavailable(e.to_string()))?;
        let runtime = RuntimeBuilder::current_thread()
            .build()
            .map_err(|e| EmbedderError::Internal(format!("runtime init failed: {e}")))?;
        let dimension = FrankensearchEmbedder::dimension(&delegate);

        Ok(Self {
            backend: FastEmbedBackend::Frankensearch { runtime, delegate },
            id: EMBEDDER_ID.to_string(),
            dimension,
        })
    }

    /// Try to load the embedder from standard locations.
    ///
    /// Checks in order:
    /// 1. `~/.local/share/xf/models`
    /// 2. `~/.cache/fastembed`
    /// 3. System data directory
    ///
    /// # Errors
    ///
    /// Returns an error if no valid model is found in any location.
    pub fn try_load() -> EmbedderResult<Self> {
        for candidate in minilm_roots() {
            if candidate.join(MODEL_DIR_NAME).exists() {
                if let Ok(embedder) = Self::load_from_dir(&candidate) {
                    return Ok(embedder);
                }
            }
        }

        Err(EmbedderError::Unavailable(
            "MiniLM model files not found in xf model directories (checked \
             ~/.local/share/xf/models, ~/.cache/fastembed, /usr/local/share/xf/models)"
                .to_string(),
        ))
    }

    /// Load the model, downloading it if necessary.
    ///
    /// This will automatically download the MiniLM model (~80MB) on first use
    /// if it's not already available. Download progress is shown when
    /// `show_progress` is true.
    ///
    /// # Errors
    ///
    /// Returns an error if the model cannot be loaded or downloaded.
    pub fn load_or_download(show_progress: bool) -> EmbedderResult<Self> {
        let _ = show_progress;

        // First try to load from existing locations
        if let Ok(embedder) = Self::try_load() {
            return Ok(embedder);
        }

        Err(EmbedderError::Unavailable(
            "MiniLM model files not found in xf model directories; place the model under \
             ~/.local/share/xf/models/all-MiniLM-L6-v2 or use the registry loader \
             (all-MiniLM-L6-v2), which downloads into the fastembed cache"
                .to_string(),
        ))
    }

    /// Check if the semantic model files are available in standard xf directories
    /// without loading the ONNX session into memory.
    #[must_use]
    pub fn is_available() -> bool {
        minilm_roots().find_map(complete_minilm_directory).is_some()
    }

    /// Get the expected model directory path.
    #[must_use]
    pub fn default_model_dir() -> std::path::PathBuf {
        dirs::data_local_dir()
            .unwrap_or_else(|| std::path::PathBuf::from("."))
            .join("xf")
            .join("models")
    }

    /// Get the model subdirectory name.
    #[must_use]
    pub const fn model_dir_name() -> &'static str {
        MODEL_DIR_NAME
    }
}

impl std::fmt::Debug for FastEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastEmbedder")
            .field("id", &self.id)
            .field("dimension", &self.dimension)
            .finish_non_exhaustive()
    }
}

impl Embedder for FastEmbedder {
    fn embed(&self, text: &str) -> EmbedderResult<Vec<f32>> {
        if text.is_empty() {
            return Err(EmbedderError::InvalidInput("empty text".to_string()));
        }

        let FastEmbedBackend::Frankensearch { runtime, delegate } = &self.backend;
        // `Cx::for_testing()` is a test-internals-only constructor and is not
        // available in a production feature set. `block_on` installs an ambient
        // Cx backed by this runtime's drivers, so take that one instead.
        runtime
            .block_on(async {
                let cx = Cx::current().expect("block_on installs an ambient Cx");
                delegate.embed(&cx, text).await
            })
            .map_err(|e| map_fs_error("embed", e))
    }

    fn embed_batch(&self, texts: &[&str]) -> EmbedderResult<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        // Filter empty texts but track their positions for reconstruction
        let (non_empty_indices, non_empty_texts): (Vec<_>, Vec<_>) = texts
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.is_empty())
            .map(|(i, t)| (i, *t))
            .unzip();

        if non_empty_texts.is_empty() {
            return Err(EmbedderError::InvalidInput(
                "all texts are empty".to_string(),
            ));
        }

        let FastEmbedBackend::Frankensearch { runtime, delegate } = &self.backend;
        let embeddings = runtime
            .block_on(async {
                let cx = Cx::current().expect("block_on installs an ambient Cx");
                delegate.embed_batch(&cx, &non_empty_texts).await
            })
            .map_err(|e| map_fs_error("embed_batch", e))?;

        // Reconstruct full result with empty slots for empty inputs
        let mut result = vec![Vec::new(); texts.len()];
        for (result_idx, embedding) in non_empty_indices.into_iter().zip(embeddings) {
            result[result_idx] = embedding;
        }

        // Fill empty slots with error indicators (zero vectors)
        // Callers should check for empty inputs before calling
        for (i, text) in texts.iter().enumerate() {
            if text.is_empty() && result[i].is_empty() {
                result[i] = vec![0.0; self.dimension];
            }
        }

        Ok(result)
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn model_name(&self) -> &str {
        MODEL_DIR_NAME
    }

    fn is_semantic(&self) -> bool {
        true // This IS a semantic embedder
    }
}

impl std::fmt::Debug for FastEmbedModelEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastEmbedModelEmbedder")
            .field("id", &self.id)
            .field("model_name", &self.model_name)
            .field("dimension", &self.dimension)
            .finish_non_exhaustive()
    }
}

impl Embedder for FastEmbedModelEmbedder {
    fn document_chunks(&self, text: &str) -> EmbedderResult<Vec<std::ops::Range<usize>>> {
        let model = self
            .model
            .lock()
            .map_err(|e| EmbedderError::Internal(format!("model lock poisoned: {e}")))?;
        let limit = model
            .tokenizer
            .get_truncation()
            .map_or(224, |p| p.max_length.min(224));
        let mut tokenizer = model.tokenizer.clone();
        drop(model);
        tokenizer.with_truncation(None).map_err(|e| {
            EmbedderError::Internal(format!("cannot disable tokenizer truncation: {e}"))
        })?;
        tokenizer.with_padding(None);
        crate::embedder::document_chunks_with_prompt(text, self.model_name(), |input| {
            let encoded = tokenizer.encode(input, true).map_err(|e| {
                EmbedderError::InvalidInput(format!("cannot tokenize document chunk: {e}"))
            })?;
            Ok(encoded.len() <= limit)
        })
    }

    fn embed(&self, text: &str) -> EmbedderResult<Vec<f32>> {
        if text.is_empty() {
            return Err(EmbedderError::InvalidInput("empty text".to_string()));
        }

        let embeddings = {
            let mut model = self
                .model
                .lock()
                .map_err(|e| EmbedderError::Internal(format!("model lock poisoned: {e}")))?;
            model
                .embed(vec![text], None)
                .map_err(|e| EmbedderError::EmbeddingFailed(format!("embedding failed: {e}")))?
        };

        let mut embedding = embeddings
            .into_iter()
            .next()
            .ok_or_else(|| EmbedderError::Internal("no embedding returned".to_string()))?;

        normalize_embedding(self.model_name(), &mut embedding);
        Ok(embedding)
    }

    fn embed_batch(&self, texts: &[&str]) -> EmbedderResult<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let (non_empty_indices, non_empty_texts): (Vec<_>, Vec<_>) = texts
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.is_empty())
            .map(|(i, t)| (i, *t))
            .unzip();

        if non_empty_texts.is_empty() {
            return Err(EmbedderError::InvalidInput(
                "all texts are empty".to_string(),
            ));
        }

        let mut embeddings = {
            let mut model = self
                .model
                .lock()
                .map_err(|e| EmbedderError::Internal(format!("model lock poisoned: {e}")))?;
            model.embed(non_empty_texts, None).map_err(|e| {
                EmbedderError::EmbeddingFailed(format!("batch embedding failed: {e}"))
            })?
        };

        for embedding in &mut embeddings {
            normalize_embedding(self.model_name(), embedding);
        }

        let mut result = vec![Vec::new(); texts.len()];
        for (result_idx, embedding) in non_empty_indices.into_iter().zip(embeddings) {
            result[result_idx] = embedding;
        }

        for (i, text) in texts.iter().enumerate() {
            if text.is_empty() && result[i].is_empty() {
                result[i] = vec![0.0; self.dimension];
            }
        }

        Ok(result)
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn is_semantic(&self) -> bool {
        true
    }

    fn truncate_embedding(&self, embedding: &[f32], target_dim: usize) -> EmbedderResult<Vec<f32>> {
        truncate_transformer(&self.model_name, self.supports_mrl, embedding, target_dim)
    }

    fn supports_mrl(&self) -> bool {
        self.supports_mrl
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma_retrieval_roles_and_reduced_dimensions() {
        let gemma = crate::model_registry::EMBEDDER_EMBEDDINGGEMMA_300M;
        assert_eq!(prepare_document_text(gemma, "星"), "title: none | text: 星");
        assert_eq!(
            prepare_query_text("google/EmbeddingGemma-300M", "星"),
            "task: search result | query: 星"
        );
        assert!(matches!(
            prepare_document_text("hash", "text"),
            Cow::Borrowed("text")
        ));
        assert!(matches!(prepare_query_text(gemma, ""), Cow::Borrowed("")));
        let full = [0.3, 0.4, 0.75_f32.sqrt()];
        let reduced = truncate_transformer(gemma, true, &full, 2).unwrap();
        assert!((reduced[0] - 0.6).abs() < 1e-6);
        assert!((reduced[1] - 0.8).abs() < 1e-6);
        assert!(truncate_transformer(gemma, true, &full, 4).is_err());
        assert_eq!(
            truncate_transformer(gemma, true, &[0.0; 3], 2).unwrap(),
            [0.0; 2]
        );
    }

    #[test]
    fn transformer_retrieval_helpers_share_prompts_and_normalized_mrl() {
        for (model, query_prefix, document_prefix) in [
            ("intfloat/multilingual-e5-small", "query: ", "passage: "),
            (
                "nomic-ai/nomic-embed-text-v1.5",
                "search_query: ",
                "search_document: ",
            ),
        ] {
            assert_eq!(prepare_query_text(model, "星"), format!("{query_prefix}星"));
            assert_eq!(
                prepare_document_text(model, "星"),
                format!("{document_prefix}星")
            );
        }
        let nomic = crate::model_registry::EMBEDDER_NOMIC_V15;
        let mut full = [1.0, 2.0, 3.0, 4.0];
        normalize_embedding(nomic, &mut full);
        let reduced = truncate_transformer(nomic, true, &full, 2).unwrap();
        assert!((reduced[0] + 0.948_683_3).abs() < 1e-6);
        assert!((reduced[1] + 0.316_227_76).abs() < 1e-6);
    }

    #[test]
    fn gemma_cache_requires_external_weights_and_preserves_output_selection() -> anyhow::Result<()>
    {
        let model = EmbeddingModel::EmbeddingGemma300M;
        let cache = tempfile::tempdir()?;
        let repo = cache
            .path()
            .join("models--onnx-community--embeddinggemma-300m-ONNX");
        let snapshot = repo.join("snapshots/test");
        std::fs::create_dir_all(snapshot.join("onnx"))?;
        std::fs::create_dir_all(repo.join("refs"))?;
        std::fs::write(repo.join("refs/main"), "test")?;
        for name in [
            "onnx/model.onnx",
            "tokenizer.json",
            "config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ] {
            std::fs::write(snapshot.join(name), name)?;
        }
        assert!(cached_model_snapshot(&model, cache.path()).is_err());
        std::fs::write(snapshot.join("onnx/model.onnx_data"), b"weights")?;
        let definition = cached_model_definition(&model, cache.path())?;
        assert_eq!(definition.pooling, Some(fastembed::Pooling::Mean));
        assert!(matches!(
            definition.output_key,
            Some(fastembed::OutputKey::ByName("sentence_embedding"))
        ));
        assert_eq!(definition.external_initializers.len(), 1);
        let external = &definition.external_initializers[0];
        assert_eq!(external.file_name, "model.onnx_data");
        assert_eq!(external.buffer, b"weights");
        Ok(())
    }

    #[test]
    fn cached_snapshot_requires_complete_selected_revision() -> anyhow::Result<()> {
        let cache = tempfile::tempdir()?;
        let repo = cache.path().join("models--Qdrant--all-MiniLM-L6-v2-onnx");
        let snapshot = repo.join("snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
        std::fs::create_dir_all(&snapshot)?;
        std::fs::create_dir_all(repo.join("refs"))?;
        let model = EmbeddingModel::AllMiniLML6V2;

        // A repository directory or an unreferenced snapshot is not a model.
        assert!(cached_model_snapshot(&model, cache.path()).is_err());
        std::fs::write(
            repo.join("refs/main"),
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
        )?;
        for filename in REQUIRED_FILES {
            assert!(cached_model_snapshot(&model, cache.path()).is_err());
            std::fs::write(snapshot.join(filename), filename)?;
        }
        assert_eq!(cached_model_snapshot(&model, cache.path())?, snapshot);

        // Partial download placeholders do not count as installed files.
        std::fs::write(snapshot.join("tokenizer.json"), "")?;
        assert!(cached_model_snapshot(&model, cache.path()).is_err());
        std::fs::write(snapshot.join("tokenizer.json"), "tokenizer.json")?;

        // Do not scan another revision or follow a malformed reference.
        for revision in ["bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "../outside", ""] {
            std::fs::write(repo.join("refs/main"), revision)?;
            assert!(cached_model_snapshot(&model, cache.path()).is_err());
        }
        Ok(())
    }

    #[test]
    fn offline_minilm_resolves_complete_legacy_installation() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().join("xf/models");
        let flat = root.join(MODEL_DIR_NAME);
        let cache = tmp.path().join("hf");
        let resolve = |model: &EmbeddingModel| {
            offline_model_directory(model, &cache, std::iter::once(root.clone()))
        };
        let model = EmbeddingModel::AllMiniLML6V2;
        std::fs::create_dir_all(&flat)?;
        for name in REQUIRED_FILES {
            std::fs::write(flat.join(name), name.as_bytes())?;
        }
        std::fs::write(flat.join("model.onnx"), b"")?;
        assert!(resolve(&model).is_err());
        std::fs::write(flat.join("model.onnx"), b"legacy model")?;
        assert_eq!(resolve(&model)?, flat);
        assert!(resolve(&EmbeddingModel::BGESmallENV15).is_err());

        let repo = cache.join("models--Qdrant--all-MiniLM-L6-v2-onnx");
        let snapshot = repo.join("snapshots/revision");
        std::fs::create_dir_all(&snapshot)?;
        std::fs::create_dir_all(repo.join("refs"))?;
        std::fs::write(repo.join("refs/main"), "revision")?;
        for name in REQUIRED_FILES {
            std::fs::write(snapshot.join(name), name.as_bytes())?;
        }
        assert_eq!(resolve(&model)?, snapshot);
        Ok(())
    }

    #[test]
    fn cached_definitions_preserve_builtin_pooling_and_model_files() -> anyhow::Result<()> {
        for (model, folder, model_file, pooling) in [
            (
                EmbeddingModel::AllMiniLML6V2,
                "Qdrant--all-MiniLM-L6-v2-onnx",
                "model.onnx",
                fastembed::Pooling::Mean,
            ),
            (
                EmbeddingModel::BGESmallENV15,
                "Xenova--bge-small-en-v1.5",
                "onnx/model.onnx",
                fastembed::Pooling::Cls,
            ),
            (
                EmbeddingModel::NomicEmbedTextV15,
                "nomic-ai--nomic-embed-text-v1.5",
                "onnx/model.onnx",
                fastembed::Pooling::Mean,
            ),
            (
                EmbeddingModel::MultilingualE5Small,
                "intfloat--multilingual-e5-small",
                "onnx/model.onnx",
                fastembed::Pooling::Mean,
            ),
        ] {
            let cache = tempfile::tempdir()?;
            let repo = cache.path().join(format!("models--{folder}"));
            let snapshot = repo.join("snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
            std::fs::create_dir_all(snapshot.join("onnx"))?;
            std::fs::create_dir_all(repo.join("refs"))?;
            std::fs::write(
                repo.join("refs/main"),
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            )?;
            for filename in [
                model_file,
                "tokenizer.json",
                "config.json",
                "special_tokens_map.json",
                "tokenizer_config.json",
            ] {
                std::fs::write(snapshot.join(filename), filename)?;
            }

            let definition = cached_model_definition(&model, cache.path())?;
            assert_eq!(definition.onnx_file, model_file.as_bytes());
            assert_eq!(definition.tokenizer_files.tokenizer_file, b"tokenizer.json");
            assert_eq!(definition.tokenizer_files.config_file, b"config.json");
            assert_eq!(
                definition.tokenizer_files.special_tokens_map_file,
                b"special_tokens_map.json"
            );
            assert_eq!(
                definition.tokenizer_files.tokenizer_config_file,
                b"tokenizer_config.json"
            );
            assert_eq!(definition.pooling, Some(pooling));
            assert_eq!(definition.quantization, fastembed::QuantizationMode::None);
            assert!(definition.output_key.is_none());
            assert!(definition.external_initializers.is_empty());
        }
        Ok(())
    }

    #[test]
    fn test_embedder_id() {
        // Just test constants are correct
        assert_eq!(EMBEDDER_ID, "minilm-384");
        assert_eq!(EMBEDDING_DIMENSION, 384);
        assert_eq!(MODEL_DIR_NAME, "all-MiniLM-L6-v2");
    }

    #[test]
    fn test_required_files() {
        assert!(REQUIRED_FILES.contains(&"model.onnx"));
        assert!(REQUIRED_FILES.contains(&"tokenizer.json"));
    }

    #[test]
    fn test_default_model_dir() {
        let dir = FastEmbedder::default_model_dir();
        assert!(dir.to_string_lossy().contains("xf"));
    }

    #[test]
    fn test_minilm_baseline_constants() {
        // MiniLM baseline should have fixed characteristics
        // This is used as the reference point for all model comparisons

        // Fixed 384-dimensional output (no MRL support)
        assert_eq!(EMBEDDING_DIMENSION, 384);

        // Model identifier matches sentence-transformers convention
        assert!(MODEL_DIR_NAME.contains("MiniLM"));

        // Required files for ONNX inference
        assert_eq!(REQUIRED_FILES.len(), 5);
        assert!(REQUIRED_FILES.contains(&"model.onnx"));
        assert!(REQUIRED_FILES.contains(&"tokenizer.json"));
        assert!(REQUIRED_FILES.contains(&"config.json"));
        assert!(REQUIRED_FILES.contains(&"special_tokens_map.json"));
        assert!(REQUIRED_FILES.contains(&"tokenizer_config.json"));
    }

    #[test]
    fn test_embedder_id_format() {
        // ID format: "minilm-{dimension}"
        assert!(EMBEDDER_ID.starts_with("minilm-"));
        let dim_str = EMBEDDER_ID.strip_prefix("minilm-").unwrap();
        let dim: usize = dim_str.parse().unwrap();
        assert_eq!(dim, EMBEDDING_DIMENSION);
    }

    #[test]
    fn test_model_dir_name_convention() {
        // Should match HuggingFace model ID convention
        // all-MiniLM-L6-v2 = all layers, MiniLM architecture, 6 layers, version 2
        assert!(MODEL_DIR_NAME.starts_with("all-"));
        assert!(MODEL_DIR_NAME.contains("MiniLM"));
        assert!(MODEL_DIR_NAME.contains("L6")); // 6 transformer layers
        assert!(MODEL_DIR_NAME.ends_with("v2")); // Version 2
    }

    // Integration tests require actual model files
    #[test]
    #[ignore = "requires model files"]
    fn test_embed_semantic_similarity() {
        use crate::embedder::dot_product;

        let embedder = FastEmbedder::try_load().expect("model not available");

        let happy = embedder.embed("I am very happy today").unwrap();
        let joyful = embedder.embed("I am feeling joyful").unwrap();
        let sad = embedder.embed("I am feeling very sad").unwrap();

        let sim_happy_joyful = dot_product(&happy, &joyful);
        let sim_happy_sad = dot_product(&happy, &sad);

        // "happy" should be more similar to "joyful" than to "sad"
        assert!(
            sim_happy_joyful > sim_happy_sad,
            "semantic similarity failed: happy-joyful={sim_happy_joyful}, happy-sad={sim_happy_sad}"
        );
    }

    #[test]
    #[ignore = "requires model files"]
    fn test_minilm_output_dimensions() {
        let embedder = FastEmbedder::try_load().expect("model not available");

        // Dimension should always be 384 (no MRL support)
        assert_eq!(embedder.dimension(), 384);

        // Embed a test text and verify output dimension
        let embedding = embedder.embed("test text").unwrap();
        assert_eq!(embedding.len(), 384);
    }

    #[test]
    #[ignore = "requires model files"]
    fn test_minilm_l2_normalization() {
        let embedder = FastEmbedder::try_load().expect("model not available");

        let embedding = embedder.embed("any text").unwrap();

        // L2 norm should be approximately 1.0 (unit vector)
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-5,
            "embedding not normalized: L2 norm = {norm}"
        );
    }

    #[test]
    #[ignore = "requires model files"]
    fn test_minilm_batch_matches_individual() {
        let embedder = FastEmbedder::try_load().expect("model not available");

        let texts = ["first text", "second text", "third text"];

        // Embed individually
        let individual: Vec<Vec<f32>> = texts.iter().map(|t| embedder.embed(t).unwrap()).collect();

        // Embed as batch
        let batch = embedder.embed_batch(&texts).unwrap();

        // Results should match
        assert_eq!(individual.len(), batch.len());
        for (i, (ind, bat)) in individual.iter().zip(batch.iter()).enumerate() {
            assert_eq!(ind.len(), bat.len(), "dimension mismatch at index {i}");
            for (a, b) in ind.iter().zip(bat.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "value mismatch at index {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires model files"]
    fn test_minilm_is_semantic() {
        let embedder = FastEmbedder::try_load().expect("model not available");

        // MiniLM is a semantic embedder (not a hash-based one)
        assert!(embedder.is_semantic());
    }
}
