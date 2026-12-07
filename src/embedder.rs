//! Embedder trait and types for text embedding.
//!
//! Provides a common interface for converting text into dense vectors
//! for semantic similarity search.

use std::borrow::Cow;

use asupersync::Cx;
use frankensearch_core::{
    Embedder as FrankensearchEmbedder, ModelCategory as FrankensearchModelCategory, SearchError,
    SearchFuture, SearchResult as FrankensearchSearchResult,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Category of embedding model (for benchmark classification).
///
/// This distinguishes between fast static embedders (feature hashing, Model2Vec)
/// and slower but more capable transformer-based embedders (MiniLM, BGE, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelCategory {
    /// Static/hashing embedders: FNV-1a hash, Model2Vec, static-retrieval-mrl.
    /// Very fast (~0ms per embedding), no GPU required.
    StaticEmbedder,
    /// Transformer-based embedders: MiniLM, BGE, Nomic, Gemma (ONNX inference).
    /// Slower (~5-100ms per embedding) but more semantically aware.
    TransformerEmbedder,
}

impl std::fmt::Display for ModelCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StaticEmbedder => write!(f, "static"),
            Self::TransformerEmbedder => write!(f, "transformer"),
        }
    }
}

/// Errors that can occur during embedding operations.
#[derive(Debug, Error)]
pub enum EmbedderError {
    /// The embedder is not available (e.g., model files missing).
    #[error("embedder unavailable: {0}")]
    Unavailable(String),

    /// Failed to generate an embedding.
    #[error("embedding failed: {0}")]
    EmbeddingFailed(String),

    /// Invalid input provided to the embedder.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Internal error during embedding.
    #[error("internal error: {0}")]
    Internal(String),
}

/// Result type for embedder operations.
pub type EmbedderResult<T> = Result<T, EmbedderError>;

/// The retrieval role required by models trained with input instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EmbeddingPurpose {
    Query,
    Document,
}

/// Prepare exactly one model input without changing the archived text. Empty
/// inputs retain the raw embedder's validation, and models without retrieval
/// instructions borrow their original input unchanged.
pub(crate) fn embedding_input<'a>(
    model_name: &str,
    text: &'a str,
    purpose: EmbeddingPurpose,
) -> Cow<'a, str> {
    use crate::model_registry::{
        EMBEDDER_E5_SMALL, EMBEDDER_EMBEDDINGGEMMA_300M, EMBEDDER_NOMIC_V15, ModelRegistry,
    };

    if text.is_empty() {
        return Cow::Borrowed(text);
    }
    let prefix = match (ModelRegistry::canonical_embedder_name(model_name), purpose) {
        (Some(EMBEDDER_E5_SMALL), EmbeddingPurpose::Query) => "query: ",
        (Some(EMBEDDER_E5_SMALL), EmbeddingPurpose::Document) => "passage: ",
        (Some(EMBEDDER_NOMIC_V15), EmbeddingPurpose::Query) => "search_query: ",
        (Some(EMBEDDER_NOMIC_V15), EmbeddingPurpose::Document) => "search_document: ",
        (Some(EMBEDDER_EMBEDDINGGEMMA_300M), EmbeddingPurpose::Query) => {
            "task: search result | query: "
        }
        (Some(EMBEDDER_EMBEDDINGGEMMA_300M), EmbeddingPurpose::Document) => "title: none | text: ",
        _ => return Cow::Borrowed(text),
    };
    Cow::Owned(format!("{prefix}{text}"))
}

/// Split the complete original text into overlapping UTF-8 byte ranges.
/// Each window contains at most 800 characters and overlaps the next by 20%.
/// Transformer implementations additionally enforce their tokenizer's limit.
/// No markdown, code, URLs, or tail text is discarded.
pub(crate) fn overlapping_chunks(
    text: &str,
    fits: impl Fn(&str) -> EmbedderResult<bool>,
) -> EmbedderResult<Vec<std::ops::Range<usize>>> {
    let mut boundaries: Vec<usize> = text.char_indices().map(|(offset, _)| offset).collect();
    boundaries.push(text.len());
    let chars = boundaries.len() - 1;
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < chars {
        let mut end = (start + 800).min(chars);
        if !fits(&text[boundaries[start]..boundaries[end]])? {
            // Find a fitting prefix without ever relying on silent truncation.
            let mut low = start;
            let mut high = end;
            while low + 1 < high {
                let mid = low + (high - low) / 2;
                if fits(&text[boundaries[start]..boundaries[mid]])? {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            end = low;
            if end == start {
                return Err(EmbedderError::InvalidInput(
                    "a single character exceeds the embedding token budget".to_string(),
                ));
            }
        }
        chunks.push(boundaries[start]..boundaries[end]);
        if end == chars {
            break;
        }
        let overlap = (end - start) / 5;
        start = end - overlap;
    }
    Ok(chunks)
}

/// Budget the complete model input, including its document instruction, while
/// returning byte ranges into the original archived text.
pub(crate) fn document_chunks_with_prompt(
    text: &str,
    model_name: &str,
    fits: impl Fn(&str) -> EmbedderResult<bool>,
) -> EmbedderResult<Vec<std::ops::Range<usize>>> {
    overlapping_chunks(text, |chunk| {
        let input = embedding_input(model_name, chunk, EmbeddingPurpose::Document);
        fits(input.as_ref())
    })
}

/// Preserve every input byte while respecting both the inference window and
/// any smaller limit configured by the model's tokenizer. Count real tokens,
/// including special tokens, without allowing padding or truncation to hide
/// an oversized window.
pub(crate) fn token_limited_chunks(
    text: &str,
    mut tokenizer: tokenizers::Tokenizer,
    max_tokens: usize,
) -> EmbedderResult<Vec<std::ops::Range<usize>>> {
    let limit = tokenizer
        .get_truncation()
        .map_or(max_tokens, |params| params.max_length.min(max_tokens));
    tokenizer.with_truncation(None).map_err(|error| {
        EmbedderError::Internal(format!("cannot disable tokenizer truncation: {error}"))
    })?;
    tokenizer.with_padding(None);
    overlapping_chunks(text, |chunk| {
        let encoded = tokenizer.encode(chunk, true).map_err(|error| {
            EmbedderError::InvalidInput(format!("cannot tokenize document chunk: {error}"))
        })?;
        Ok(encoded.len() <= limit)
    })
}

/// Information about an embedder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedderInfo {
    /// Unique identifier for this embedder (e.g., "fnv1a-384", "minilm-384").
    pub id: String,
    /// Human-readable model name (registry key).
    pub model_name: String,
    /// Output dimension of embeddings.
    pub dimension: usize,
    /// Whether this is a semantic (ML-based) embedder.
    pub is_semantic: bool,
    /// Whether this embedder supports MRL truncation.
    pub supports_mrl: bool,
    /// Model category for benchmark classification.
    pub category: ModelCategory,
}

/// Intended use of an embedding in an asymmetric retrieval model.
#[derive(Clone, Copy, Debug)]
pub enum RetrievalRole {
    Document,
    Query,
}

/// Trait for text embedding implementations.
///
/// Embedders convert text into fixed-dimension dense vectors that can be
/// compared using cosine similarity (or dot product for normalized vectors).
///
/// # Implementations
///
/// - [`HashEmbedder`](crate::hash_embedder::HashEmbedder): Fast, deterministic
///   hash-based embeddings using FNV-1a. Always available, ~0ms per embedding.
///
/// - `FastEmbedder` (optional): ML-based semantic embeddings using `MiniLM`.
///   Requires model files, ~5ms per embedding.
pub trait Embedder: Send + Sync {
    /// Apply model-specific retrieval prompts, keeping raw batch inference available
    /// for callers (including the daemon) that already prepared their inputs.
    ///
    /// # Errors
    ///
    /// Returns the underlying model's inference error.
    fn embed_retrieval_batch(
        &self,
        role: RetrievalRole,
        texts: &[&str],
    ) -> EmbedderResult<Vec<Vec<f32>>> {
        match role {
            RetrievalRole::Document => self.embed_documents(texts),
            RetrievalRole::Query => self.embed_queries(texts),
        }
    }

    /// Full-document windows, expressed as byte ranges in the original text.
    /// Models with a token limit must override this to check every window.
    fn document_chunks(&self, text: &str) -> EmbedderResult<Vec<std::ops::Range<usize>>> {
        overlapping_chunks(text, |_| Ok(true))
    }

    /// Embed raw model input into a dense vector, without adding instructions.
    ///
    /// The returned vector is L2-normalized (unit length).
    ///
    /// # Errors
    ///
    /// Returns an error if the input is invalid or embedding fails.
    fn embed(&self, text: &str) -> EmbedderResult<Vec<f32>>;

    /// Embed multiple raw model inputs in a batch.
    ///
    /// Default implementation calls `embed` for each text.
    /// Implementations may override for better batching performance.
    ///
    /// # Errors
    ///
    /// Returns an error if any input is invalid or embedding fails.
    fn embed_batch(&self, texts: &[&str]) -> EmbedderResult<Vec<Vec<f32>>> {
        texts.iter().map(|t| self.embed(t)).collect()
    }

    /// Embed a search query with the instructions required by this model.
    ///
    /// # Errors
    ///
    /// Returns an error if the input is invalid or embedding fails.
    fn embed_query(&self, text: &str) -> EmbedderResult<Vec<f32>> {
        let input = embedding_input(self.model_name(), text, EmbeddingPurpose::Query);
        self.embed(input.as_ref())
    }

    /// Embed search queries in a batch with their model-specific instructions.
    ///
    /// # Errors
    ///
    /// Returns an error if any input is invalid or embedding fails.
    fn embed_queries(&self, texts: &[&str]) -> EmbedderResult<Vec<Vec<f32>>> {
        let inputs: Vec<_> = texts
            .iter()
            .map(|text| embedding_input(self.model_name(), text, EmbeddingPurpose::Query))
            .collect();
        let references: Vec<_> = inputs.iter().map(AsRef::as_ref).collect();
        self.embed_batch(&references)
    }

    /// Embed an archived document with the instructions required by this model.
    ///
    /// # Errors
    ///
    /// Returns an error if the input is invalid or embedding fails.
    fn embed_document(&self, text: &str) -> EmbedderResult<Vec<f32>> {
        let input = embedding_input(self.model_name(), text, EmbeddingPurpose::Document);
        self.embed(input.as_ref())
    }

    /// Embed document windows in a batch, preparing each model input once.
    ///
    /// # Errors
    ///
    /// Returns an error if any input is invalid or embedding fails.
    fn embed_documents(&self, texts: &[&str]) -> EmbedderResult<Vec<Vec<f32>>> {
        let inputs: Vec<_> = texts
            .iter()
            .map(|text| embedding_input(self.model_name(), text, EmbeddingPurpose::Document))
            .collect();
        let references: Vec<_> = inputs.iter().map(AsRef::as_ref).collect();
        self.embed_batch(&references)
    }

    /// Get the output dimension of embeddings.
    fn dimension(&self) -> usize;

    /// Get the unique identifier for this embedder.
    fn id(&self) -> &str;

    /// Human-readable model name (registry key).
    ///
    /// Defaults to `id()` if not overridden.
    fn model_name(&self) -> &str {
        self.id()
    }

    /// Check if this is a semantic (ML-based) embedder.
    ///
    /// Hash-based embedders return `false`, ML embedders return `true`.
    fn is_semantic(&self) -> bool;

    /// Get the model category for benchmark classification.
    ///
    /// Defaults to `TransformerEmbedder` for semantic models,
    /// `StaticEmbedder` for non-semantic models.
    fn category(&self) -> ModelCategory {
        if self.is_semantic() {
            ModelCategory::TransformerEmbedder
        } else {
            ModelCategory::StaticEmbedder
        }
    }

    /// Whether this model supports Matryoshka truncation.
    ///
    /// Defaults to `false`.
    fn supports_mrl(&self) -> bool {
        false
    }

    /// Truncate an embedding to a target dimension.
    ///
    /// By default, truncation is supported only when `supports_mrl()` is true.
    /// Re-normalize the retained coordinates so dot-product search continues
    /// to measure cosine similarity after reducing the dimension.
    fn truncate_embedding(&self, embedding: &[f32], target_dim: usize) -> EmbedderResult<Vec<f32>> {
        truncate_mrl_prefix(self.supports_mrl(), embedding, target_dim)
    }

    /// Truncate a batch of embeddings to a target dimension.
    fn truncate_batch(
        &self,
        embeddings: &[Vec<f32>],
        target_dim: usize,
    ) -> EmbedderResult<Vec<Vec<f32>>> {
        embeddings
            .iter()
            .map(|e| self.truncate_embedding(e, target_dim))
            .collect()
    }

    /// Get information about this embedder.
    fn info(&self) -> EmbedderInfo {
        EmbedderInfo {
            id: self.id().to_string(),
            model_name: self.model_name().to_string(),
            dimension: self.dimension(),
            is_semantic: self.is_semantic(),
            supports_mrl: self.supports_mrl(),
            category: self.category(),
        }
    }
}

/// Validate, take, and normalize the requested prefix of a Matryoshka embedding.
pub(crate) fn truncate_mrl_prefix(
    supported: bool,
    embedding: &[f32],
    target_dim: usize,
) -> EmbedderResult<Vec<f32>> {
    if !supported {
        return Err(EmbedderError::InvalidInput(
            "model does not support MRL truncation".to_string(),
        ));
    }
    if target_dim == 0 || target_dim > embedding.len() {
        return Err(EmbedderError::InvalidInput(format!(
            "invalid target_dim {target_dim} for embedding length {}",
            embedding.len()
        )));
    }
    let mut truncated = embedding[..target_dim].to_vec();
    l2_normalize(&mut truncated);
    Ok(truncated)
}

/// Normalize the model's full output before any optional MRL projection.
/// Nomic v1.5 uses LayerNorm before L2 normalization; its variance scale
/// cancels in the final L2 step, but every coordinate must first be centered.
pub(crate) fn normalize_embedding(model_name: &str, embedding: &mut [f32]) {
    if !embedding.is_empty()
        && crate::model_registry::ModelRegistry::canonical_embedder_name(model_name)
            == Some(crate::model_registry::EMBEDDER_NOMIC_V15)
    {
        #[allow(clippy::cast_precision_loss)]
        let mean = embedding.iter().sum::<f32>() / embedding.len() as f32;
        for value in embedding.iter_mut() {
            *value -= mean;
        }
    }
    l2_normalize(embedding);
}

/// L2-normalize a vector in place.
///
/// After normalization, the vector has unit length (L2 norm = 1.0).
/// This allows cosine similarity to be computed as a simple dot product.
#[inline]
pub fn l2_normalize(vec: &mut [f32]) {
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

/// Compute the dot product of two vectors.
///
/// For L2-normalized vectors, this equals cosine similarity.
#[inline]
#[must_use]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "vectors must have same dimension");
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Compute the dot product using SIMD (8 floats per iteration).
///
/// Falls back to scalar for remainder elements.
///
/// # Panics
///
/// Panics if the internal SIMD chunk conversion fails (should be unreachable
/// because chunks are always length 8).
#[inline]
#[must_use]
pub fn dot_product_simd(a: &[f32], b: &[f32]) -> f32 {
    use wide::f32x8;

    debug_assert_eq!(a.len(), b.len(), "vectors must have same dimension");

    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);
    let remainder_a = chunks_a.remainder();
    let remainder_b = chunks_b.remainder();

    let mut sum = f32x8::ZERO;
    for (ca, cb) in chunks_a.zip(chunks_b) {
        let arr_a: [f32; 8] = ca.try_into().unwrap();
        let arr_b: [f32; 8] = cb.try_into().unwrap();
        sum += f32x8::from(arr_a) * f32x8::from(arr_b);
    }

    let mut scalar_sum: f32 = sum.reduce_add();
    for (a, b) in remainder_a.iter().zip(remainder_b) {
        scalar_sum += a * b;
    }
    scalar_sum
}

fn map_embedder_error(model: &str, err: EmbedderError) -> SearchError {
    match err {
        EmbedderError::Unavailable(reason) => SearchError::EmbedderUnavailable {
            model: model.to_string(),
            reason,
        },
        EmbedderError::InvalidInput(value) => SearchError::InvalidConfig {
            field: "embedder_input".to_string(),
            value,
            reason: "invalid embedder input".to_string(),
        },
        other => SearchError::EmbeddingFailed {
            model: model.to_string(),
            source: Box::new(other),
        },
    }
}

const fn map_model_category(category: ModelCategory) -> FrankensearchModelCategory {
    match category {
        ModelCategory::StaticEmbedder => FrankensearchModelCategory::StaticEmbedder,
        ModelCategory::TransformerEmbedder => FrankensearchModelCategory::TransformerEmbedder,
    }
}

/// Adapter from xf's synchronous embedder trait to frankensearch's async trait.
pub struct FrankensearchEmbedderAdapter {
    inner: Box<dyn Embedder>,
    adapter_id: String,
}

impl FrankensearchEmbedderAdapter {
    #[must_use]
    pub fn new(inner: Box<dyn Embedder>) -> Self {
        let adapter_id = format!("xf-adapter::{}", inner.id());
        Self { inner, adapter_id }
    }

    #[must_use]
    pub fn into_inner(self) -> Box<dyn Embedder> {
        self.inner
    }
}

impl FrankensearchEmbedder for FrankensearchEmbedderAdapter {
    fn embed<'a>(&'a self, _cx: &'a Cx, text: &'a str) -> SearchFuture<'a, Vec<f32>> {
        Box::pin(async move {
            self.inner
                .embed(text)
                .map_err(|err| map_embedder_error(self.inner.model_name(), err))
        })
    }

    fn embed_batch<'a>(
        &'a self,
        _cx: &'a Cx,
        texts: &'a [&'a str],
    ) -> SearchFuture<'a, Vec<Vec<f32>>> {
        Box::pin(async move {
            self.inner
                .embed_batch(texts)
                .map_err(|err| map_embedder_error(self.inner.model_name(), err))
        })
    }

    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn id(&self) -> &str {
        &self.adapter_id
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn is_semantic(&self) -> bool {
        self.inner.is_semantic()
    }

    fn category(&self) -> FrankensearchModelCategory {
        map_model_category(self.inner.category())
    }

    fn supports_mrl(&self) -> bool {
        self.inner.supports_mrl()
    }

    fn truncate_embedding(
        &self,
        embedding: &[f32],
        target_dim: usize,
    ) -> FrankensearchSearchResult<Vec<f32>> {
        self.inner
            .truncate_embedding(embedding, target_dim)
            .map_err(|err| map_embedder_error(self.inner.model_name(), err))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct RecordingEmbedder<'a> {
        name: &'a str,
        mrl: bool,
        inputs: std::sync::Mutex<Vec<String>>,
    }

    impl Embedder for RecordingEmbedder<'_> {
        fn embed(&self, text: &str) -> EmbedderResult<Vec<f32>> {
            if text.is_empty() {
                return Err(EmbedderError::InvalidInput(
                    "empty fixture input".to_string(),
                ));
            }
            self.inputs.lock().unwrap().push(text.to_string());
            Ok(vec![1.0, 0.0])
        }

        fn dimension(&self) -> usize {
            2
        }

        fn id(&self) -> &str {
            self.name
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn supports_mrl(&self) -> bool {
            self.mrl
        }
    }

    #[test]
    fn retrieval_methods_prepare_unicode_inputs_and_preserve_raw_inference() {
        // A prefix appearing in archived content is content, not an instruction
        // supplied by our API. Keep it, along with every Unicode byte.
        let text = "query: café 中文 🦀\noriginal text";
        for (name, query_prefix, document_prefix) in [
            ("multilingual-e5-small", "query: ", "passage: "),
            ("INTFLOAT/MULTILINGUAL-E5-SMALL", "query: ", "passage: "),
            (
                "nomic-embed-text-v1.5",
                "search_query: ",
                "search_document: ",
            ),
            (
                "NOMIC-AI/NOMIC-EMBED-TEXT-V1.5",
                "search_query: ",
                "search_document: ",
            ),
            (
                "embeddinggemma-300m",
                "task: search result | query: ",
                "title: none | text: ",
            ),
            (
                "GOOGLE/EMBEDDINGGEMMA-300M",
                "task: search result | query: ",
                "title: none | text: ",
            ),
            ("all-MiniLM-L6-v2", "", ""),
            ("hash", "", ""),
            ("static-retrieval-mrl-en-v1", "", ""),
            ("minishlab/potion-retrieval-32M", "", ""),
        ] {
            let model = RecordingEmbedder {
                name,
                mrl: false,
                inputs: std::sync::Mutex::default(),
            };
            model.embed(text).unwrap();
            model.embed_batch(&[text]).unwrap();
            model.embed_query(text).unwrap();
            model.embed_queries(&[text, "second query"]).unwrap();
            model.embed_document(text).unwrap();
            model.embed_documents(&[text, "second document"]).unwrap();
            model
                .embed_retrieval_batch(RetrievalRole::Query, &[text])
                .unwrap();
            model
                .embed_retrieval_batch(RetrievalRole::Document, &[text])
                .unwrap();
            assert_eq!(
                *model.inputs.lock().unwrap(),
                [
                    text.to_string(),
                    text.to_string(),
                    format!("{query_prefix}{text}"),
                    format!("{query_prefix}{text}"),
                    format!("{query_prefix}second query"),
                    format!("{document_prefix}{text}"),
                    format!("{document_prefix}{text}"),
                    format!("{document_prefix}second document"),
                    format!("{query_prefix}{text}"),
                    format!("{document_prefix}{text}"),
                ],
                "incorrect raw inputs for {name}"
            );
            assert!(model.embed_query("").is_err());
            assert_eq!(model.embed_queries(&[]).unwrap(), [] as [Vec<f32>; 0]);
            assert!(model.embed_document("").is_err());
            assert_eq!(model.embed_documents(&[]).unwrap(), [] as [Vec<f32>; 0]);
            if query_prefix.is_empty() {
                assert!(matches!(
                    embedding_input(name, text, EmbeddingPurpose::Query),
                    Cow::Borrowed(_)
                ));
            }
        }
    }

    #[test]
    fn nomic_outputs_match_layer_norm_at_native_and_mrl_dimensions() {
        let raw = vec![1.0, 2.0, 3.0, 4.0];
        let mean = raw.iter().sum::<f32>() / 4.0;
        let variance = raw.iter().map(|value| (value - mean).powi(2)).sum::<f32>() / 4.0;
        let layer_normalized: Vec<_> = raw
            .iter()
            .map(|value| (value - mean) / (variance + 1e-5).sqrt())
            .collect();
        for name in ["nomic-embed-text-v1.5", "NOMIC-AI/NOMIC-EMBED-TEXT-V1.5"] {
            let model = RecordingEmbedder {
                name,
                mrl: true,
                inputs: std::sync::Mutex::default(),
            };
            // FastEmbed currently normalizes its output before returning it.
            // Both raw and pre-normalized outputs must produce the same space.
            for already_normalized in [false, true] {
                let mut input = raw.clone();
                if already_normalized {
                    l2_normalize(&mut input);
                }
                normalize_embedding(name, &mut input);
                let mut expected_native = layer_normalized.clone();
                l2_normalize(&mut expected_native);
                for (got, want) in input.iter().zip(&expected_native) {
                    assert!((got - want).abs() < 1e-6);
                }
                for target in [1, 2, 3, 4] {
                    let mut expected = layer_normalized[..target].to_vec();
                    l2_normalize(&mut expected);
                    let actual = model.truncate_embedding(&input, target).unwrap();
                    for (got, want) in actual.iter().zip(&expected) {
                        assert!((got - want).abs() < 1e-6, "{actual:?} != {expected:?}");
                    }
                }
                let actual = model.truncate_embedding(&input, 2).unwrap();
                assert!((actual[0] + 0.948_683_3).abs() < 1e-6);
                assert!((actual[1] + 0.316_227_76).abs() < 1e-6);
            }
        }

        let other = RecordingEmbedder {
            name: "static-retrieval-mrl-en-v1",
            mrl: true,
            inputs: std::sync::Mutex::default(),
        };
        let mut input = raw.clone();
        normalize_embedding(other.model_name(), &mut input);
        let mut expected_native = raw;
        l2_normalize(&mut expected_native);
        assert_eq!(input, expected_native);
        let mut expected = input[..2].to_vec();
        l2_normalize(&mut expected);
        assert_eq!(other.truncate_embedding(&input, 2).unwrap(), expected);
    }

    #[test]
    fn retrieval_document_chunks_budget_prefix_tokens_and_preserve_source_ranges() {
        use tokenizers::Tokenizer;
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;
        use tokenizers::processors::bert::BertProcessing;

        let vocabulary = [("[UNK]".to_string(), 0)].into_iter().collect();
        let model = WordLevel::builder()
            .vocab(vocabulary)
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
        tokenizer.with_post_processor(Some(BertProcessing::new(
            ("[SEP]".to_string(), 1),
            ("[CLS]".to_string(), 2),
        )));

        let short = "α 中文 rust";
        let text = format!("{}UNIQUE TAIL 🦀", "α 中文 rust code ".repeat(30));
        for (name, budget) in [
            ("multilingual-e5-small", 5),
            ("nomic-embed-text-v1.5", 5),
            ("embeddinggemma-300m", 8),
        ] {
            let fits = |input: &str| Ok(tokenizer.encode(input, true).unwrap().len() <= budget);
            assert_eq!(
                overlapping_chunks(short, fits).unwrap(),
                vec![0..short.len()]
            );
            // Three source tokens fit without a prompt, but the instruction
            // consumes more tokens and must force an earlier boundary.
            assert!(
                document_chunks_with_prompt(short, name, fits)
                    .unwrap()
                    .len()
                    > 1
            );
            let chunks = document_chunks_with_prompt(&text, name, fits).unwrap();
            assert_eq!(chunks.first().unwrap().start, 0);
            assert_eq!(chunks.last().unwrap().end, text.len());
            for range in &chunks {
                assert!(text.is_char_boundary(range.start) && text.is_char_boundary(range.end));
                let input = embedding_input(name, &text[range.clone()], EmbeddingPurpose::Document);
                assert!(tokenizer.encode(input.as_ref(), true).unwrap().len() <= budget);
            }
            for pair in chunks.windows(2) {
                assert!(pair[0].start < pair[1].start);
                assert!(pair[0].end >= pair[1].start);
                assert!(pair[0].end < pair[1].end);
            }
            assert!(text[chunks.last().unwrap().clone()].ends_with('🦀'));
            assert!(
                document_chunks_with_prompt("🦀", name, |input| {
                    Ok(tokenizer.encode(input, true).unwrap().len() <= 3)
                })
                .is_err()
            );
        }
    }

    #[test]
    fn token_chunks_obey_model_and_tokenizer_limits_without_losing_text() {
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;
        use tokenizers::processors::bert::BertProcessing;
        use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

        let vocabulary = [("[UNK]".to_string(), 0)].into_iter().collect();
        let model = WordLevel::builder()
            .vocab(vocabulary)
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
        tokenizer.with_post_processor(Some(BertProcessing::new(
            ("[SEP]".to_string(), 1),
            ("[CLS]".to_string(), 2),
        )));
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 6,
                ..TruncationParams::default()
            }))
            .unwrap();
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::Fixed(32),
            ..PaddingParams::default()
        }));

        let text = format!("{}UNIQUE TAIL 🦀", "α 中文 rust code ".repeat(70));
        let mut unbounded = tokenizer.clone();
        unbounded.with_truncation(None).unwrap();
        unbounded.with_padding(None);
        assert!(unbounded.encode(text.as_str(), true).unwrap().len() > 6);

        // Either the model or the tokenizer can impose the tighter limit.
        for (model_limit, expected_limit) in [(512, 6), (5, 5)] {
            let chunks = token_limited_chunks(&text, tokenizer.clone(), model_limit).unwrap();
            assert!(chunks.len() > 1);
            assert_eq!(chunks[0].start, 0);
            assert_eq!(chunks.last().unwrap().end, text.len());
            for range in &chunks {
                let chunk = &text[range.clone()];
                assert!(unbounded.encode(chunk, true).unwrap().len() <= expected_limit);
            }
            for pair in chunks.windows(2) {
                assert!(pair[0].start < pair[1].start);
                assert!(pair[0].end >= pair[1].start);
                assert!(pair[0].end < pair[1].end);
            }
            assert!(text[chunks.last().unwrap().clone()].ends_with("TAIL 🦀"));
        }

        // Counting chunks must leave inference settings untouched.
        assert_eq!(tokenizer.get_truncation().unwrap().max_length, 6);
        assert_eq!(tokenizer.encode("α", true).unwrap().len(), 32);
        assert!(token_limited_chunks("α", tokenizer.clone(), 2).is_err());
        assert!(token_limited_chunks("", tokenizer, 2).unwrap().is_empty());
    }

    #[test]
    fn chunks_preserve_every_byte_and_overlap_without_splitting_unicode() {
        let text = format!(
            "{}{}",
            "α🦀中文 code_with_marks **text**\n".repeat(200),
            "UNIQUE TAIL"
        );
        let chunks = overlapping_chunks(&text, |s| Ok(s.chars().count() <= 211)).unwrap();
        assert_eq!(chunks.first().unwrap().start, 0);
        assert_eq!(chunks.last().unwrap().end, text.len());
        for range in &chunks {
            assert!(text.is_char_boundary(range.start) && text.is_char_boundary(range.end));
            assert!(text[range.clone()].chars().count() <= 211);
        }
        for pair in chunks.windows(2) {
            assert!(pair[0].start < pair[1].start);
            assert!(pair[0].end > pair[1].start);
            assert!(pair[0].end < pair[1].end);
        }
        assert!(text[chunks.last().unwrap().clone()].ends_with("UNIQUE TAIL"));
        assert_eq!(overlapping_chunks("", |_| Ok(true)).unwrap().len(), 0);
        assert_eq!(overlapping_chunks("é", |_| Ok(true)).unwrap(), vec![0..2]);
        assert!(overlapping_chunks("x", |_| Ok(false)).is_err());
    }

    #[test]
    fn test_l2_normalize() {
        let mut vec = vec![3.0, 4.0];
        l2_normalize(&mut vec);

        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        assert!((vec[0] - 0.6).abs() < 1e-6);
        assert!((vec[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_l2_normalize_zero_vector() {
        let mut vec = vec![0.0, 0.0, 0.0];
        l2_normalize(&mut vec);
        // Should not panic, vector remains zero
        assert!(vec.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn test_dot_product() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        let result = dot_product(&a, &b);
        assert!((result - 32.0).abs() < 1e-6); // 1*4 + 2*5 + 3*6 = 32
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_dot_product_simd() {
        // Test with 16 elements (exactly 2 SIMD chunks)
        let a: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..16).map(|i| (i * 2) as f32).collect();

        let scalar = dot_product(&a, &b);
        let simd = dot_product_simd(&a, &b);

        assert!((scalar - simd).abs() < 1e-4);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_dot_product_simd_with_remainder() {
        // Test with 19 elements (2 chunks + 3 remainder)
        let a: Vec<f32> = (0..19).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..19).map(|i| (i + 1) as f32).collect();

        let scalar = dot_product(&a, &b);
        let simd = dot_product_simd(&a, &b);

        assert!((scalar - simd).abs() < 1e-4);
    }

    #[test]
    fn test_normalized_dot_is_cosine() {
        let mut a = vec![1.0, 2.0, 3.0];
        let mut b = vec![4.0, 5.0, 6.0];

        l2_normalize(&mut a);
        l2_normalize(&mut b);

        let cosine = dot_product(&a, &b);
        // Cosine similarity of [1,2,3] and [4,5,6] = 32 / (√14 * √77) ≈ 0.9746
        assert!((cosine - 0.9746).abs() < 0.001);
    }
}
