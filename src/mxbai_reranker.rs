//! Mixedbread AI mxbai-rerank-xsmall-v1 cross-encoder reranker via ONNX.
//!
//! Implements a ~100M parameter cross-encoder model for CPU-based reranking.
//! Slightly slower than FlashRank nano but offers better quality.
//!
//! # Model Source
//!
//! - <https://huggingface.co/mixedbread-ai/mxbai-rerank-xsmall-v1>
//! - License: Apache-2.0
//!
//! # Usage
//!
//! ```rust,ignore
//! let reranker = MxbaiReranker::load()?;
//! let scores = reranker.rerank("what is rust?", &["Rust is a language", "Python is cool"])?;
//! ```

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::TensorRef;
use tokenizers::{Encoding, Tokenizer};

use crate::reranker::passages::PassageTokenizer;

use crate::reranker::{Reranker, RerankerError, RerankerResult};

/// Model name constant.
pub const MODEL_NAME: &str = "mxbai-rerank-xsmall";

/// Default max sequence length for cross-encoder.
const MAX_SEQ_LEN: usize = 512;

/// Batch size for ONNX inference.
const BATCH_SIZE: usize = 16;

/// Required model files.
const REQUIRED_FILES: &[&str] = &["model.onnx", "tokenizer.json"];

/// Mixedbread AI mxbai-rerank-xsmall-v1 cross-encoder reranker.
///
/// Uses a distilled cross-encoder (~100M params) for quality/speed balance.
pub struct MxbaiReranker {
    session: Mutex<Session>,
    passages: PassageTokenizer,
    name: String,
    _model_dir: PathBuf,
}

impl MxbaiReranker {
    /// Load the model from a directory containing model files.
    ///
    /// # Errors
    ///
    /// Returns an error if the model files are missing or invalid.
    pub fn load_from_dir(model_dir: &Path) -> RerankerResult<Self> {
        // Validate required files
        for file in REQUIRED_FILES {
            let file_path = model_dir.join(file);
            if !file_path.exists() {
                return Err(RerankerError::Unavailable(format!(
                    "missing required model file: {}",
                    file_path.display()
                )));
            }
        }

        // Load tokenizer
        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| RerankerError::Internal(format!("failed to load tokenizer: {e}")))?;

        let passages = PassageTokenizer::new(tokenizer, MAX_SEQ_LEN)?;

        // Load ONNX model
        let model_path = model_dir.join("model.onnx");
        let session = Session::builder()
            .map_err(|e| RerankerError::Internal(format!("failed to create session builder: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| RerankerError::Internal(format!("failed to set optimization level: {e}")))?
            .with_intra_threads(rayon::current_num_threads())
            .map_err(|e| RerankerError::Internal(format!("failed to set thread count: {e}")))?
            .commit_from_file(&model_path)
            .map_err(|e| RerankerError::Internal(format!("failed to load ONNX model: {e}")))?;

        Ok(Self {
            session: Mutex::new(session),
            passages,
            name: MODEL_NAME.to_string(),
            _model_dir: model_dir.to_path_buf(),
        })
    }

    /// Try to load from standard model locations.
    ///
    /// Searches in order:
    /// 1. `~/.cache/xf/models/mxbai-rerank-xsmall`
    /// 2. `~/.local/share/xf/models/mxbai-rerank-xsmall`
    /// 3. `~/.cache/huggingface/hub/models--mixedbread-ai--mxbai-rerank-xsmall-v1`
    ///
    /// # Errors
    ///
    /// Returns an error if the model is not found in any location.
    pub fn load() -> RerankerResult<Self> {
        Self::load_from_dir(&Self::find_model_dir()?)
    }

    /// Check for complete local files without initializing native inference.
    #[must_use]
    pub fn is_available() -> bool {
        Self::find_model_dir().is_ok()
    }

    fn find_model_dir() -> RerankerResult<PathBuf> {
        let home = dirs::home_dir()
            .ok_or_else(|| RerankerError::Unavailable("cannot determine home directory".into()))?;

        let search_paths = [
            home.join(".cache/xf/models/mxbai-rerank-xsmall"),
            home.join(".local/share/xf/models/mxbai-rerank-xsmall"),
            home.join(
                ".cache/huggingface/hub/models--mixedbread-ai--mxbai-rerank-xsmall-v1/snapshots",
            ),
        ];

        for path in &search_paths {
            if path.exists() {
                // For HuggingFace hub, look for snapshot directory
                let model_dir = if path.ends_with("snapshots") {
                    find_latest_snapshot(path)?
                } else {
                    path.clone()
                };

                if has_required_files(&model_dir) {
                    return Ok(model_dir);
                }
            }
        }

        Err(RerankerError::Unavailable(format!(
            "mxbai-rerank-xsmall model not found in standard locations: {:?}",
            search_paths
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
        )))
    }

    /// Batch score multiple query-document pairs.
    #[allow(clippy::significant_drop_tightening)] // Session lock needed throughout inference
    #[allow(clippy::too_many_lines)] // Inference logic is self-contained
    fn score_batch(&self, pairs: &[Encoding]) -> RerankerResult<Vec<f32>> {
        let batch_size = pairs.len();
        let [input_ids, attention_mask, token_type_ids] = self.passages.inputs(pairs);

        // Run inference
        // ort rc.11 tightened Session::run to require &mut self.
        let mut session = self
            .session
            .lock()
            .map_err(|e| RerankerError::Internal(format!("session lock failed: {e}")))?;

        // ort 2.0.0-rc.11 migration: ort::inputs![] no longer returns a
        // Result and no longer auto-converts ndarray views. Each input
        // is wrapped in TensorRef; error propagation happens on the
        // inner `?` of from_array_view.
        let inputs = ort::inputs![
            "input_ids" => TensorRef::from_array_view(input_ids.view())
                .map_err(|e| RerankerError::Internal(format!("failed to wrap input_ids: {e}")))?,
            "attention_mask" => TensorRef::from_array_view(attention_mask.view())
                .map_err(|e| RerankerError::Internal(format!("failed to wrap attention_mask: {e}")))?,
            "token_type_ids" => TensorRef::from_array_view(token_type_ids.view())
                .map_err(|e| RerankerError::Internal(format!("failed to wrap token_type_ids: {e}")))?,
        ];

        let outputs = session
            .run(inputs)
            .map_err(|e| RerankerError::RerankFailed(format!("ONNX inference failed: {e}")))?;

        // Extract scores from output
        // mxbai outputs logits of shape (batch_size, 1) or (batch_size,).
        // ort rc.11 changed try_extract_tensor to return `(&Shape, &[f32])`
        // — the data slice is already flat and contiguous, no extraction step
        // needed. Try named outputs first, fall back to index-based access.
        let scores: Vec<f32> = if let Some(output) = outputs.get("logits") {
            let (_shape, data) = output
                .try_extract_tensor::<f32>()
                .map_err(|e| RerankerError::Internal(format!("failed to extract logits: {e}")))?;
            data.iter().take(batch_size).copied().collect()
        } else if let Some(output) = outputs.get("output") {
            let (_shape, data) = output
                .try_extract_tensor::<f32>()
                .map_err(|e| RerankerError::Internal(format!("failed to extract output: {e}")))?;
            data.iter().take(batch_size).copied().collect()
        } else if let Some(output) = outputs.get("sentence_embedding") {
            // Some models use different output names
            let (_shape, data) = output.try_extract_tensor::<f32>().map_err(|e| {
                RerankerError::Internal(format!("failed to extract sentence_embedding: {e}"))
            })?;
            data.iter().take(batch_size).copied().collect()
        } else {
            // Try first output by index
            #[allow(clippy::len_zero)] // SessionOutputs doesn't have is_empty()
            if outputs.len() > 0 {
                let output = &outputs[0];
                let (_shape, data) = output.try_extract_tensor::<f32>().map_err(|e| {
                    RerankerError::Internal(format!("failed to extract first output: {e}"))
                })?;
                data.iter().take(batch_size).copied().collect()
            } else {
                return Err(RerankerError::Internal("no output tensor found".into()));
            }
        };

        // Apply sigmoid for probability-like scores
        let scores: Vec<f32> = scores
            .into_iter()
            .map(|s| 1.0 / (1.0 + (-s).exp()))
            .collect();

        Ok(scores)
    }
}

impl Reranker for MxbaiReranker {
    fn rerank(&self, query: &str, documents: &[&str]) -> RerankerResult<Vec<f32>> {
        self.passages.score(query, documents, BATCH_SIZE, |pairs| {
            self.score_batch(pairs)
        })
    }

    fn model_name(&self) -> &str {
        &self.name
    }

    fn max_length(&self) -> usize {
        self.passages.max_length()
    }
}

/// Find the latest snapshot directory in a HuggingFace hub cache.
fn find_latest_snapshot(snapshots_dir: &Path) -> RerankerResult<PathBuf> {
    let mut entries: Vec<_> = std::fs::read_dir(snapshots_dir)
        .map_err(|e| RerankerError::Unavailable(format!("cannot read snapshots dir: {e}")))?
        .filter_map(Result::ok)
        .filter(|e| e.path().is_dir())
        .collect();

    entries.sort_by(|a, b| {
        b.metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .cmp(&a.metadata().ok().and_then(|m| m.modified().ok()))
    });

    entries
        .first()
        .map(std::fs::DirEntry::path)
        .ok_or_else(|| RerankerError::Unavailable("no snapshot found".into()))
}

/// Check if a directory has all required model files.
fn has_required_files(dir: &Path) -> bool {
    REQUIRED_FILES.iter().all(|file| {
        dir.join(file)
            .metadata()
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_name() {
        assert_eq!(MODEL_NAME, "mxbai-rerank-xsmall");
    }

    #[test]
    fn test_has_required_files_missing() {
        let temp = std::env::temp_dir().join("mxbai_test_empty");
        let _ = std::fs::create_dir_all(&temp);
        assert!(!has_required_files(&temp));
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn availability_requires_nonempty_regular_files() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("model.onnx"), b"weights").unwrap();
        assert!(!has_required_files(root.path()));
        std::fs::write(root.path().join("tokenizer.json"), b"").unwrap();
        assert!(!has_required_files(root.path()));
        std::fs::write(root.path().join("tokenizer.json"), b"{}").unwrap();
        assert!(has_required_files(root.path()));

        let directory = root.path().join("directory");
        std::fs::create_dir_all(directory.join("model.onnx")).unwrap();
        std::fs::write(directory.join("tokenizer.json"), b"{}").unwrap();
        assert!(!has_required_files(&directory));
    }

    #[test]
    fn test_batch_size() {
        assert_eq!(BATCH_SIZE, 16);
    }

    #[test]
    fn test_max_seq_len() {
        assert_eq!(MAX_SEQ_LEN, 512);
    }
}
