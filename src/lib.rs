//! xf - Ultra-fast X data archive search
//!
//! This library provides the core functionality for indexing and searching
//! X data archives exported from x.com.
//!
//! # Modules
//!
//! - [`cli`] - Command-line interface definitions
//! - [`error`] - Custom error types with rich context
//! - [`model`] - Data models for X archive data
//! - [`parser`] - Archive parsing and data extraction
//! - [`search`] - Tantivy-based full-text search engine
//! - [`storage`] - `SQLite` storage layer

pub mod benchmark;
pub mod canonicalize;
pub mod cli;
pub mod completions;
pub mod config;
pub mod daemon;
pub mod date_parser;
pub mod doctor;
pub mod embedder;
pub mod embedder_resolution;
pub mod error;
pub mod fastembed_embedder;
pub mod flashrank_reranker;
pub mod hash_embedder;
pub mod hybrid;
pub mod list_tables;
pub mod logging;
pub mod messages;
pub mod model;
pub mod model2vec_embedder;
pub mod model_registry;
pub mod mxbai_reranker;
pub mod output;
pub mod parser;
pub mod perf;
pub mod progress;
pub mod quality_deadline;
pub mod repl;
pub mod rerank_step;
pub mod reranker;
pub mod robot_docs;
pub mod search;
pub mod search_results;
pub mod static_mrl_embedder;
pub mod stats_analytics;
pub mod stats_dashboard;
pub mod storage;
pub mod theme;
pub mod tweet_card;
pub mod tweet_filters;
pub mod vector;

pub use cli::*;
pub use error::{
    Result, ResultExt, VALID_CONFIG_KEYS, VALID_DATA_TYPES, VALID_OUTPUT_FIELDS, XfError,
    find_closest_match, format_did_you_mean, format_error, format_unknown_value_error,
};
pub use model::*;
pub use parser::ArchiveParser;
pub use search::SearchEngine;
pub use storage::Storage;

use chrono::{DateTime, Datelike, Utc};

/// Default database filename
pub const DEFAULT_DB_NAME: &str = "xf.db";

/// Default index directory name
pub const DEFAULT_INDEX_DIR: &str = "xf_index";

/// Default archive path - if user extracts to this location, xf works without arguments
pub const DEFAULT_ARCHIVE_PATH: &str = "/data/projects/my_twitter_data";

/// Standard width for content dividers in CLI output
pub const CONTENT_DIVIDER_WIDTH: usize = 60;

/// Standard width for major header dividers in CLI output
pub const HEADER_DIVIDER_WIDTH: usize = 70;

const BYTES_PER_KB: u64 = 1024;
const BYTES_PER_MB: u64 = 1024 * 1024;
const BYTES_PER_GB: u64 = 1024 * 1024 * 1024;

/// Get the default data directory for xf
#[must_use]
pub fn default_data_dir() -> std::path::PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join("xf")
}

/// Get the default database path
#[must_use]
pub fn default_db_path() -> std::path::PathBuf {
    default_data_dir().join(DEFAULT_DB_NAME)
}

/// Get the default index path
#[must_use]
pub fn default_index_path() -> std::path::PathBuf {
    default_data_dir().join(DEFAULT_INDEX_DIR)
}

/// Format an integer with thousands separators.
#[must_use]
pub fn format_number(value: i64) -> String {
    let abs = value.unsigned_abs().to_string();
    let mut out = String::with_capacity(abs.len() + abs.len() / 3);

    for (idx, ch) in abs.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }

    let mut formatted: String = out.chars().rev().collect();
    if value < 0 {
        formatted.insert(0, '-');
    }
    formatted
}

/// Format an unsigned integer with thousands separators.
#[must_use]
pub fn format_number_u64(value: u64) -> String {
    let mut out = String::with_capacity(24);

    for (idx, ch) in value.to_string().chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }

    out.chars().rev().collect()
}

/// Format a usize with thousands separators.
#[must_use]
pub fn format_number_usize(value: usize) -> String {
    format_number_u64(u64::try_from(value).unwrap_or(u64::MAX))
}

/// Format a datetime as a human-friendly relative string.
///
/// Uses smart thresholds for readability:
/// - < 1 minute: "just now"
/// - < 1 hour: "Nm ago"
/// - < 24 hours: "Nh ago"
/// - < 7 days: "Nd ago"
/// - Same calendar year: "Mon D"
/// - Different year: "Mon D, YYYY"
#[must_use]
pub fn format_relative_date(dt: DateTime<Utc>) -> String {
    format_relative_date_with_base(dt, Utc::now())
}

/// Format a datetime relative to a fixed base time (useful for tests).
#[must_use]
pub fn format_relative_date_with_base(dt: DateTime<Utc>, now: DateTime<Utc>) -> String {
    let duration = now.signed_duration_since(dt);

    // Handle future dates (shouldn't happen, but be safe)
    if duration.num_seconds() < 0 {
        return dt.format("%b %d, %Y").to_string();
    }

    let seconds = duration.num_seconds();
    let minutes = duration.num_minutes();
    let hours = duration.num_hours();
    let days = duration.num_days();

    if seconds < 60 {
        "just now".to_string()
    } else if minutes < 60 {
        format!("{minutes}m ago")
    } else if hours < 24 {
        format!("{hours}h ago")
    } else if days < 7 {
        format!("{days}d ago")
    } else if dt.year() == now.year() {
        // Same calendar year: "Jan 15"
        dt.format("%b %d").to_string()
    } else {
        // Different year: "Jan 15, 2023"
        dt.format("%b %d, %Y").to_string()
    }
}

/// Format an optional datetime with human-friendly output.
#[must_use]
pub fn format_optional_date(value: Option<DateTime<Utc>>) -> String {
    value.map_or_else(|| "unknown".to_string(), format_relative_date)
}

/// Format a duration into a short human-friendly string.
#[must_use]
pub fn format_duration(duration: std::time::Duration) -> String {
    let secs = duration.as_secs();
    if secs == 0 {
        let ms = duration.as_secs_f64() * 1000.0;
        return format!("{ms:.1}ms");
    }
    if secs < 60 {
        return format!("{:.2}s", duration.as_secs_f64());
    }
    if secs < 3600 {
        let minutes = secs / 60;
        let seconds = secs % 60;
        return format!("{minutes}m {seconds:02}s");
    }
    let hours = secs / 3600;
    let minutes = (secs % 3600) / 60;
    format!("{hours}h {minutes:02}m")
}

/// Generate embeddings for all documents in the archive.
///
/// This function creates embeddings for tweets, likes, DMs, and Grok messages
/// using the hash-based embedder, storing them in the `SQLite` embeddings table.
///
/// # Errors
///
/// Returns an error if any storage query fails or if embedding generation
/// encounters an unexpected failure.
///
/// # Panics
///
/// Panics only if the progress bar template is invalid (a programming error).
/// Configuration for embedding generation.
#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    /// Show progress bar during embedding generation.
    pub show_progress: bool,
    /// Use semantic (ML-based) embeddings instead of hash embeddings.
    /// When true, uses FastEmbed with MiniLM model for true semantic similarity.
    /// When false, uses hash-based embeddings (faster but lexical, not semantic).
    pub use_semantic: bool,
    /// Optional embedder model name (registry key).
    pub model: Option<String>,
    /// Optional MRL dimension override.
    pub dimensions: Option<usize>,
    /// Enable two-tier embedding generation (fast + quality models).
    pub two_tier: bool,
    /// Fast model name for two-tier mode.
    pub fast_model: Option<String>,
    /// Quality model name for two-tier mode.
    pub quality_model: Option<String>,
}

/// Validate a dimension override for CLI or daemon indexing.
///
/// # Errors
/// Returns an error if the requested width is outside the supported indexing choices.
pub fn validate_index_dimensions(dims: usize) -> Result<()> {
    match dims {
        128 | 256 | 512 | 768 | 1024 => Ok(()),
        _ => Err(
            anyhow::anyhow!("MRL dimensions must be 128, 256, 512, 768, or 1024; got {dims}")
                .into(),
        ),
    }
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            show_progress: true,
            use_semantic: false,
            model: None,
            dimensions: None,
            two_tier: false,
            fast_model: None,
            quality_model: None,
        }
    }
}

impl EmbeddingConfig {
    /// Resolve indexing options with CLI values taking precedence over config/env.
    ///
    /// A tier-specific model requests two-tier indexing. The other tier uses its
    /// configured model or the usual hash/MiniLM default. A single-model override
    /// cannot select two different embedding slots.
    ///
    /// # Errors
    /// Rejects ambiguous model choices, unknown or unsupported models, and
    /// incompatible dimensions before any model is loaded or archive is modified.
    pub fn resolve(mut self, semantic: &crate::config::SemanticConfig) -> Result<Self> {
        use crate::model_registry::{EMBEDDER_HASH_FNV1A_384, EMBEDDER_MINILM_L6_V2};

        self.two_tier |= self.fast_model.is_some() || self.quality_model.is_some();
        if self.two_tier && self.model.is_some() {
            return Err(anyhow::anyhow!(
                "--model selects a single embedding pass; use --fast-model and --quality-model with --two-tier"
            ).into());
        }
        self.dimensions = semantic.effective_dimensions(self.dimensions);
        if self.two_tier {
            let fast = self
                .fast_model
                .as_deref()
                .or(semantic.two_tier.fast_model.as_deref())
                .unwrap_or(EMBEDDER_HASH_FNV1A_384);
            let quality = self
                .quality_model
                .as_deref()
                .or(semantic.two_tier.quality_model.as_deref())
                .unwrap_or(EMBEDDER_MINILM_L6_V2);
            let fast = validate_embedding_model("fast", fast, self.dimensions)?;
            let quality = validate_embedding_model("quality", quality, self.dimensions)?;
            self.fast_model = Some(fast.to_string());
            self.quality_model = Some(quality.to_string());
        } else {
            self.model = semantic
                .effective_model(self.model.as_deref())
                .map(str::to_string);
            let name = target_embedding_model_name(&self);
            let name = validate_embedding_model("default", &name, self.dimensions)?;
            self.model = Some(name.to_string());
            self.use_semantic = name != EMBEDDER_HASH_FNV1A_384;
        }
        Ok(self)
    }

    /// Validate every embedding pass without loading or downloading models.
    ///
    /// # Errors
    /// Rejects ignored options, unsupported models, or incompatible dimensions.
    pub fn validate(&self) -> Result<()> {
        use crate::model_registry::{EMBEDDER_HASH_FNV1A_384, EMBEDDER_MINILM_L6_V2};

        if self.two_tier {
            if self.model.is_some() {
                return Err(anyhow::anyhow!(
                    "--model selects a single embedding pass; use --fast-model and --quality-model with --two-tier"
                ).into());
            }
            validate_embedding_model(
                "fast",
                self.fast_model
                    .as_deref()
                    .unwrap_or(EMBEDDER_HASH_FNV1A_384),
                self.dimensions,
            )?;
            validate_embedding_model(
                "quality",
                self.quality_model
                    .as_deref()
                    .unwrap_or(EMBEDDER_MINILM_L6_V2),
                self.dimensions,
            )?;
        } else {
            if self.fast_model.is_some() || self.quality_model.is_some() {
                return Err(anyhow::anyhow!(
                    "Fast and quality model options require two-tier embedding generation"
                )
                .into());
            }
            validate_embedding_model(
                "default",
                &target_embedding_model_name(self),
                self.dimensions,
            )?;
        }
        Ok(())
    }
}

fn validate_embedding_model(
    slot: &str,
    name: &str,
    dimensions: Option<usize>,
) -> Result<&'static str> {
    use crate::model_registry::{EMBEDDER_HASH_FNV1A_384, ModelRegistry};

    let canonical = ModelRegistry::canonical_name(name)
        .ok_or_else(|| anyhow::anyhow!("Unknown embedding model '{name}' for {slot}"))?;
    if let Some(reason) =
        crate::model2vec_embedder::Model2VecEmbedder::unsupported_model_reason(name)
    {
        return Err(anyhow::anyhow!("{slot} model '{name}' is unsupported: {reason}").into());
    }
    if let Some(width) = dimensions {
        validate_index_dimensions(width)?;
        let info = ModelRegistry::new()
            .model_info(canonical)
            .ok_or_else(|| anyhow::anyhow!("Missing metadata for '{canonical}'"))?;
        let supported = canonical == EMBEDDER_HASH_FNV1A_384
            || width == info.native_dims
            || (info.supports_mrl && width < info.native_dims);
        if !supported {
            return Err(anyhow::anyhow!(
                "{slot} model '{name}' does not support {width} dimensions (native {}); omit --dimensions to use each model's native width",
                info.native_dims
            ).into());
        }
    }
    Ok(canonical)
}

#[allow(clippy::too_many_lines)]
pub fn generate_embeddings(storage: &Storage, show_progress: bool) -> Result<()> {
    generate_embeddings_with_config(
        storage,
        &EmbeddingConfig {
            show_progress,
            use_semantic: false,
            model: None,
            dimensions: None,
            two_tier: false,
            fast_model: None,
            quality_model: None,
        },
    )
}

/// Independent results of publishing the two embedding slots.
#[derive(Debug)]
#[must_use]
pub struct TwoTierEmbeddingOutcome {
    /// Fast-slot generation and publication result.
    pub fast: Result<()>,
    /// Quality-slot generation and publication result.
    pub quality: Result<()>,
}

impl TwoTierEmbeddingOutcome {
    /// Finish after preserving any successful pass.
    ///
    /// # Errors
    /// Reports both pass outcomes if either pass failed.
    pub fn into_result(self) -> Result<()> {
        if self.fast.is_ok() && self.quality.is_ok() {
            return Ok(());
        }
        let describe = |result: Result<()>| match result {
            Ok(()) => "completed".to_string(),
            Err(error) => format!("failed: {:#}", anyhow::Error::new(error)),
        };
        Err(anyhow::anyhow!(
            "Two-tier embeddings incomplete: fast pass {}; quality pass {}",
            describe(self.fast),
            describe(self.quality)
        )
        .into())
    }
}

/// Generate and atomically publish each SQLite embedding slot independently.
///
/// A failed model or slot publication does not prevent the other pass. Callers
/// can publish vector files for successful slots before reporting partial failure.
///
/// # Errors
/// Rejects invalid configuration before either pass starts. Execution errors are
/// retained in the returned outcome for each slot.
pub fn generate_two_tier_embeddings(
    storage: &Storage,
    config: &EmbeddingConfig,
) -> Result<TwoTierEmbeddingOutcome> {
    use crate::model_registry::{EMBEDDER_HASH_FNV1A_384, EMBEDDER_MINILM_L6_V2};
    use colored::Colorize;

    if !config.two_tier {
        return Err(anyhow::anyhow!("Two-tier embedding generation requires two_tier").into());
    }
    config.validate()?;
    if config.show_progress {
        crate::output::Output::write_stdout_line("");
        crate::output::Output::write_stdout_line(&format!(
            "{}",
            "Two-tier embedding: generating fast + quality embeddings..."
                .bold()
                .cyan()
        ));
    }
    let run_pass = |slot: &str, label: &str, model: &str| {
        if config.show_progress {
            crate::output::Output::write_stdout_line(&format!(
                "  {} {label} pass (model: {})",
                "→".cyan(),
                model.dimmed()
            ));
        }
        let pass = EmbeddingConfig {
            show_progress: config.show_progress,
            model: Some(model.to_string()),
            dimensions: config.dimensions,
            ..EmbeddingConfig::default()
        };
        generate_embeddings_for_model(storage, &pass, slot)
            .with_context(|| format!("{slot} model '{model}'"))
    };
    let fast = run_pass(
        "fast",
        "Fast",
        config
            .fast_model
            .as_deref()
            .unwrap_or(EMBEDDER_HASH_FNV1A_384),
    );
    let quality = run_pass(
        "quality",
        "Quality",
        config
            .quality_model
            .as_deref()
            .unwrap_or(EMBEDDER_MINILM_L6_V2),
    );
    Ok(TwoTierEmbeddingOutcome { fast, quality })
}

/// Generate embeddings with full configuration options.
///
/// When `config.use_semantic` is true, uses the FastEmbed MiniLM model for
/// true semantic embeddings. This is slower (~100 items/sec) but enables
/// semantic search where "happy" matches "joyful".
///
/// When `config.use_semantic` is false (default), uses hash-based embeddings
/// which are much faster but only capture lexical similarity.
/// Two-tier mode attempts both passes and retains each successful slot even
/// when its peer fails; the returned error describes both outcomes.
///
/// # Errors
///
/// Returns an error if database operations fail or if the semantic model
/// is requested but not available.
///
/// # Panics
///
/// Panics only if the progress bar template is invalid (a programming error).
#[allow(clippy::too_many_lines)]
pub fn generate_embeddings_with_config(storage: &Storage, config: &EmbeddingConfig) -> Result<()> {
    use crate::embedder::Embedder;
    use colored::Colorize;
    use indicatif::{ProgressBar, ProgressStyle};
    use std::time::Instant;

    if config.two_tier {
        return generate_two_tier_embeddings(storage, config)?.into_result();
    }
    config.validate()?;

    let embed_start = Instant::now();
    let target = target_embedding_model_name(config);
    if reuse_indexed_embeddings(storage, "default", &target, config)? {
        return Ok(());
    }

    // Create the appropriate embedder based on config
    let embedder_box = indexing_embedder(config)?;
    let embedder: &dyn Embedder = embedder_box.as_ref();
    // Use smaller batches for semantic embeddings (more memory intensive)
    let store_batch_size = if embedder.is_semantic() { 50 } else { 100 };

    let stage = storage.stage_embedding_slot("default", true)?;
    let staged_storage = stage.storage();

    if config.show_progress {
        crate::output::Output::write_stdout_line("");
        let mode = if embedder.is_semantic() {
            "semantic (ML)"
        } else {
            "hash-based"
        };
        crate::output::Output::write_stdout_line(&format!(
            "{}",
            format!("Generating {mode} embeddings...").bold().cyan()
        ));
    }

    let document_count = u64::try_from(storage.embeddable_document_count()?)
        .map_err(|_| anyhow::anyhow!("Invalid embeddable document count"))?;
    if document_count == 0 {
        staged_storage.clear_embeddings()?;
        let stage = stage.finish_scan(storage.embedding_documents(), embedder.dimension())?;
        storage.publish_embedding_slot(stage, "default", &target)?;
        if config.show_progress {
            crate::output::Output::write_stdout_line(&format!(
                "  {} No documents to embed",
                "⚠".yellow()
            ));
        }
        return Ok(());
    }

    if !stored_model_matches_target(staged_storage, "default", config, embedder)? {
        staged_storage.clear_embeddings()?;
    }

    // Create progress bar
    let pb = if config.show_progress {
        let pb = ProgressBar::new(document_count);
        let style = ProgressStyle::default_bar()
            .template("  {spinner:.green} [{bar:40.cyan/blue}] {pos}/{len} ({eta})")
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .progress_chars("█▓░");
        pb.set_style(style);
        Some(pb)
    } else {
        None
    };

    // Generate and store embeddings in batches
    let mut stored_count = 0;
    let mut reused_count = 0;
    let mut skipped_count = 0;

    let mut documents = storage.embedding_documents();
    while let Some(chunk) = documents.next_batch()? {
        let mut candidates: Vec<(String, &'static str, String, [u8; 32])> = Vec::new();
        let mut retained = Vec::with_capacity(chunk.len());

        for (doc_id, text, doc_type) in &chunk {
            if document_needs_chunks(embedder, doc_id, doc_type, text)? {
                retained.push((doc_id.as_str(), *doc_type, true));
                stored_count += embed_document_chunks(
                    staged_storage,
                    embedder,
                    doc_id,
                    doc_type,
                    text,
                    "default",
                )?;
                if let Some(ref pb) = pb {
                    pb.inc(1);
                }
                continue;
            }
            // Preserve the complete source just as the chunked path does.
            // Canonicalization can discard code lines and Markdown destinations
            // even when the document fits in one model window.
            if text.trim().is_empty() {
                skipped_count += 1;
                if let Some(ref pb) = pb {
                    pb.inc(1);
                }
                continue;
            }

            // Compute content hash for deduplication
            retained.push((doc_id.as_str(), *doc_type, false));
            let hash = embedding_content_hash(embedder, text);

            // Skip if this doc already has the same content hash.
            if stage.whole_document_matches(doc_id, doc_type, &hash)? {
                skipped_count += 1;
                if let Some(ref pb) = pb {
                    pb.inc(1);
                }
                continue;
            }
            candidates.push((doc_id.clone(), *doc_type, text.clone(), hash));
            if let Some(ref pb) = pb {
                pb.inc(1);
            }
        }

        stage.record_documents(&retained)?;

        let mut page = EmbeddingPage::prepare(staged_storage, "default", candidates)?;
        let embeddings = embed_hashed_documents(embedder, &page.missing)?;
        page.vectors.extend(embeddings);
        reused_count += page.documents.len() - page.missing.len();
        stored_count += page.store(staged_storage, "default", store_batch_size)?;
    }

    let stage = stage.finish_scan(documents, embedder.dimension())?;
    if let Some(pb) = pb {
        pb.finish_and_clear();
    }

    storage.publish_embedding_slot(stage, "default", &target)?;

    let embed_elapsed = format_duration(embed_start.elapsed());
    let generated_count = stored_count.saturating_sub(reused_count);
    if config.show_progress {
        crate::output::Output::write_stdout_line(&format!(
            "  {} {} embeddings stored {}",
            "✓".green(),
            format_number_usize(stored_count).bold(),
            format!("({embed_elapsed})").dimmed()
        ));
        if reused_count > 0 {
            crate::output::Output::write_stdout_line(&format!(
                "  {} {} reused from identical content",
                "·".dimmed(),
                format_number_usize(reused_count).dimmed()
            ));
        }
        if generated_count > 0 && reused_count > 0 {
            crate::output::Output::write_stdout_line(&format!(
                "  {} {} generated",
                "·".dimmed(),
                format_number_usize(generated_count).dimmed()
            ));
        }
        if skipped_count > 0 {
            crate::output::Output::write_stdout_line(&format!(
                "  {} {} skipped (empty or unchanged)",
                "·".dimmed(),
                format_number_usize(skipped_count).dimmed()
            ));
        }
    }

    Ok(())
}

/// Resolve the canonical model name that `config` will use for embedding.
pub(crate) fn target_embedding_model_name(config: &EmbeddingConfig) -> String {
    use crate::model_registry::{EMBEDDER_HASH_FNV1A_384, EMBEDDER_MINILM_L6_V2, ModelRegistry};

    config.model.as_ref().map_or_else(
        || {
            if config.use_semantic {
                EMBEDDER_MINILM_L6_V2.to_string()
            } else {
                EMBEDDER_HASH_FNV1A_384.to_string()
            }
        },
        |model| {
            ModelRegistry::canonical_name(model)
                .map_or_else(|| model.clone(), std::string::ToString::to_string)
        },
    )
}

/// Resolve the exact target width without initializing inference or downloading weights.
fn indexing_dimensions(model: &str, requested: Option<usize>) -> Result<usize> {
    if let Some(dimensions) = requested {
        return Ok(dimensions);
    }
    crate::model_registry::ModelRegistry::new()
        .model_info(model)
        .map(|info| info.native_dims)
        .ok_or_else(|| anyhow::anyhow!("Missing metadata for '{model}'").into())
}

fn reuse_indexed_embeddings(
    storage: &Storage,
    slot: &str,
    model: &str,
    config: &EmbeddingConfig,
) -> Result<bool> {
    let width = indexing_dimensions(model, config.dimensions)?;
    let current = storage
        .reusable_embedding_slot(slot, model, width, None)?
        .is_some();
    if current && config.show_progress {
        crate::output::Output::write_stdout_line(&format!(
            "  Reusing complete {slot} embeddings ({model}, {width} dimensions)"
        ));
    }
    Ok(current)
}

/// Resolve the model and dimensions identically for implicit and named models.
fn indexing_embedder(config: &EmbeddingConfig) -> Result<Box<dyn crate::embedder::Embedder>> {
    use crate::model_registry::{EmbedderConfig, ModelRegistry};

    let mut model = EmbedderConfig::new(target_embedding_model_name(config));
    model.dimensions = config.dimensions;
    model.show_progress = config.show_progress;
    ModelRegistry::new()
        .embedder(&model)
        .map_err(|err| anyhow::anyhow!("Failed to load embedder {}: {err}", model.model).into())
}

/// Check whether embeddings already stored under `model_id` were generated by
/// the same model and dimension as the target `config` / `embedder`.
///
/// When false (e.g., upgrading from hash embeddings to `--semantic`, changing
/// `--model`, or changing `--dimensions`), existing content hashes must not be
/// used to skip documents.
pub(crate) fn stored_model_matches_target(
    storage: &Storage,
    model_id: &str,
    config: &EmbeddingConfig,
    embedder: &dyn crate::embedder::Embedder,
) -> Result<bool> {
    let target_model = target_embedding_model_name(config);
    if let Some(recorded) = storage.get_embedding_model(model_id)? {
        if recorded != target_model {
            return Ok(false);
        }
        if let Some(sample) = storage.sample_embedding(model_id)? {
            if sample.len() != embedder.dimension() {
                return Ok(false);
            }
        }
        return Ok(true);
    }

    if let Some(sample) = storage.sample_embedding(model_id)? {
        if sample.len() != embedder.dimension() {
            return Ok(false);
        }
        let stored_looks_hash = crate::embedder_resolution::looks_like_hash_embedding(&sample);
        // Dense vectors identify no particular semantic model. Without recorded
        // identity, reusing them could silently mix equally-sized vector spaces.
        return Ok(stored_looks_hash && !embedder.is_semantic());
    }

    Ok(true)
}

/// Hash the model's complete document input and include the MRL pipeline
/// revision. Rebuild vectors generated without retrieval instructions, complete
/// token windows, or normalized coordinates even when the archive is unchanged.
/// Models unaffected by those corrections retain their existing reuse hashes.
pub(crate) fn embedding_content_hash(
    embedder: &dyn crate::embedder::Embedder,
    text: &str,
) -> [u8; 32] {
    let input = crate::embedder::embedding_input(
        embedder.model_name(),
        text,
        crate::embedder::EmbeddingPurpose::Document,
    );
    let revision: &[u8] =
        if crate::model_registry::ModelRegistry::canonical_embedder_name(embedder.model_name())
            == Some(crate::model_registry::EMBEDDER_NOMIC_V15)
        {
            // Centering changes Nomic's vector space independently of its
            // prompt. A legacy document may literally contain that prompt.
            b"\xffxf:nomic-retrieval-layer-norm:v1\0"
        } else if embedder.supports_mrl() {
            b"\xffxf:mrl-normalized-windows:v1\0"
        } else {
            return crate::canonicalize::content_hash(input.as_ref());
        };
    let mut context = ring::digest::Context::new(&ring::digest::SHA256);
    // The non-UTF-8 prefix cannot alias the bytes of an older plain-text hash.
    context.update(revision);
    context.update(input.as_bytes());
    let digest = context.finish();
    let mut hash = [0; 32];
    hash.copy_from_slice(digest.as_ref());
    hash
}

/// Keep the batch path for short messages, but never let canonicalization or
/// model truncation discard the tail of a long document of any archive type.
pub(crate) fn document_needs_chunks(
    embedder: &dyn crate::embedder::Embedder,
    doc_id: &str,
    doc_type: &str,
    text: &str,
) -> Result<bool> {
    if doc_type == "tweet" {
        return Ok(true);
    }
    if text.trim().is_empty() {
        return Ok(false);
    }
    let ranges = embedder
        .document_chunks(text)
        .map_err(|e| anyhow::anyhow!("Cannot chunk {doc_type} document {doc_id}: {e}"))?;
    Ok(ranges.len() > 1)
}

/// Index every byte of a typed document through overlapping, model-bounded
/// windows. Keep the original document identity so ranking and hydration can
/// return one complete source record, even when many windows match.
/// Fail closed on inference errors so incomplete chunks cannot replace a document.
pub(crate) fn embed_document_chunks(
    storage: &Storage,
    embedder: &dyn crate::embedder::Embedder,
    doc_id: &str,
    doc_type: &str,
    text: &str,
    model_id: &str,
) -> Result<usize> {
    let ranges = embedder
        .document_chunks(text)
        .map_err(|e| anyhow::anyhow!("Cannot chunk {doc_type} document {doc_id}: {e}"))?;
    let chunks: Vec<_> = ranges
        .iter()
        .map(|range| {
            (
                range.clone(),
                embedding_content_hash(embedder, &text[range.clone()]),
            )
        })
        .collect();
    let model_name = crate::model_registry::ModelRegistry::canonical_name(embedder.model_name())
        .unwrap_or_else(|| embedder.model_name());
    if storage.get_embedding_model(model_id)?.as_deref() == Some(model_name)
        && storage.document_chunks_match(
            doc_id,
            doc_type,
            model_id,
            &chunks,
            embedder.dimension(),
        )?
    {
        return Ok(0);
    }
    let mut embeddings = Vec::with_capacity(chunks.len());
    for batch in ranges.chunks(32) {
        let texts: Vec<_> = batch.iter().map(|range| &text[range.clone()]).collect();
        let batch_embeddings = embedder
            .embed_retrieval_batch(crate::embedder::RetrievalRole::Document, &texts)
            .map_err(|e| anyhow::anyhow!("Cannot embed {doc_type} document {doc_id}: {e}"))?;
        if batch_embeddings.len() != texts.len() {
            return Err(
                anyhow::anyhow!("Missing chunk vectors for {doc_type} document {doc_id}").into(),
            );
        }
        embeddings.extend(batch_embeddings);
    }
    for embedding in &embeddings {
        validate_generated_embedding(embedding, embedder.dimension(), doc_id)?;
    }
    storage.store_document_chunks(doc_id, doc_type, model_id, &chunks, &embeddings)?;
    Ok(chunks.len())
}

/// Resolve duplicate inputs using the private SQLite stage, keeping only the
/// current source page in memory. The same path serves foreground and daemon
/// builds, including vectors generated by an earlier page of this pass.
struct EmbeddingPage {
    documents: Vec<(String, &'static str, [u8; 32])>,
    missing: Vec<(String, String, [u8; 32])>,
    vectors: std::collections::HashMap<[u8; 32], Vec<f32>>,
}

impl EmbeddingPage {
    fn prepare(
        storage: &Storage,
        model_id: &str,
        candidates: Vec<(String, &'static str, String, [u8; 32])>,
    ) -> Result<Self> {
        let mut seen = std::collections::HashSet::new();
        let mut page = Self {
            documents: Vec::with_capacity(candidates.len()),
            missing: Vec::new(),
            vectors: std::collections::HashMap::new(),
        };
        for (id, kind, text, hash) in candidates {
            if seen.insert(hash) {
                if let Some(vector) = storage.reusable_whole_document_vector(model_id, &hash)? {
                    page.vectors.insert(hash, vector);
                } else {
                    page.missing.push((id.clone(), text, hash));
                }
            }
            page.documents.push((id, kind, hash));
        }
        Ok(page)
    }

    fn store(self, storage: &Storage, model_id: &str, batch_size: usize) -> Result<usize> {
        let count = self.documents.len();
        let mut batch = Vec::with_capacity(batch_size);
        for (id, kind, hash) in self.documents {
            let vector = self.vectors.get(&hash)
                .ok_or_else(|| anyhow::anyhow!("Missing embedding for {kind} document {id}"))?;
            batch.push((id, kind.to_owned(), vector.clone(), Some(hash)));
            if batch.len() == batch_size {
                storage.store_embeddings_batch_with_model(&batch, model_id)?;
                batch.clear();
            }
        }
        if !batch.is_empty() {
            storage.store_embeddings_batch_with_model(&batch, model_id)?;
        }
        Ok(count)
    }
}

/// Compute every requested embedding or fail the generation. Inference failures
/// must never become successful, partially populated model slots.
pub(crate) fn embed_hashed_documents(
    embedder: &dyn crate::embedder::Embedder,
    documents: &[(String, String, [u8; 32])],
) -> Result<Vec<([u8; 32], Vec<f32>)>> {
    use rayon::prelude::*;

    if embedder.is_semantic() {
        let mut generated = Vec::with_capacity(documents.len());
        // Bound native inference memory independently of SQLite's page size.
        for batch in documents.chunks(32) {
            let inputs: Vec<_> = batch.iter().map(|(_, text, _)| text.as_str()).collect();
            let vectors = embedder
                .embed_retrieval_batch(crate::embedder::RetrievalRole::Document, &inputs)
                .map_err(|error| {
                    let ids: Vec<_> = batch.iter().map(|(id, _, _)| id.as_str()).collect();
                    anyhow::anyhow!("Cannot embed document batch {}: {error}", ids.join(", "))
                })?;
            if vectors.len() != batch.len() {
                return Err(anyhow::anyhow!(
                    "Model returned {} vectors for {} documents in a batch",
                    vectors.len(),
                    batch.len()
                )
                .into());
            }
            for ((doc_id, _, hash), vector) in batch.iter().zip(vectors) {
                validate_generated_embedding(&vector, embedder.dimension(), doc_id)?;
                generated.push((*hash, vector));
            }
        }
        return Ok(generated);
    }

    documents
        .par_iter()
        .map(|(doc_id, canonical, hash)| {
            let embedding = embedder
                .embed_document(canonical)
                .map_err(|e| anyhow::anyhow!("Cannot embed document {doc_id}: {e}"))?;
            validate_generated_embedding(&embedding, embedder.dimension(), doc_id)?;
            Ok((*hash, embedding))
        })
        .collect()
}

fn validate_generated_embedding(embedding: &[f32], dimension: usize, doc_id: &str) -> Result<()> {
    if dimension == 0
        || embedding.len() != dimension
        || embedding
            .iter()
            .any(|value| !value.is_finite() || !half::f16::from_f32(*value).is_finite())
    {
        return Err(anyhow::anyhow!("Invalid embedding vector for document {doc_id}").into());
    }
    Ok(())
}

/// Generate embeddings for a specific model and store with the given `model_id`.
///
/// Used by two-tier mode to run separate passes for fast and quality models.
///
/// # Errors
///
/// Returns an error if embedding generation or storage fails.
#[allow(clippy::too_many_lines)]
fn generate_embeddings_for_model(
    storage: &Storage,
    config: &EmbeddingConfig,
    model_id: &str,
) -> Result<()> {
    use crate::embedder::Embedder;
    use colored::Colorize;
    use indicatif::{ProgressBar, ProgressStyle};
    use std::time::Instant;

    let embed_start = Instant::now();
    let target = target_embedding_model_name(config);
    if reuse_indexed_embeddings(storage, model_id, &target, config)? {
        return Ok(());
    }

    let embedder_box = indexing_embedder(config)?;
    let embedder: &dyn Embedder = embedder_box.as_ref();
    let store_batch_size = if embedder.is_semantic() { 50 } else { 100 };

    let stage = storage.stage_embedding_slot(model_id, true)?;
    let staged_storage = stage.storage();

    let document_count = u64::try_from(storage.embeddable_document_count()?)
        .map_err(|_| anyhow::anyhow!("Invalid embeddable document count"))?;
    if document_count == 0 {
        staged_storage.clear_embeddings()?;
        let stage = stage.finish_scan(storage.embedding_documents(), embedder.dimension())?;
        storage.publish_embedding_slot(stage, model_id, &target)?;
        if config.show_progress {
            crate::output::Output::write_stdout_line(&format!(
                "    {} No documents to embed",
                "⚠".yellow()
            ));
        }
        return Ok(());
    }

    if !stored_model_matches_target(staged_storage, model_id, config, embedder)? {
        staged_storage.clear_embeddings()?;
    }

    let pb = if config.show_progress {
        let pb = ProgressBar::new(document_count);
        let style = ProgressStyle::default_bar()
            .template("    {spinner:.green} [{bar:40.cyan/blue}] {pos}/{len} ({per_sec:.cyan} docs/sec) [{elapsed_precise}] ETA: {eta}")
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .progress_chars("█▓░");
        pb.set_style(style);
        Some(pb)
    } else {
        None
    };

    let mut stored_count = 0;
    let mut reused_count = 0;
    let mut skipped_count = 0;

    let mut documents = storage.embedding_documents();
    while let Some(chunk) = documents.next_batch()? {
        let mut candidates: Vec<(String, &'static str, String, [u8; 32])> = Vec::new();
        let mut retained = Vec::with_capacity(chunk.len());

        for (doc_id, text, doc_type) in &chunk {
            if document_needs_chunks(embedder, doc_id, doc_type, text)? {
                retained.push((doc_id.as_str(), *doc_type, true));
                stored_count += embed_document_chunks(
                    staged_storage,
                    embedder,
                    doc_id,
                    doc_type,
                    text,
                    model_id,
                )?;
                if let Some(ref pb) = pb {
                    pb.inc(1);
                }
                continue;
            }
            if text.trim().is_empty() {
                skipped_count += 1;
                if let Some(ref pb) = pb {
                    pb.inc(1);
                }
                continue;
            }
            retained.push((doc_id.as_str(), *doc_type, false));
            let hash = embedding_content_hash(embedder, text);
            if stage.whole_document_matches(doc_id, doc_type, &hash)? {
                skipped_count += 1;
                if let Some(ref pb) = pb {
                    pb.inc(1);
                }
                continue;
            }
            candidates.push((doc_id.clone(), *doc_type, text.clone(), hash));
            if let Some(ref pb) = pb {
                pb.inc(1);
            }
        }

        stage.record_documents(&retained)?;

        let mut page = EmbeddingPage::prepare(staged_storage, model_id, candidates)?;
        let embeddings = embed_hashed_documents(embedder, &page.missing)?;
        page.vectors.extend(embeddings);
        reused_count += page.documents.len() - page.missing.len();
        stored_count += page.store(staged_storage, model_id, store_batch_size)?;
    }

    let stage = stage.finish_scan(documents, embedder.dimension())?;
    if let Some(pb) = pb {
        pb.finish_and_clear();
    }

    storage.publish_embedding_slot(stage, model_id, &target)?;

    let embed_elapsed_secs = embed_start.elapsed().as_secs_f64();
    let embed_elapsed = format_duration(embed_start.elapsed());
    let generated_count = stored_count.saturating_sub(reused_count);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let docs_per_sec = if embed_elapsed_secs > 0.0 {
        (stored_count as f64 / embed_elapsed_secs) as u64
    } else {
        0
    };
    if config.show_progress {
        crate::output::Output::write_stdout_line(&format!(
            "    {} {} embeddings stored ({} docs/sec) {}",
            "✓".green(),
            format_number_usize(stored_count).bold(),
            format_number_u64(docs_per_sec).cyan(),
            format!("({embed_elapsed})").dimmed()
        ));
        if reused_count > 0 {
            crate::output::Output::write_stdout_line(&format!(
                "    {} {} reused from identical content",
                "·".dimmed(),
                format_number_usize(reused_count).dimmed()
            ));
        }
        if generated_count > 0 && reused_count > 0 {
            crate::output::Output::write_stdout_line(&format!(
                "    {} {} generated",
                "·".dimmed(),
                format_number_usize(generated_count).dimmed()
            ));
        }
        if skipped_count > 0 {
            crate::output::Output::write_stdout_line(&format!(
                "    {} {} skipped (empty or unchanged)",
                "·".dimmed(),
                format_number_usize(skipped_count).dimmed()
            ));
        }
    }

    Ok(())
}

/// Escape text for CSV by sanitizing newlines and quotes.
#[must_use]
pub fn csv_escape_text(text: &str) -> String {
    text.replace('"', "\"\"").replace(['\n', '\r'], " ")
}

/// Format a long identifier as a short token (e.g., 1234...6789).
#[must_use]
pub fn format_short_id(id: &str) -> String {
    let chars: Vec<char> = id.chars().collect();
    if chars.len() <= 10 {
        return id.to_string();
    }
    let start: String = chars.iter().take(4).collect();
    let end: String = chars.iter().rev().take(4).rev().collect();
    format!("{start}...{end}")
}

/// Format bytes into a human-friendly string.
#[must_use]
pub fn format_bytes(bytes: u64) -> String {
    if bytes < BYTES_PER_KB {
        format!("{bytes} B")
    } else if bytes < BYTES_PER_MB {
        format_bytes_with_unit(bytes, BYTES_PER_KB, "KB")
    } else if bytes < BYTES_PER_GB {
        format_bytes_with_unit(bytes, BYTES_PER_MB, "MB")
    } else {
        format_bytes_with_unit(bytes, BYTES_PER_GB, "GB")
    }
}

/// Format bytes for signed input, clamping negatives to zero.
#[must_use]
pub fn format_bytes_i64(bytes: i64) -> String {
    let bytes = u64::try_from(bytes.max(0)).unwrap_or(0);
    format_bytes(bytes)
}

fn format_bytes_with_unit(bytes: u64, unit: u64, suffix: &str) -> String {
    let whole = bytes / unit;
    let tenths = (bytes % unit) * 10 / unit;
    format!("{whole}.{tenths} {suffix}")
}

#[cfg(test)]
mod tests {
    use super::{
        Like, Storage, Tweet, TweetUrl, csv_escape_text, format_bytes_i64, format_duration,
        format_number, format_relative_date_with_base, format_short_id, generate_embeddings,
    };
    use crate::canonicalize::{canonicalize_for_embedding, content_hash};
    use crate::embedder::Embedder;
    use crate::hash_embedder::HashEmbedder;
    use crate::model::{DirectMessage, DmConversation, GrokMessage};
    use anyhow::Result;
    use chrono::{DateTime, Duration, TimeZone, Utc};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration as StdDuration;

    type EmbedBatch = Vec<(String, String, Vec<f32>, Option<[u8; 32]>)>;

    #[test]
    fn indexing_models_resolve_tier_overrides_config_and_defaults() -> Result<()> {
        use crate::EmbeddingConfig;
        use crate::config::{SemanticConfig, TwoTierConfig};
        use crate::model_registry::{
            EMBEDDER_HASH_FNV1A_384, EMBEDDER_MINILM_L6_V2, EMBEDDER_NOMIC_V15,
        };

        let semantic = SemanticConfig {
            model: Some("unused-single-tier-model".into()),
            dimensions: Some(256),
            two_tier: TwoTierConfig {
                fast_model: Some("potion-multilingual-128M".into()),
                quality_model: Some("nomic-embed-text-v1.5".into()),
                ..TwoTierConfig::default()
            },
            ..SemanticConfig::default()
        };
        let resolved = EmbeddingConfig {
            fast_model: Some("fnv1a".into()),
            dimensions: Some(128),
            ..EmbeddingConfig::default()
        }
        .resolve(&semantic)?;
        assert!(resolved.two_tier);
        assert_eq!(
            resolved.fast_model.as_deref(),
            Some(EMBEDDER_HASH_FNV1A_384)
        );
        assert_eq!(resolved.quality_model.as_deref(), Some(EMBEDDER_NOMIC_V15));
        assert_eq!(resolved.dimensions, Some(128));
        assert!(resolved.model.is_none());

        let configured = EmbeddingConfig {
            two_tier: true,
            ..EmbeddingConfig::default()
        }
        .resolve(&semantic)?;
        assert_eq!(
            configured.fast_model.as_deref(),
            Some("potion-multilingual-128M")
        );
        assert_eq!(configured.dimensions, Some(256));

        let defaults = EmbeddingConfig {
            two_tier: true,
            ..EmbeddingConfig::default()
        }
        .resolve(&SemanticConfig::default())?;
        assert_eq!(
            defaults.fast_model.as_deref(),
            Some(EMBEDDER_HASH_FNV1A_384)
        );
        assert_eq!(
            defaults.quality_model.as_deref(),
            Some(EMBEDDER_MINILM_L6_V2)
        );
        assert_eq!(defaults.dimensions, None);

        let single = EmbeddingConfig {
            model: Some("hash".into()),
            ..EmbeddingConfig::default()
        }
        .resolve(&semantic)?;
        assert!(
            !single.two_tier,
            "configured tier names do not enable two-tier mode"
        );
        assert_eq!(single.model.as_deref(), Some(EMBEDDER_HASH_FNV1A_384));
        assert!(single.fast_model.is_none() && single.quality_model.is_none());
        Ok(())
    }

    #[test]
    fn indexing_models_reject_ambiguous_unsupported_and_incompatible_choices() {
        use crate::EmbeddingConfig;
        use crate::config::SemanticConfig;

        for (config, expected) in [
            (
                EmbeddingConfig {
                    two_tier: true,
                    model: Some("hash".into()),
                    ..EmbeddingConfig::default()
                },
                "--fast-model",
            ),
            (
                EmbeddingConfig {
                    fast_model: Some("unknown-fast".into()),
                    ..EmbeddingConfig::default()
                },
                "unknown-fast",
            ),
            (
                EmbeddingConfig {
                    quality_model: Some("unknown-quality".into()),
                    ..EmbeddingConfig::default()
                },
                "unknown-quality",
            ),
            (
                EmbeddingConfig {
                    quality_model: Some("minishlab/potion-retrieval-32M".into()),
                    ..EmbeddingConfig::default()
                },
                "unsupported",
            ),
            (
                EmbeddingConfig {
                    two_tier: true,
                    dimensions: Some(256),
                    ..EmbeddingConfig::default()
                },
                "quality model",
            ),
            (
                EmbeddingConfig {
                    model: Some("nomic-embed-text-v1.5".into()),
                    dimensions: Some(1024),
                    ..EmbeddingConfig::default()
                },
                "1024 dimensions",
            ),
        ] {
            let error = config.resolve(&SemanticConfig::default()).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn complete_pass_reuse_tracks_typed_inputs_and_each_slot_independently() -> Result<()> {
        use crate::{EmbeddingConfig, generate_embeddings_with_config};

        let mut storage = Storage::open_memory()?;
        let mut like = Like {
            tweet_id: "same".into(),
            full_text: Some("orbital telescope".repeat(100)),
            expanded_url: None,
        };
        storage.store_likes(std::slice::from_ref(&like))?;
        let config = EmbeddingConfig {
            show_progress: false,
            two_tier: true,
            fast_model: Some("hash".into()),
            quality_model: Some("fnv1a".into()),
            dimensions: Some(128),
            ..EmbeddingConfig::default()
        };
        let generate = |storage: &Storage| generate_embeddings_with_config(storage, &config);
        generate(&storage)?;
        let fast = storage.get_embedding_generation("fast")?;
        let quality = storage.get_embedding_generation("quality")?;
        assert!(fast.is_some() && quality.is_some());
        assert!(storage.embedding_count_for_model("fast")? > 1);
        like.expanded_url = Some("https://example.org".into());
        storage.store_likes(std::slice::from_ref(&like))?;
        generate(&storage)?;
        assert_eq!(storage.get_embedding_generation("fast")?, fast);
        assert_eq!(storage.get_embedding_generation("quality")?, quality);

        // A direct vector write retires only the affected slot. The next
        // generation must prune the orphan without touching the other tier.
        storage.store_embedding_with_model("extra", "like", &[0.0; 128], None, "fast")?;
        let mutated = storage.get_embedding_generation("fast")?;
        generate(&storage)?;
        let repaired = storage.get_embedding_generation("fast")?;
        assert_ne!(repaired, mutated);
        assert_eq!(storage.get_embedding_generation("quality")?, quality);
        assert_eq!(
            storage.embedding_count_for_model("fast")?,
            storage.embedding_count_for_model("quality")?
        );

        // Legacy writers may keep all counts, IDs and generation metadata
        // unchanged. A same-length edit must still invalidate both scans.
        storage.connection().execute(
            "UPDATE likes SET full_text = replace(full_text, 'orbital', 'optical')",
            [],
        )?;
        generate(&storage)?;
        assert_ne!(storage.get_embedding_generation("fast")?, repaired);
        assert_ne!(storage.get_embedding_generation("quality")?, quality);
        Ok(())
    }

    #[test]
    fn complete_pass_requires_current_model_pipeline_and_full_scan() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_likes(&[Like {
            tweet_id: "one".into(),
            full_text: Some("a single document".into()),
            expanded_url: None,
        }])?;
        let slot = "default";
        let name = crate::model_registry::EMBEDDER_HASH_FNV1A_384;
        let width = crate::hash_embedder::DEFAULT_DIMENSION;
        let reusable = |model: &str, dims| {
            storage
                .reusable_embedding_slot(slot, model, dims, None)
                .map(|complete| complete.is_some())
        };
        generate_embeddings(&storage, false)?;
        let generation = storage.get_embedding_generation(slot)?;
        assert!(reusable(name, width)?);
        assert!(!reusable("all-MiniLM-L6-v2", width)?);
        assert!(!reusable(name, 128)?);
        generate_embeddings(&storage, false)?;
        assert_eq!(storage.get_embedding_generation(slot)?, generation);

        storage.set_meta("embedding_pipeline.default", "previous-revision")?;
        assert!(!reusable(name, width)?);
        generate_embeddings(&storage, false)?;
        assert_ne!(storage.get_embedding_generation(slot)?, generation);
        assert!(reusable(name, width)?);

        // A manually published stage need not have visited every document.
        let stage = storage.stage_embedding_slot(slot, true)?;
        storage.publish_embedding_slot(stage, slot, name)?;
        assert!(!reusable(name, width)?);
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn short_documents_keep_code_and_link_targets_through_rebuilds() -> Result<()> {
        use crate::{EmbeddingConfig, generate_embeddings_with_config};

        let mut storage = Storage::open_memory()?;
        let embedder = HashEmbedder::default();
        let original = format!(
            "```txt\n{}quasarneedle\n{}```\n[report](https://example.test/oldtarget)",
            "x\n".repeat(20),
            "y\n".repeat(10)
        );
        let edited = original
            .replace("quasarneedle", "pulsarneedle")
            .replace("oldtarget", "newtarget");
        assert_eq!(original.len(), edited.len());
        assert_eq!(
            canonicalize_for_embedding(&original),
            canonicalize_for_embedding(&edited)
        );
        assert!(!canonicalize_for_embedding(&original).contains("quasarneedle"));
        assert!(!canonicalize_for_embedding(&original).contains("oldtarget"));
        let config = EmbeddingConfig {
            show_progress: false,
            two_tier: true,
            fast_model: Some("hash".into()),
            quality_model: Some("hash".into()),
            ..EmbeddingConfig::default()
        };
        let slots = ["default", "fast", "quality"];
        let mut previous_generations = [None, None, None];

        for (attempt, text) in [&original, &edited, &edited].into_iter().enumerate() {
            storage.store_likes(&[
                Like {
                    tweet_id: "same".into(),
                    full_text: Some(text.clone()),
                    expanded_url: None,
                },
                Like {
                    tweet_id: "blank".into(),
                    full_text: Some(" \n\t ".into()),
                    expanded_url: None,
                },
            ])?;
            storage.store_dm_conversations(&[DmConversation {
                conversation_id: "thread".into(),
                messages: vec![DirectMessage {
                    id: "same".into(),
                    conversation_id: "thread".into(),
                    sender_id: "self".into(),
                    recipient_id: "other".into(),
                    text: text.clone(),
                    created_at: DateTime::UNIX_EPOCH,
                    urls: Vec::new(),
                    media_urls: Vec::new(),
                    media_paths: Default::default(),
                }],
            }])?;
            storage.store_grok_messages(&[GrokMessage {
                chat_id: "chat".into(),
                message: text.clone(),
                sender: "user".into(),
                created_at: DateTime::UNIX_EPOCH,
                grok_mode: None,
            }])?;
            storage.store_bookmarks(&[crate::model::Bookmark {
                tweet_id: "same".into(),
                full_text: Some(text.clone()),
            }])?;
            for kind in ["like", "dm", "grok", "bookmark"] {
                assert!(!super::document_needs_chunks(&embedder, "same", kind, text)?);
            }

            if attempt == 0 {
                // Model identity and complete input scans are valid, but these
                // old vectors contain only the lossy canonicalized body.
                for (position, slot) in slots.iter().enumerate() {
                    let stage = storage.stage_embedding_slot(slot, false)?;
                    let mut documents = storage.embedding_documents();
                    while let Some(batch) = documents.next_batch()? {
                        for (id, body, kind) in batch {
                            let legacy = canonicalize_for_embedding(&body);
                            if legacy.is_empty() {
                                continue;
                            }
                            let hash = super::embedding_content_hash(&embedder, &legacy);
                            let vector = embedder.embed_document(&legacy)?;
                            stage.storage().store_embedding_with_model(
                                &id, kind, &vector, Some(&hash), slot,
                            )?;
                            stage.record_documents(&[(&id, kind, false)])?;
                        }
                    }
                    let stage = stage.finish_scan(documents, embedder.dimension())?;
                    storage.publish_embedding_slot(stage, slot, embedder.model_name())?;
                    storage.set_meta(&format!("embedding_pipeline.{slot}"), "retrieval-v2")?;
                    let key = format!("embedding_complete.{slot}");
                    let mut complete: serde_json::Value =
                        serde_json::from_str(&storage.get_meta(&key)?.unwrap())?;
                    complete["pipeline"] = serde_json::Value::String("retrieval-v2".into());
                    storage.set_meta(&key, &serde_json::to_string(&complete)?)?;
                    previous_generations[position] = storage.get_embedding_generation(slot)?;
                    assert!(storage
                        .reusable_embedding_slot(slot, embedder.model_name(), embedder.dimension(), None)?
                        .is_none());
                }
            }

            generate_embeddings(&storage, false)?;
            generate_embeddings_with_config(&storage, &config)?;
            let expected = embedder.embed_document(text)?;
            let expected_hash = super::embedding_content_hash(&embedder, text);
            for (position, slot) in slots.iter().enumerate() {
                let vectors = storage.load_all_embeddings_filtered(Some(slot))?;
                let mut kinds: Vec<&str> = vectors.iter().map(|(_, kind, _)| kind.as_str()).collect();
                kinds.sort_unstable();
                assert_eq!(kinds, ["bookmark", "dm", "grok", "like"]);
                let hashes = storage.load_embedding_hashes_by_doc_for_model(slot)?;
                for (id, kind, vector) in &vectors {
                    assert_eq!(hashes[id][kind], expected_hash, "{slot} {kind}/{id}");
                    assert_eq!(vector.len(), expected.len());
                    assert!(vector.iter().zip(&expected).all(|(actual, expected)| {
                        (*actual - *expected).abs() < 0.001
                    }), "{slot} {kind}/{id}: full source must reach inference");
                }
                let generation = storage.get_embedding_generation(slot)?;
                assert!(generation.is_some());
                if attempt < 2 {
                    assert_ne!(generation, previous_generations[position]);
                } else {
                    assert_eq!(generation, previous_generations[position]);
                }
                previous_generations[position] = generation;
                assert!(storage
                    .reusable_embedding_slot(slot, embedder.model_name(), embedder.dimension(), None)?
                    .is_some());
            }
        }
        Ok(())
    }

    #[test]
    fn incremental_rebuild_repairs_legacy_orphans_and_shortened_chunk_sets() -> Result<()> {
        let storage = Storage::open_memory()?;
        let conn = storage.connection();
        let original = format!("{}{}", "a".repeat(760), "z".repeat(300));
        conn.execute(
            "INSERT INTO likes(tweet_id,full_text) VALUES ('bm_same',?1),
             ('nulled','old null body'),('blank','old blank body'),('gone','old deleted body')",
            [&original],
        )?;
        // This bookmark and the shortened like have the same vector ID.
        conn.execute("INSERT INTO bookmarks(tweet_id,full_text) VALUES ('same',?)", [&original])?;
        generate_embeddings(&storage, false)?;
        let rows = |kind: &str| -> rusqlite::Result<Vec<(i64, Option<i64>, Vec<u8>, String)>> {
            conn.prepare(
                "SELECT chunk_index,chunk_start,content_hash,created_at FROM embeddings
                 WHERE model_id='default' AND doc_id='bm_same' AND doc_type=? ORDER BY chunk_index",
            )?.query_map([kind], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?.collect()
        };
        let before = rows("bookmark")?;
        assert!(before.len() > 1);
        let old_tail = &original[usize::try_from(before.last().unwrap().1.unwrap())?..];
        assert_eq!(content_hash(old_tail).as_slice(), before.last().unwrap().2);
        // Simulate an archive updated by an importer predating vector invalidation.
        conn.execute("UPDATE likes SET full_text=? WHERE tweet_id='bm_same'", [old_tail])?;
        conn.execute_batch(
            "UPDATE likes SET full_text=NULL WHERE tweet_id='nulled';
             UPDATE likes SET full_text='   ' WHERE tweet_id='blank';
             DELETE FROM likes WHERE tweet_id='gone';",
        )?;
        storage.store_embedding_with_model("gone", "like", &[1.0], None, "quality")?;
        let other_generation = storage.get_embedding_generation("quality")?;
        generate_embeddings(&storage, false)?;
        let repaired = rows("like")?;
        assert_eq!(repaired.len(), 1);
        assert_eq!((repaired[0].0, repaired[0].1), (0, None));
        assert_eq!(repaired[0].2.as_slice(), content_hash(old_tail));
        assert_eq!(rows("bookmark")?, before);
        assert_eq!(usize::try_from(storage.embedding_count_for_model("default")?)?, before.len() + 1);
        assert_eq!(storage.embedding_count_for_model("quality")?, 1);
        assert_eq!(storage.get_embedding_generation("quality")?, other_generation);
        generate_embeddings(&storage, false)?;
        assert_eq!(rows("like")?, repaired);
        assert_eq!(rows("bookmark")?, before);
        Ok(())
    }

    #[test]
    fn independent_tier_outcome_preserves_nested_error_sources() {
        let failure: crate::Result<()> = Err(anyhow::anyhow!("injected inner storage failure")
            .context("storage publication context")
            .into());
        let outcome = crate::TwoTierEmbeddingOutcome {
            fast: crate::error::ResultExt::with_context(failure, || {
                "fast model 'hash'".to_string()
            }),
            quality: Ok(()),
        };
        let message = outcome.into_result().unwrap_err().to_string();
        for detail in [
            "fast pass failed",
            "fast model 'hash'",
            "storage publication context",
            "injected inner storage failure",
            "quality pass completed",
        ] {
            assert!(message.contains(detail), "Missing {detail:?} in {message}");
        }
    }

    #[test]
    fn independent_tiers_preserve_failed_slots_and_report_each_outcome() -> Result<()> {
        use crate::{EmbeddingConfig, generate_two_tier_embeddings};

        for rejected in ["fast", "quality", "both"] {
            let mut storage = Storage::open_memory()?;
            storage.store_likes(&[Like {
                tweet_id: "9007199254740993".into(),
                full_text: Some("independent tier publication".into()),
                expanded_url: None,
            }])?;
            let mut config = EmbeddingConfig {
                show_progress: false,
                two_tier: true,
                fast_model: Some("hash".into()),
                quality_model: Some("hash".into()),
                dimensions: Some(128),
                ..EmbeddingConfig::default()
            };
            generate_two_tier_embeddings(&storage, &config)?.into_result()?;
            let generations = [
                storage.get_embedding_generation("fast")?,
                storage.get_embedding_generation("quality")?,
            ];
            let predicate = match rejected {
                "fast" => "NEW.model_id = 'fast'",
                "quality" => "NEW.model_id = 'quality'",
                _ => "1",
            };
            storage.connection().execute_batch(&format!(
                "CREATE TRIGGER reject_tier BEFORE INSERT ON embeddings WHEN {predicate}
                 BEGIN SELECT RAISE(ABORT, 'injected slot publication failure'); END;"
            ))?;
            config.dimensions = Some(256);
            let outcome = generate_two_tier_embeddings(&storage, &config)?;
            assert_eq!(outcome.fast.is_err(), rejected != "quality");
            assert_eq!(outcome.quality.is_err(), rejected != "fast");
            for (slot, previous) in ["fast", "quality"].into_iter().zip(generations) {
                let failed = rejected == slot || rejected == "both";
                assert_eq!(storage.embedding_count_for_model(slot)?, 1);
                assert_eq!(
                    storage.sample_embedding(slot)?.unwrap().len(),
                    if failed { 128 } else { 256 }
                );
                assert_eq!(storage.get_embedding_generation(slot)? == previous, failed);
                assert_eq!(
                    storage.get_embedding_model(slot)?.as_deref(),
                    Some("hash-fnv1a-384")
                );
            }
            let message = outcome.into_result().unwrap_err().to_string();
            assert!(
                message.contains("injected slot publication failure"),
                "{message}"
            );
            for slot in ["fast", "quality"] {
                let status = if rejected == slot || rejected == "both" {
                    "failed"
                } else {
                    "completed"
                };
                assert!(
                    message.contains(&format!("{slot} pass {status}")),
                    "{message}"
                );
            }
        }

        let storage = Storage::open_memory()?;
        assert!(generate_two_tier_embeddings(&storage, &EmbeddingConfig::default()).is_err());
        assert_eq!(storage.embedding_count()?, 0);
        Ok(())
    }

    #[test]
    fn indexing_models_validate_both_tiers_before_replacing_vectors() -> Result<()> {
        use crate::{EmbeddingConfig, generate_embeddings_with_config};

        let mut storage = Storage::open_memory()?;
        storage.store_likes(&[Like {
            tweet_id: "9007199254740993".into(),
            full_text: Some("retrieval model selection".into()),
            expanded_url: None,
        }])?;
        let mut config = EmbeddingConfig {
            show_progress: false,
            two_tier: true,
            fast_model: Some("hash".into()),
            quality_model: Some("fnv1a".into()),
            dimensions: Some(128),
            ..EmbeddingConfig::default()
        };
        generate_embeddings_with_config(&storage, &config)?;
        for slot in ["fast", "quality"] {
            assert_eq!(storage.embedding_count_for_model(slot)?, 1);
            assert_eq!(storage.sample_embedding(slot)?.unwrap().len(), 128);
            assert_eq!(
                storage.get_embedding_model(slot)?.as_deref(),
                Some("hash-fnv1a-384")
            );
        }
        let fast_generation = storage.get_embedding_generation("fast")?;
        let quality_generation = storage.get_embedding_generation("quality")?;
        config.dimensions = Some(256);
        for quality in ["unknown-quality", "all-MiniLM-L6-v2"] {
            config.quality_model = Some(quality.into());
            assert!(generate_embeddings_with_config(&storage, &config).is_err());
            assert_eq!(storage.sample_embedding("fast")?.unwrap().len(), 128);
            assert_eq!(storage.get_embedding_generation("fast")?, fast_generation);
            assert_eq!(
                storage.get_embedding_generation("quality")?,
                quality_generation
            );
        }
        Ok(())
    }

    #[test]
    fn gemma_ingestion_prompts_documents_and_keeps_source_chunk_offsets() -> Result<()> {
        use crate::embedder::EmbedderResult;
        use std::sync::Mutex;

        struct RecordingGemma(Mutex<Vec<String>>);
        impl Embedder for RecordingGemma {
            fn embed(&self, input: &str) -> EmbedderResult<Vec<f32>> {
                self.0.lock().unwrap().push(input.to_string());
                Ok(vec![1.0])
            }
            fn id(&self) -> &'static str {
                crate::model_registry::EMBEDDER_EMBEDDINGGEMMA_300M
            }
            fn dimension(&self) -> usize {
                1
            }
            fn is_semantic(&self) -> bool {
                true
            }
            fn document_chunks(&self, text: &str) -> EmbedderResult<Vec<std::ops::Range<usize>>> {
                Ok(vec![0..5, 5..text.len()])
            }
        }

        let model = RecordingGemma(Mutex::default());
        let storage = Storage::open_memory()?;
        let hash = content_hash("title: none | text: short");
        assert_eq!(super::embedding_content_hash(&model, "short"), hash);
        let rows = super::embed_hashed_documents(&model, &[("doc".into(), "short".into(), hash)])?;
        assert_eq!(rows[0].0, hash);
        let text = "firstsecond";
        super::embed_document_chunks(&storage, &model, "long", "tweet", text, "quality")?;
        assert_eq!(
            *model.0.lock().unwrap(),
            [
                "title: none | text: short",
                "title: none | text: first",
                "title: none | text: second",
            ]
        );
        assert!(storage.document_chunks_match(
            "long",
            "tweet",
            "quality",
            &[
                (0..5, content_hash("title: none | text: first")),
                (5..11, content_hash("title: none | text: second"))
            ],
            1,
        )?);
        Ok(())
    }

    struct FailingEmbedder {
        missing_batch: bool,
    }

    impl Embedder for FailingEmbedder {
        fn embed(&self, text: &str) -> crate::embedder::EmbedderResult<Vec<f32>> {
            match text {
                "failure" => Err(crate::embedder::EmbedderError::EmbeddingFailed(
                    "fixture inference error".to_string(),
                )),
                "short" => Ok(vec![1.0]),
                "nan" => Ok(vec![f32::NAN, 0.0]),
                "overflow" => Ok(vec![f32::MAX, 0.0]),
                _ => Ok(vec![0.6, 0.8]),
            }
        }

        fn embed_batch(&self, texts: &[&str]) -> crate::embedder::EmbedderResult<Vec<Vec<f32>>> {
            if self.missing_batch {
                Ok(Vec::new())
            } else {
                texts.iter().map(|text| self.embed(text)).collect()
            }
        }

        fn dimension(&self) -> usize {
            2
        }
        fn id(&self) -> &str {
            "fixture-semantic"
        }
        fn is_semantic(&self) -> bool {
            true
        }
    }

    #[derive(Default)]
    struct CountingMrlEmbedder {
        calls: AtomicUsize,
    }

    impl Embedder for CountingMrlEmbedder {
        fn embed(&self, _text: &str) -> crate::embedder::EmbedderResult<Vec<f32>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.truncate_embedding(&[0.3, 0.4, 0.866_025_4], 2)
        }

        fn dimension(&self) -> usize {
            2
        }

        fn id(&self) -> &'static str {
            "fixture-mrl"
        }

        fn is_semantic(&self) -> bool {
            true
        }

        fn supports_mrl(&self) -> bool {
            true
        }
    }

    struct RetrievalEmbedder {
        name: &'static str,
        mrl: bool,
        inputs: std::sync::Mutex<Vec<String>>,
    }

    impl Embedder for RetrievalEmbedder {
        fn embed(&self, text: &str) -> crate::embedder::EmbedderResult<Vec<f32>> {
            self.inputs.lock().unwrap().push(text.to_string());
            Ok(vec![0.0, 1.0])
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
    fn embedding_pages_reuse_prior_inference_without_mixing_slots_or_chunked_inputs() -> Result<()> {
        let source = Storage::open_memory()?;
        let embedder = HashEmbedder::new(8);
        let text = "repeated archive text";
        let hash = super::embedding_content_hash(&embedder, text);
        let different = [0.25; 8];
        source.store_embedding_with_model("same-id", "like", &different, Some(&hash), "quality")?;
        source.store_document_chunks(
            "same-id", "dm", "fast", &[(0..text.len(), hash)], &[different.to_vec()],
        )?;
        let stage = source.stage_embedding_slot("fast", true)?;
        assert!(!stage.whole_document_matches("same-id", "dm", &hash)?);
        assert!(!stage.whole_document_matches("same-id", "like", &hash)?);
        assert!(stage.storage().reusable_whole_document_vector("fast", &hash)?.is_none());

        let docs = (0..1000).map(|i| (i.to_string(), "like", text.to_owned(), hash)).collect();
        let mut first = super::EmbeddingPage::prepare(stage.storage(), "fast", docs)?;
        assert_eq!(first.missing.len(), 1);
        first.vectors.extend(super::embed_hashed_documents(&embedder, &first.missing)?);
        assert_eq!(first.store(stage.storage(), "fast", 50)?, 1000);
        assert!(stage.whole_document_matches("0", "like", &hash)?);
        assert!(!stage.whole_document_matches("0", "dm", &hash)?);
        assert!(!stage.whole_document_matches("0", "like", &[0; 32])?);

        // The previous page is gone from memory. Repeating the content in
        // another collection must require no new inference and retain its ID.
        let second = super::EmbeddingPage::prepare(
            stage.storage(), "fast", vec![("0".into(), "dm", text.into(), hash)],
        )?;
        assert!(second.missing.is_empty());
        assert_ne!(second.vectors[&hash], different);
        assert_eq!(second.store(stage.storage(), "fast", 50)?, 1);
        assert!(stage.whole_document_matches("0", "dm", &hash)?);
        assert_eq!(source.embedding_count_for_model("fast")?, 1);
        assert_eq!(source.embedding_count_for_model("quality")?, 1);
        Ok(())
    }

    #[test]
    fn retrieval_instructions_rebuild_old_vectors_once_in_every_slot() -> Result<()> {
        let text = "The archived café and 中文 text remain unchanged.";
        let legacy_mrl = CountingMrlEmbedder::default();
        for (name, prefix, mrl) in [
            ("multilingual-e5-small", "passage: ", false),
            ("nomic-embed-text-v1.5", "search_document: ", true),
        ] {
            // Nomic must also invalidate the previous MRL repair's hash, not
            // just the original unversioned hash of the plain document text.
            let old_hash = if mrl {
                super::embedding_content_hash(&legacy_mrl, text)
            } else {
                content_hash(text)
            };
            let prepared = format!("{prefix}{text}");
            for model_id in ["default", "fast", "quality"] {
                let storage = Storage::open_memory()?;
                let model = RetrievalEmbedder {
                    name,
                    mrl,
                    inputs: std::sync::Mutex::default(),
                };
                let new_hash = super::embedding_content_hash(&model, text);
                assert_ne!(new_hash, old_hash);
                if !mrl {
                    assert_eq!(new_hash, content_hash(&prepared));
                }

                storage.set_embedding_model(model_id, name)?;
                let old_chunks = [(0..text.len(), old_hash)];
                storage.store_document_chunks(
                    "post",
                    "tweet",
                    model_id,
                    &old_chunks,
                    &[vec![1.0, 0.0]],
                )?;
                let generation = storage.get_embedding_generation(model_id)?;
                let stage = storage.stage_embedding_slot(model_id, true)?;
                assert_eq!(
                    super::embed_document_chunks(
                        stage.storage(),
                        &model,
                        "post",
                        "tweet",
                        text,
                        model_id,
                    )?,
                    1
                );
                assert_eq!(
                    model.inputs.lock().unwrap().as_slice(),
                    std::slice::from_ref(&prepared)
                );
                assert!(storage.document_chunks_match(
                    "post",
                    "tweet",
                    model_id,
                    &old_chunks,
                    2
                )?);
                assert_eq!(storage.get_embedding_generation(model_id)?, generation);

                storage.publish_embedding_slot(stage, model_id, name)?;
                assert!(storage.document_chunks_match(
                    "post",
                    "tweet",
                    model_id,
                    &[(0..text.len(), new_hash)],
                    2,
                )?);
                assert_eq!(storage.get_embedding("post", "tweet")?.unwrap(), [0.0, 1.0]);
                assert_ne!(storage.get_embedding_generation(model_id)?, generation);

                let next_stage = storage.stage_embedding_slot(model_id, true)?;
                assert_eq!(
                    super::embed_document_chunks(
                        next_stage.storage(),
                        &model,
                        "post",
                        "tweet",
                        text,
                        model_id,
                    )?,
                    0
                );
                assert_eq!(model.inputs.lock().unwrap().len(), 1);
            }

            // Short non-tweet documents use the separate hashed-document path.
            let model = RetrievalEmbedder {
                name,
                mrl,
                inputs: std::sync::Mutex::default(),
            };
            let expected_hash = super::embedding_content_hash(&model, text);
            let documents = [("message".to_string(), text.to_string(), expected_hash)];
            let generated = super::embed_hashed_documents(&model, &documents)?;
            assert_eq!(generated, vec![(expected_hash, vec![0.0, 1.0])]);
            assert_eq!(*model.inputs.lock().unwrap(), [prepared]);
        }
        Ok(())
    }

    #[test]
    fn nomic_layer_norm_revision_excludes_legacy_literal_prefix_cache_hits() -> Result<()> {
        let text = "body containing café and 中文";
        let prepared = format!("search_document: {text}");
        let legacy_mrl = CountingMrlEmbedder::default();
        let legacy_prefixed_hash = super::embedding_content_hash(&legacy_mrl, &prepared);
        let storage = Storage::open_memory()?;
        // This old archived document literally started with the new prefix.
        // Its raw input equals the new document's prepared input, but it was
        // embedded before the full-vector LayerNorm correction.
        storage.store_embeddings_batch_with_model(
            &[(
                "legacy".to_string(),
                "like".to_string(),
                vec![1.0, 0.0],
                Some(legacy_prefixed_hash),
            )],
            "default",
        )?;
        assert_eq!(
            storage
                .load_embeddings_by_hashes_for_model(&[legacy_prefixed_hash], "default")?
                .len(),
            1
        );
        for name in ["nomic-embed-text-v1.5", "NOMIC-AI/NOMIC-EMBED-TEXT-V1.5"] {
            // The model's normalization revision is independent of whether
            // the caller asks for its native or a truncated representation.
            for mrl in [false, true] {
                let model = RetrievalEmbedder {
                    name,
                    mrl,
                    inputs: std::sync::Mutex::default(),
                };
                let current_hash = super::embedding_content_hash(&model, text);
                assert_ne!(current_hash, content_hash(text));
                assert_ne!(current_hash, content_hash(&prepared));
                assert_ne!(
                    current_hash,
                    super::embedding_content_hash(&legacy_mrl, text)
                );
                assert_ne!(current_hash, legacy_prefixed_hash);
                assert!(
                    storage
                        .load_embeddings_by_hashes_for_model(&[current_hash], "default")?
                        .is_empty()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn mrl_hash_revision_preserves_other_models_and_distinguishes_legacy_vectors() {
        let hash_model = HashEmbedder::default();
        let semantic_model = FailingEmbedder {
            missing_batch: false,
        };
        let mrl_model = CountingMrlEmbedder::default();
        for text in ["", "identical archived text", "Unicode é 🦀\0body"] {
            let legacy = content_hash(text);
            assert_eq!(super::embedding_content_hash(&hash_model, text), legacy);
            assert_eq!(super::embedding_content_hash(&semantic_model, text), legacy);
            assert_ne!(super::embedding_content_hash(&mrl_model, text), legacy);
        }
    }

    #[test]
    fn legacy_mrl_chunks_are_regenerated_atomically_then_reused() -> Result<()> {
        let text = "The archived text, model and chunk boundaries are unchanged.";
        let legacy_chunks = [(0..text.len(), content_hash(text))];
        for model_id in ["default", "fast", "quality"] {
            let storage = Storage::open_memory()?;
            let model = CountingMrlEmbedder::default();
            storage.set_embedding_model(model_id, model.model_name())?;
            storage.store_document_chunks(
                "post",
                "tweet",
                model_id,
                &legacy_chunks,
                &[vec![0.3, 0.4]],
            )?;
            let legacy_vector = storage.get_embedding("post", "tweet")?.unwrap();
            let legacy_generation = storage.get_embedding_generation(model_id)?;

            let stage = storage.stage_embedding_slot(model_id, true)?;
            let replaced = super::embed_document_chunks(
                stage.storage(),
                &model,
                "post",
                "tweet",
                text,
                model_id,
            )?;
            assert_eq!(
                replaced, 1,
                "legacy vectors must not pass the unchanged-text cache check"
            );
            assert_eq!(model.calls.load(Ordering::Relaxed), 1);
            assert_eq!(
                storage.get_embedding("post", "tweet")?.unwrap(),
                legacy_vector
            );
            assert_eq!(
                storage.get_embedding_generation(model_id)?,
                legacy_generation
            );
            assert!(storage.document_chunks_match("post", "tweet", model_id, &legacy_chunks, 2)?);

            storage.publish_embedding_slot(stage, model_id, model.model_name())?;
            let repaired = storage.get_embedding("post", "tweet")?.unwrap();
            assert!((crate::embedder::dot_product(&repaired, &repaired) - 1.0).abs() < 0.001);
            assert_ne!(repaired, legacy_vector);
            assert_ne!(
                storage.get_embedding_generation(model_id)?,
                legacy_generation
            );

            let next_stage = storage.stage_embedding_slot(model_id, true)?;
            assert_eq!(
                super::embed_document_chunks(
                    next_stage.storage(),
                    &model,
                    "post",
                    "tweet",
                    text,
                    model_id,
                )?,
                0
            );
            assert_eq!(
                model.calls.load(Ordering::Relaxed),
                1,
                "repaired vectors should reuse the next import"
            );
        }
        Ok(())
    }

    #[test]
    fn semantic_document_batches_preserve_prompts_order_and_content_hashes() -> Result<()> {
        use crate::embedder::EmbedderResult;
        use std::sync::Mutex;

        struct BatchModel(Mutex<Vec<usize>>);
        impl Embedder for BatchModel {
            fn embed(&self, _text: &str) -> EmbedderResult<Vec<f32>> {
                panic!("short semantic documents must use batch inference");
            }
            fn embed_batch(&self, texts: &[&str]) -> EmbedderResult<Vec<Vec<f32>>> {
                self.0.lock().unwrap().push(texts.len());
                Ok(texts
                    .iter()
                    .map(|text| {
                        let number: u8 = text.strip_prefix("passage: doc ").unwrap().parse().unwrap();
                        vec![f32::from(number), 1.0]
                    })
                    .collect())
            }
            fn id(&self) -> &str {
                "multilingual-e5-small"
            }
            fn dimension(&self) -> usize {
                2
            }
            fn is_semantic(&self) -> bool {
                true
            }
        }
        let documents: Vec<_> = (0_u8..67)
            .map(|id| (id.to_string(), format!("doc {id}"), [id; 32]))
            .collect();
        let model = BatchModel(Mutex::default());
        let rows = super::embed_hashed_documents(&model, &documents)?;
        assert_eq!(*model.0.lock().unwrap(), [32, 32, 3]);
        assert_eq!(rows.len(), documents.len());
        for ((hash, vector), (_, _, expected_hash)) in rows.iter().zip(&documents) {
            assert_eq!(hash, expected_hash);
            assert_eq!(vector, &[f32::from(expected_hash[0]), 1.0]);
        }
        let incomplete = FailingEmbedder { missing_batch: true };
        assert!(super::embed_hashed_documents(&incomplete, &documents).is_err());
        Ok(())
    }

    #[test]
    fn document_embedding_errors_are_not_successful_partial_batches() -> Result<()> {
        let embedder = FailingEmbedder {
            missing_batch: false,
        };
        for text in ["failure", "short", "nan", "overflow"] {
            let documents = vec![
                ("good".to_string(), "ordinary text".to_string(), [1; 32]),
                ("bad".to_string(), text.to_string(), [2; 32]),
            ];
            let error = super::embed_hashed_documents(&embedder, &documents).unwrap_err();
            assert!(error.to_string().contains("bad"), "{error}");
        }
        let documents = [("good".to_string(), "ordinary text".to_string(), [1; 32])];
        let vectors = super::embed_hashed_documents(&embedder, &documents)?;
        assert_eq!(vectors.len(), 1);
        assert_eq!(vectors[0].0, [1; 32]);
        assert_eq!(vectors[0].1.len(), 2);
        Ok(())
    }

    #[test]
    fn incomplete_chunk_batches_preserve_existing_typed_document_vectors() -> Result<()> {
        let storage = Storage::open_memory()?;
        let chunks = [(0..3, [1; 32])];
        let kinds = ["tweet", "like", "dm", "grok", "bookmark"];
        for kind in kinds {
            storage.store_document_chunks("shared", kind, "default", &chunks, &[vec![1.0, 0.0]])?;
        }
        let generation = storage.get_embedding_generation("default")?;
        let embedder = FailingEmbedder {
            missing_batch: true,
        };
        for kind in kinds {
            assert!(
                super::embed_document_chunks(
                    &storage,
                    &embedder,
                    "shared",
                    kind,
                    "replacement text",
                    "default",
                )
                .is_err()
            );
            assert!(storage.document_chunks_match("shared", kind, "default", &chunks, 2)?);
        }
        assert_eq!(storage.embedding_count()?, i64::try_from(kinds.len())?);
        assert_eq!(storage.get_embedding_generation("default")?, generation);
        Ok(())
    }

    #[test]
    fn non_post_chunk_selection_obeys_model_windows_and_skips_blank_text() -> Result<()> {
        let embedder = HashEmbedder::default();
        let short = "é".repeat(800);
        let long = format!("{short}é");
        let blank = " \t\n".repeat(800);
        for kind in ["like", "dm", "grok", "bookmark"] {
            assert!(!super::document_needs_chunks(
                &embedder, "id", kind, &short
            )?);
            assert!(super::document_needs_chunks(&embedder, "id", kind, &long)?);
            assert!(!super::document_needs_chunks(&embedder, "id", kind, "")?);
            assert!(!super::document_needs_chunks(
                &embedder, "id", kind, &blank
            )?);
        }
        Ok(())
    }

    #[test]
    fn unrecorded_semantic_vectors_cannot_be_reused_by_dimension_alone() -> Result<()> {
        let storage = Storage::open_memory()?;
        storage.store_embedding("doc", "like", &[0.6, 0.8], None)?;
        let config = crate::EmbeddingConfig {
            model: Some("fixture-semantic".to_string()),
            use_semantic: true,
            ..crate::EmbeddingConfig::default()
        };
        let embedder = FailingEmbedder {
            missing_batch: false,
        };
        assert!(!super::stored_model_matches_target(
            &storage, "default", &config, &embedder
        )?);
        storage.set_embedding_model("default", "fixture-semantic")?;
        assert!(super::stored_model_matches_target(
            &storage, "default", &config, &embedder
        )?);
        Ok(())
    }

    #[test]
    fn post_chunks_cover_tail_and_replace_edits_idempotently() -> Result<()> {
        let storage = Storage::open_memory()?;
        let embedder = HashEmbedder::default();
        let text = format!(
            "{}\n```rust\n{}\n```\nRare tail: orbital telescope spectroscopy 🔭",
            "opening paragraph ".repeat(250),
            "let middle = 42;\n".repeat(100)
        );
        let count =
            super::embed_document_chunks(&storage, &embedder, "post", "tweet", &text, "default")?;
        assert!(count > 5);
        storage.set_embedding_model("default", "hash-fnv1a-384")?;
        assert_eq!(
            super::embed_document_chunks(&storage, &embedder, "post", "tweet", &text, "default")?,
            0
        );
        assert_eq!(storage.embedding_count()?, i64::try_from(count)?);
        let index = crate::vector::InMemoryVectorIndex::load_from_storage(&storage)?;
        let query = embedder.embed("orbital telescope spectroscopy")?;
        let hits = index.search_top_k(&query, 10, None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "post");
        // This deterministic hash model measures lexical overlap, not semantic
        // quality. The tail must improve retrieval over the legacy prefix.
        let truncated = embedder.embed(&canonicalize_for_embedding(&text))?;
        let prefix_score = crate::embedder::dot_product(&query, &truncated);
        assert!(
            hits[0].score > prefix_score,
            "tail score {} must exceed truncated-prefix score {prefix_score}",
            hits[0].score
        );
        // An edit limited to the previously truncated tail must invalidate it.
        let changed = format!("{text} New ending: geothermal energy.");
        assert!(
            super::embed_document_chunks(
                &storage, &embedder, "post", "tweet", &changed, "default",
            )? > 0
        );
        // Shortening a post removes all its obsolete chunk vectors.
        assert_eq!(
            super::embed_document_chunks(
                &storage,
                &embedder,
                "post",
                "tweet",
                "short edited post",
                "default",
            )?,
            1
        );
        assert_eq!(storage.embedding_count()?, 1);
        Ok(())
    }

    #[test]
    fn format_number_adds_separators() {
        assert_eq!(format_number(0), "0");
        assert_eq!(format_number(999), "999");
        assert_eq!(format_number(1000), "1,000");
        assert_eq!(format_number(12_345_678), "12,345,678");
        assert_eq!(format_number(-12_345), "-12,345");
    }

    #[test]
    fn format_relative_date_thresholds() {
        let base = Utc
            .with_ymd_and_hms(2025, 1, 10, 12, 0, 0)
            .single()
            .unwrap();

        assert_eq!(
            format_relative_date_with_base(base - Duration::seconds(30), base),
            "just now"
        );
        assert_eq!(
            format_relative_date_with_base(base - Duration::minutes(5), base),
            "5m ago"
        );
        assert_eq!(
            format_relative_date_with_base(base - Duration::hours(3), base),
            "3h ago"
        );
        assert_eq!(
            format_relative_date_with_base(base - Duration::days(2), base),
            "2d ago"
        );

        let same_year = Utc.with_ymd_and_hms(2025, 1, 1, 0, 0, 0).single().unwrap();
        assert_eq!(format_relative_date_with_base(same_year, base), "Jan 01");

        let different_year = Utc
            .with_ymd_and_hms(2024, 12, 11, 0, 0, 0)
            .single()
            .unwrap();
        assert_eq!(
            format_relative_date_with_base(different_year, base),
            "Dec 11, 2024"
        );

        let future = base + Duration::days(2);
        assert_eq!(
            format_relative_date_with_base(future, base),
            future.format("%b %d, %Y").to_string()
        );
    }

    #[test]
    fn csv_escape_text_sanitizes_newlines_and_quotes() {
        let input = "Hello\r\n\"world\", ok";
        let escaped = csv_escape_text(input);
        assert_eq!(escaped, "Hello  \"\"world\"\", ok");
    }

    #[test]
    fn format_duration_thresholds() {
        assert_eq!(format_duration(StdDuration::from_millis(120)), "120.0ms");
        assert_eq!(format_duration(StdDuration::from_millis(1500)), "1.50s");
        assert_eq!(format_duration(StdDuration::from_secs(75)), "1m 15s");
        assert_eq!(format_duration(StdDuration::from_secs(7260)), "2h 01m");
    }

    #[test]
    fn format_short_id_truncates_long_ids() {
        assert_eq!(format_short_id("short"), "short");
        assert_eq!(format_short_id("1234567890123"), "1234...0123");
    }

    #[test]
    fn format_bytes_i64_clamps_negative() {
        assert_eq!(format_bytes_i64(-5), "0 B");
    }

    fn seed_storage(storage: &mut Storage, base: DateTime<Utc>) -> Result<()> {
        let tweet = Tweet {
            id: "t1".to_string(),
            referenced_tweets: Vec::new(),
            created_at: base,
            full_text: "hello world".to_string(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: None,
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: Vec::new(),
            user_mentions: Vec::new(),
            urls: vec![TweetUrl {
                url: "https://example.com".to_string(),
                expanded_url: None,
                display_url: None,
            }],
            media: Vec::new(),
        };
        storage.store_tweets(&[tweet])?;

        let like = Like {
            tweet_id: "l1".to_string(),
            full_text: Some("liked tweet".to_string()),
            expanded_url: None,
        };
        storage.store_likes(&[like])?;

        let dm = DirectMessage {
            id: "dm1".to_string(),
            conversation_id: "conv1".to_string(),
            sender_id: "u1".to_string(),
            recipient_id: "u2".to_string(),
            text: "dm body".to_string(),
            created_at: base,
            urls: Vec::new(),
            media_urls: Vec::new(),
            media_paths: Default::default(),
        };
        storage.store_dm_conversations(&[DmConversation {
            conversation_id: "conv1".to_string(),
            messages: vec![dm],
        }])?;

        let grok = GrokMessage {
            chat_id: "chat1".to_string(),
            message: "grok response".to_string(),
            sender: "user".to_string(),
            created_at: base,
            grok_mode: None,
        };
        storage.store_grok_messages(&[grok])?;

        Ok(())
    }

    fn generate_embeddings_sequential(storage: &Storage) -> Result<()> {
        let embedder = HashEmbedder::default();
        let mut batch: EmbedBatch = Vec::new();

        for tweet in storage.get_all_tweets(None)? {
            let canonical = canonicalize_for_embedding(&tweet.full_text);
            if canonical.is_empty() {
                continue;
            }
            let hash = content_hash(&canonical);
            let embedding = embedder.embed(&canonical)?;
            batch.push((tweet.id, "tweet".to_string(), embedding, Some(hash)));
        }

        for like in storage.get_all_likes(None)? {
            let Some(text) = like.full_text else {
                continue;
            };
            if text.is_empty() {
                continue;
            }
            let canonical = canonicalize_for_embedding(&text);
            if canonical.is_empty() {
                continue;
            }
            let hash = content_hash(&canonical);
            let embedding = embedder.embed(&canonical)?;
            batch.push((like.tweet_id, "like".to_string(), embedding, Some(hash)));
        }

        for dm in storage.get_all_dms(None)? {
            if dm.text.is_empty() {
                continue;
            }
            let canonical = canonicalize_for_embedding(&dm.text);
            if canonical.is_empty() {
                continue;
            }
            let hash = content_hash(&canonical);
            let embedding = embedder.embed(&canonical)?;
            batch.push((dm.id, "dm".to_string(), embedding, Some(hash)));
        }

        for msg in storage.get_all_grok_messages(None)? {
            if msg.message.is_empty() {
                continue;
            }
            let canonical = canonicalize_for_embedding(&msg.message);
            if canonical.is_empty() {
                continue;
            }
            let hash = content_hash(&canonical);
            let embedding = embedder.embed(&canonical)?;
            let doc_id = msg.search_document_id();
            batch.push((doc_id, "grok".to_string(), embedding, Some(hash)));
        }

        if !batch.is_empty() {
            storage.store_embeddings_batch(&batch)?;
        }

        Ok(())
    }

    #[test]
    fn generate_embeddings_matches_sequential_output() -> Result<()> {
        let base = Utc
            .with_ymd_and_hms(2025, 1, 10, 12, 0, 0)
            .single()
            .unwrap();

        let mut storage_seq = Storage::open_memory()?;
        seed_storage(&mut storage_seq, base)?;
        generate_embeddings_sequential(&storage_seq)?;
        let mut seq = storage_seq.load_all_embeddings()?;

        let mut storage_par = Storage::open_memory()?;
        seed_storage(&mut storage_par, base)?;
        generate_embeddings(&storage_par, false)?;
        let mut par = storage_par.load_all_embeddings()?;

        seq.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        par.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        assert_eq!(seq.len(), par.len());
        for ((id_a, ty_a, emb_a), (id_b, ty_b, emb_b)) in seq.iter().zip(par.iter()) {
            assert_eq!(id_a, id_b);
            assert_eq!(ty_a, ty_b);
            assert_eq!(emb_a.len(), emb_b.len());
            for (a, b) in emb_a.iter().zip(emb_b.iter()) {
                assert!((a - b).abs() < 1e-6);
            }
        }

        Ok(())
    }

    #[test]
    fn test_stored_model_matches_target_detects_model_and_dimension_upgrades() -> Result<()> {
        use crate::{
            EmbeddingConfig, generate_embeddings_with_config, stored_model_matches_target,
        };
        let base = Utc
            .with_ymd_and_hms(2025, 1, 10, 12, 0, 0)
            .single()
            .unwrap();
        let mut storage = Storage::open_memory()?;
        seed_storage(&mut storage, base)?;

        // Initial pass: default 384d hash embeddings
        generate_embeddings(&storage, false)?;
        assert_eq!(
            storage.get_embedding_model("default")?.as_deref(),
            Some("hash-fnv1a-384")
        );

        let hash_embedder_384 = HashEmbedder::new(384);
        let hash_cfg_384 = EmbeddingConfig {
            show_progress: false,
            use_semantic: false,
            model: None,
            dimensions: None,
            two_tier: false,
            fast_model: None,
            quality_model: None,
        };
        assert!(stored_model_matches_target(
            &storage,
            "default",
            &hash_cfg_384,
            &hash_embedder_384
        )?);

        // Upgrading to semantic (use_semantic = true) must NOT match stored hash model
        let semantic_cfg = EmbeddingConfig {
            show_progress: false,
            use_semantic: true,
            model: None,
            dimensions: None,
            two_tier: false,
            fast_model: None,
            quality_model: None,
        };
        assert!(!stored_model_matches_target(
            &storage,
            "default",
            &semantic_cfg,
            &hash_embedder_384
        )?);

        // Changing dimensions (e.g. 128d hash) must NOT match 384d stored embeddings
        // and re-running generate_embeddings_with_config must overwrite with 128d vectors!
        storage.store_embedding("obsolete", "like", &[0.5; 384], None)?;
        storage.store_embedding_with_model("quality", "tweet", &[0.0, 1.0], None, "quality")?;
        let quality_before = storage.load_all_embeddings_raw_filtered(Some("quality"))?;
        let old_generation = storage.get_embedding_generation("default")?;
        let hash_cfg_128 = EmbeddingConfig {
            show_progress: false,
            use_semantic: false,
            model: None,
            dimensions: Some(128),
            two_tier: false,
            fast_model: None,
            quality_model: None,
        };
        generate_embeddings_with_config(&storage, &hash_cfg_128)?;
        assert_eq!(
            crate::embed_document_chunks(
                &storage,
                &HashEmbedder::new(128),
                "t1",
                "tweet",
                "hello world",
                "default",
            )?,
            0,
            "reindexing an unchanged tweet at the same dimension must reuse its vector"
        );
        let sample = storage
            .sample_embedding("default")?
            .expect("sample embedding present");
        assert_eq!(sample.len(), 128);
        assert!(
            storage
                .load_all_embeddings_filtered(Some("default"))?
                .iter()
                .all(|(id, _, vector)| id != "obsolete" && vector.len() == 128)
        );
        assert_eq!(
            storage.load_all_embeddings_raw_filtered(Some("quality"))?,
            quality_before
        );
        assert_ne!(storage.get_embedding_generation("default")?, old_generation);

        Ok(())
    }
}
