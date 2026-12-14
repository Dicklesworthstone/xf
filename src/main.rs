//! xf - Ultra-fast X data archive search CLI
//!
//! Main entry point for the xf command-line tool.

mod export;
mod federated;
mod index_input;
mod http_search;

use anyhow::{Context, Result};
use chrono::{DateTime, Datelike, NaiveDate, TimeZone, Utc};
use colored::control;
use index_input::Collection;
use rayon::ThreadPoolBuilder;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, IsTerminal};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};
use tracing::{info, warn};
use xf::logging::{LogConfig, init_logging};

use xf::benchmark::datasets::BenchmarkCorpus;
use xf::benchmark::reporters;
use xf::benchmark::runner::{BenchmarkConfig, BenchmarkMetadata, run_full_benchmark};
use xf::canonicalize::canonicalize_for_embedding;
use xf::cli;
use xf::config::Config;
use xf::date_parser;
use xf::embedder::Embedder;
use xf::embedder_resolution::{QualityQuery, QueryInferenceCache, QueryVectorCache};
use xf::hybrid::{self, SearchMode};
use xf::model_registry::{EmbedderConfig, ModelRegistry};
use xf::output::{
    EmbeddingReport, ImportReport, IndexReport, OperationReport, Output, OutputFormat as OutFmt,
    Verbosity, format_operation_report,
};
use xf::quality_deadline::{QualityOutcome, QualityPolicy, QualityRefiner};
use xf::repl;
use xf::search;
use xf::search_results::apply_search_filters;
use xf::stats_analytics::{self, ContentStats, EngagementStats, TemporalStats};
use xf::vector::{
    VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME, VectorIndex, VectorSnapshot,
    VectorSnapshotCache, vector_index_filename, write_primary_vector_index,
    write_vector_index_named,
};
use xf::{
    ArchiveParser, ArchiveStats, CONTENT_DIVIDER_WIDTH, Cli, Commands, DataType, ExportFormat,
    HEADER_DIVIDER_WIDTH, ListTarget, OutputFormat, SearchEngine, SearchResult, SearchResultType,
    SearchType, SortOrder, Storage, TweetUrl, VALID_CONFIG_KEYS, VALID_OUTPUT_FIELDS,
    csv_escape_text, find_closest_match, format_bytes, format_duration, format_error,
    format_number, format_number_u64, format_number_usize, format_optional_date,
    format_relative_date, format_short_id,
};

/// Cache container for the `VectorIndex`.
struct VectorIndexCache {
    index: OnceLock<Arc<VectorSnapshot>>,
    meta: OnceLock<CacheMeta>,
    init_lock: Mutex<()>,
    /// Fast-tier index for two-tier search.
    fast_index: OnceLock<Option<Arc<VectorSnapshot>>>,
    fast_meta: OnceLock<CacheMeta>,
    /// Quality-tier index for two-tier search.
    quality_index: OnceLock<Option<Arc<VectorSnapshot>>>,
    quality_meta: OnceLock<CacheMeta>,
    snapshots: Arc<VectorSnapshotCache>,
}

impl VectorIndexCache {
    #[cfg(test)]
    fn new() -> Self {
        Self::with_snapshots(Arc::default())
    }

    fn with_snapshots(snapshots: Arc<VectorSnapshotCache>) -> Self {
        Self {
            index: OnceLock::new(),
            meta: OnceLock::new(),
            init_lock: Mutex::new(()),
            fast_index: OnceLock::new(),
            fast_meta: OnceLock::new(),
            quality_index: OnceLock::new(),
            quality_meta: OnceLock::new(),
            snapshots,
        }
    }

    fn meta(&self) -> Option<&CacheMeta> {
        self.meta.get()
    }

    #[cfg(test)]
    fn index(&self) -> Option<&VectorIndex> {
        self.index.get().map(|snapshot| snapshot.index())
    }

    fn ensure_current(&self, storage: &Storage, db_path: &Path) -> Result<()> {
        let meta = self.meta.get().context("Missing vector cache metadata")?;
        anyhow::ensure!(
            !meta.is_stale(storage, db_path)?,
            "Embeddings changed after loading; restart xf to load the current vectors and model"
        );
        Ok(())
    }

    fn current_meta(&self, storage: &Storage, index: &VectorIndex) -> Result<&CacheMeta> {
        let entries = [
            (
                self.index.get().map(|snapshot| snapshot.index()),
                self.meta.get(),
            ),
            (
                self.fast_index
                    .get()
                    .and_then(Option::as_ref)
                    .map(|snapshot| snapshot.index()),
                self.fast_meta.get(),
            ),
            (
                self.quality_index
                    .get()
                    .and_then(Option::as_ref)
                    .map(|snapshot| snapshot.index()),
                self.quality_meta.get(),
            ),
        ];
        let meta = entries
            .into_iter()
            .find_map(|(cached, meta)| {
                cached
                    .filter(|cached| std::ptr::eq(*cached, index))
                    .and(meta)
            })
            .context("Missing generation for cached vector index")?;
        meta.ensure_generation(storage)?;
        Ok(meta)
    }

    fn load<'a>(
        &'a self,
        storage: &Storage,
        db_path: &Path,
        index_path: &Path,
    ) -> Result<(&'a VectorIndex, bool)> {
        if let Some(index) = self.index.get() {
            self.ensure_current(storage, db_path)?;
            return Ok((index.index(), false));
        }

        let _guard = self
            .init_lock
            .lock()
            .map_err(|err| anyhow::anyhow!("lock vector index initialization: {err}"))?;
        if let Some(index) = self.index.get() {
            self.ensure_current(storage, db_path)?;
            return Ok((index.index(), false));
        }

        info!("Selecting current vector snapshot...");
        let start = Instant::now();

        // Keep the selected slot with the cached vectors so a later publication
        // cannot make their query embedder resolve from a different slot.
        let model_id = storage.primary_embedding_model_id()?;
        let generation = storage.get_embedding_generation(&model_id)?;
        let index = self.snapshots.load(storage, Some(index_path), &model_id)?;

        // Collect stats for staleness checking
        let type_counts = index.type_counts().clone();
        let embedding_count = index.index().len();

        let db_mtime = db_path
            .metadata()
            .and_then(|meta| meta.modified())
            .context("read database mtime")?;
        let meta = CacheMeta {
            db_mtime,
            embedding_count,
            type_counts,
            model_id,
            generation,
        };
        anyhow::ensure!(
            !meta.is_stale(storage, db_path)?,
            "Embeddings changed while loading; retry the search"
        );
        let _ = self.meta.set(meta);

        let _ = self.index.set(index);
        info!(
            "Vector snapshot selected: {} embeddings in {:?}",
            embedding_count,
            start.elapsed()
        );

        self.index
            .get()
            .map(|snapshot| (snapshot.index(), true))
            .ok_or_else(|| anyhow::anyhow!("VectorIndex cache not initialized"))
    }

    /// Load the fast slot from its current file, or from SQLite if it is stale.
    fn load_fast(&self, storage: &Storage, index_path: &Path) -> Result<Option<&VectorIndex>> {
        self.load_tier(storage, index_path, "fast")
    }

    /// Load the quality slot from its current file, or from SQLite if it is stale.
    fn load_quality(&self, storage: &Storage, index_path: &Path) -> Result<Option<&VectorIndex>> {
        self.load_tier(storage, index_path, "quality")
    }

    fn load_tier(
        &self,
        storage: &Storage,
        index_path: &Path,
        model_id: &str,
    ) -> Result<Option<&VectorIndex>> {
        let (cache, metadata) = match model_id {
            "fast" => (&self.fast_index, &self.fast_meta),
            "quality" => (&self.quality_index, &self.quality_meta),
            _ => anyhow::bail!("Unknown vector tier '{model_id}'"),
        };
        let _guard = self
            .init_lock
            .lock()
            .map_err(|err| anyhow::anyhow!("lock vector index initialization: {err}"))?;
        if let Some(index) = cache.get() {
            metadata
                .get()
                .context("Missing tier cache metadata")?
                .ensure_generation(storage)?;
            return Ok(index.as_ref().map(|snapshot| snapshot.index()));
        }

        let generation = storage.get_embedding_generation(model_id)?;
        let index = if storage.embedding_count_for_model(model_id)? > 0 {
            Some(self.snapshots.load(storage, Some(index_path), model_id)?)
        } else {
            None
        };
        let meta = CacheMeta {
            db_mtime: SystemTime::UNIX_EPOCH,
            embedding_count: index.as_ref().map_or(0, |snapshot| snapshot.index().len()),
            type_counts: index
                .as_ref()
                .map_or_else(HashMap::new, |snapshot| snapshot.type_counts().clone()),
            model_id: model_id.to_string(),
            generation,
        };
        meta.ensure_generation(storage)?;
        let _ = metadata.set(meta);
        let _ = cache.set(index);
        Ok(cache
            .get()
            .and_then(Option::as_ref)
            .map(|snapshot| snapshot.index()))
    }
}

/// Use the slot belonging to the cached primary vectors, if already loaded.
fn primary_query_model_id(cache: &VectorIndexCache, storage: &Storage) -> Result<String> {
    cache.meta().map_or_else(
        || storage.primary_embedding_model_id(),
        |meta| {
            meta.ensure_generation(storage)?;
            Ok(meta.model_id.clone())
        },
    )
}

/// Resolve the model and dimension belonging to the primary index without loading it.
fn resolve_primary_query_config(
    cache: &VectorIndexCache,
    storage: &Storage,
    index: &VectorIndex,
    configured_model: Option<&str>,
    configured_dimensions: Option<usize>,
    context: &str,
) -> Result<EmbedderConfig> {
    let meta = cache.current_meta(storage, index)?;
    let model_id = &meta.model_id;
    let dimension = index.dimension();
    anyhow::ensure!(
        configured_dimensions.is_none_or(|requested| requested == dimension),
        "Requested dimensions do not match the {model_id} index dimension ({dimension})"
    );
    let query_config = xf::embedder_resolution::tier_query_config(
        storage,
        model_id,
        configured_model,
        None,
        dimension,
    )?;
    meta.ensure_generation(storage)?;
    info!("{context}: using {} from {model_id}", query_config.model);
    Ok(query_config)
}

#[derive(Debug, Clone)]
struct CacheMeta {
    db_mtime: SystemTime,
    embedding_count: usize,
    type_counts: HashMap<String, usize>,
    model_id: String,
    generation: Option<String>,
}

impl CacheMeta {
    fn ensure_generation(&self, storage: &Storage) -> Result<()> {
        anyhow::ensure!(
            storage.get_embedding_generation(&self.model_id)? == self.generation,
            "Embedding generation for '{}' changed; retry with current vectors and model",
            self.model_id
        );
        Ok(())
    }

    fn is_stale(&self, storage: &Storage, db_path: &Path) -> Result<bool> {
        let db_mtime = db_path
            .metadata()
            .and_then(|meta| meta.modified())
            .context("read database mtime")?;
        if db_mtime != self.db_mtime {
            return Ok(true);
        }

        if storage.primary_embedding_model_id()? != self.model_id {
            return Ok(true);
        }
        if storage.get_embedding_generation(&self.model_id)? != self.generation {
            return Ok(true);
        }
        let current_count = usize::try_from(storage.embedding_count_for_model(&self.model_id)?)
            .context("convert embedding count")?;
        Ok(current_count != self.embedding_count)
    }
}

/// Convert CLI output format to the output module's format enum.
///
/// The output module uses a simplified format enum (Text, Json, Csv) while
/// the CLI has additional variants (JsonPretty, Compact, Toon). Non-text
/// formats are mapped to Json/Csv to disable styling.
#[allow(clippy::needless_pass_by_value)] // const fn requires owned value
const fn cli_format_to_output(format: OutputFormat) -> OutFmt {
    match format {
        OutputFormat::Text | OutputFormat::Compact => OutFmt::Text,
        OutputFormat::Json
        | OutputFormat::JsonPretty
        | OutputFormat::Toon
        | OutputFormat::Jsonl => OutFmt::Json,
        OutputFormat::Csv => OutFmt::Csv,
    }
}

fn main() -> Result<()> {
    let mut cli = match Cli::try_from_args(std::env::args_os()) {
        Ok(cli) => cli,
        Err(err) => {
            let code = err.exit_code();
            if err.use_stderr() {
                let _ = err.print();
            } else {
                let rendered = if io::stdout().is_terminal() {
                    err.render().ansi().to_string()
                } else {
                    err.render().to_string()
                };
                Output::write_stdout_str(&rendered);
            }
            std::process::exit(code);
        }
    };
    let config = Config::load();

    // Resolve format: CLI explicit value wins, then env vars, then config.output.format
    if cli.format == OutputFormat::Text {
        if let Some(env_fmt) = OutputFormat::from_env() {
            cli.format = env_fmt;
        } else if let Some(cfg_fmt) = OutputFormat::from_config_str(&config.output.format) {
            cli.format = cfg_fmt;
        }
    }

    // Handle --no-color flag, NO_COLOR env var, config.output.colors, and non-interactive output
    if should_disable_color(&cli) || !config.output.colors {
        control::set_override(false);
    }

    if config.output.quiet {
        cli.quiet = true;
    }

    // Setup logging
    // Default to xf-only logs so machine-readable output stays clean.
    let machine_output = matches!(
        cli.format,
        OutputFormat::Json
            | OutputFormat::JsonPretty
            | OutputFormat::Csv
            | OutputFormat::Toon
            | OutputFormat::Jsonl
    );
    // For machine-readable formats, force quiet unless user explicitly asked for verbose
    let effective_quiet = cli.quiet || (machine_output && cli.verbose == 0);
    let verbosity = Verbosity::from_flags(effective_quiet, cli.verbose);

    // Create output abstraction for styled terminal output
    let output = Output::new(cli_format_to_output(cli.format.clone())).with_verbosity(verbosity);

    // Initialize structured logging via xf::logging
    let log_config = LogConfig::from_verbosity(verbosity, output.is_stderr_styled());
    init_logging(&log_config);

    // Run the appropriate command
    match &cli.command {
        None => {
            print_quickstart(&output);
            Ok(())
        }
        Some(Commands::Import(args)) => cmd_import(&cli, args, &output),
        Some(Commands::Index(args)) => cmd_index(&cli, args, &output),
        Some(Commands::Serve {
            port,
            sources,
            allow_origins,
            workers,
        }) => http_search::run(&cli, *port, sources, allow_origins, usize::from(*workers)),
        Some(Commands::Search(args)) => cmd_search(&cli, args, &output),
        Some(Commands::SearchAll(args)) => federated::run(&cli, args, &output),
        Some(Commands::Stats(args)) => cmd_stats(&cli, args, &output),
        Some(Commands::Tweet(args)) => cmd_tweet(&cli, args, &output),
        Some(Commands::List(args)) => cmd_list(&cli, args, &output),
        Some(Commands::Export(args)) => cmd_export(&cli, args, &output),
        Some(Commands::Config(args)) => cmd_config(&cli, args, &output),
        Some(Commands::Update) => {
            cmd_update(&output);
            Ok(())
        }
        Some(Commands::Completions(args)) => {
            cmd_completions(&cli, args);
            Ok(())
        }
        Some(Commands::Doctor(args)) => cmd_doctor(&cli, args, &output),
        Some(Commands::Shell(args)) => cmd_shell(&cli, args, &output),
        Some(Commands::Benchmark(args)) => cmd_benchmark(&cli, args, &output),
        Some(Commands::RobotDocs(args)) => cmd_robot_docs(args, &output),
        Some(Commands::Models(args)) => cmd_models(&cli, args, &output),
        Some(Commands::Daemon(args)) => cmd_daemon(&cli, args, &output),
    }
}

/// Print a colorful quickstart guide when xf is run with no arguments.
#[allow(clippy::too_many_lines)]
fn print_quickstart(output: &Output) {
    let version = env!("CARGO_PKG_VERSION");

    // Box-drawing characters
    let tl = "╭"; // top-left
    let tr = "╮"; // top-right
    let bl = "╰"; // bottom-left
    let br = "╯"; // bottom-right
    let h = "─"; // horizontal
    let v = "│"; // vertical

    let width = 78;
    let inner = width - 2;

    // Helper to create a horizontal line
    let hline =
        |left: &str, right: &str| -> String { format!("{}{}{}", left, h.repeat(inner), right) };

    // Helper to pad a line to fill the box - strips markup for width calculation
    let pad = |text: &str| -> String {
        let visible_len = console::measure_text_width(&Output::strip_markup(text));
        let padding = inner.saturating_sub(visible_len);
        format!("{v} {text}{}{v}", " ".repeat(padding.saturating_sub(1)))
    };

    // Header
    output.print(&format!("[bright_cyan]{}[/]", hline(tl, tr)));
    output.print(&pad(""));
    output.print(&pad(&format!(
        "[bold bright_cyan]xf[/]  [dim]v{version}[/]"
    )));
    output.print(&pad(
        "[italic]Ultra-fast CLI for searching your X data archive[/]",
    ));
    output.print(&pad(""));
    output.print(&format!(
        "[bright_cyan]{v}[dim]{}[/]{v}[/]",
        h.repeat(inner)
    ));

    // Quick Start section
    output.print(&pad(""));
    output.print(&pad("[bold yellow]1.[/]  Getting Started"));
    output.print(&pad(""));
    output.print(&pad(
        "   Download your archive from: [cyan]x.com/settings/download_your_data[/]",
    ));
    output.print(&pad(
        "   (X emails you when it's ready, usually 24-48 hours)",
    ));
    output.print(&pad(""));
    output.print(&pad("[bold yellow]2.[/]  Extract Your Archive"));
    output.print(&pad(""));
    output.print(&pad(
        "   [bright_green]unzip ~/Downloads/twitter-*.zip -d ~/my_twitter_data[/]",
    ));
    output.print(&pad(""));
    output.print(&pad("[bold yellow]3.[/]  Index Your Data"));
    output.print(&pad(""));
    output.print(&pad(
        "   [bright_green]xf index[/]  [dim]# Uses default path: /data/projects/my_twitter_data[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf index ~/other/path[/]  [dim]# Or specify a custom path[/]",
    ));
    output.print(&pad("   (Takes ~5-30 seconds depending on archive size)"));
    output.print(&pad(""));
    output.print(&format!(
        "[bright_cyan]{v}[dim]{}[/]{v}[/]",
        h.repeat(inner)
    ));

    // Example searches section
    output.print(&pad(""));
    output.print(&pad("[bold bright_magenta]Example Searches[/]"));
    output.print(&pad(""));
    output.print(&pad(
        "   [bright_green]xf search \"machine learning\"[/]  [dim]# Find tweets about ML[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf search \"dinner plans\" --types dm[/]  [dim]# Search your DMs[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf search \"conference\" --types dm --context[/]  [dim]# DMs with full convo[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf search \"interesting article\" --types like[/]  [dim]# Tweets you liked[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf search \"bug fix\" --since \"last month\"[/]  [dim]# Recent tweets only[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf search \"project update\" --format json[/]  [dim]# JSON output[/]",
    ));
    output.print(&pad(""));
    output.print(&format!(
        "[bright_cyan]{v}[dim]{}[/]{v}[/]",
        h.repeat(inner)
    ));

    // More commands section
    output.print(&pad(""));
    output.print(&pad("[bold bright_magenta]More Commands[/]"));
    output.print(&pad(""));
    output.print(&pad(
        "   [bright_green]xf stats[/]  [dim]# Archive overview (counts, date range)[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf stats --detailed[/]  [dim]# Full analytics dashboard[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf list tweets --limit 20[/]  [dim]# Browse recent tweets[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf list conversations[/]  [dim]# See all DM threads[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf tweet 1234567890 --thread[/]  [dim]# View a tweet thread[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf export tweets --format csv -o tweets.csv[/]  [dim]# Export to CSV[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf shell[/]  [dim]# Interactive REPL mode[/]",
    ));
    output.print(&pad(
        "   [bright_green]xf doctor[/]  [dim]# Check archive/index health[/]",
    ));
    output.print(&pad(""));
    output.print(&format!(
        "[bright_cyan]{v}[dim]{}[/]{v}[/]",
        h.repeat(inner)
    ));

    // Footer
    output.print(&pad(""));
    output.print(&pad(
        "Documentation: [cyan underline]https://github.com/Dicklesworthstone/xf[/]",
    ));
    output.print(&pad("Run [bright_green]xf --help[/] for all options"));
    output.print(&pad(""));
    output.print(&format!("[bright_cyan]{}[/]", hline(bl, br)));
}

fn no_color_env_set() -> bool {
    match std::env::var("NO_COLOR") {
        Err(std::env::VarError::NotPresent) => false,
        Ok(_) | Err(std::env::VarError::NotUnicode(_)) => true,
    }
}

fn should_disable_color(cli: &Cli) -> bool {
    cli.no_color || no_color_env_set() || !std::io::stdout().is_terminal()
}

fn get_db_path(cli: &Cli) -> PathBuf {
    if let Some(db) = &cli.db {
        return db.clone();
    }
    let config = Config::load();
    config.db_path()
}

fn get_index_path(cli: &Cli) -> PathBuf {
    if let Some(index) = &cli.index {
        return index.clone();
    }
    let config = Config::load();
    config.index_path()
}

/// Import an X data archive from a zip file.
///
/// Extracts the archive to a standard location and optionally indexes it.
#[allow(clippy::too_many_lines)]
fn cmd_import(cli: &Cli, args: &cli::ImportArgs, output: &Output) -> Result<()> {
    let machine_output = !matches!(cli.format, OutputFormat::Text | OutputFormat::Compact);
    let quiet_output = machine_output.then(|| {
        Output::new(cli_format_to_output(cli.format.clone())).with_verbosity(Verbosity::Quiet)
    });
    let output = quiet_output.as_ref().unwrap_or(output);

    // Validate zip file exists
    if !args.zip_file.exists() {
        anyhow::bail!(
            "{}",
            format_error(
                "Zip file not found",
                &format!("The file '{}' does not exist.", args.zip_file.display()),
                &[
                    "Check the path for typos",
                    "Download your data from x.com/settings/download_your_data",
                ],
            )
        );
    }

    // Determine output directory
    let output_dir = args.output.clone().unwrap_or_else(|| {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("my_x_history")
    });

    check_import_destination(&output_dir, args, cli)?;

    output.print("");
    output.print("[bold bright_cyan]Importing X data archive...[/]");
    output.print("");

    // Create progress bar for extraction
    let extract_msg = format!(
        "Extracting {}...",
        args.zip_file
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
    );
    let mut pb = xf::progress::ProgressIndicator::new_spinner(&extract_msg, output);

    // Open and extract zip file
    let file = File::open(&args.zip_file)
        .with_context(|| format!("Failed to open '{}'", args.zip_file.display()))?;
    let reader = BufReader::new(file);
    let mut archive = zip::ZipArchive::new(reader)
        .with_context(|| format!("Failed to read zip file '{}'", args.zip_file.display()))?;

    let (archive_data, _) = zip_data_directory(&archive, &args.zip_file)?;
    let root = archive_data.parent().context("Missing archive root")?;
    let parent = output_dir
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".xf-import-")
        .tempdir_in(parent)?;
    let extracted = staging.path().join("archive");
    fs::create_dir(&extracted)?;

    // Extract files
    let total_files = archive.len();
    let mut extracted_size: u64 = 0;
    let mut extracted_files = 0_u64;

    for i in 0..total_files {
        let entry = archive.by_index_data(i)?;
        let path = entry.enclosed_name().context("Invalid path in ZIP")?;
        let Ok(relative) = path.strip_prefix(root) else {
            continue;
        };
        if relative
            .components()
            .any(|part| !matches!(part, std::path::Component::Normal(_)))
        {
            anyhow::bail!("Invalid path inside the archive root");
        }
        if relative.as_os_str().is_empty() {
            continue;
        }
        let outpath = extracted.join(relative);
        if entry.is_dir() {
            fs::create_dir_all(&outpath)?;
        } else if entry.is_file() {
            if let Some(parent) = outpath.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut outfile = File::create_new(&outpath)?;
            extracted_size += io::copy(&mut archive.by_index(i)?, &mut outfile)
                .with_context(|| format!("Failed to extract '{}'", path.display()))?;
            extracted_files += 1;
        } else {
            anyhow::bail!("Unsupported ZIP entry '{}'", path.display());
        }

        if i % 100 == 0 {
            pb.set_message(&format!("Extracting... ({}/{} files)", i + 1, total_files));
        }
    }

    pb.finish_and_clear();

    // Publish on the same filesystem, keeping the original available for rollback.
    let previous = staging.path().join("previous");
    let replacing = check_import_destination(&output_dir, args, cli)?;
    let parser = ArchiveParser::new(&extracted);
    if replacing {
        archive_identity(&parser)?;
        // Indexed imports retain the previous extraction until the archive
        // transaction commits. Extract-only replacements have no later rollback.
        if args.no_index && fs::read_dir(&output_dir)?.next().transpose()?.is_some() {
            index_input::validate_extraction(&parser)
                .context("Replacement archive failed validation; kept the existing extraction")?;
        }
    } else {
        parser.parse_manifest()?;
    }
    if replacing {
        fs::rename(&output_dir, &previous)?;
    }
    if let Err(err) = fs::rename(&extracted, &output_dir) {
        if replacing && let Err(restore) = fs::rename(&previous, &output_dir) {
            let recovery = staging.keep().join("previous");
            anyhow::bail!(
                "Failed to publish extraction: {err}. Restore failed: {restore}. Previous archive retained at '{}'",
                recovery.display()
            );
        }
        return Err(err).context("Failed to publish extracted archive");
    }
    output.print(&format!(
        "  [bold green]✓[/] Extracted to [cyan]{}[/]",
        output_dir.display()
    ));
    output.print(&format!(
        "    [dim]→[/] [bold]{}[/] in {extracted_files} files",
        format_bytes(extracted_size)
    ));
    let index = if args.no_index {
        output.print(&format!(
            "  Run [bright_green]xf index {}[/] to index later.",
            output_dir.display()
        ));
        None
    } else {
        let index_args = cli::IndexArgs {
            archive_path: Some(output_dir.clone()),
            force: false, // --force on import only authorizes replacing the extraction.
            only: None,
            skip: None,
            jobs: 0,
            semantic: false, // Don't use semantic embeddings by default for import
            two_tier: false,
            fast_model: None,
            quality_model: None,
            no_embeddings: false,
            sync_embeddings: false, // Allow background embedding for import
            model: None,
            dimensions: None,
        };
        let mut archive_committed = false;
        let indexed = index_archive(cli, &index_args, output, || archive_committed = true);
        let report = match indexed {
            Ok(report) => report,
            Err(err) => {
                if archive_committed {
                    return Err(err).with_context(|| {
                        format!(
                            "Archive data and lexical index committed. Kept the corresponding extraction at '{}'",
                            output_dir.display()
                        )
                    });
                }
                if replacing {
                    let restore = fs::rename(&output_dir, &extracted)
                        .and_then(|()| fs::rename(&previous, &output_dir));
                    if let Err(restore) = restore {
                        let recovery = staging.keep().join("previous");
                        anyhow::bail!(
                            "Indexing failed: {err:#}. Restore failed: {restore}. Previous archive retained at '{}'",
                            recovery.display()
                        );
                    }
                }
                return Err(err);
            }
        };
        if !machine_output {
            print_import_welcome(&output_dir, cli, output)?;
        }
        Some(report)
    };

    output.print("");
    let report = OperationReport::Import(ImportReport {
        archive_path: args.zip_file.display().to_string(),
        output_path: output_dir.display().to_string(),
        extracted_files,
        extracted_bytes: extracted_size,
        index,
    });
    if let Some(rendered) = format_operation_report(&report, &cli.format)? {
        output.print_data(&rendered);
    }
    Ok(())
}

/// Read the account identity used to authorize both extraction and indexing.
fn archive_identity(parser: &ArchiveParser) -> Result<(xf::ArchiveInfo, Option<xf::Account>)> {
    let mut manifest = parser.parse_manifest()?;
    let account = parser.parse_account().context("Reading account.js")?;
    if let Some(account) = &account {
        if manifest.account_id.is_empty() {
            manifest.account_id.clone_from(&account.account_id);
        } else if !account.account_id.is_empty() && manifest.account_id != account.account_id {
            anyhow::bail!("Account IDs in manifest.js and account.js disagree");
        }
    }
    anyhow::ensure!(
        !manifest.account_id.trim().is_empty(),
        "Archive has no account ID in manifest.js or account.js"
    );
    Ok((manifest, account))
}

/// Only a previous archive or an empty directory can be replaced by --force.
fn check_import_destination(output: &Path, args: &cli::ImportArgs, cli: &Cli) -> Result<bool> {
    let metadata = match fs::symlink_metadata(output) {
        Ok(metadata) => metadata,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(err.into()),
    };
    if !args.force {
        anyhow::bail!(
            "Directory already exists: '{}'. Use --force to replace an existing extraction or choose another output.",
            output.display()
        );
    }
    if !metadata.is_dir()
        || (fs::read_dir(output)?.next().transpose()?.is_some()
            && archive_identity(&ArchiveParser::new(output)).is_err())
    {
        anyhow::bail!(
            "Refusing to replace '{}': choose an empty directory or an existing X archive.",
            output.display()
        );
    }
    let root = output.canonicalize()?;
    for (kind, path) in [
        ("database", get_db_path(cli)),
        ("index", get_index_path(cli)),
    ] {
        if path.try_exists()? && path.canonicalize()?.starts_with(&root) {
            anyhow::bail!(
                "Replacing '{}' would remove the configured {kind} at '{}'. Choose another extraction directory.",
                output.display(),
                path.display()
            );
        }
    }
    if args.zip_file.canonicalize()?.starts_with(&root) {
        anyhow::bail!(
            "The source ZIP is inside '{}'. Choose another output directory.",
            output.display()
        );
    }
    Ok(true)
}

/// Print a beautiful welcome box after successful import.
fn print_import_welcome(_archive_path: &PathBuf, cli: &Cli, output: &Output) -> Result<()> {
    let db_path = get_db_path(cli);
    let storage = Storage::open(&db_path)?;

    // Get stats
    let stats = storage.get_stats()?;

    let date_range = match (stats.first_tweet_date, stats.last_tweet_date) {
        (Some(first), Some(_last)) => format!("since {}", first.format("%b %Y")),
        _ => String::new(),
    };

    output.print("");

    // Box drawing
    let h = "─";
    let tl = "╭";
    let tr = "╮";
    let bl = "╰";
    let br = "╯";
    let v = "│";
    let width = 48;
    let inner = width - 2;

    let hline = format!("[bright_cyan]{}{}{}[/]", tl, h.repeat(inner), tr);
    let bline = format!("[bright_cyan]{}{}{}[/]", bl, h.repeat(inner), br);

    // Pad closure - strips markup for width calculation
    let pad = |text: &str| -> String {
        let visible_len = console::measure_text_width(&Output::strip_markup(text));
        // inner = width - 2 (for the two │ chars), minus 1 for the leading space
        let padding = inner.saturating_sub(visible_len).saturating_sub(1);
        format!(
            "[bright_cyan]{v}[/] {text}{}[bright_cyan]{v}[/]",
            " ".repeat(padding)
        )
    };

    output.print(&hline);
    output.print(&pad(""));
    output.print(&pad("  [bold bright_magenta]Welcome to your X archive![/]"));
    output.print(&pad(""));

    if stats.tweets_count > 0 {
        let tweets_str = format_number(stats.tweets_count);
        output.print(&pad(&format!(
            "  Tweets:    [bold]{tweets_str:>6}[/]  [dim]{date_range}[/]"
        )));
    }
    if stats.likes_count > 0 {
        let likes_str = format_number(stats.likes_count);
        output.print(&pad(&format!("  Likes:     [bold]{likes_str:>6}[/]")));
    }
    if stats.dms_count > 0 {
        let dms_str = format_number(stats.dms_count);
        let convos = stats.dm_conversations_count;
        output.print(&pad(&format!(
            "  DMs:       [bold]{dms_str:>6}[/]  [dim]in {convos} conversations[/]"
        )));
    }
    if stats.grok_messages_count > 0 {
        let grok_str = format_number(stats.grok_messages_count);
        output.print(&pad(&format!("  Grok:      [bold]{grok_str:>6}[/]")));
    }
    if stats.bookmarks_count > 0 {
        let bookmarks_str = format_number(stats.bookmarks_count);
        output.print(&pad(&format!("  Bookmarks: [bold]{bookmarks_str:>6}[/]")));
    }

    output.print(&pad(""));
    output.print(&pad(
        "  Try: [bright_green]xf search \"your first tweet\"[/]",
    ));
    output.print(&pad(""));
    output.print(&bline);

    Ok(())
}

/// Try to submit embedding job to daemon for background processing.
async fn try_background_embedding(
    db_path: &Path,
    index_path: &Path,
    embedding: &xf::EmbeddingConfig,
) -> Result<xf::daemon::EmbeddingJobSubmitResult> {
    use xf::daemon::{ClientConfig, DaemonClient};

    embedding.validate()?;
    let mut client = DaemonClient::with_config(ClientConfig::load()?.without_auto_spawn());
    if !client.is_daemon_running() {
        anyhow::bail!("Daemon is not running. Start it with `xf daemon start`");
    }

    client
        .submit_embedding_job_with_dimensions(
            db_path
                .to_str()
                .context("Database path is not valid UTF-8")?,
            index_path
                .to_str()
                .context("Index path is not valid UTF-8")?,
            embedding.two_tier,
            embedding.fast_model.clone(),
            if embedding.two_tier {
                embedding.quality_model.clone()
            } else {
                embedding.model.clone()
            },
            embedding.dimensions,
        )
        .await
}

/// Generate embeddings synchronously (blocking).
fn generate_embeddings_sync(
    quiet: bool,
    embed_config: &xf::EmbeddingConfig,
    storage: &Storage,
    index_path: &Path,
    output: &Output,
) -> Result<()> {
    if embed_config.two_tier {
        let mut outcome = xf::generate_two_tier_embeddings(storage, embed_config)?;
        let mut primary: Option<(&str, xf::vector::WriteVectorIndexStats)> = None;
        for (slot, label, filename, result) in [
            (
                "fast",
                "Fast",
                VECTOR_INDEX_FAST_FILENAME,
                &mut outcome.fast,
            ),
            (
                "quality",
                "Quality",
                VECTOR_INDEX_QUALITY_FILENAME,
                &mut outcome.quality,
            ),
        ] {
            if result.is_err() {
                continue;
            }
            let cached = xf::vector::current_vector_index_stats(index_path, storage, slot);
            let action = if cached.is_some() { "reused" } else { "written" };
            match cached.map_or_else(
                || write_vector_index_named(index_path, storage, filename, Some(slot)),
                Ok,
            ) {
                Ok(stats) => {
                    if !quiet && stats.record_count > 0 {
                        output.print(&format!(
                            "  [green]✓[/] {label} vector index {action} ({} records, {})",
                            format_number_usize(stats.record_count),
                            format_bytes(stats.file_size)
                        ));
                    }
                    // Prefer populated quality, then successful fast. If only an
                    // empty tier succeeded, never promote its failed peer's old slot.
                    if primary.is_none() || stats.record_count > 0 {
                        primary = Some((slot, stats));
                    }
                }
                Err(error) => {
                    *result = Err(error.context(format!(
                        "Could not publish the {slot} vector file; the completed SQLite embeddings remain available"
                    )).into());
                }
            }
        }
        if let Some((slot, stats)) = primary {
            if let Err(error) = storage.set_primary_embedding_model_id(slot) {
                let result = if slot == "quality" {
                    &mut outcome.quality
                } else {
                    &mut outcome.fast
                };
                *result = Err(error
                    .context(format!(
                        "Could not select the published {slot} slot as primary"
                    ))
                    .into());
            } else if !quiet && stats.record_count > 0 {
                output.print(&format!(
                    "  [green]✓[/] Primary vector index: {slot} ({} records, {})",
                    format_number_usize(stats.record_count),
                    format_bytes(stats.file_size)
                ));
            }
        }
        return outcome.into_result().map_err(Into::into);
    }

    xf::generate_embeddings_with_config(storage, embed_config)?;
    let (vector_stats, action) = if let Some(stats) =
        xf::vector::current_vector_index_stats(index_path, storage, "default")
    {
        storage.set_primary_embedding_model_id("default")?;
        (stats, "reused")
    } else {
        (write_primary_vector_index(index_path, storage, "default")?, "written")
    };
    if !quiet && vector_stats.record_count > 0 {
        output.print(&format!(
            "  [green]✓[/] Vector index {action} ({} records, {})",
            format_number_usize(vector_stats.record_count),
            format_bytes(vector_stats.file_size)
        ));
    }

    Ok(())
}

/// Locate the account's data directory, including exports wrapped in a folder.
/// Modern archives identify it with a manifest, older ones with user_details.js.
fn zip_data_directory(
    zip: &zip::ZipArchive<BufReader<File>>,
    zip_path: &Path,
) -> Result<(PathBuf, bool)> {
    let mut modern = None;
    let mut grailbird = None;
    for i in 0..zip.len() {
        let entry = zip.by_index_data(i)?;
        if entry.name()?.split(['/', '\\']).any(|part| part == "..") {
            anyhow::bail!("Parent directory components are not allowed in archive paths");
        }
        let Some(path) = entry.enclosed_name() else { continue };
        if !entry.is_file() { continue }
        let marker = if path.ends_with("data/manifest.js") {
            path.parent().map(|dir| (&mut modern, dir))
        } else if path.ends_with("data/js/user_details.js") {
            path.parent().and_then(Path::parent).map(|dir| (&mut grailbird, dir))
        } else {
            None
        };
        if let Some((slot, dir)) = marker && slot.replace(dir.to_owned()).is_some() {
            anyhow::bail!("Multiple archive manifests or account roots in '{}'", zip_path.display());
        }
    }
    match (modern, grailbird) {
        (Some(dir), Some(legacy)) if dir != legacy => {
            anyhow::bail!("Multiple archive manifests or account roots in '{}'", zip_path.display())
        }
        (Some(dir), _) => Ok((dir, false)),
        (None, Some(dir)) => Ok((dir, true)),
        (None, None) => anyhow::bail!(
            "Missing data/manifest.js or data/js/user_details.js in '{}'", zip_path.display()
        ),
    }
}

/// Stage the parser's JS inputs in a private directory for this invocation.
fn unpack_index_data(
    zip_path: &Path,
    index_media: bool,
) -> Result<(tempfile::TempDir, xf::parser::TweetMediaFiles)> {
    let file = File::open(zip_path)
        .with_context(|| format!("Failed to open ZIP '{}'", zip_path.display()))?;
    let mut zip = zip::ZipArchive::new(BufReader::new(file))
        .with_context(|| format!("Failed to read ZIP '{}'", zip_path.display()))?;
    let (data_dir, grailbird) = zip_data_directory(&zip, zip_path)?;
    let staging = tempfile::Builder::new().prefix("xf-index-").tempdir()?;
    let dest = staging.path().join("data");
    fs::create_dir(&dest)?;
    let mut media_files = xf::parser::TweetMediaFiles::default();
    for i in 0..zip.len() {
        let entry = zip.by_index_data(i)?;
        let Some(path) = entry.enclosed_name() else {
            continue;
        };
        if !entry.is_file() {
            continue;
        }
        let Ok(relative) = path.strip_prefix(&data_dir) else { continue };
        if index_media {
            media_files.register(relative);
        }
        let selected = if grailbird {
            xf::parser::is_grailbird_data_file(relative)
        } else {
            path.parent() == Some(data_dir.as_path())
                && path.extension().is_some_and(|ext| ext == "js")
        };
        if selected {
            let staged = dest.join(relative);
            fs::create_dir_all(staged.parent().context("Missing archive directory")?)?;
            let mut entry = zip.by_index(i)?;
            let mut output = File::create_new(staged)?;
            io::copy(&mut entry, &mut output)
                .with_context(|| format!("Failed to extract '{}'", path.display()))?;
        }
    }
    Ok((staging, media_files))
}

/// Check every destination before clearing either one. A force rebuild may be
/// pointed at arbitrary user paths through the CLI or configuration.
fn validate_force_database(path: &Path) -> Result<()> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    anyhow::ensure!(
        metadata.is_file(),
        "Refusing to replace non-file database path {}",
        path.display()
    );
    if metadata.len() == 0 {
        // SQLite can initialize a pre-created empty file in place.
        return Ok(());
    }
    let check = || -> Result<()> {
        let conn = rusqlite::Connection::open_with_flags(
            path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        let version: String = conn.query_row(
            "SELECT value FROM meta WHERE key = 'schema_version'",
            [],
            |row| row.get(0),
        )?;
        anyhow::ensure!(version.parse::<u32>()? > 0, "Missing xf schema version");
        conn.prepare("SELECT account_id, username FROM archive_info LIMIT 0")?;
        conn.prepare("SELECT id, full_text FROM tweets LIMIT 0")?;
        Ok(())
    };
    check().with_context(|| {
        format!(
            "Refusing to replace unrecognized database {}",
            path.display()
        )
    })?;
    Ok(())
}

fn is_vector_cache_filename(name: &Path) -> bool {
    let Some(name) = name.to_str() else {
        return false;
    };
    [
        xf::vector::VECTOR_INDEX_FILENAME,
        VECTOR_INDEX_FAST_FILENAME,
        VECTOR_INDEX_QUALITY_FILENAME,
    ]
    .iter()
    .any(|&filename| {
        name == filename
            || name == format!("{filename}.tmp")
            || name
                .strip_prefix(&format!(".{filename}."))
                .and_then(|suffix| suffix.strip_suffix(".tmp"))
                .is_some_and(|random| {
                    random.len() == 6 && random.bytes().all(|byte| byte.is_ascii_alphanumeric())
                })
    })
}

fn validate_force_index(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => anyhow::ensure!(
            metadata.is_dir(),
            "Refusing to clear non-directory index {}",
            path.display()
        ),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        if matches!(
            entry.file_name().to_str(),
            Some(".tantivy-meta.lock" | ".tantivy-writer.lock")
        ) {
            anyhow::ensure!(
                entry.file_type()?.is_file(),
                "Expected a regular Tantivy lock file"
            );
        } else {
            entries.push(entry);
        }
    }
    if entries.is_empty() {
        return Ok(());
    }
    let meta_path = path.join("meta.json");
    let managed_path = path.join(".managed.json");
    let check = || -> Result<HashSet<PathBuf>> {
        for metadata in [&meta_path, &managed_path] {
            anyhow::ensure!(
                fs::symlink_metadata(metadata)?.is_file(),
                "Expected a regular index metadata file"
            );
        }
        search::validate_index_schema(&meta_path)?;
        Ok(serde_json::from_reader(BufReader::new(File::open(
            &managed_path,
        )?))?)
    };
    let managed = check().with_context(|| {
        format!(
            "Refusing to clear unrecognized index directory {}",
            path.display()
        )
    })?;
    for entry in entries {
        let name = entry.file_name();
        let name_path = Path::new(&name);
        let is_metadata = matches!(name.to_str(), Some("meta.json" | ".managed.json"));
        let is_vector = is_vector_cache_filename(name_path);
        anyhow::ensure!(
            entry.file_type()?.is_file()
                && (is_metadata || is_vector || managed.contains(name_path)),
            "Refusing to clear index directory containing unrelated entry {}",
            entry.path().display()
        );
    }
    Ok(())
}

fn index_stored_batches<R: xf::storage::ArchiveRecord>(
    storage: &Storage,
    mut index: impl FnMut(&[R]) -> Result<usize>,
) -> Result<usize> {
    const BATCH_SIZE: usize = 256;
    let mut batch = Vec::with_capacity(BATCH_SIZE);
    let mut indexed = 0;
    storage.visit_records(None, |record| {
        batch.push(record);
        if batch.len() == BATCH_SIZE {
            indexed += index(&batch)?;
            batch.clear();
        }
        Ok(())
    })?;
    if !batch.is_empty() {
        indexed += index(&batch)?;
    }
    Ok(indexed)
}

/// Restore a stale or missing lexical index from one complete database snapshot.
/// An incoming archive may contain only a subset of the records kept here.
/// The caller holds the archive transaction throughout rebuilding and publication.
fn rebuild_lexical_index_from_storage(
    storage: &Storage,
    engine: &SearchEngine,
    writer: &mut tantivy::IndexWriter,
) -> Result<usize> {
    let expected = usize::try_from(storage.indexable_document_count()?)?;
    writer.delete_all_documents()?;
    let mut indexed = index_stored_batches(storage, |rows| engine.index_tweets(writer, rows))?;
    indexed += index_stored_batches(storage, |rows| engine.index_likes(writer, rows))?;
    indexed += index_stored_batches(storage, |rows| engine.index_stored_dms(writer, rows))?;
    indexed += index_stored_batches(storage, |rows| engine.index_grok_messages(writer, rows))?;
    indexed += index_stored_batches(storage, |rows| engine.index_bookmarks(writer, rows))?;
    anyhow::ensure!(
        indexed == expected,
        "Could not rebuild the complete search index: loaded {indexed} of {expected} stored documents"
    );
    Ok(indexed)
}

fn cmd_index(cli: &Cli, args: &cli::IndexArgs, output: &Output) -> Result<()> {
    let quiet_output =
        (!matches!(cli.format, OutputFormat::Text | OutputFormat::Compact)).then(|| {
            Output::new(cli_format_to_output(cli.format.clone())).with_verbosity(Verbosity::Quiet)
        });
    let output = quiet_output.as_ref().unwrap_or(output);
    let report = OperationReport::Index(index_archive(cli, args, output, || {})?);
    if let Some(rendered) = format_operation_report(&report, &cli.format)? {
        output.print_data(&rendered);
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn index_archive(
    cli: &Cli,
    args: &cli::IndexArgs,
    output: &Output,
    on_archive_commit: impl FnOnce(),
) -> Result<IndexReport> {
    // Use provided path or fall back to config/default
    let config = Config::load();
    let data_types = index_input::select_data_types(
        args.only.as_deref(),
        args.skip.as_deref(),
        &config.indexing.skip_types,
    )?;
    // Resolve both passes before archive extraction, database writes, or downloads.
    let embedding_config = if args.no_embeddings {
        None
    } else {
        Some(
            xf::EmbeddingConfig {
                show_progress: !output.is_quiet(),
                use_semantic: args.semantic,
                model: args.model.clone(),
                dimensions: args.dimensions,
                two_tier: args.two_tier,
                fast_model: args.fast_model.clone(),
                quality_model: args.quality_model.clone(),
            }
            .resolve(&config.semantic)?,
        )
    };
    let default_path = config
        .paths
        .archive
        .clone()
        .unwrap_or_else(|| PathBuf::from(xf::DEFAULT_ARCHIVE_PATH));
    let raw_archive_path = args.archive_path.as_ref().unwrap_or(&default_path);

    // Validate archive path
    if !raw_archive_path.exists() {
        if output.is_stderr_styled() {
            xf::messages::MessagePanel::archive_not_found(raw_archive_path)
                .render_to_stderr(output);
        }
        anyhow::bail!(
            "{}",
            format_error(
                "Archive not found",
                &format!("The path '{}' does not exist.", raw_archive_path.display()),
                &[
                    "Check the path for typos",
                    "Download your data from x.com/settings/download_your_data",
                ],
            )
        );
    }

    let (staging, zip_media) = if raw_archive_path.is_file()
        && raw_archive_path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
    {
        let index_media = data_types.contains(&DataType::Tweet) || data_types.contains(&DataType::Dm);
        let (dir, files) = unpack_index_data(raw_archive_path, index_media)?;
        (Some(dir), Some(files))
    } else {
        (None, None)
    };
    let archive_path = staging
        .as_ref()
        .map_or(raw_archive_path.as_path(), tempfile::TempDir::path);

    let data_path = archive_path.join("data");
    if !data_path.exists() {
        anyhow::bail!(
            "{}",
            format_error(
                "Invalid archive structure",
                &format!(
                    "No 'data' directory found at '{}'.\n   This doesn't look like a valid X data archive.",
                    archive_path.display()
                ),
                &[
                    "Ensure you're pointing to the extracted archive root (or a valid .zip archive)",
                    "The archive should contain a 'data' folder with .js files",
                ],
            )
        );
    }

    let mut parser = ArchiveParser::new(archive_path);
    if let Some(files) = zip_media {
        parser = parser.with_zip_media(files);
    }
    let (manifest, account) = archive_identity(&parser)?;
    let profile = parser.parse_profile().context("Reading profile.js")?;

    let threads = if args.jobs > 0 {
        args.jobs
    } else if !config.indexing.parallel {
        1
    } else {
        config.indexing.threads
    };
    if threads > 0 {
        let _ = ThreadPoolBuilder::new().num_threads(threads).build_global();
    }

    // Setup database and index paths
    let db_path = get_db_path(cli);
    let index_path = get_index_path(cli);

    let inputs = index_input::prepare(&parser, &data_types)?;

    // Create data directory
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::create_dir_all(&index_path)?;

    if args.force {
        validate_force_database(&db_path)?;
        // Verify ownership before Tantivy creates lock files in this directory.
        validate_force_index(&index_path)?;
    }

    let index_timer = xf::perf::Timer::start(xf::perf::INDEX_FULL);

    output.print("[bold cyan]Indexing X data archive...[/]");
    output.print(&format!("  Archive: {}", raw_archive_path.display()));
    output.print(&format!("  Database: {}", db_path.display()));
    output.print(&format!("  Index: {}", index_path.display()));
    output.print("");

    // Open storage and search engine
    let storage_timer = xf::perf::Timer::start(xf::perf::STORAGE_OPEN);
    let mut storage = Storage::open(&db_path)?;
    let _ = storage_timer.stop();
    let search_engine = SearchEngine::open(&index_path)?;
    let buffer_bytes = config
        .indexing
        .buffer_size_mb
        .max(15)
        .saturating_mul(1_000_000);
    let mut writer = search_engine.writer(buffer_bytes)?;
    // Another writer may have published between opening the reader and taking
    // this lock. Decide whether to restore records using the committed index.
    search_engine.reload()?;
    storage.with_archive_transaction(|storage| {
    let rebuild_lexical_index = args.force || !search_engine.is_current_for_storage(storage)?;

    // Parse and store manifest, account, and profile metadata
    // Hold the writer lock while checking ownership. Both paths are independently configurable.
    if args.force {
        validate_force_index(&index_path)?;
        storage.clear_archive_for_rebuild()?;
    } else if let Some(owner) = search_engine.account_id()? {
        anyhow::ensure!(
            owner == manifest.account_id,
            "The search index belongs to a different or unidentified X account. Use separate --db and --index paths."
        );
    } else if search_engine.doc_count() > 0 {
        anyhow::ensure!(
            storage
                .get_archive_info()?
                .is_some_and(|info| info.account_id == manifest.account_id),
            "Cannot identify the owner of this older search index. Use its original --db or an empty --index directory."
        );
    }
    storage.store_archive_info(&manifest)?;
    if let Some(account) = &account {
        storage.store_account(account)?;
    }
    if let Some(profile) = &profile {
        storage.store_profile(profile)?;
    }
    output.print(&format!(
        "  [green]✓[/] Archive for @{} ({})",
        manifest.username,
        manifest.display_name.as_deref().unwrap_or("Unknown")
    ));

    // Progress bar (hidden when stdout is non-tty or quiet)
    let mut pb =
        xf::progress::ProgressIndicator::new_bar(data_types.len() as u64, "indexing", output);

    // Merge each data type by document ID, just like SQLite. A later archive
    // can contain only a subset of earlier records (or omit an optional file).
    // The index_* methods replace incoming IDs without hiding retained data.
    for input in inputs {
        let item_start = Instant::now();
        match input? {
            Collection::Tweets(archive) => {
                pb.set_message("tweets");
                let tweets = storage.store_changed_tweet_archive(archive)?;
                if !rebuild_lexical_index && !tweets.is_empty() {
                    search_engine.index_tweets(&mut writer, &tweets)?;
                }
                let elapsed = format_duration(item_start.elapsed());
                pb.print_line(
                    &format!(
                        "  [green]✓[/] [bold]{}[/] new or updated tweets [dim]({elapsed})[/]",
                        format_number_usize(tweets.len())
                    ),
                    output,
                );
            }
            Collection::Likes(mut likes) => {
                pb.set_message("likes");
                storage.store_changed_like_archive(&mut likes)?;
                if !rebuild_lexical_index && !likes.is_empty() {
                    search_engine.index_likes(&mut writer, &likes)?;
                }
                let elapsed = format_duration(item_start.elapsed());
                pb.print_line(
                    &format!(
                        "  [green]✓[/] [bold]{}[/] new or updated likes [dim]({elapsed})[/]",
                        format_number_usize(likes.len())
                    ),
                    output,
                );
            }
            Collection::Dms(mut archive) => {
                pb.set_message("DMs");
                let rooms = archive.conversations.len();
                let msg_count = storage.store_changed_dm_archive(&mut archive)?;
                let convos = &archive.conversations;
                if !rebuild_lexical_index && msg_count > 0 {
                    search_engine.index_dms(&mut writer, convos)?;
                }
                let elapsed = format_duration(item_start.elapsed());
                pb.print_line(
                    &format!(
                        "  [green]✓[/] [bold]{}[/] DM conversations ([bold]{}[/] new or updated messages) [dim]({elapsed})[/]",
                        format_number_usize(rooms),
                        format_number_usize(msg_count)
                    ),
                    output,
                );
            }
            Collection::Grok(mut messages) => {
                pb.set_message("Grok");
                storage.store_changed_grok_archive(&mut messages)?;
                if !rebuild_lexical_index && !messages.is_empty() {
                    search_engine.index_grok_messages(&mut writer, &messages)?;
                }
                let elapsed = format_duration(item_start.elapsed());
                pb.print_line(
                    &format!(
                        "  [green]✓[/] [bold]{}[/] new or updated Grok messages [dim]({elapsed})[/]",
                        format_number_usize(messages.len())
                    ),
                    output,
                );
            }
            Collection::Bookmarks(mut bookmarks) => {
                pb.set_message("bookmarks");
                storage.hydrate_bookmarks(&mut bookmarks)?;
                storage.store_changed_bookmarks(&mut bookmarks)?;
                if !rebuild_lexical_index && !bookmarks.is_empty() {
                    search_engine.index_bookmarks(&mut writer, &bookmarks)?;
                }
                let with_text = bookmarks.iter().filter(|b| b.full_text.is_some()).count();
                let elapsed = format_duration(item_start.elapsed());
                pb.print_line(
                    &format!(
                        "  [green]✓[/] [bold]{}[/] new or updated bookmarks ({} with text) [dim]({elapsed})[/]",
                        format_number_usize(bookmarks.len()),
                        format_number_usize(with_text)
                    ),
                    output,
                );
            }
            Collection::Followers(followers) => {
                pb.set_message("followers");
                storage.store_followers(&followers)?;
                let elapsed = format_duration(item_start.elapsed());
                pb.print_line(
                    &format!(
                        "  [green]✓[/] [bold]{}[/] followers [dim]({elapsed})[/]",
                        format_number_usize(followers.len())
                    ),
                    output,
                );
            }
            Collection::Following(following) => {
                pb.set_message("following");
                storage.store_following(&following)?;
                let elapsed = format_duration(item_start.elapsed());
                pb.print_line(
                    &format!(
                        "  [green]✓[/] [bold]{}[/] following [dim]({elapsed})[/]",
                        format_number_usize(following.len())
                    ),
                    output,
                );
            }
            Collection::Blocks(blocks) => {
                pb.set_message("blocks");
                storage.store_blocks(&blocks)?;
                let elapsed = format_duration(item_start.elapsed());
                pb.print_line(
                    &format!(
                        "  [green]✓[/] [bold]{}[/] blocks [dim]({elapsed})[/]",
                        format_number_usize(blocks.len())
                    ),
                    output,
                );
            }
            Collection::Mutes(mutes) => {
                pb.set_message("mutes");
                storage.store_mutes(&mutes)?;
                let elapsed = format_duration(item_start.elapsed());
                pb.print_line(
                    &format!(
                        "  [green]✓[/] [bold]{}[/] mutes [dim]({elapsed})[/]",
                        format_number_usize(mutes.len())
                    ),
                    output,
                );
            }
        }
        pb.inc(1);
    }

    pb.finish_and_clear();

    if data_types.iter().any(|t| matches!(t, DataType::Tweet | DataType::Like)) {
        let changed = storage.changed_bookmark_texts()?;
        if !changed.is_empty() {
            storage.store_bookmarks(&changed)?;
            if !rebuild_lexical_index {
                search_engine.index_bookmarks(&mut writer, &changed)?;
            }
        }
    }

    if rebuild_lexical_index {
        let restored = rebuild_lexical_index_from_storage(storage, &search_engine, &mut writer)?;
        output.print(&format!(
            "  [green]✓[/] Restored search index from {} stored documents",
            format_number_usize(restored)
        ));
    }

    // A group event can change search scope without replacing any documents.
    // Publish on source identity changes, including recovery and first ownership,
    // while leaving a current reader untouched for identical imports.
    if rebuild_lexical_index
        || !search_engine.is_current_for_storage(storage)?
        || search_engine.account_id()?.as_deref() != Some(manifest.account_id.as_str())
    {
        let commit_timer = xf::perf::Timer::start(xf::perf::INDEX_COMMIT);
        search_engine.commit_for_storage(&mut writer, storage)?;
        let _ = commit_timer.stop();
    }
    Ok(())
    })?;
    // SQLite and Tantivy now contain this import even if embedding work fails.
    on_archive_commit();

    if args.force {
        // Retain the old caches until SQLite commits. If removal fails,
        // the generation check still prevents reuse against the new archive.
        for filename in [
            xf::vector::VECTOR_INDEX_FILENAME,
            VECTOR_INDEX_FAST_FILENAME,
            VECTOR_INDEX_QUALITY_FILENAME,
        ] {
            let path = index_path.join(filename);
            if let Err(err) = fs::remove_file(&path)
                && err.kind() != io::ErrorKind::NotFound
            {
                warn!(path = %path.display(), %err, "Could not remove obsolete vector cache");
            }
        }
    }

    // Handle embeddings based on flags
    let embeddings = if let Some(embedding) = embedding_config.as_ref() {
        if args.sync_embeddings {
            generate_embeddings_sync(output.is_quiet(), embedding, &storage, &index_path, output)?;
            EmbeddingReport::Completed
        } else {
            // Try background embedding via daemon, fall back to sync
            let runtime = tokio::runtime::Runtime::new()?;
            let background_succeeded = runtime.block_on(async {
                try_background_embedding(&db_path, &index_path, embedding).await
            });

            match background_succeeded {
                Ok(result) => {
                    if !output.is_quiet() {
                        output.print(&format!(
                            "  [cyan]⟳[/] Embeddings generating in background (job #{})",
                            result.job_id
                        ));
                        #[allow(clippy::cast_sign_loss)]
                        let est_docs = result.estimated_docs as u64;
                        output.print(&format!(
                            "    {} documents queued",
                            format_number_u64(est_docs)
                        ));
                        output.print("    Run `xf daemon status` to check progress");
                        output.print("");
                        output.print("    [dim]Lexical search works immediately.[/]");
                        output.print(
                            "    [dim]Hybrid/semantic search improves as embeddings complete.[/]",
                        );
                    }
                    EmbeddingReport::Queued {
                        job_id: result.job_id,
                        estimated_docs: result.estimated_docs,
                    }
                }
                Err(e)
                    if e.is::<xf::daemon::UnconfirmedDaemonRequest>()
                        || e.is::<xf::daemon::InvalidEmbeddingJob>() =>
                {
                    return Err(e);
                }
                Err(e) => {
                    // Daemon not available, fall back to sync
                    if !output.is_quiet() {
                        info!("Background embedding unavailable ({}), using sync", e);
                    }
                    generate_embeddings_sync(
                        output.is_quiet(),
                        embedding,
                        &storage,
                        &index_path,
                        output,
                    )?;
                    EmbeddingReport::Completed
                }
            }
        }
    } else {
        if !output.is_quiet() {
            output.print("  [yellow]⚠[/] Skipping embeddings (--no-embeddings)");
            output.print("    Lexical search will work immediately.");
            output
                .print("    Run `xf index` again without --no-embeddings to add semantic search.");
        }
        EmbeddingReport::Skipped
    };

    let stats = storage.get_stats()?;
    let elapsed = index_timer.stop();
    let total_elapsed = format_duration(elapsed);
    let documents_indexed = search_engine.doc_count();

    output.print("");
    output.print(&format!(
        "[green]✓[/] [bold]Indexing complete in {total_elapsed}[/]"
    ));
    output.print(&format!(
        "  Total documents indexed: [bold]{}[/]",
        format_number_u64(documents_indexed)
    ));
    output.print("");
    output.print("Run [bold]xf search <query>[/] to search your archive.");

    Ok(IndexReport {
        archive_path: raw_archive_path.display().to_string(),
        database_path: db_path.display().to_string(),
        index_path: index_path.display().to_string(),
        account_id: manifest.account_id,
        username: manifest.username,
        documents_indexed,
        stats,
        embeddings,
        elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
    })
}

/// Resources reused by one command or one persistent search worker.
/// HTTP workers keep independent quality permits while sharing local models.
#[derive(Default)]
struct SearchResources {
    quality_refiner: QualityRefiner,
    query_models: Arc<QueryInferenceCache>,
    rerankers: Arc<xf::rerank_step::QueryRerankerCache>,
    vector_snapshots: Arc<VectorSnapshotCache>,
}

struct SearchTarget {
    db_path: PathBuf,
    index_path: PathBuf,
    offset: usize,
    limit: usize,
    single_archive: bool,
    dates: Option<SearchDates>,
    query_vectors: Option<Arc<QueryVectorCache>>,
}

#[derive(Clone, Copy)]
struct SearchDates {
    since: Option<DateTime<Utc>>,
    until: Option<DateTime<Utc>>,
}

impl SearchDates {
    fn resolve(args: &cli::SearchArgs, verbose: bool) -> Result<Self> {
        let base = chrono::Local::now();
        Ok(Self {
            since: args.since.as_deref()
                .map(|s| parse_date_arg("--since", s, false, verbose, base)).transpose()?,
            until: args.until.as_deref()
                .map(|s| parse_date_arg("--until", s, true, verbose, base)).transpose()?,
        })
    }
}

/// Generation identities for the source and only the vector slots this query read.
struct SearchGenerations {
    lexical: Option<String>,
    primary: Option<String>,
    slots: Vec<(String, Option<String>)>,
}

impl SearchGenerations {
    fn verify(&self, storage: &Storage) -> Result<()> {
        anyhow::ensure!(
            storage.lexical_generation()? == self.lexical,
            "Archive changed during search; retry the query"
        );
        if let Some(slot) = &self.primary {
            anyhow::ensure!(
                storage.primary_embedding_model_id()? == *slot,
                "Primary embedding slot changed during search; retry the query"
            );
        }
        for (slot, generation) in &self.slots {
            anyhow::ensure!(
                storage.get_embedding_generation(slot)? == *generation,
                "Embedding generation for '{slot}' changed; retry with current vectors and model"
            );
        }
        Ok(())
    }
}

struct SearchPage {
    results: Vec<SearchResult>,
    contexts: Option<Vec<ConversationContext>>,
    storage: Storage,
    generations: SearchGenerations,
    elapsed: Duration,
    refinement_note: Option<&'static str>,
}

fn search_limit(args: &cli::SearchArgs, config: &Config) -> usize {
    let cli_limit_passed = std::env::args_os().any(|a| {
        let s = a.to_string_lossy();
        s == "--limit"
            || s == "-n"
            || s.starts_with("--limit=")
            || (s.starts_with("-n") && s.len() > 2 && s[2..].chars().all(|c| c.is_ascii_digit()))
    });
    if cli_limit_passed {
        args.limit
    } else {
        config.search.default_limit
    }
}

#[allow(clippy::too_many_lines)]
fn collect_search_page(
    cli: &Cli,
    args: &cli::SearchArgs,
    output: &Output,
    target: SearchTarget,
    mut config: Config,
    resources: &SearchResources,
) -> Result<SearchPage> {
    let SearchResources {
        quality_refiner,
        query_models,
        rerankers,
        vector_snapshots,
    } = resources;
    let SearchTarget { db_path, index_path, offset, limit: effective_limit, single_archive, dates, query_vectors } = target;
    let cache = VectorIndexCache::with_snapshots(Arc::clone(vector_snapshots));

    // Determine effective search mode and blend factor from CLI flags
    let effective_mode = if args.fast_only || args.quality_only || args.blend_factor.is_some() {
        // These flags imply two-tier mode
        SearchMode::TwoTier
    } else {
        args.mode
    };

    // Override blend factor based on CLI flags
    if args.fast_only {
        config.semantic.two_tier.blend_factor = 0.0;
    } else if args.quality_only {
        config.semantic.two_tier.blend_factor = 1.0;
    } else if let Some(factor) = args.blend_factor {
        config.semantic.two_tier.blend_factor = factor;
    }

    if !db_path.exists() {
        anyhow::bail!(
            "{}",
            format_error(
                "No archive indexed yet",
                "Before searching, you need to index your X data archive.",
                &[
                    "1. Download your data from x.com/settings/download_your_data",
                    "2. Run: xf index ~/Downloads/twitter-archive",
                    "Then try your search again!",
                ],
            )
        );
    }

    let storage = Storage::open_existing(&db_path)?;
    if args.replies_only && args.no_replies {
        anyhow::bail!(
            "{}",
            format_error(
                "Conflicting options",
                "--replies-only and --no-replies cannot be used together.\n   These flags are mutually exclusive.",
                &[
                    "--replies-only    Show only replies",
                    "--no-replies      Exclude replies from results",
                ],
            )
        );
    }

    if args.context {
        if !matches!(
            cli.format,
            OutputFormat::Text
                | OutputFormat::Json
                | OutputFormat::JsonPretty
                | OutputFormat::Toon
                | OutputFormat::Jsonl
        ) {
            anyhow::bail!(
                "--context only supports text, json, json-pretty, jsonl, or toon output."
            );
        }
    }
    let message_scope =
        args.conversation.is_some() || args.sender.is_some() || args.participant.is_some();
    args.tweet_filters
        .validate_scope(args.types.as_deref(), message_scope)?;
    let filter_tweets = args.tweet_filters.is_active();
    let grok_scope = message_scope && args.types.as_deref() == Some(&[SearchType::Grok][..]);
    if args.participant.is_some()
        && args
            .types
            .as_ref()
            .is_some_and(|types| types.as_slice() != [SearchType::Dm])
    {
        anyhow::bail!("--participant only supports --types dm.");
    }
    if message_scope
        && !grok_scope
        && args
            .types
            .as_ref()
            .is_some_and(|types| types.as_slice() != [SearchType::Dm])
    {
        let flag = if args.conversation.is_some() {
            "--conversation"
        } else {
            "--sender"
        };
        anyhow::bail!("{flag} only supports --types dm or --types grok.");
    }
    let context_type = if args.context {
        Some(match args.types.as_deref() {
            None if filter_tweets => search::DocType::Tweet,
            None | Some([SearchType::Dm]) => search::DocType::DirectMessage,
            Some([SearchType::Grok]) => search::DocType::GrokMessage,
            Some([SearchType::Tweet]) => search::DocType::Tweet,
            _ => anyhow::bail!("--context requires a single type: dm, grok, or tweet."),
        })
    } else {
        None
    };

    if let Some(fields) = &args.fields {
        if args.context {
            anyhow::bail!("--fields is not supported with --context.");
        }
        if !matches!(
            cli.format,
            OutputFormat::Json
                | OutputFormat::JsonPretty
                | OutputFormat::Toon
                | OutputFormat::Jsonl
        ) {
            anyhow::bail!(
                "--fields is only supported with --format json, json-pretty, jsonl, or toon."
            );
        }
        validate_output_fields(fields)?;
    }

    let source_generation = storage.lexical_generation()?;
    // Convert data types to search doc types
    let doc_types: Option<Vec<search::DocType>> = if let Some(kind) = context_type {
        Some(vec![kind])
    } else if filter_tweets {
        Some(vec![search::DocType::Tweet])
    } else if grok_scope {
        Some(vec![search::DocType::GrokMessage])
    } else if message_scope {
        Some(vec![search::DocType::DirectMessage])
    } else {
        args.types.as_ref().and_then(|types| {
            if types.iter().any(|t| matches!(t, SearchType::All)) {
                return None;
            }
            Some(
                types
                    .iter()
                    .filter_map(|t| match t {
                        SearchType::Tweet => Some(search::DocType::Tweet),
                        SearchType::Like => Some(search::DocType::Like),
                        SearchType::Dm => Some(search::DocType::DirectMessage),
                        SearchType::Grok => Some(search::DocType::GrokMessage),
                        SearchType::Bookmark => Some(search::DocType::Bookmark),
                        SearchType::All => None,
                    })
                    .collect(),
            )
        })
    };

    // Use the same archive membership for both ranking phases. The final
    // source-generation check also covers this SQLite read.
    let scope = if grok_scope {
        storage.grok_search_scope(args.conversation.as_deref(), args.sender.as_deref())?
    } else {
        storage.dm_search_scope(
            args.conversation.as_deref(),
            args.sender.as_deref(),
            args.participant.as_deref(),
        )?
    };
    // Tweet predicates use the authoritative archive, including metadata absent
    // from older, otherwise current Tantivy indexes. Share one membership set
    // across lexical, primary, fast, and quality retrieval before their limits.
    let tweet_scope = args.tweet_filters.resolve(&storage)?;
    let scoped_ids = tweet_scope
        .as_ref()
        .map(|scope| Arc::clone(&scope.ids))
        .or_else(|| scope.as_ref().map(|scope| Arc::clone(&scope.message_ids)));
    let empty_source = !single_archive && match &scoped_ids {
        Some(ids) => ids.is_empty(),
        None => !federated::has_selected_documents(&storage, doc_types.as_deref())?,
    };
    let (mut search_engine, mut total_indexed_docs) = if empty_source {
        (None, 0)
    } else {
        open_lexical_index(&index_path, || storage.indexable_document_count())?
    };
    if let Some(engine) = &mut search_engine {
        engine.check_database_account(&storage)?;
        engine.set_fuzzy(config.search.fuzzy);
        if !engine.is_current_for_storage(&storage)? {
            warn!(
                "Tantivy index does not match the stored archive; using SQLite FTS5. Run 'xf doctor --fix' to rebuild it from SQLite."
            );
            total_indexed_docs = usize::try_from(storage.indexable_document_count()?)?;
            search_engine = None;
        }
    }
    if !empty_source
        && search_engine.is_none()
        && config.search.fuzzy
        && !matches!(effective_mode, SearchMode::Semantic)
    {
        warn!("Typo tolerance requires a Tantivy index; using exact SQLite FTS5 search");
    }

    if let Some(ids) = &scoped_ids {
        total_indexed_docs = ids.len();
    }

    // Two-tier search opens only the vector files needed for its requested blend.
    let empty_scope = empty_source || scoped_ids.as_deref().is_some_and(HashSet::is_empty);
    let vector_index = if !empty_scope
        && matches!(effective_mode, SearchMode::Semantic | SearchMode::Hybrid)
    {
        let index = cache.load(&storage, &db_path, &index_path)?.0;
        if matches!(effective_mode, SearchMode::Semantic)
            && !has_embeddings_for_types(&cache, doc_types.as_deref())
        {
            anyhow::bail!(
                "{}",
                format_error(
                    "No embeddings found",
                    "Semantic search requires embeddings. Your archive may need re-indexing.",
                    &["Run 'xf index <archive_path> --force' to rebuild with embeddings"],
                )
            );
        }
        Some(index)
    } else {
        None
    };

    let SearchDates { since, until } = match dates {
        Some(bounds) => bounds,
        None => SearchDates::resolve(args, cli.verbose > 0)?,
    };

    let mut reranker = xf::rerank_step::QueryReranker::configured(
        &config.semantic, args.rerank, args.reranker.as_deref(),
        (args.rerank_top != 100).then_some(args.rerank_top),
    ).map(|reranker| reranker.with_cache(Arc::clone(rerankers)));
    let rerank_enabled = reranker.is_some();
    let limit_target = effective_limit.saturating_add(offset);
    let retrieval_target = reranker.as_ref().map_or(limit_target, |r| limit_target.max(r.top_k()));
    let needs_post_filter =
        since.is_some() || until.is_some() || args.replies_only || args.no_replies;
    let fast_field_date_order = if matches!(effective_mode, SearchMode::Lexical)
        && !args.replies_only
        && !args.no_replies
        && config.search.min_score == 0.0
        && !rerank_enabled
        && search_engine.is_some()
    {
        match args.sort {
            SortOrder::Date => Some(tantivy::Order::Asc),
            SortOrder::DateDesc => Some(tantivy::Order::Desc),
            _ => None,
        }
    } else {
        None
    };
    let needs_full_sort =
        !matches!(args.sort, SortOrder::Relevance) && fast_field_date_order.is_none();
    let max_docs = if needs_post_filter || needs_full_sort || fast_field_date_order.is_some() {
        total_indexed_docs.max(retrieval_target)
    } else {
        retrieval_target
    };

    let run_lexical = |fetch_limit: usize| -> Result<Vec<xf::SearchResult>> {
        search_engine.as_ref().map_or_else(
            || {
                if let Some(tweets) = &tweet_scope {
                    tweets.search_fts(&storage, &args.query, fetch_limit)
                } else if let Some(scope) = &scope {
                    scope.search_fts(&storage, &args.query, fetch_limit)
                } else {
                    storage.search_fts(&args.query, doc_types.as_deref(), fetch_limit)
                }
            },
            |engine| {
                // Hybrid fusion must rank the unfiltered lexical stream alongside
                // its semantic candidates before applying the common filters.
                let (since, until) = if matches!(effective_mode, SearchMode::Lexical) {
                    // The index predicate works in whole seconds. Include the
                    // lower boundary second and check exact archive times below.
                    (
                        since.and_then(|dt| DateTime::from_timestamp(dt.timestamp(), 0)),
                        until,
                    )
                } else {
                    (None, None)
                };
                engine.search_date_range_in_ids(
                    &args.query,
                    doc_types.as_deref(),
                    fetch_limit,
                    fast_field_date_order,
                    since,
                    until,
                    scoped_ids.as_deref(),
                )
            },
        )
    };

    let embed_query = |model: EmbedderConfig, text: &str| -> Result<Vec<f32>> {
        query_models.embed(
            &model,
            text,
            !args.no_daemon && config.semantic.daemon,
            args.daemon,
            query_vectors.as_deref(),
        )
    };

    // RRF needs complete source rankings. Expanding either source with the
    // requested page can promote a late intersection ahead of previous pages.
    // These readers collect typed identities and scores without loading bodies.
    let run_ranked_lexical = || -> Result<Vec<search::RankedDocument>> {
        search_engine.as_ref().map_or_else(
            || {
                if let Some(tweets) = &tweet_scope {
                    tweets.search_fts_ranked(&storage, &args.query)
                } else {
                    storage.search_fts_ranked(&args.query, doc_types.as_deref(), scope.as_ref())
                }
            },
            |engine| {
                engine.search_ranked_in_ids(
                    &args.query,
                    doc_types.as_deref(),
                    scoped_ids.as_deref(),
                )
            },
        )
    };

    let hydrate_lookups =
        |lookups: &[search::DocLookup<'_>]| -> Result<Vec<Option<xf::SearchResult>>> {
            if let Some(ref engine) = search_engine {
                engine.get_by_ids(lookups)
            } else {
                storage.get_search_results_by_ids(lookups)
            }
        };

    let restore_dates = |rows: &mut [SearchResult], sort_by_date: bool| -> Result<()> {
        if search_engine.is_some() {
            restore_archive_timestamps(&storage, rows, since, until, sort_by_date)?;
        }
        Ok(())
    };
    let sort_uses_date = !matches!(args.sort, SortOrder::Relevance);

    let prepare_fused = |lexical: &[search::RankedDocument],
                         semantic: &[xf::vector::VectorSearchResult]|
     -> Result<Vec<SearchResult>> {
        let fused = hybrid::rrf_fuse_ranked(lexical, semantic, usize::MAX, 0);
        // A fixed reranker prefix is included on every page. Filters are applied
        // before counting that prefix or the requested page window. Only global
        // date/engagement sorting needs all eligible document metadata.
        let mut rows = hybrid::hydrate_ranked_hits(
            &fused,
            if needs_full_sort {
                usize::MAX
            } else {
                retrieval_target
            },
            config.search.min_score,
            |lookups| {
                if config.search.highlight
                    && let Some(engine) = &search_engine
                {
                    engine.get_by_ids_with_highlights(lookups, &args.query)
                } else {
                    hydrate_lookups(lookups)
                }
            },
            |batch| {
                restore_dates(batch, false)?;
                apply_search_filters(batch, since, until, args.replies_only, args.no_replies);
                Ok(())
            },
        )?;
        // Ties can straddle hydration batches. Resolve fractional timestamps
        // over the whole eligible set before the common global sort.
        restore_dates(&mut rows, sort_uses_date)?;
        Ok(rows)
    };

    // Time the search operation against performance budgets
    let search_budget = if search_engine.is_none() {
        xf::perf::STORAGE_FTS
    } else if doc_types.is_some() || needs_post_filter {
        xf::perf::SEARCH_FILTERED
    } else if args.query.contains('*') {
        xf::perf::SEARCH_WILDCARD
    } else if args.query.contains('"') {
        xf::perf::SEARCH_PHRASE
    } else if args.query.contains(" AND ")
        || args.query.contains(" OR ")
        || args.query.contains(" NOT ")
        || !matches!(effective_mode, SearchMode::Lexical)
    {
        xf::perf::SEARCH_COMPLEX
    } else {
        xf::perf::SEARCH_SIMPLE
    };
    let search_timer = xf::perf::Timer::start(search_budget);

    // Recheck the slots used by this ranking after all blocking work, including reranking.
    let mut primary_used = vector_index.is_some();
    let mut used_tiers = Vec::new();
    let mut used_quality_generation = None;
    let mut refinement_note = None;

    // Perform search based on mode
    let mut results = match effective_mode {
        _ if empty_scope => Vec::new(),
        SearchMode::Lexical => {
            // Original lexical-only search (with SQLite FTS5 fallback when Tantivy is absent)
            // One lookahead distinguishes a complete boundary second from
            // a tie continuing onto the next date-ordered page.
            let mut fetch_limit = retrieval_target
                .saturating_add(usize::from(fast_field_date_order.is_some()))
                .min(max_docs);
            loop {
                let mut batch = run_lexical(fetch_limit)?;
                let exhausted = search_engine.is_some() && batch.len() < fetch_limit;
                let frontier = batch.last().map(|row| row.created_at.timestamp());
                restore_dates(&mut batch, sort_uses_date)?;
                if needs_post_filter {
                    apply_search_filters(
                        &mut batch,
                        since,
                        until,
                        args.replies_only,
                        args.no_replies,
                    );
                }

                let incomplete_second = fast_field_date_order.is_some()
                    && retrieval_target
                        .checked_sub(1)
                        .and_then(|i| batch.get(i))
                        .is_some_and(|row| Some(row.created_at.timestamp()) == frontier);
                if exhausted
                    || (batch.len() >= retrieval_target && !needs_full_sort && !incomplete_second)
                    || fetch_limit >= max_docs
                {
                    break batch;
                }

                let next = fetch_limit
                    .saturating_mul(2)
                    .max(fetch_limit.saturating_add(1));
                fetch_limit = next.min(max_docs);
            }
        }

        SearchMode::Semantic => {
            // Semantic-only search using vector similarity
            let vector_index = vector_index
                .ok_or_else(|| anyhow::anyhow!("vector index required for semantic"))?;
            let effective_model = config.semantic.effective_model(args.model.as_deref());
            let effective_dims = config.semantic.effective_dimensions(args.dimensions);
            let query_config = resolve_primary_query_config(
                    &cache,
                &storage,
                vector_index,
                effective_model,
                effective_dims,
                "semantic search",
            )?;
            let canonical_query = canonicalize_for_embedding(&args.query);

            if canonical_query.is_empty() {
                Vec::new()
            } else {
                let query_embedding = embed_query(query_config, &canonical_query)?;
                cache.current_meta(&storage, vector_index)?;
                anyhow::ensure!(
                    query_embedding.len() == vector_index.dimension(),
                    "Primary query dimension mismatch"
                );

                // Convert doc_types to string slices for vector search
                let type_strs: Option<Vec<&str>> = doc_types
                    .as_ref()
                    .map(|types| types.iter().map(|t| t.as_str()).collect());

                let max_vec_docs = scoped_ids
                    .as_ref()
                    .map_or(vector_index.len(), |ids| ids.len().min(vector_index.len()))
                    .max(retrieval_target);
                let mut fetch_limit = if needs_full_sort {
                    max_vec_docs
                } else {
                    retrieval_target
                        .saturating_mul(hybrid::CANDIDATE_MULTIPLIER)
                        .min(max_vec_docs)
                };

                loop {
                    let semantic_hits = vector_index.search_top_k_in_ids(
                        &query_embedding,
                        fetch_limit,
                        type_strs.as_deref(),
                        scoped_ids.as_deref(),
                    );

                    let lookups: Vec<_> = semantic_hits
                        .iter()
                        .map(|hit| search::DocLookup::with_type(&hit.doc_id, hit.doc_type))
                        .collect();
                    let fetched = hydrate_lookups(&lookups)?;

                    // Look up full results by doc_id + type
                    let mut results = Vec::new();
                    for (hit, result) in semantic_hits.into_iter().zip(fetched) {
                        if let Some(mut result) = result {
                            result.score = hit.score;
                            results.push(result);
                        }
                    }

                    restore_dates(&mut results, sort_uses_date)?;
                    if needs_post_filter {
                        apply_search_filters(
                            &mut results,
                            since,
                            until,
                            args.replies_only,
                            args.no_replies,
                        );
                    }

                    if (results.len() >= retrieval_target && !needs_full_sort)
                        || fetch_limit >= max_vec_docs
                    {
                        break results;
                    }

                    let next = fetch_limit
                        .saturating_mul(2)
                        .max(fetch_limit.saturating_add(1));
                    fetch_limit = next.min(max_vec_docs);
                }
            }
        }

        SearchMode::Hybrid => {
            // Hybrid search using RRF fusion
            let primary_index =
                vector_index.ok_or_else(|| anyhow::anyhow!("vector index required for hybrid"))?;
            let effective_model = config.semantic.effective_model(args.model.as_deref());
            let effective_dims = config.semantic.effective_dimensions(args.dimensions);
            let query_config = if primary_index.is_empty() {
                None
            } else {
                Some(resolve_primary_query_config(
                    &cache,
                    &storage,
                    primary_index,
                    effective_model,
                    effective_dims,
                    "hybrid search (semantic half)",
                )?)
            };
            let canonical_query = canonicalize_for_embedding(&args.query);
            let lexical_results = run_ranked_lexical()?;

            // Get semantic results (if embeddings exist and query canonicalizes)
            let mut semantic_results = if let Some(query_config) = query_config {
                if canonical_query.is_empty() {
                    Vec::new()
                } else {
                    match embed_query(query_config, &canonical_query) {
                        Ok(query_embedding) => {
                            let type_strs: Option<Vec<&str>> = doc_types
                                .as_ref()
                                .map(|types| types.iter().map(|t| t.as_str()).collect());
                            primary_index.search_top_k_in_ids(
                                &query_embedding,
                                primary_index.len(),
                                type_strs.as_deref(),
                                scoped_ids.as_deref(),
                            )
                        }
                        Err(err) if args.daemon => return Err(err),
                        Err(err) => {
                            warn!(
                                "Semantic query embedding unavailable ({err}); using lexical results"
                            );
                            Vec::new()
                        }
                    }
                }
            } else {
                Vec::new()
            };
            cache.current_meta(&storage, primary_index)?;

            hybrid::LexicalMembership::from_ranked(&args.query, &lexical_results)?
                .retain(&mut semantic_results);
            prepare_fused(&lexical_results, &semantic_results)?
        }

        SearchMode::TwoTier if effective_limit == 0 => Vec::new(),
        SearchMode::TwoTier => {
            // Two-tier progressive search: fast results refined by quality model
            let two_tier_cfg = &config.semantic.two_tier;
            let effective_dims = config.semantic.effective_dimensions(args.dimensions);

            let canonical_query = canonicalize_for_embedding(&args.query);
            let lexical_results = run_ranked_lexical()?;
            let membership = hybrid::LexicalMembership::from_ranked(&args.query, &lexical_results)?;

            let type_strs: Option<Vec<&'static str>> = doc_types
                .as_ref()
                .map(|types| types.iter().map(|t| t.as_str()).collect());
            let search_tier = |index: &VectorIndex, tier: &str, model: Option<&str>| -> Result<_> {
                if index.is_empty() || canonical_query.is_empty() {
                    return Ok(Vec::new());
                }
                let meta = cache.current_meta(&storage, index)?;
                let dimension = index.dimension();
                anyhow::ensure!(
                    effective_dims.is_none_or(|dim| dim == dimension),
                    "Requested dimensions do not match the {tier} index dimension ({dimension})"
                );
                let query_config = xf::embedder_resolution::tier_query_config(
                    &storage,
                    tier,
                    model,
                    config.semantic.effective_model(args.model.as_deref()),
                    dimension,
                )?;
                let query = embed_query(query_config, &canonical_query)?;
                meta.ensure_generation(&storage)?;
                anyhow::ensure!(query.len() == dimension, "{tier} query dimension mismatch");
                let mut hits = index.search_top_k_in_ids(
                    &query,
                    index.len(),
                    type_strs.as_deref(),
                    scoped_ids.as_deref(),
                );
                membership.retain(&mut hits);
                Ok(hits)
            };

            let prepare_phase =
                |hits: &[xf::vector::VectorSearchResult]| -> Result<Vec<SearchResult>> {
                    prepare_fused(&lexical_results, hits)
                };
            let blend = two_tier_cfg.blend_factor;
            let fast_index = if blend < 1.0 && storage.embedding_count_for_model("fast")? > 0 {
                cache
                    .load_fast(&storage, &index_path)?
                    .filter(|idx| !idx.is_empty())
            } else {
                None
            };
            let has_quality = blend > 0.0 && storage.embedding_count_for_model("quality")? > 0;
            let fast = fast_index
                .map(|index| -> Result<_> {
                    let hits = search_tier(index, "fast", two_tier_cfg.fast_model.as_deref())?;
                    Ok((cache.current_meta(&storage, index)?, hits))
                })
                .transpose();
            let fast = match fast {
                Err(error)
                    if has_quality
                        && xf::embedder_resolution::can_retry_with_quality(&error, args.daemon) =>
                {
                    warn!("Fast model unavailable ({error:#}); requiring quality results");
                    None
                }
                result => result?,
            };
            match (fast, has_quality) {
                (Some((fast_meta, mut fast_hits)), true) => {
                    // Keep the complete fused candidate order for final reranking.
                    // Sorting the preview must not reorder its fallback snapshot.
                    let fast_results = prepare_phase(&fast_hits)?;
                    let initial_page = search_preview_page(
                        &fast_results,
                        &args.sort,
                        offset,
                        effective_limit,
                    );
                    used_tiers.push(fast_meta);
                    let generation = storage.get_embedding_generation("quality")?;
                    let quality_query = QualityQuery {
                        db_path: db_path.clone(),
                        index_path: Some(index_path.clone()),
                        query: canonical_query.clone(),
                        model: two_tier_cfg.quality_model.clone(),
                        shared_model: config
                            .semantic
                            .effective_model(args.model.as_deref())
                            .map(str::to_owned),
                        dimensions: effective_dims,
                        doc_types: type_strs.clone(),
                        doc_ids: scoped_ids.clone(),
                        // Read after capturing the generation: a concurrent
                        // change then fails the worker's generation checks.
                        // Complete quality scores keep normalization endpoints
                        // independent of the requested page, like the fast tier.
                        candidates: usize::try_from(
                            storage.embedding_count_for_model("quality")?,
                        )?,
                        prefer_daemon: !args.no_daemon && config.semantic.daemon,
                        require_daemon: args.daemon,
                        generation: generation.clone(),
                    };
                    let policy = if fast_results.is_empty() {
                        // Choose the fallback policy from the eligible ranking,
                        // independent of the requested offset. Otherwise an
                        // empty later page silently switches to a different
                        // required-quality ranking than the first page used.
                        QualityPolicy::Required
                    } else {
                        QualityPolicy::Optional {
                            timeout: Duration::from_millis(two_tier_cfg.quality_timeout_ms),
                            fallback_on_error: !args.daemon,
                        }
                    };
                    let mut initial_shown = false;
                    let quality_vectors = query_vectors.clone();
                    let quality_models = Arc::clone(query_models);
                    let quality_snapshots = Arc::clone(vector_snapshots);
                    let quality_result = quality_refiner.refine(
                        policy,
                        move || {
                            quality_query.run_with_resources(
                                quality_vectors,
                                Some(quality_models),
                                Some(quality_snapshots),
                            )
                        },
                        || {
                            // Validate before publishing either phase. A worker
                            // never owns stdout or a mutable result snapshot.
                            fast_meta.ensure_generation(&storage)?;
                            anyhow::ensure!(
                                storage.lexical_generation()? == source_generation,
                                "Archive changed during search; retry the query"
                            );
                            if single_archive && cli.format == OutputFormat::Text
                                && output.stdout_is_tty()
                                && !cli.quiet
                                && !args.context
                            {
                                let query_terms = if config.search.highlight {
                                    xf::search_results::extract_terms(&args.query)
                                } else {
                                    Vec::new()
                                };
                                output
                                    .print("[bold]Fast results[/] [dim](refinement pending)[/]\n");
                                for (i, mut row) in initial_page.into_iter().enumerate() {
                                    if !config.search.highlight {
                                        row.highlights.clear();
                                    }
                                    print_result(i + 1, &row, &query_terms, output);
                                }
                                output.flush();
                                initial_shown = true;
                            }
                            Ok(())
                        },
                    )?;
                    match quality_result {
                        QualityOutcome::Ready(mut quality_hits) => {
                            anyhow::ensure!(
                                storage.get_embedding_generation("quality")? == generation,
                                "Quality embeddings changed during refinement; retry the search"
                            );
                            used_quality_generation = Some(generation);
                            refinement_note = initial_shown.then_some("[bold]Refined results[/]");
                            membership.retain(&mut quality_hits);
                            hybrid::min_max_normalize(&mut fast_hits);
                            hybrid::min_max_normalize(&mut quality_hits);
                            let blended = hybrid::blend_two_tier(&fast_hits, &quality_hits, blend);
                            drop(fast_results);
                            prepare_phase(&blended)?
                        }
                        QualityOutcome::Disabled => {
                            info!("Quality refinement disabled by its zero time budget");
                            fast_results
                        }
                        QualityOutcome::Busy => {
                            info!("Previous archive is still refining; using fast results");
                            fast_results
                        }
                        QualityOutcome::TimedOut => {
                            warn!(
                                timeout_ms = two_tier_cfg.quality_timeout_ms,
                                "Quality refinement did not finish in time; using fast results"
                            );
                            refinement_note = initial_shown.then_some(
                                "[dim]Quality refinement timed out; retained fast results.[/]",
                            );
                            fast_results
                        }
                        QualityOutcome::Unavailable(err) => {
                            warn!("Quality refinement unavailable ({err}); using fast results");
                            refinement_note = initial_shown.then_some(
                                "[dim]Quality refinement unavailable; retained fast results.[/]",
                            );
                            fast_results
                        }
                    }
                }
                (Some((fast_meta, hits)), false) => {
                    used_tiers.push(fast_meta);
                    prepare_phase(&hits)?
                }
                (None, true) => {
                    // Quality-only searches have no usable fast fallback and
                    // therefore do not apply the optional-refinement deadline.
                    let hits = quality_refiner.run_required(|| {
                        let quality = cache
                            .load_quality(&storage, &index_path)?
                            .context("Quality vector index unavailable")?;
                        used_tiers.push(cache.current_meta(&storage, quality)?);
                        search_tier(quality, "quality", two_tier_cfg.quality_model.as_deref())
                    })?;
                    prepare_phase(&hits)?
                }
                (None, false) if blend <= 0.0 || blend >= 1.0 => {
                    let tier = if blend <= 0.0 { "fast" } else { "quality" };
                    anyhow::bail!(
                        "No {tier} vector index available; build it with 'xf index --two-tier'"
                    );
                }
                (None, false) => {
                    primary_used = true;
                    let primary = cache.load(&storage, &db_path, &index_path)?.0;
                    let model_id = primary_query_model_id(&cache, &storage)?;
                    let hits = search_tier(primary, &model_id, None)?;
                    prepare_phase(&hits)?
                }
            }
        }
    };

    if config.search.min_score > 0.0 {
        results.retain(|r| r.score >= config.search.min_score);
    }

    if let Some(reranker) = &mut reranker {
        reranker.rerank(&args.query, &mut results, !args.no_daemon && config.semantic.daemon, args.daemon)?;
    }

    apply_search_sort(&mut results, &args.sort);

    // Apply offset
    let mut results: Vec<_> = results.into_iter().skip(offset).collect();
    if effective_limit == 0 {
        results.clear();
    } else if results.len() > effective_limit {
        results.truncate(effective_limit);
    }

    // A second unique in this source can still tie a hit from another
    // archive. Resolve page timestamps before the global comparison.
    if !single_archive && sort_uses_date && search_engine.is_some() {
        xf::search_results::restore_page_timestamps(&storage, &mut results)?;
    }

    if !config.search.highlight {
        for result in &mut results {
            result.highlights.clear();
        }
    }

    // Hydrating whole conversations can span multiple SQLite reads. Finish
    // those reads before checking the source and vector generations.
    let contexts = (single_archive && args.context)
        .then(|| build_context(&results, &storage))
        .transpose()?;
    let primary = if primary_used {
        let meta = cache.meta().context("Missing primary vector cache metadata")?;
        used_tiers.push(meta);
        Some(meta.model_id.clone())
    } else {
        None
    };
    let mut slots: Vec<_> = used_tiers.into_iter()
        .map(|meta| (meta.model_id.clone(), meta.generation.clone())).collect();
    if let Some(generation) = used_quality_generation {
        slots.push(("quality".to_owned(), generation));
    }
    let generations = SearchGenerations { lexical: source_generation, primary, slots };
    if single_archive {
        generations.verify(&storage)?;
    }
    let search_elapsed = search_timer.stop();

    Ok(SearchPage { results, contexts, storage, generations, elapsed: search_elapsed, refinement_note })
}

fn cmd_search(cli: &Cli, args: &cli::SearchArgs, output: &Output) -> Result<()> {
    let config = Config::load();
    let target = SearchTarget {
        db_path: get_db_path(cli),
        index_path: get_index_path(cli),
        offset: args.offset,
        limit: search_limit(args, &config),
        single_archive: true,
        dates: None,
        query_vectors: None,
    };
    let SearchPage { results, contexts, elapsed: search_elapsed, refinement_note, .. } =
        collect_search_page(cli, args, output, target, config.clone(), &SearchResources::default())?;

    if results.is_empty() {
        match cli.format {
            OutputFormat::Json | OutputFormat::JsonPretty => {
                output.print_data("[]");
                return Ok(());
            }
            OutputFormat::Jsonl | OutputFormat::Compact => {
                return Ok(());
            }
            OutputFormat::Csv => {
                output.print_data("type,id,created_at,score,text");
                return Ok(());
            }
            OutputFormat::Toon => {
                let json = serde_json::Value::Array(Vec::new());
                output.print_data(&toon_rust::encode(json, None));
                return Ok(());
            }
            OutputFormat::Text => {}
        }

        if output.is_styled() {
            let mut panel = xf::messages::MessagePanel::no_results(&args.query);
            if args.since.is_some() || args.until.is_some() {
                panel = panel.with_suggestion("Removing date filters (--since / --until)");
            }
            if let Some(types) = &args.types {
                if types.len() == 1 {
                    panel = panel.with_suggestion(
                        "Searching other data types: xf search \"...\" --types tweet,dm,like",
                    );
                }
            }
            panel.render(output);
            return Ok(());
        }

        output.print(&format!(
            "[yellow]No results found[/] for \"[bold]{}[/]\"\n",
            args.query
        ));
        output.print("[dim]  Try:[/]");
        output.print("[dim]    • Using different keywords[/]");
        output.print("[dim]    • Checking your spelling[/]");
        if args.since.is_some() || args.until.is_some() {
            output.print("[dim]    • Removing date filters[/]");
        }
        if let Some(types) = &args.types {
            if types.len() == 1 {
                output.print("[dim]    •[/] Searching other data types: [cyan]xf search \"...\" --types tweet,dm,like[/]");
            }
        }
        return Ok(());
    }

    if let Some(contexts) = contexts {
        output_conversation_context(cli, &contexts, config.search.highlight, output)?;
        return Ok(());
    }

    // Output results
    match cli.format {
        OutputFormat::Json => {
            if let Some(fields) = &args.fields {
                let filtered = filter_results_fields(&results, fields)?;
                output.print_data(&serde_json::to_string(&filtered)?);
            } else {
                output.print_data(&serde_json::to_string(&results)?);
            }
        }
        OutputFormat::JsonPretty => {
            if let Some(fields) = &args.fields {
                let filtered = filter_results_fields(&results, fields)?;
                output.print_data(&serde_json::to_string_pretty(&filtered)?);
            } else {
                output.print_data(&serde_json::to_string_pretty(&results)?);
            }
        }
        OutputFormat::Jsonl => {
            if let Some(fields) = &args.fields {
                for value in filter_results_fields(&results, fields)? {
                    output.print_data(&serde_json::to_string(&value)?);
                }
            } else {
                for r in &results {
                    output.print_data(&serde_json::to_string(r)?);
                }
            }
        }
        OutputFormat::Csv => {
            output.print_data("type,id,created_at,score,text");
            for r in &results {
                // Escape quotes and replace newlines/carriage returns for valid CSV
                let text_escaped = csv_escape_text(&r.text);
                output.print_data(&format!(
                    "{},{},{},{:.4},\"{}\"",
                    r.result_type,
                    r.id,
                    r.created_at.to_rfc3339(),
                    r.score,
                    text_escaped
                ));
            }
        }
        OutputFormat::Compact => {
            for r in &results {
                output.print(&format!(
                    "[{}] {} | {}",
                    r.result_type,
                    r.id,
                    truncate(&r.text, 100)
                ));
            }
        }
        OutputFormat::Text => {
            let timing_str = format_duration(search_elapsed);
            let query_terms = if config.search.highlight {
                xf::search_results::extract_terms(&args.query)
            } else {
                Vec::new()
            };

            if let Some(note) = refinement_note {
                output.print(note);
            }
            output.print(&format!(
                "Found [bold]{}[/] results for \"[bold]{}[/]\" in [dim]{timing_str}[/]\n",
                format_number_usize(results.len()),
                args.query
            ));

            for (i, r) in results.iter().enumerate() {
                print_result(i + 1, r, &query_terms, output);
            }
        }
        OutputFormat::Toon => {
            let json = if let Some(fields) = &args.fields {
                let filtered = filter_results_fields(&results, fields)?;
                serde_json::to_value(&filtered)?
            } else {
                serde_json::to_value(&results)?
            };
            output.print_data(&toon_rust::encode(json, None));
        }
    }

    Ok(())
}

/// Only count the SQLite corpus when deciding whether to use FTS5. In the
/// common case the live Tantivy reader already has the exact document count.
fn open_lexical_index(
    path: &Path,
    sqlite_count: impl FnOnce() -> Result<i64>,
) -> Result<(Option<SearchEngine>, usize)> {
    let opened = path
        .join("meta.json")
        .exists()
        .then(|| SearchEngine::open_existing(path));
    if let Some(Ok(ref engine)) = opened {
        let count = engine.doc_count();
        if count > 0 {
            return Ok((
                opened.transpose()?,
                usize::try_from(count).unwrap_or(usize::MAX),
            ));
        }
    }
    let count = usize::try_from(sqlite_count()?)?;
    if count > 0 {
        if let Some(Err(err)) = opened {
            warn!("Failed to open Tantivy index ({err}); falling back to SQLite FTS5");
        } else {
            info!("Tantivy index empty or missing; using SQLite FTS5 ({count} documents)");
        }
        return Ok((None, count));
    }
    match opened {
        Some(result) => Ok((Some(result?), 0)),
        None => anyhow::bail!(
            "{}",
            format_error(
                "Search index missing",
                &format!(
                    "Database exists but search index not found at '{}'.",
                    path.display()
                ),
                &["Run 'xf index <archive_path>' to rebuild the search index"],
            )
        ),
    }
}

fn has_embeddings_for_types(cache: &VectorIndexCache, doc_types: Option<&[search::DocType]>) -> bool {
    let Some(meta) = cache.meta() else {
        return true;
    };
    if meta.embedding_count == 0 {
        return false;
    }

    let Some(types) = doc_types else {
        return true;
    };

    types.iter().any(|doc_type| {
        meta.type_counts
            .get(doc_type.as_str())
            .copied()
            .unwrap_or(0)
            > 0
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
enum ConversationId {
    #[serde(rename = "thread_id")]
    Thread(String),
    #[serde(rename = "conversation_id")]
    Dm(String),
    #[serde(rename = "chat_id")]
    Grok(String),
}

impl ConversationId {
    fn from_result(row: &SearchResult) -> Result<Self> {
        match row.result_type {
            SearchResultType::DirectMessage => row.metadata["conversation_id"]
                .as_str().map(|id| Self::Dm(id.to_owned())).context("DM missing conversation_id"),
            SearchResultType::GrokMessage => row.metadata["chat_id"]
                .as_str().map(|id| Self::Grok(id.to_owned())).context("Grok message missing chat_id"),
            _ => anyhow::bail!("Search result has no conversation"),
        }
    }
}

#[derive(Serialize)]
struct ConversationContext {
    #[serde(flatten)]
    id: ConversationId,
    messages: Vec<ContextMessage>,
}

#[derive(Serialize)]
struct ContextMessage {
    id: String,
    #[serde(flatten)]
    content: ContextContent,
    is_match: bool,
    highlights: Vec<String>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum ContextContent {
    Tweet { tweet: Box<xf::Tweet> },
    Dm {
        sender_id: String,
        recipient_id: String,
        text: String,
        created_at: DateTime<Utc>,
        urls: Vec<TweetUrl>,
        media_urls: Vec<String>,
        media_paths: std::collections::BTreeMap<String, String>,
    },
    Grok(xf::GrokMessage),
}

fn build_context(results: &[SearchResult], storage: &Storage) -> Result<Vec<ConversationContext>> {
    if results.first().is_some_and(|row| row.result_type == SearchResultType::Tweet) {
        return build_tweet_context(results, storage);
    }
    let mut order = Vec::new();
    let mut matches: HashMap<ConversationId, HashMap<&str, &[String]>> = HashMap::new();
    for result in results {
        let id = ConversationId::from_result(result)?;
        let hits = matches.entry(id.clone()).or_insert_with(|| {
            order.push(id);
            HashMap::new()
        });
        hits.insert(result.id.as_str(), &result.highlights);
    }

    let mut contexts = Vec::with_capacity(order.len());
    for id in order {
        let hits = &matches[&id];
        let mut messages = Vec::new();
        let mut add = |message_id: String, content| {
            let highlights = hits.get(message_id.as_str());
            messages.push(ContextMessage {
                id: message_id,
                content,
                is_match: highlights.is_some(),
                highlights: highlights.copied().unwrap_or_default().to_vec(),
            });
            Ok(())
        };
        match &id {
            ConversationId::Thread(_) => unreachable!("tweet threads are hydrated separately"),
            ConversationId::Dm(room) => storage.visit_conversation_messages(room, None, |msg| {
                add(msg.id, ContextContent::Dm {
                    sender_id: msg.sender_id,
                    recipient_id: msg.recipient_id,
                    text: msg.text,
                    created_at: msg.created_at,
                    urls: msg.urls,
                    media_urls: msg.media_urls,
                    media_paths: msg.media_paths,
                })
            })?,
            ConversationId::Grok(chat) => storage.visit_grok_conversation_messages(chat, None, |msg| {
                add(msg.search_document_id(), ContextContent::Grok(msg))
            })?,
        }
        contexts.push(ConversationContext { id, messages });
    }
    Ok(contexts)
}

/// Use the same connected component as `xf tweet --thread`, including branches
/// joined through an unarchived parent. Fetch each selected component once.
fn build_tweet_context(results: &[SearchResult], storage: &Storage) -> Result<Vec<ConversationContext>> {
    let mut hits: HashMap<_, _> = results.iter()
        .map(|row| (row.id.as_str(), row.highlights.as_slice()))
        .collect();
    let mut contexts = Vec::new();
    for row in results {
        if !hits.contains_key(row.id.as_str()) {
            continue;
        }
        let tweets = storage.get_tweet_thread(&row.id)?;
        let thread_id = archived_thread_id(&tweets)
            .with_context(|| format!("Tweet {} is no longer in the archive; retry the search", row.id))?
            .to_owned();
        let messages = tweets.into_iter().map(|tweet| {
            let highlights = hits.remove(tweet.id.as_str());
            ContextMessage {
                id: tweet.id.clone(),
                content: ContextContent::Tweet { tweet: Box::new(tweet) },
                is_match: highlights.is_some(),
                highlights: highlights.unwrap_or_default().to_vec(),
            }
        }).collect();
        contexts.push(ConversationContext { id: ConversationId::Thread(thread_id), messages });
    }
    Ok(contexts)
}

/// Follow parent IDs from any member. Missing roots keep their original ID.
/// Malformed cycles use the smallest ID in the cycle as a deterministic key.
fn archived_thread_id(tweets: &[xf::Tweet]) -> Option<&str> {
    let parents: HashMap<_, _> = tweets.iter()
        .map(|tweet| (tweet.id.as_str(), tweet.in_reply_to_status_id.as_deref()))
        .collect();
    let mut id = tweets.first()?.id.as_str();
    let mut chain = Vec::new();
    let mut positions = HashMap::new();
    loop {
        if let Some(start) = positions.insert(id, chain.len()) {
            return chain[start..].iter().copied().min();
        }
        chain.push(id);
        match parents.get(id).copied().flatten().filter(|p| !p.is_empty()) {
            Some(parent) => id = parent,
            None => return Some(id),
        }
    }
}

fn output_conversation_context(
    cli: &Cli,
    contexts: &[ConversationContext],
    highlight_enabled: bool,
    output: &Output,
) -> Result<()> {
    match cli.format {
        OutputFormat::Json => {
            output.print_data(&serde_json::to_string(contexts)?);
        }
        OutputFormat::Jsonl => {
            for context in contexts {
                output.print_data(&serde_json::to_string(context)?);
            }
        }
        OutputFormat::JsonPretty => {
            output.print_data(&serde_json::to_string_pretty(contexts)?);
        }
        OutputFormat::Text => {
            print_context_text(contexts, highlight_enabled, output);
        }
        OutputFormat::Toon => {
            let json = serde_json::to_value(contexts)?;
            output.print_data(&toon_rust::encode(json, None));
        }
        _ => {
            anyhow::bail!(
                "--context only supports text, json, json-pretty, jsonl, or toon output."
            );
        }
    }
    Ok(())
}

fn print_context_text(
    contexts: &[ConversationContext],
    highlight_enabled: bool,
    output: &Output,
) {
    for context in contexts {
        let (label, id) = match &context.id {
            ConversationId::Thread(id) => ("Tweet thread", id),
            ConversationId::Dm(id) => ("Conversation", id),
            ConversationId::Grok(id) => ("Grok chat", id),
        };
        output.print(&format!("[bold cyan]{label}[/] [dim]{id}[/]"));
        output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));

        for message in &context.messages {
            let (created_at, author, text) = match &message.content {
                ContextContent::Tweet { tweet } => (
                    tweet.created_at,
                    format!("tweet {}", tweet.id),
                    &tweet.full_text,
                ),
                ContextContent::Dm { sender_id, recipient_id, text, created_at, .. } => (
                    *created_at,
                    format!("{} → {}", format_short_id(sender_id), format_short_id(recipient_id)),
                    text,
                ),
                ContextContent::Grok(msg) => (msg.created_at, msg.sender.clone(), &msg.message),
            };
            let timestamp = format_relative_date(created_at);
            output.print(&format!("[dim]{timestamp} {author}[/]"));

            let lines = textwrap::wrap(text, 78);
            for line in lines {
                if highlight_enabled && message.is_match {
                    output.print(&format!("  [bold yellow]{line}[/]"));
                } else {
                    output.print(&format!("  {line}"));
                }
            }
            if let ContextContent::Tweet { tweet } = &message.content {
                xf::tweet_card::TweetCard::new(tweet).render_references(output);
            }
            if let ContextContent::Dm {
                media_urls,
                media_paths,
                ..
            } = &message.content
                && !output.is_quiet()
            {
                for url in media_urls {
                    let location = media_paths.get(url).unwrap_or(url);
                    output.print_data(&format!("  Attachment: {location}"));
                }
            }
            output.print("");
        }
    }
}

fn print_dm_result_attachments(result: &SearchResult, output: &Output) {
    if result.result_type != SearchResultType::DirectMessage || output.is_quiet() {
        return;
    }
    let Some(urls) = result
        .metadata
        .get("media_urls")
        .and_then(serde_json::Value::as_array)
    else {
        return;
    };
    for url in urls.iter().filter_map(serde_json::Value::as_str) {
        let location = result
            .metadata
            .get("media_paths")
            .and_then(|paths| paths.get(url))
            .and_then(serde_json::Value::as_str)
            .unwrap_or(url);
        output.print_data(&format!("   Attachment: {location}"));
    }
}

fn print_result(num: usize, result: &SearchResult, query_terms: &[String], output: &Output) {
    if output.is_styled() {
        output.print(&format!("[bold]{num}.[/]"));
        let doc_type_str = match result.result_type {
            SearchResultType::Tweet => "tweet",
            SearchResultType::Like => "like",
            SearchResultType::DirectMessage => "dm",
            SearchResultType::GrokMessage => "grok",
            SearchResultType::Bookmark => "bookmark",
        };
        let mut card = xf::search_results::SearchResultCard::new()
            .doc_id(&result.id)
            .doc_type(doc_type_str)
            .content(&result.text)
            .score(result.score)
            .max_content_length(560)
            .highlight_terms(query_terms.to_vec());
        if result.created_at.timestamp() > 0 {
            card = card.timestamp(result.created_at);
        }
        card.render(output);
        print_dm_result_attachments(result, output);
        return;
    }

    let type_badge = match result.result_type {
        SearchResultType::Tweet => "[on blue]TWEET[/]",
        SearchResultType::Like => "[on magenta]LIKE[/]",
        SearchResultType::DirectMessage => "[on green]DM[/]",
        SearchResultType::GrokMessage => "[on yellow]GROK[/]",
        SearchResultType::Bookmark => "[on cyan]BOOKMARK[/]",
    };

    // Result number is bold for easy scanning, ID is shown but dimmed
    // Score is hidden in text output (kept in JSON for programmatic use)
    output.print(&format!(
        "[bold]{}[/]. {} [dim]{}[/]",
        num,
        type_badge,
        format_short_id(&result.id)
    ));

    // Use highlighted text if available, otherwise use plain text
    let display_text = if result.highlights.is_empty() {
        result.text.clone()
    } else {
        // Convert HTML highlights to ANSI colors
        // Tantivy uses <b> tags for highlighting
        html_highlights_to_ansi(&result.highlights[0])
    };

    // Word wrap the text
    let wrapped = textwrap::wrap(&display_text, 78);
    for line in wrapped {
        output.print(&format!("   {line}"));
    }
    print_dm_result_attachments(result, output);

    if result.created_at.timestamp() > 0 {
        output.print(&format!(
            "   [dim]{}[/]",
            format_relative_date(result.created_at)
        ));
    }

    output.print("");
}

/// Convert HTML-style highlights (from Tantivy) to ANSI colored text
fn html_highlights_to_ansi(html: &str) -> String {
    // Tantivy uses <b>...</b> for highlighting
    // We'll convert these to ANSI bold + yellow (or strip tags if color is disabled)
    if !control::SHOULD_COLORIZE.should_colorize()
        || no_color_env_set()
        || !std::io::stdout().is_terminal()
    {
        return html.replace("<b>", "").replace("</b>", "");
    }
    let mut result = html.to_string();

    // Replace opening tags with ANSI escape for bold yellow
    result = result.replace("<b>", "\x1b[1;33m");
    // Replace closing tags with ANSI reset
    result = result.replace("</b>", "\x1b[0m");

    result
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else if max_len <= 3 {
        // Can't fit any text + "...", just truncate without ellipsis
        // Find a valid UTF-8 char boundary
        let mut end = max_len;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        s[..end].to_string()
    } else {
        // Find a valid UTF-8 char boundary to avoid panic on multi-byte chars
        let mut end = max_len - 3;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &s[..end])
    }
}

fn parse_date_arg(
    label: &str,
    value: &str,
    prefer_end: bool,
    verbose: bool,
    base: DateTime<chrono::Local>,
) -> Result<DateTime<Utc>> {
    let parsed = date_parser::parse_date_flexible_with_base(value, prefer_end, base)
        .map_err(|err| anyhow::anyhow!("{label} date '{value}' could not be parsed: {err}"))?;

    if verbose {
        eprintln!("Parsed {label} '{value}' as {}", parsed.to_rfc3339());
    }

    Ok(parsed)
}

fn engagement_score(result: &SearchResult) -> i64 {
    if result.result_type != SearchResultType::Tweet {
        return 0;
    }
    let favs = result
        .metadata
        .get("favorite_count")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0);
    let rts = result
        .metadata
        .get("retweet_count")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0);
    favs.saturating_add(rts)
}

fn restore_archive_timestamps(
    storage: &Storage,
    results: &mut [SearchResult],
    since: Option<DateTime<Utc>>,
    until: Option<DateTime<Utc>>,
    sort_by_date: bool,
) -> Result<()> {
    for (index, timestamp) in xf::search_results::archive_timestamp_corrections(
        storage,
        results,
        since,
        until,
        sort_by_date,
    )? {
        results[index].created_at = timestamp;
    }
    Ok(())
}

fn apply_search_sort(results: &mut [SearchResult], sort: &SortOrder) {
    if !matches!(sort, SortOrder::Relevance) {
        results.sort_by(|a, b| compare_search_results(a, b, sort));
    }
}

fn compare_search_results(
    a: &SearchResult,
    b: &SearchResult,
    sort: &SortOrder,
) -> std::cmp::Ordering {
    match sort {
        SortOrder::Relevance => std::cmp::Ordering::Equal,
        SortOrder::Date => a
            .created_at
            .cmp(&b.created_at)
            .then_with(|| b.score.total_cmp(&a.score)),
        SortOrder::DateDesc => b
            .created_at
            .cmp(&a.created_at)
            .then_with(|| b.score.total_cmp(&a.score)),
        SortOrder::Engagement => engagement_score(b)
            .cmp(&engagement_score(a))
            .then_with(|| b.created_at.cmp(&a.created_at)),
    }
}

/// Sort references and clone only the displayed page. The original candidate
/// order and document bodies remain available for final reranking or fallback.
fn search_preview_page(
    results: &[SearchResult],
    sort: &SortOrder,
    offset: usize,
    limit: usize,
) -> Vec<SearchResult> {
    if limit == 0 {
        return Vec::new();
    }
    if matches!(sort, SortOrder::Relevance) {
        return results.iter().skip(offset).take(limit).cloned().collect();
    }
    let mut ordered: Vec<_> = results.iter().collect();
    ordered.sort_by(|a, b| compare_search_results(a, b, sort));
    ordered
        .into_iter()
        .skip(offset)
        .take(limit)
        .cloned()
        .collect()
}

#[cfg(test)]
mod search_filter_tests {
    use super::apply_search_filters;
    use chrono::{TimeZone, Utc};
    use xf::{SearchResult, SearchResultType};

    #[test]
    fn healthy_lexical_index_avoids_the_sqlite_count() {
        let dir = tempfile::tempdir().unwrap();
        assert!(super::open_lexical_index(dir.path(), || Ok(0)).is_err());
        assert!(!dir.path().join("meta.json").exists());
        let (missing, count) = super::open_lexical_index(dir.path(), || Ok(7)).unwrap();
        assert!(missing.is_none());
        assert_eq!(count, 7);
        let index = super::SearchEngine::open(dir.path()).unwrap();
        let (fallback, count) = super::open_lexical_index(dir.path(), || Ok(3)).unwrap();
        assert!(fallback.is_none());
        assert_eq!(count, 3);

        let mut writer = index.writer(15_000_000).unwrap();
        index
            .index_likes(
                &mut writer,
                &[xf::model::Like {
                    tweet_id: "one".into(),
                    full_text: Some("searchable".into()),
                    expanded_url: None,
                }],
            )
            .unwrap();
        writer.commit().unwrap();
        let (primary, count) =
            super::open_lexical_index(dir.path(), || panic!("unexpected SQLite count")).unwrap();
        assert!(primary.is_some());
        assert_eq!(count, 1);
    }

    fn make_result(
        result_type: SearchResultType,
        created_at: chrono::DateTime<Utc>,
    ) -> SearchResult {
        SearchResult {
            result_type,
            id: "id".to_string(),
            text: "text".to_string(),
            created_at,
            score: 1.0,
            highlights: Vec::new(),
            metadata: serde_json::json!({}),
            rerank_score: None,
        }
    }

    #[test]
    fn date_filters_exclude_likes_without_timestamps() {
        let mut results = vec![
            make_result(SearchResultType::Like, Utc.timestamp_opt(0, 0).unwrap()),
            make_result(
                SearchResultType::Tweet,
                Utc.with_ymd_and_hms(2024, 1, 15, 12, 0, 0)
                    .single()
                    .unwrap(),
            ),
        ];

        let until = Some(Utc.with_ymd_and_hms(2024, 2, 1, 0, 0, 0).single().unwrap());
        apply_search_filters(&mut results, None, until, false, false);

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].result_type, SearchResultType::Tweet);
    }

    #[test]
    fn preview_uses_final_sort_and_page_without_reordering_rerank_candidates() {
        let rows: Vec<_> = [
            ("best", 30, 9.0, 2),
            ("old", 10, 8.0, 7),
            ("new", 40, 7.0, 3),
            ("mid", 20, 6.0, 7),
        ]
        .into_iter()
        .map(|(id, timestamp, score, favorites)| {
            let mut row = make_result(
                SearchResultType::Tweet,
                Utc.timestamp_opt(timestamp, 0).unwrap(),
            );
            row.id = id.into();
            row.score = score;
            row.metadata = serde_json::json!({"favorite_count": favorites});
            row
        })
        .collect();
        for sort in [
            xf::SortOrder::Relevance,
            xf::SortOrder::Date,
            xf::SortOrder::DateDesc,
            xf::SortOrder::Engagement,
        ] {
            let mut final_rows = rows.clone();
            super::apply_search_sort(&mut final_rows, &sort);
            let preview = super::search_preview_page(&rows, &sort, 1, 2);
            assert_eq!(
                preview.iter().map(|row| &row.id).collect::<Vec<_>>(),
                final_rows
                    .iter()
                    .skip(1)
                    .take(2)
                    .map(|row| &row.id)
                    .collect::<Vec<_>>()
            );
            assert!(super::search_preview_page(&rows, &sort, 4, 2).is_empty());
            assert!(super::search_preview_page(&rows, &sort, 0, 0).is_empty());
        }
        assert_eq!(
            rows.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
            ["best", "old", "new", "mid"]
        );
    }
}

fn validate_output_fields(fields: &[String]) -> Result<()> {
    for field in fields {
        if !VALID_OUTPUT_FIELDS.contains(&field.as_str()) {
            let mut suggestions = Vec::new();

            // Check for close matches (typos)
            if let Some(closest) = find_closest_match(field, VALID_OUTPUT_FIELDS, None) {
                suggestions.push(format!("Did you mean '{closest}'?"));
            }

            suggestions.push(format!("Valid fields: {}", VALID_OUTPUT_FIELDS.join(", ")));

            let suggestion_refs: Vec<&str> = suggestions.iter().map(String::as_str).collect();
            anyhow::bail!(
                "{}",
                format_error(&format!("Unknown field: '{field}'"), "", &suggestion_refs,)
            );
        }
    }
    Ok(())
}

fn filter_results_fields(
    results: &[SearchResult],
    fields: &[String],
) -> Result<Vec<serde_json::Value>> {
    let mut filtered = Vec::with_capacity(results.len());
    for result in results {
        let value = serde_json::to_value(result)?;
        let obj = value.as_object().ok_or_else(|| {
            anyhow::anyhow!("Failed to serialize search result for field filtering.")
        })?;
        let mut new_obj = serde_json::Map::new();
        for field in fields {
            if let Some(val) = obj.get(field) {
                new_obj.insert(field.clone(), val.clone());
            }
        }
        filtered.push(serde_json::Value::Object(new_obj));
    }
    Ok(filtered)
}

#[allow(clippy::too_many_lines)]
fn cmd_stats(cli: &Cli, args: &cli::StatsArgs, output: &Output) -> Result<()> {
    let db_path = get_db_path(cli);

    if !db_path.exists() {
        anyhow::bail!(
            "{}",
            format_error(
                "No archive indexed yet",
                "You need to index your X data archive first.",
                &["Run: xf index ~/Downloads/twitter-archive"],
            )
        );
    }

    let storage_timer = xf::perf::Timer::start(xf::perf::STORAGE_OPEN);
    let storage = Storage::open(&db_path)?;
    let _ = storage_timer.stop();
    let stats_timer = xf::perf::Timer::start(xf::perf::STORAGE_STATS);
    let stats = storage.get_stats()?;
    let _ = stats_timer.stop();

    // --detailed shows all analytics (temporal + engagement + content)
    let show_temporal = args.temporal || args.detailed;
    let show_engagement = args.engagement || args.detailed;
    let show_content = args.content || args.detailed;

    // Show progress for large archives when computing detailed analytics
    if args.detailed && stats.tweets_count > 10_000 {
        output.eprint("Computing detailed analytics...");
    }

    // Temporal analytics uses efficient SQL aggregations
    let temporal = if show_temporal {
        Some(TemporalStats::compute(&storage)?)
    } else {
        None
    };

    // Engagement analytics
    let engagement = if show_engagement {
        Some(EngagementStats::compute(&storage, args.top)?)
    } else {
        None
    };

    // Content analytics - also provides top_hashtags and top_mentions efficiently
    let content = if show_content || args.hashtags || args.mentions {
        Some(ContentStats::compute(&storage, args.top)?)
    } else {
        None
    };

    // Extract top_hashtags/mentions from ContentStats if requested separately
    #[allow(clippy::cast_possible_truncation)]
    let top_hashtags = if args.hashtags && !show_content {
        content.as_ref().map(|c| {
            c.top_hashtags
                .iter()
                .map(|t| CountItem {
                    value: t.tag.clone(),
                    count: t.count as usize,
                })
                .collect::<Vec<_>>()
        })
    } else {
        None
    };

    #[allow(clippy::cast_possible_truncation)]
    let top_mentions = if args.mentions && !show_content {
        content.as_ref().map(|c| {
            c.top_mentions
                .iter()
                .map(|t| CountItem {
                    value: t.tag.clone(),
                    count: t.count as usize,
                })
                .collect::<Vec<_>>()
        })
    } else {
        None
    };

    let needs_extended =
        show_temporal || show_engagement || show_content || args.hashtags || args.mentions;

    // For backward compatibility with JSON output, include monthly breakdown in detailed
    let detailed = if args.detailed && temporal.is_some() {
        temporal
            .as_ref()
            .map(|t| build_monthly_counts_from_daily(&t.daily_counts))
    } else {
        None
    };

    match cli.format {
        OutputFormat::Json | OutputFormat::JsonPretty | OutputFormat::Jsonl => {
            if needs_extended {
                let extended = StatsExtended {
                    stats,
                    detailed,
                    top_hashtags,
                    top_mentions,
                    temporal,
                    engagement,
                    content,
                };
                let json = if matches!(cli.format, OutputFormat::JsonPretty) {
                    serde_json::to_string_pretty(&extended)?
                } else {
                    serde_json::to_string(&extended)?
                };
                output.print_data(&json);
            } else {
                let json = if matches!(cli.format, OutputFormat::JsonPretty) {
                    serde_json::to_string_pretty(&stats)?
                } else {
                    serde_json::to_string(&stats)?
                };
                output.print_data(&json);
            }
        }
        OutputFormat::Toon => {
            if needs_extended {
                let extended = StatsExtended {
                    stats,
                    detailed,
                    top_hashtags,
                    top_mentions,
                    temporal,
                    engagement,
                    content,
                };
                let json = serde_json::to_value(&extended)?;
                output.print_data(&toon_rust::encode(json, None));
            } else {
                let json = serde_json::to_value(&stats)?;
                output.print_data(&toon_rust::encode(json, None));
            }
        }
        _ => {
            // Show fancy banner for --detailed mode
            if args.detailed {
                output.print(&format!(
                    "[bright_blue]{}[/]",
                    "═".repeat(HEADER_DIVIDER_WIDTH)
                ));
                output.print("[bold on bright_blue]              ARCHIVE ANALYTICS DASHBOARD              [/]");
                output.print(&format!(
                    "[bright_blue]{}[/]",
                    "═".repeat(HEADER_DIVIDER_WIDTH)
                ));
                output.print("");
            }

            if output.is_styled() {
                let index_path = get_index_path(cli);
                let config = Config::load();
                let archive_path = config.paths.archive;
                let storage_info = xf::stats_dashboard::StorageInfo {
                    archive_bytes: archive_path.as_deref().map_or(0, path_size_bytes),
                    index_bytes: path_size_bytes(&index_path),
                    database_bytes: path_size_bytes(&db_path),
                    archive_path,
                };
                let counts = xf::storage::AllCounts::from(&stats);
                xf::stats_dashboard::StatsDashboard::new(&counts)
                    .with_storage(storage_info)
                    .render(output);
            } else {
                output.print("[bold cyan]Overview[/]");
                output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));
                output.print(&format!(
                    "  [dim]{:<20}[/] [bold]{:>10}[/]",
                    "Tweets:",
                    format_number(stats.tweets_count)
                ));
                output.print(&format!(
                    "  [dim]{:<20}[/] [bold]{:>10}[/]",
                    "Likes:",
                    format_number(stats.likes_count)
                ));
                output.print(&format!(
                    "  [dim]{:<20}[/] [bold]{:>10}[/]",
                    "DM Conversations:",
                    format_number(stats.dm_conversations_count)
                ));
                output.print(&format!(
                    "  [dim]{:<20}[/] [bold]{:>10}[/]",
                    "DM Messages:",
                    format_number(stats.dms_count)
                ));
                output.print(&format!(
                    "  [dim]{:<20}[/] [bold]{:>10}[/]",
                    "Grok Messages:",
                    format_number(stats.grok_messages_count)
                ));
                if stats.bookmarks_count > 0 {
                    output.print(&format!(
                        "  [dim]{:<20}[/] [bold]{:>10}[/]",
                        "Bookmarks:",
                        format_number(stats.bookmarks_count)
                    ));
                }
                output.print(&format!(
                    "  [dim]{:<20}[/] [bold]{:>10}[/]",
                    "Followers:",
                    format_number(stats.followers_count)
                ));
                output.print(&format!(
                    "  [dim]{:<20}[/] [bold]{:>10}[/]",
                    "Following:",
                    format_number(stats.following_count)
                ));
                output.print(&format!(
                    "  [dim]{:<20}[/] [bold]{:>10}[/]",
                    "Blocks:",
                    format_number(stats.blocks_count)
                ));
                output.print(&format!(
                    "  [dim]{:<20}[/] [bold]{:>10}[/]",
                    "Mutes:",
                    format_number(stats.mutes_count)
                ));
                output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));

                if let (Some(first), Some(last)) = (stats.first_tweet_date, stats.last_tweet_date) {
                    output.print(&format!(
                        "  [dim]{}[/] [bold]{}[/]",
                        "First tweet:",
                        format_relative_date(first)
                    ));
                    output.print(&format!(
                        "  [dim]{}[/] [bold]{}[/]",
                        "Last tweet:",
                        format_relative_date(last)
                    ));
                }
            }

            if let Some(detailed) = detailed {
                if !detailed.is_empty() {
                    output.print("");
                    output.print("[bold cyan]Tweets by Month[/]");
                    output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));
                    for entry in detailed {
                        output.print(&format!(
                            "  {:04}-{:02}: [bold]{}[/]",
                            entry.year,
                            entry.month,
                            format_number_usize(entry.count)
                        ));
                    }
                }
            }

            if let Some(items) = top_hashtags {
                if !items.is_empty() {
                    if output.is_styled() {
                        let pairs: Vec<(String, usize)> = items
                            .iter()
                            .map(|item| (item.value.clone(), item.count))
                            .collect();
                        xf::list_tables::render_hashtag_list(&pairs, output);
                    } else {
                        output.print("");
                        output.print("[bold cyan]Top Hashtags[/]");
                        output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));
                        for item in items {
                            output.print(&format!(
                                "  {:<20} [bold]{}[/]",
                                item.value,
                                format_number_usize(item.count)
                            ));
                        }
                    }
                }
            }

            if let Some(items) = top_mentions {
                if !items.is_empty() {
                    if output.is_styled() {
                        let pairs: Vec<(String, usize)> = items
                            .iter()
                            .map(|item| (item.value.clone(), item.count))
                            .collect();
                        xf::list_tables::render_mention_list(&pairs, output);
                    } else {
                        output.print("");
                        output.print("[bold cyan]Top Mentions[/]");
                        output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));
                        for item in items {
                            output.print(&format!(
                                "  {:<20} [bold]{}[/]",
                                item.value,
                                format_number_usize(item.count)
                            ));
                        }
                    }
                }
            }

            #[allow(clippy::cast_possible_wrap)]
            if let Some(ref temporal) = temporal {
                output.print("");
                output.print("[bold cyan]Temporal Patterns[/]");
                output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));

                // Activity sparkline
                let sparkline = stats_analytics::sparkline_from_daily(&temporal.daily_counts, 50);
                output.print(&format!("  Activity: [dim]{sparkline}[/]"));

                // Key metrics
                output.print(&format!(
                    "  [dim]{:<25}[/] [bold]{:>10}[/]",
                    "Active days:",
                    format_number_u64(temporal.active_days_count)
                ));
                output.print(&format!(
                    "  [dim]{:<25}[/] [bold]{:>10}[/]",
                    "Total days in range:",
                    format_number_u64(temporal.total_days_in_range)
                ));
                output.print(&format!(
                    "  [dim]{:<25}[/] [bold]{:>10.1}[/]",
                    "Avg tweets/active day:", temporal.avg_tweets_per_active_day
                ));

                // Most active day
                if let Some(day) = temporal.most_active_day {
                    output.print(&format!(
                        "  [dim]{:<25}[/] [bold]{}[/] ([bold]{}[/])",
                        "Most active day:",
                        format_naive_date(day),
                        format_number_u64(temporal.most_active_day_count)
                    ));
                }

                // Most active hour
                let hour_label = format!("{:02}:00", temporal.most_active_hour);
                output.print(&format!(
                    "  [dim]{:<25}[/] [bold]{}[/] ([bold]{}[/])",
                    "Most active hour:",
                    hour_label,
                    format_number_u64(temporal.most_active_hour_count)
                ));

                // Longest gap
                if temporal.longest_gap_days > 1 {
                    let gap_info = if let (Some(start), Some(end)) =
                        (temporal.longest_gap_start, temporal.longest_gap_end)
                    {
                        format!(
                            "{} days ({} to {})",
                            format_number(temporal.longest_gap_days),
                            format_naive_date(start),
                            format_naive_date(end)
                        )
                    } else {
                        format!("{} days", format_number(temporal.longest_gap_days))
                    };
                    output.print(&format!(
                        "  [dim]{:<25}[/] [yellow]{}[/]",
                        "Longest gap:", gap_info
                    ));
                }

                // Hourly distribution
                output.print("");
                output.print(&format!("  [dim]{} (00-23):[/]", "Hourly distribution"));
                let hourly_sparkline =
                    stats_analytics::format_hourly_sparkline(&temporal.hourly_distribution);
                output.print(&format!("  {hourly_sparkline}"));

                // Day of week distribution
                output.print("");
                output.print(&format!("  [dim]{}:[/]", "Day of week"));
                let dow_chart =
                    stats_analytics::format_dow_distribution(&temporal.dow_distribution);
                for line in dow_chart.lines() {
                    output.print(&format!("  {line}"));
                }
            }

            #[allow(clippy::cast_possible_wrap)]
            if let Some(ref engagement) = engagement {
                output.print("");
                output.print("[bold cyan]Engagement Analytics[/]");
                output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));

                // Summary metrics
                output.print(&format!(
                    "  Total Likes: [bold]{}[/] | Total Retweets: [bold]{}[/]",
                    format_number_u64(engagement.total_likes),
                    format_number_u64(engagement.total_retweets)
                ));
                output.print(&format!(
                    "  Average per Tweet: [bold]{:.1}[/] | Median: [bold]{}[/]",
                    engagement.avg_engagement,
                    format_number_u64(engagement.median_engagement)
                ));

                // Trend sparkline
                if !engagement.monthly_trend.is_empty() {
                    output.print("");
                    output.print(&format!("  [dim]{} (monthly avg):[/]", "Engagement trend"));
                    let trend_sparkline =
                        stats_analytics::sparkline_from_monthly(&engagement.monthly_trend, 24);
                    output.print(&format!("  {trend_sparkline}"));
                }

                // Likes histogram
                output.print("");
                output.print(&format!("  [dim]{}:[/]", "Likes distribution"));
                let histogram =
                    stats_analytics::format_likes_histogram(&engagement.likes_histogram);
                for line in histogram.lines() {
                    output.print(&format!("  {line}"));
                }

                // Top performing tweets
                if !engagement.top_tweets.is_empty() {
                    output.print("");
                    output.print(&format!("  [dim]{}:[/]", "Top performing tweets"));
                    for (i, tweet) in engagement.top_tweets.iter().enumerate() {
                        output.print(&format!(
                            "  {}. [[bold]{}[/] [dim]♥[/] [bold]{}[/]] \"[dim]{}[/]\" ({})",
                            i + 1,
                            format_number_u64(tweet.likes),
                            format_number_u64(tweet.retweets),
                            tweet.text_preview,
                            format_relative_date(tweet.created_at)
                        ));
                    }
                }
            }

            #[allow(clippy::cast_possible_wrap)]
            if let Some(ref content) = content {
                output.print("");
                output.print("[bold cyan]Content Analysis[/]");
                output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));

                // Content type ratios
                output.print(&format!(
                    "  [dim]{:<25}[/] [bold]{:>6.1}%[/]",
                    "Tweets with media:", content.media_ratio
                ));
                output.print(&format!(
                    "  [dim]{:<25}[/] [bold]{:>6.1}%[/]",
                    "Tweets with links:", content.link_ratio
                ));
                output.print(&format!(
                    "  [dim]{:<25}[/] [bold]{:>6.1}%[/]",
                    "Replies:", content.reply_ratio
                ));
                output.print(&format!(
                    "  [dim]{:<25}[/] [bold]{:>10}[/]",
                    "Self-threads:",
                    format_number_u64(content.thread_count)
                ));
                output.print(&format!(
                    "  [dim]{:<25}[/] [bold]{:>10}[/]",
                    "Standalone tweets:",
                    format_number_u64(content.standalone_count)
                ));

                // Tweet length
                output.print("");
                output.print(&format!(
                    "  [dim]{:<25}[/] [bold]{:.1} chars[/]",
                    "Average tweet length:", content.avg_tweet_length
                ));
                output.print("");
                output.print(&format!("  [dim]{}:[/]", "Length distribution"));
                let length_chart =
                    stats_analytics::format_length_distribution(&content.length_distribution);
                for line in length_chart.lines() {
                    output.print(&format!("  {line}"));
                }

                // Top hashtags
                if !content.top_hashtags.is_empty() {
                    output.print("");
                    output.print(&format!("  [dim]{}:[/]", "Top hashtags"));
                    for tag in content.top_hashtags.iter().take(6) {
                        output.print(&format!(
                            "    #{:<20} [bold]{}[/]",
                            tag.tag,
                            format_number_u64(tag.count)
                        ));
                    }
                }

                // Top mentions
                if !content.top_mentions.is_empty() {
                    output.print("");
                    output.print(&format!("  [dim]{}:[/]", "Top mentions"));
                    for mention in content.top_mentions.iter().take(6) {
                        output.print(&format!(
                            "    @{:<20} [bold]{}[/]",
                            mention.tag,
                            format_number_u64(mention.count)
                        ));
                    }
                }
            }
        }
    }

    Ok(())
}

#[derive(Serialize)]
struct StatsExtended {
    stats: ArchiveStats,
    #[serde(skip_serializing_if = "Option::is_none")]
    detailed: Option<Vec<StatsPeriod>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_hashtags: Option<Vec<CountItem>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_mentions: Option<Vec<CountItem>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temporal: Option<TemporalStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    engagement: Option<EngagementStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<ContentStats>,
}

#[derive(Serialize)]
struct StatsPeriod {
    year: i32,
    month: u32,
    count: usize,
}

#[derive(Serialize)]
struct CountItem {
    value: String,
    count: usize,
}

/// Build monthly counts from pre-computed daily counts (efficient SQL-based approach).
#[allow(clippy::cast_possible_truncation)]
fn build_monthly_counts_from_daily(
    daily_counts: &[stats_analytics::DailyCount],
) -> Vec<StatsPeriod> {
    use std::collections::BTreeMap;

    let mut counts: BTreeMap<(i32, u32), usize> = BTreeMap::new();
    for day in daily_counts {
        let key = (day.date.year(), day.date.month());
        *counts.entry(key).or_insert(0) += day.count as usize;
    }

    counts
        .into_iter()
        .map(|((year, month), count)| StatsPeriod { year, month, count })
        .collect()
}

fn format_naive_date(date: NaiveDate) -> String {
    date.and_hms_opt(0, 0, 0)
        .map(|dt| Utc.from_utc_datetime(&dt))
        .map_or_else(
            || date.format("%b %d, %Y").to_string(),
            format_relative_date,
        )
}

fn path_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| path_size_bytes(&entry.path()))
        .sum()
}

fn cmd_tweet(cli: &Cli, args: &cli::TweetArgs, output: &Output) -> Result<()> {
    let db_path = get_db_path(cli);
    let storage = Storage::open(&db_path)?;

    if args.thread || args.replies {
        return cmd_tweet_context(cli, &storage, args, output);
    }

    let lookup_timer = xf::perf::Timer::start(xf::perf::STORAGE_LOOKUP);
    let tweet = storage.get_tweet(&args.id)?;
    let _ = lookup_timer.stop();

    match tweet {
        Some(t) => match cli.format {
            OutputFormat::Json | OutputFormat::JsonPretty | OutputFormat::Jsonl => {
                let json = if matches!(cli.format, OutputFormat::JsonPretty) {
                    serde_json::to_string_pretty(&t)?
                } else {
                    serde_json::to_string(&t)?
                };
                output.print_data(&json);
            }
            OutputFormat::Toon => {
                let json = serde_json::to_value(&t)?;
                output.print_data(&toon_rust::encode(json, None));
            }
            _ => {
                if output.is_styled() {
                    xf::tweet_card::TweetCard::new(&t)
                        .show_engagement(args.engagement)
                        .render(output);
                } else {
                    output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));
                    output.print(&t.full_text);
                    xf::tweet_card::TweetCard::new(&t).render_references(output);
                }
                if !output.is_quiet() {
                    for attachment in &t.media {
                        let location = attachment
                            .local_path
                            .as_deref()
                            .or_else(|| attachment.playback_url())
                            .unwrap_or(&attachment.url);
                        output.print_data(&format!("  Media: {location:?}"));
                        if let Some(alt) = &attachment.alt_text {
                            output.print_data(&format!("    Alt: {alt:?}"));
                        }
                    }
                }
                output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));
                output.print(&format!(
                    "  [dim]ID: {}  Date: {}[/]",
                    t.id,
                    format_relative_date(t.created_at)
                ));
                if args.engagement && !output.is_styled() {
                    output.print(&format!(
                        "  [bold]{}[/] likes  [bold]{}[/] retweets",
                        format_number(t.favorite_count),
                        format_number(t.retweet_count)
                    ));
                }
                if !t.hashtags.is_empty() {
                    output.print(&format!("  Hashtags: [blue]{}[/]", t.hashtags.join(", ")));
                }
                if let Some(reply_to) = &t.in_reply_to_screen_name {
                    output.print(&format!("  [dim]Reply to:[/] [bold]@{reply_to}[/]"));
                }
            }
        },
        None => {
            output.print(&format!("[red]Tweet {} not found.[/]", args.id));
        }
    }

    Ok(())
}

fn print_list_machine_output<T: Serialize>(
    cli: &Cli,
    items: &[T],
    output: &Output,
) -> Result<bool> {
    match cli.format {
        OutputFormat::Json => {
            output.print_data(&serde_json::to_string(items)?);
            Ok(true)
        }
        OutputFormat::JsonPretty => {
            output.print_data(&serde_json::to_string_pretty(items)?);
            Ok(true)
        }
        OutputFormat::Jsonl => {
            for item in items {
                output.print_data(&serde_json::to_string(item)?);
            }
            Ok(true)
        }
        OutputFormat::Toon => {
            let json = serde_json::to_value(items)?;
            output.print_data(&toon_rust::encode(json, None));
            Ok(true)
        }
        OutputFormat::Csv => {
            let csv = format_csv(items)?;
            output.print_data(csv.trim_end_matches('\n'));
            Ok(true)
        }
        OutputFormat::Text | OutputFormat::Compact => Ok(false),
    }
}

#[allow(clippy::too_many_lines)]
fn cmd_list(cli: &Cli, args: &cli::ListArgs, output: &Output) -> Result<()> {
    anyhow::ensure!(
        args.participant.is_none() || matches!(args.what, ListTarget::Conversations),
        "--participant is only supported by list conversations"
    );
    let db_path = get_db_path(cli);

    if matches!(args.what, ListTarget::Files) {
        let config = Config::load();
        let Some(archive_path) = config.paths.archive else {
            if matches!(cli.format, OutputFormat::Csv) {
                output.print_data("file");
                return Ok(());
            }
            if print_list_machine_output::<String>(cli, &[], output)? {
                return Ok(());
            }
            output.print("[yellow]No archive path configured. Use 'xf config --archive <path>' or set XF_ARCHIVE.[/]");
            return Ok(());
        };

        if !archive_path.exists() {
            if matches!(cli.format, OutputFormat::Csv) {
                output.print_data("file");
                return Ok(());
            }
            if print_list_machine_output::<String>(cli, &[], output)? {
                return Ok(());
            }
            output.print(&format!(
                "[red]Archive path not found: {}[/]",
                archive_path.display()
            ));
            return Ok(());
        }

        let parser = ArchiveParser::new(&archive_path);
        let files = parser.list_data_files()?;
        if matches!(cli.format, OutputFormat::Csv) {
            output.print_data("file");
            for file in &files {
                output.print_data(&csv_escape(&serde_json::Value::String(file.clone())));
            }
            return Ok(());
        }
        if print_list_machine_output(cli, &files, output)? {
            return Ok(());
        }

        if files.is_empty() {
            output.print("[yellow]No data files found in archive.[/]");
            return Ok(());
        }

        output.print(&format!(
            "[dim]Showing[/] [bold]{}[/] files:\n",
            format_number_usize(files.len())
        ));
        for file in &files {
            output.print(file);
        }
        return Ok(());
    }

    if !db_path.exists() {
        anyhow::bail!(
            "{}",
            format_error(
                "No archive indexed yet",
                "You need to index your X data archive first.",
                &["Run: xf index ~/Downloads/twitter-archive"],
            )
        );
    }

    let storage = Storage::open(&db_path)?;
    let limit = Some(args.limit);

    match args.what {
        ListTarget::Files => unreachable!(),
        ListTarget::Tweets => {
            let tweets = storage.get_all_tweets(limit)?;
            if print_list_machine_output(cli, &tweets, output)? {
                return Ok(());
            }
            if output.is_styled() {
                use xf::list_tables::{ListTable, TableColumn};
                ListTable::new("Tweets", tweets)
                    .add_column(TableColumn::new("Date", |t: &xf::Tweet| {
                        format_relative_date(t.created_at)
                    }))
                    .add_column(TableColumn::new("ID", |t: &xf::Tweet| {
                        format_short_id(&t.id)
                    }))
                    .add_column(TableColumn::new("Text", |t: &xf::Tweet| {
                        truncate_text(&t.full_text, 80)
                    }))
                    .render(output);
                return Ok(());
            }
            output.print(&format!(
                "[dim]Showing[/] [bold]{}[/] tweets:\n",
                format_number_usize(tweets.len())
            ));
            for tweet in &tweets {
                let date = format_relative_date(tweet.created_at);
                let text = truncate_text(&tweet.full_text, 80);
                output.print(&format!(
                    "[dim]{} {}[/] {}",
                    date,
                    format_short_id(&tweet.id),
                    text
                ));
            }
        }
        ListTarget::Likes => {
            let likes = storage.get_all_likes(limit)?;
            if print_list_machine_output(cli, &likes, output)? {
                return Ok(());
            }
            if output.is_styled() {
                use xf::list_tables::{ListTable, TableColumn};
                ListTable::new("Likes", likes)
                    .add_column(TableColumn::new("Tweet ID", |l: &xf::Like| {
                        format_short_id(&l.tweet_id)
                    }))
                    .add_column(TableColumn::new("Text", |l: &xf::Like| {
                        l.full_text
                            .as_ref()
                            .map_or_else(|| "[No text]".to_string(), |t| truncate_text(t, 80))
                    }))
                    .render(output);
                return Ok(());
            }
            output.print(&format!(
                "[dim]Showing[/] [bold]{}[/] likes:\n",
                format_number_usize(likes.len())
            ));
            for like in &likes {
                let text = like
                    .full_text
                    .as_ref()
                    .map_or_else(|| "[No text]".to_string(), |t| truncate_text(t, 80));
                output.print(&format!(
                    "[dim]{}[/] {}",
                    format_short_id(&like.tweet_id),
                    text
                ));
            }
        }
        ListTarget::Dms => {
            let dms = storage.get_all_dms(limit)?;
            if print_list_machine_output(cli, &dms, output)? {
                return Ok(());
            }
            output.print(&format!(
                "[dim]Showing[/] [bold]{}[/] DM messages:\n",
                format_number_usize(dms.len())
            ));
            for dm in &dms {
                let date = format_relative_date(dm.created_at);
                let text = truncate_text(&dm.text, 60);
                output.print(&format!(
                    "[dim]{} {} → {}[/] {}",
                    date,
                    format_short_id(&dm.sender_id),
                    format_short_id(&dm.recipient_id),
                    text
                ));
                if !output.is_quiet() {
                    for url in &dm.media_urls {
                        let location = dm.media_paths.get(url).unwrap_or(url);
                        output.print_data(&format!("  Attachment: {location}"));
                    }
                }
            }
        }
        ListTarget::Conversations => {
            let conversations =
                storage.list_dm_conversation_summaries(args.participant.as_deref(), limit)?;
            if print_list_machine_output(cli, &conversations, output)? {
                return Ok(());
            }
            output.print(&format!(
                "[dim]Showing[/] [bold]{}[/] conversations:\n",
                format_number_usize(conversations.len())
            ));
            for convo in &conversations {
                if let Some(name) = &convo.name
                    && !output.is_quiet()
                {
                    output.print_data(&format!("Group {name:?}"));
                }
                let participants = if convo.participant_ids.is_empty() {
                    "[unknown]".to_string()
                } else {
                    convo
                        .participant_ids
                        .iter()
                        .map(|id| format_short_id(id))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let first = format_optional_date(convo.first_message_at);
                let last = format_optional_date(convo.last_message_at);
                output.print(&format!(
                    "[dim]{}[/] [bold]{}[/] msgs  [dim]{} → {}  {}[/]",
                    convo.conversation_id,
                    format_number(convo.message_count),
                    first,
                    last,
                    participants
                ));
            }
        }
        ListTarget::Followers => {
            let followers = storage.get_all_followers(limit)?;
            if print_list_machine_output(cli, &followers, output)? {
                return Ok(());
            }
            output.print(&format!(
                "[dim]Showing[/] [bold]{}[/] followers:\n",
                format_number_usize(followers.len())
            ));
            for follower in &followers {
                let link = follower.user_link.as_deref().unwrap_or("[no link]");
                output.print(&format!(
                    "[dim]{} {}[/]",
                    format_short_id(&follower.account_id),
                    link
                ));
            }
        }
        ListTarget::Following => {
            let following = storage.get_all_following(limit)?;
            if print_list_machine_output(cli, &following, output)? {
                return Ok(());
            }
            output.print(&format!(
                "[dim]Showing[/] [bold]{}[/] following:\n",
                format_number_usize(following.len())
            ));
            for f in &following {
                let link = f.user_link.as_deref().unwrap_or("[no link]");
                output.print(&format!(
                    "[dim]{} {}[/]",
                    format_short_id(&f.account_id),
                    link
                ));
            }
        }
        ListTarget::Blocks => {
            let blocks = storage.get_all_blocks(limit)?;
            if print_list_machine_output(cli, &blocks, output)? {
                return Ok(());
            }
            output.print(&format!(
                "[dim]Showing[/] [bold]{}[/] blocks:\n",
                format_number_usize(blocks.len())
            ));
            for block in &blocks {
                let link = block.user_link.as_deref().unwrap_or("[no link]");
                output.print(&format!(
                    "[dim]{} {}[/]",
                    format_short_id(&block.account_id),
                    link
                ));
            }
        }
        ListTarget::Mutes => {
            let mutes = storage.get_all_mutes(limit)?;
            if print_list_machine_output(cli, &mutes, output)? {
                return Ok(());
            }
            output.print(&format!(
                "[dim]Showing[/] [bold]{}[/] mutes:\n",
                format_number_usize(mutes.len())
            ));
            for mute in &mutes {
                let link = mute.user_link.as_deref().unwrap_or("[no link]");
                output.print(&format!(
                    "[dim]{} {}[/]",
                    format_short_id(&mute.account_id),
                    link
                ));
            }
        }
        ListTarget::Bookmarks => {
            let bookmarks = storage.get_all_bookmarks(limit)?;
            if print_list_machine_output(cli, &bookmarks, output)? {
                return Ok(());
            }
            output.print(&format!(
                "[dim]Showing[/] [bold]{}[/] bookmarks:\n",
                format_number_usize(bookmarks.len())
            ));
            for bm in &bookmarks {
                let text = bm
                    .full_text
                    .as_ref()
                    .map_or_else(|| "[No text]".to_string(), |t| truncate_text(t, 80));
                output.print(&format!(
                    "[dim]{}[/] {}",
                    format_short_id(&bm.tweet_id),
                    text
                ));
            }
        }
        ListTarget::Grok => {
            let grok = storage.get_all_grok_messages(limit)?;
            if print_list_machine_output(cli, &grok, output)? {
                return Ok(());
            }
            output.print(&format!(
                "[dim]Showing[/] [bold]{}[/] Grok messages:\n",
                format_number_usize(grok.len())
            ));
            for msg in &grok {
                let date = format_relative_date(msg.created_at);
                let text = truncate_text(&msg.message, 60);
                output.print(&format!(
                    "[dim]{} {} ({})[/] {}",
                    date,
                    format_short_id(&msg.chat_id),
                    msg.sender,
                    text
                ));
            }
        }
        ListTarget::Account => {
            let account = storage.get_account()?;
            let profile = storage.get_profile()?;
            let info = storage.get_archive_info()?;
            let combined = serde_json::json!({
                "archive_info": info,
                "account": account,
                "profile": profile,
            });
            if print_list_machine_output(cli, std::slice::from_ref(&combined), output)? {
                return Ok(());
            }
            output.print("[bold cyan]Account & Profile[/]");
            output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));
            if let Some(ref acc) = account {
                output.print(&format!(
                    "  [dim]Username:[/]     [bold]@{}[/]",
                    acc.username
                ));
                output.print(&format!("  [dim]Account ID:[/]   {}", acc.account_id));
                if let Some(ref name) = acc.display_name {
                    output.print(&format!("  [dim]Display Name:[/] {name}"));
                }
                if let Some(ref email) = acc.email {
                    output.print(&format!("  [dim]Email:[/]        {email}"));
                }
            } else if let Some(ref inf) = info {
                output.print(&format!(
                    "  [dim]Username:[/]     [bold]@{}[/]",
                    inf.username
                ));
                output.print(&format!("  [dim]Account ID:[/]   {}", inf.account_id));
                if let Some(ref name) = inf.display_name {
                    output.print(&format!("  [dim]Display Name:[/] {name}"));
                }
            }
            if let Some(ref prof) = profile {
                if let Some(ref bio) = prof.bio {
                    output.print(&format!("  [dim]Bio:[/]          {bio}"));
                }
                if let Some(ref loc) = prof.location {
                    output.print(&format!("  [dim]Location:[/]     {loc}"));
                }
                if let Some(ref web) = prof.website {
                    output.print(&format!("  [dim]Website:[/]      {web}"));
                }
            }
        }
    }

    Ok(())
}

/// Truncate text to a maximum length, adding ellipsis if needed.
/// Uses character count, not byte count, to properly handle UTF-8.
fn truncate_text(text: &str, max_len: usize) -> String {
    let text = text.replace('\n', " ").replace('\r', "");
    let char_count = text.chars().count();
    if char_count <= max_len {
        text
    } else if max_len <= 3 {
        // Can't fit any text + "...", just truncate without ellipsis
        text.chars().take(max_len).collect()
    } else {
        let truncated: String = text.chars().take(max_len - 3).collect();
        format!("{truncated}...")
    }
}

fn cmd_export(cli: &Cli, args: &cli::ExportArgs, output: &Output) -> Result<()> {
    let date_base = chrono::Local::now();
    let since = args
        .since
        .as_deref()
        .map(|date| parse_date_arg("since", date, false, cli.verbose, date_base))
        .transpose()?;
    let until = args
        .until
        .as_deref()
        .map(|date| parse_date_arg("until", date, true, cli.verbose, date_base))
        .transpose()?;
    let db_path = get_db_path(cli);

    if !db_path.exists() {
        anyhow::bail!(
            "{}",
            format_error(
                "No archive indexed yet",
                "You need to index your X data archive first.",
                &["Run: xf index ~/Downloads/twitter-archive"],
            )
        );
    }

    let storage = Storage::open(&db_path)?;
    let export = export::Export::new(
        &storage,
        &args.what,
        args.limit,
        args.conversation.as_deref(),
    )?
    .with_dates(since, until)?;
    let format = args.report.map_or_else(
        || ExportFormat::from_output(&cli.format),
        ExportFormat::Report,
    );

    if let Some(path) = &args.output {
        export.to_file(path, &db_path, &format)?;
        output.print(&format!(
            "[green]✓[/] Exported to [bold]{}[/]",
            path.display()
        ));
    } else {
        export.to_stdout(&format)?;
    }
    Ok(())
}

/// Format a small list of command results as a CSV table.
fn format_csv<T: serde::Serialize>(data: &[T]) -> Result<String> {
    if data.is_empty() {
        return Ok(String::new());
    }
    // Use serde_json to get a consistent field representation
    let first = serde_json::to_value(&data[0])?;
    if let serde_json::Value::Object(map) = first {
        let headers: Vec<&str> = map.keys().map(String::as_str).collect();
        let mut output = headers.join(",");
        output.push('\n');

        for item in data {
            let val = serde_json::to_value(item)?;
            if let serde_json::Value::Object(obj) = val {
                let row: Vec<String> = headers
                    .iter()
                    .map(|&h| obj.get(h).map(csv_escape).unwrap_or_default())
                    .collect();
                output.push_str(&row.join(","));
                output.push('\n');
            }
        }
        Ok(output)
    } else {
        anyhow::bail!("Data structure not suitable for CSV export");
    }
}

/// Escape a JSON value for CSV output
fn csv_escape(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => String::new(),
        serde_json::Value::Bool(b) => b.to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => {
            // Quote if contains comma, quote, newline, or carriage return per RFC 4180
            let sanitized = csv_escape_text(s);
            if sanitized.contains(',') || sanitized.contains('"') {
                format!("\"{sanitized}\"")
            } else {
                sanitized
            }
        }
        serde_json::Value::Array(arr) => {
            let inner = serde_json::to_string(arr).unwrap_or_default();
            let sanitized = csv_escape_text(&inner);
            format!("\"{sanitized}\"")
        }
        serde_json::Value::Object(obj) => {
            let inner = serde_json::to_string(obj).unwrap_or_default();
            let sanitized = csv_escape_text(&inner);
            format!("\"{sanitized}\"")
        }
    }
}

fn cmd_config(cli: &Cli, args: &cli::ConfigArgs, output: &Output) -> Result<()> {
    let mut config = Config::load();
    let set_present = args.set.is_some();
    let archive_present = args.archive.is_some();

    if let Some(set) = &args.set {
        apply_config_set(&mut config, set)?;
    }

    if let Some(archive) = &args.archive {
        config.paths.archive = Some(archive.clone());
    }

    if set_present || archive_present {
        config
            .save()
            .with_context(|| "Failed to save config file".to_string())?;
        output.print("[green]✓ Updated configuration[/]");
    }
    if args.show {
        let db = get_db_path(cli);
        let index = get_index_path(cli);
        match cli.format {
            OutputFormat::Json | OutputFormat::Jsonl => {
                let val = serde_json::json!({
                    "database": db,
                    "index": index,
                    "archive": config.paths.archive,
                    "config": config,
                });
                output.print_data(&serde_json::to_string(&val)?);
            }
            OutputFormat::JsonPretty => {
                let val = serde_json::json!({
                    "database": db,
                    "index": index,
                    "archive": config.paths.archive,
                    "config": config,
                });
                output.print_data(&serde_json::to_string_pretty(&val)?);
            }
            OutputFormat::Toon => {
                let val = serde_json::json!({
                    "database": db,
                    "index": index,
                    "archive": config.paths.archive,
                    "config": config,
                });
                output.print_data(&toon_rust::encode(val, None));
            }
            _ => {
                output.print("[bold cyan]Current Configuration[/]");
                output.print(&format!("  Database: {}", db.display()));
                output.print(&format!("  Index: {}", index.display()));
                if let Some(archive) = &config.paths.archive {
                    output.print(&format!("  Archive: {}", archive.display()));
                }
                output.print(&format!(
                    "  Search: default_limit={}, highlight={}, fuzzy={}, min_score={}, cache_size={}",
                    config.search.default_limit,
                    config.search.highlight,
                    config.search.fuzzy,
                    config.search.min_score,
                    config.search.cache_size
                ));
                output.print(&format!(
                    "  Indexing: parallel={}, buffer_size_mb={}, threads={}, skip_types={:?}",
                    config.indexing.parallel,
                    config.indexing.buffer_size_mb,
                    config.indexing.threads,
                    config.indexing.skip_types
                ));
                output.print(&format!(
                    "  Output: format={}, colors={}, quiet={}, timings={}",
                    config.output.format,
                    config.output.colors,
                    config.output.quiet,
                    config.output.timings
                ));
                output.print(&format!(
                    "  Semantic: model={}, dimensions={:?}, reranker={}, rerank={}, daemon={}, rerank_top={}",
                    config.semantic.model.as_deref().unwrap_or("default"),
                    config.semantic.dimensions,
                    config.semantic.reranker.as_deref().unwrap_or("default"),
                    config.semantic.rerank,
                    config.semantic.daemon,
                    config.semantic.rerank_top
                ));
                output.print(&format!(
                    "  Two-Tier: fast_model={}, quality_model={}, blend_factor={}, quality_timeout_ms={}",
                    config.semantic.two_tier.fast_model.as_deref().unwrap_or("default"),
                    config.semantic.two_tier.quality_model.as_deref().unwrap_or("default"),
                    config.semantic.two_tier.blend_factor,
                    config.semantic.two_tier.quality_timeout_ms
                ));
            }
        }
    }
    Ok(())
}

fn cmd_tweet_context(
    cli: &Cli,
    storage: &Storage,
    args: &cli::TweetArgs,
    output: &Output,
) -> Result<()> {
    let (title, tweets) = if args.replies {
        (
            "Tweet and direct replies",
            storage.get_tweet_with_replies(&args.id)?,
        )
    } else {
        ("Thread", storage.get_tweet_thread(&args.id)?)
    };
    if print_list_machine_output(cli, &tweets, output)? {
        return Ok(());
    }
    if tweets.is_empty() {
        output.print(&format!("[red]Tweet {} not found.[/]", args.id));
        return Ok(());
    }

    output.print(&format!("[bold cyan]{title}[/]"));
    output.print(&format!("[dim]{}[/]", "─".repeat(CONTENT_DIVIDER_WIDTH)));
    for tweet in &tweets {
        let date = format_relative_date(tweet.created_at);
        let text = truncate_text(&tweet.full_text, 100);
        output.print(&format!(
            "[dim]{} {}[/] {}",
            date,
            format_short_id(&tweet.id),
            text
        ));
        xf::tweet_card::TweetCard::new(tweet).render_references(output);
        if args.engagement {
            output.print(&format!(
                "  [bold]{}[/] likes  [bold]{}[/] retweets",
                format_number(tweet.favorite_count),
                format_number(tweet.retweet_count)
            ));
        }
    }
    Ok(())
}

fn apply_semantic_config_set(config: &mut Config, key: &str, value: &str) -> Result<bool> {
    match key {
        "semantic.model" => {
            if value.is_empty() {
                anyhow::bail!("semantic.model cannot be empty.");
            }
            config.semantic.model = Some(value.to_string());
        }
        "semantic.dimensions" => {
            if value.is_empty() || value.eq_ignore_ascii_case("none") {
                config.semantic.dimensions = None;
            } else {
                config.semantic.dimensions = Some(parse_usize(value, key)?);
            }
        }
        "semantic.reranker" => {
            if value.is_empty() {
                anyhow::bail!("semantic.reranker cannot be empty.");
            }
            config.semantic.reranker = Some(value.to_string());
        }
        "semantic.rerank" => {
            config.semantic.rerank = parse_bool(value, key)?;
        }
        "semantic.daemon" => {
            config.semantic.daemon = parse_bool(value, key)?;
        }
        "semantic.rerank_top" => {
            config.semantic.rerank_top = parse_usize(value, key)?;
        }
        "semantic.two_tier.fast_model" => {
            if value.is_empty() {
                anyhow::bail!("semantic.two_tier.fast_model cannot be empty.");
            }
            config.semantic.two_tier.fast_model = Some(value.to_string());
        }
        "semantic.two_tier.quality_model" => {
            if value.is_empty() {
                anyhow::bail!("semantic.two_tier.quality_model cannot be empty.");
            }
            config.semantic.two_tier.quality_model = Some(value.to_string());
        }
        "semantic.two_tier.blend_factor" => {
            let parsed = parse_f32(value, key)?;
            if !(0.0..=1.0).contains(&parsed) {
                anyhow::bail!("{key} must be between 0.0 and 1.0.");
            }
            config.semantic.two_tier.blend_factor = parsed;
        }
        "semantic.two_tier.quality_timeout_ms" => {
            config.semantic.two_tier.quality_timeout_ms = value
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid integer value for {key}: {value}"))?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn apply_config_set(config: &mut Config, raw: &str) -> Result<()> {
    let (key, value) = raw
        .split_once('=')
        .map(|(k, v)| (k.trim(), v.trim()))
        .ok_or_else(|| anyhow::anyhow!("Invalid --set format. Use key=value."))?;

    if key.is_empty() {
        anyhow::bail!("Invalid --set key. Use key=value.");
    }

    if apply_semantic_config_set(config, key, value)? {
        return Ok(());
    }

    match key {
        "db" | "paths.db" => {
            config.paths.db = parse_optional_path(value);
        }
        "index" | "paths.index" => {
            config.paths.index = parse_optional_path(value);
        }
        "archive" | "paths.archive" => {
            config.paths.archive = parse_optional_path(value);
        }
        "search.default_limit" => {
            config.search.default_limit = parse_usize(value, key)?;
        }
        "search.highlight" => {
            config.search.highlight = parse_bool(value, key)?;
        }
        "search.fuzzy" => {
            config.search.fuzzy = parse_bool(value, key)?;
        }
        "search.min_score" => {
            let parsed = parse_f32(value, key)?;
            if !(0.0..=1.0).contains(&parsed) {
                anyhow::bail!("{key} must be between 0.0 and 1.0.");
            }
            config.search.min_score = parsed;
        }
        "search.cache_size" => {
            config.search.cache_size = parse_usize(value, key)?;
        }
        "indexing.parallel" => {
            config.indexing.parallel = parse_bool(value, key)?;
        }
        "indexing.buffer_size_mb" => {
            config.indexing.buffer_size_mb = parse_usize(value, key)?;
        }
        "indexing.threads" => {
            config.indexing.threads = parse_usize(value, key)?;
        }
        "indexing.skip_types" => {
            let skip_types = parse_csv_list(value);
            index_input::parse_skip_types(&skip_types)?;
            config.indexing.skip_types = skip_types;
        }
        "output.format" => {
            if value.is_empty() {
                anyhow::bail!("output.format cannot be empty.");
            }
            config.output.format = value.to_string();
        }
        "output.colors" => {
            config.output.colors = parse_bool(value, key)?;
        }
        "output.quiet" => {
            config.output.quiet = parse_bool(value, key)?;
        }
        "output.timings" => {
            config.output.timings = parse_bool(value, key)?;
        }
        _ => {
            let mut suggestions = Vec::new();

            // Check for close matches (typos)
            if let Some(closest) = find_closest_match(key, VALID_CONFIG_KEYS, Some(3)) {
                suggestions.push(format!("Did you mean '{closest}'?"));
            }

            suggestions.push("Run 'xf config --show' to see current configuration".to_string());

            let suggestion_refs: Vec<&str> = suggestions.iter().map(String::as_str).collect();
            anyhow::bail!(
                "{}",
                format_error(
                    &format!("Unknown config key: '{key}'"),
                    "",
                    &suggestion_refs,
                )
            );
        }
    }

    Ok(())
}

fn parse_optional_path(value: &str) -> Option<PathBuf> {
    if value.is_empty() {
        None
    } else {
        Some(PathBuf::from(value))
    }
}

fn parse_bool(value: &str, key: &str) -> Result<bool> {
    match value.to_lowercase().as_str() {
        "true" | "1" | "yes" | "y" | "on" => Ok(true),
        "false" | "0" | "no" | "n" | "off" => Ok(false),
        _ => anyhow::bail!("Invalid boolean value for {key}: {value}"),
    }
}

fn parse_usize(value: &str, key: &str) -> Result<usize> {
    value
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid integer value for {key}: {value}"))
}

fn parse_f32(value: &str, key: &str) -> Result<f32> {
    value
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid float value for {key}: {value}"))
}

fn parse_csv_list(value: &str) -> Vec<String> {
    if value.is_empty() {
        return Vec::new();
    }
    value
        .split(',')
        .map(|entry| entry.trim().to_string())
        .filter(|entry| !entry.is_empty())
        .collect()
}

fn cmd_update(output: &Output) {
    output.print("[cyan]Checking for updates...[/]");
    output.print("To update, run:\n  [bold]curl -fsSL https://raw.githubusercontent.com/Dicklesworthstone/xf/main/install.sh | bash[/]");
}

fn cmd_completions(_cli: &Cli, args: &cli::CompletionsArgs) {
    use xf::output::{Output, OutputFormat as OutFmt};

    // Create output - no_color is handled by Output's env detection
    let output = Output::new(OutFmt::Text);
    xf::completions::generate_completions(args.shell, &output);
}

// ============================================================================
// Doctor Command (xf-11.4.5)
// ============================================================================

use xf::doctor::{self, CheckCategory, CheckStatus, DoctorRenderer, DoctorSummary, HealthCheck};

/// Full doctor output for JSON format.
#[derive(Debug, Serialize)]
struct DoctorOutput {
    checks: Vec<HealthCheck>,
    summary: DoctorSummary,
    suggestions: Vec<String>,
    runtime_ms: u64,
}

#[allow(clippy::too_many_lines)]
fn cmd_doctor(cli: &Cli, args: &cli::DoctorArgs, output: &Output) -> Result<()> {
    let start = Instant::now();
    let mut all_checks: Vec<HealthCheck> = Vec::new();

    // Resolve paths
    let db_path = get_db_path(cli);
    let index_path = get_index_path(cli);

    // Get archive path from args or config
    let config = Config::load();
    let archive_path = args.archive.clone().or(config.paths.archive);

    info!("Running xf doctor...");

    // ========== Archive Checks ==========
    if let Some(ref archive) = archive_path {
        if archive.exists() {
            info!("Checking archive at: {}", archive.display());
            match doctor::validate_archive(archive) {
                Ok(checks) => all_checks.extend(checks),
                Err(e) => {
                    warn!("Archive validation failed: {}", e);
                    all_checks.push(HealthCheck {
                        category: CheckCategory::Archive,
                        name: "Archive Validation".into(),
                        status: CheckStatus::Error,
                        message: format!("Failed: {e}"),
                        suggestion: Some("Check archive path and permissions".into()),
                    });
                }
            }
        } else {
            all_checks.push(HealthCheck {
                category: CheckCategory::Archive,
                name: "Archive Path".into(),
                status: CheckStatus::Warning,
                message: format!("Path does not exist: {}", archive.display()),
                suggestion: Some("Provide a valid archive path with --archive".into()),
            });
        }
    } else {
        all_checks.push(HealthCheck {
            category: CheckCategory::Archive,
            name: "Archive Path".into(),
            status: CheckStatus::Warning,
            message: "No archive path configured".into(),
            suggestion: Some("Use --archive or set via 'xf config --archive <path>'".into()),
        });
    }

    // ========== Apply Fixes (--fix) ==========
    let mut fix_checks: Vec<HealthCheck> = Vec::new();
    if args.fix {
        info!("Applying safe fixes...");
        if db_path.exists() {
            match Storage::open(&db_path) {
                Ok(mut storage) => {
                    let db_checks = storage.database_health_checks();
                    let fts_issue = db_checks
                        .iter()
                        .any(|check| check.name.starts_with("FTS") && !check.status.is_ok());
                    let dm_issue = db_checks
                        .iter()
                        .any(|check| check.name == "Orphaned DM messages" && !check.status.is_ok());

                    let mut applied_any = false;

                    if fts_issue {
                        match storage.rebuild_fts_tables() {
                            Ok(stats) => {
                                applied_any = true;
                                fix_checks.push(HealthCheck {
                                    category: CheckCategory::Database,
                                    name: "Auto-fix (FTS rebuild)".into(),
                                    status: CheckStatus::Pass,
                                    message: format!(
                                        "fts_tweets={}; fts_likes={}; fts_dms={}; fts_grok={}; fts_bookmarks={}",
                                        stats.tweets,
                                        stats.likes,
                                        stats.dms,
                                        stats.grok,
                                        stats.bookmarks
                                    ),
                                    suggestion: None,
                                });
                            }
                            Err(err) => {
                                fix_checks.push(HealthCheck {
                                    category: CheckCategory::Database,
                                    name: "Auto-fix (FTS rebuild)".into(),
                                    status: CheckStatus::Error,
                                    message: format!("Failed to rebuild FTS tables: {err}"),
                                    suggestion: Some(
                                        "Run 'xf index --force' to rebuild the database.".into(),
                                    ),
                                });
                            }
                        }
                    }

                    if dm_issue {
                        match storage.rebuild_dm_conversations() {
                            Ok(rebuilt) => {
                                applied_any = true;
                                fix_checks.push(HealthCheck {
                                    category: CheckCategory::Database,
                                    name: "Auto-fix (DM conversations)".into(),
                                    status: CheckStatus::Pass,
                                    message: format!("Rebuilt {rebuilt} conversations"),
                                    suggestion: None,
                                });
                            }
                            Err(err) => {
                                fix_checks.push(HealthCheck {
                                    category: CheckCategory::Database,
                                    name: "Auto-fix (DM conversations)".into(),
                                    status: CheckStatus::Error,
                                    message: format!("Failed to rebuild DM conversations: {err}"),
                                    suggestion: Some(
                                        "Run 'xf index --force' to rebuild DM conversations."
                                            .into(),
                                    ),
                                });
                            }
                        }
                    }

                    let lexical_repair = (|| -> Result<Option<String>> {
                        let engine = SearchEngine::open(&index_path)?;
                        let buffer_bytes = config
                            .indexing
                            .buffer_size_mb
                            .max(15)
                            .saturating_mul(1_000_000);
                        let mut writer = engine.writer(buffer_bytes)?;
                        // Follow the same writer-lock order as archive imports,
                        // then decide against the latest committed index.
                        engine.reload()?;
                        storage.with_archive_transaction(|storage| {
                            engine.check_database_account(storage)?;
                            let expected = u64::try_from(storage.indexable_document_count()?)
                                .context("Invalid searchable document count")?;
                            if engine.is_current_for_storage(storage)?
                                && engine.doc_count() == expected
                            {
                                return Ok(None);
                            }
                            let rebuilt =
                                rebuild_lexical_index_from_storage(storage, &engine, &mut writer)?;
                            engine.commit_for_storage(&mut writer, storage)?;
                            Ok(Some(format!(
                                "Rebuilt lexical index from the retained SQLite archive ({} documents)",
                                format_number_usize(rebuilt)
                            )))
                        })
                    })();
                    let lexical_issue = lexical_repair.is_err();
                    match lexical_repair {
                        Ok(Some(message)) => {
                            applied_any = true;
                            fix_checks.push(HealthCheck {
                                category: CheckCategory::Index,
                                name: "Auto-fix (Lexical index)".into(),
                                status: CheckStatus::Pass,
                                message,
                                suggestion: None,
                            });
                        }
                        Ok(None) => {}
                        Err(err) => {
                            fix_checks.push(HealthCheck {
                                category: CheckCategory::Index,
                                name: "Auto-fix (Lexical index)".into(),
                                status: CheckStatus::Error,
                                message: format!("Failed to repair the lexical index: {err}"),
                                suggestion: Some(
                                    "Check that --db and --index belong to the same archive and are writable."
                                        .into(),
                                ),
                            });
                        }
                    }

                    // Keep all vector files intact if ownership of the lexical index
                    // could not be established against this database.
                    let mut vector_issue = false;
                    if !lexical_issue {
                        for check in repair_vector_indexes(&index_path, &storage) {
                            applied_any |= check.status.is_ok();
                            vector_issue |= !check.status.is_ok();
                            fix_checks.push(check);
                        }
                    }

                    match storage.optimize() {
                        Ok(()) => {
                            fix_checks.push(HealthCheck {
                                category: CheckCategory::Database,
                                name: "Auto-fix (SQLite optimize)".into(),
                                status: CheckStatus::Pass,
                                message: "PRAGMA optimize completed".into(),
                                suggestion: None,
                            });
                        }
                        Err(err) => {
                            fix_checks.push(HealthCheck {
                                category: CheckCategory::Database,
                                name: "Auto-fix (SQLite optimize)".into(),
                                status: CheckStatus::Warning,
                                message: format!("Optimize failed: {err}"),
                                suggestion: Some(
                                    "Database may be locked by another process.".into(),
                                ),
                            });
                        }
                    }

                    if !applied_any && !fts_issue && !dm_issue && !lexical_issue && !vector_issue {
                        fix_checks.push(HealthCheck {
                            category: CheckCategory::Database,
                            name: "Auto-fix".into(),
                            status: CheckStatus::Pass,
                            message: "No structural issues detected".into(),
                            suggestion: None,
                        });
                    }
                }
                Err(err) => {
                    fix_checks.push(HealthCheck {
                        category: CheckCategory::Database,
                        name: "Auto-fix".into(),
                        status: CheckStatus::Error,
                        message: format!("Failed to open database: {err}"),
                        suggestion: Some(
                            "Run 'xf index <archive_path>' to create the database".into(),
                        ),
                    });
                }
            }
        } else {
            fix_checks.push(HealthCheck {
                category: CheckCategory::Database,
                name: "Auto-fix".into(),
                status: CheckStatus::Error,
                message: format!("No database found at {}", db_path.display()),
                suggestion: Some("Run 'xf index <archive_path>' to create the database".into()),
            });
        }
    }

    // ========== Database Checks ==========
    if db_path.exists() {
        info!("Checking database at: {}", db_path.display());
        match Storage::open(&db_path) {
            Ok(storage) => {
                let db_checks = storage.database_health_checks();
                all_checks.extend(db_checks);

                // ========== Index Checks ==========
                if index_path.join("meta.json").exists() {
                    info!("Checking index at: {}", index_path.display());
                    match SearchEngine::open(&index_path) {
                        Ok(engine) => {
                            let index_checks = engine.index_health_checks(&storage);
                            all_checks.extend(index_checks);

                            // ========== Performance Checks ==========
                            info!("Running performance benchmarks...");
                            let perf_checks =
                                doctor::run_performance_benchmarks(&index_path, &engine, &storage);
                            all_checks.extend(perf_checks);

                            // ========== Vector Index Checks ==========
                            info!("Checking vector index...");
                            all_checks.extend(check_vector_index_health(&index_path, &storage));
                        }
                        Err(e) => {
                            warn!("Failed to open index: {}", e);
                            all_checks.push(HealthCheck {
                                category: CheckCategory::Index,
                                name: "Index Open".into(),
                                status: CheckStatus::Error,
                                message: format!("Failed to open: {e}"),
                                suggestion: Some(
                                    "Run 'xf index' to rebuild the search index".into(),
                                ),
                            });
                        }
                    }
                } else {
                    all_checks.push(HealthCheck {
                        category: CheckCategory::Index,
                        name: "Index Directory".into(),
                        status: CheckStatus::Warning,
                        message: format!("No index found at {}", index_path.display()),
                        suggestion: Some(
                            "Run 'xf doctor --fix' to rebuild the index from the retained SQLite archive"
                                .into(),
                        ),
                    });
                }
            }
            Err(e) => {
                warn!("Failed to open database: {}", e);
                all_checks.push(HealthCheck {
                    category: CheckCategory::Database,
                    name: "Database Open".into(),
                    status: CheckStatus::Error,
                    message: format!("Failed to open: {e}"),
                    suggestion: Some("Run 'xf index <archive_path>' to create the database".into()),
                });
            }
        }
    } else {
        all_checks.push(HealthCheck {
            category: CheckCategory::Database,
            name: "Database File".into(),
            status: CheckStatus::Warning,
            message: format!("No database found at {}", db_path.display()),
            suggestion: Some("Run 'xf index <archive_path>' to create the database".into()),
        });
    }

    all_checks.extend(fix_checks);

    // ========== Sort Checks ==========
    // Sort by category (Archive -> Database -> Index -> Performance), then by name
    all_checks.sort_by(|a, b| {
        let cat_order = |c: &CheckCategory| match c {
            CheckCategory::Archive => 0,
            CheckCategory::Database => 1,
            CheckCategory::Index => 2,
            CheckCategory::Performance => 3,
        };
        cat_order(&a.category)
            .cmp(&cat_order(&b.category))
            .then_with(|| a.name.cmp(&b.name))
    });

    // ========== Build Summary ==========
    let summary = DoctorSummary::from_checks(&all_checks);
    let has_errors = summary.errors > 0;

    // Collect unique suggestions (sorted for deterministic output)
    let mut suggestions: Vec<String> = all_checks
        .iter()
        .filter_map(|c| c.suggestion.clone())
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    suggestions.sort();

    #[allow(clippy::cast_possible_truncation)]
    let runtime_ms = start.elapsed().as_millis() as u64; // Safe: health check won't run 584M years

    // ========== Output ==========
    match cli.format {
        OutputFormat::Json | OutputFormat::Jsonl => {
            let doctor_output = DoctorOutput {
                checks: all_checks,
                summary,
                suggestions,
                runtime_ms,
            };
            output.print_data(&serde_json::to_string(&doctor_output)?);
        }
        OutputFormat::JsonPretty => {
            let doctor_output = DoctorOutput {
                checks: all_checks,
                summary,
                suggestions,
                runtime_ms,
            };
            output.print_data(&serde_json::to_string_pretty(&doctor_output)?);
        }
        OutputFormat::Toon => {
            let doctor_output = DoctorOutput {
                checks: all_checks,
                summary,
                suggestions,
                runtime_ms,
            };
            let json = serde_json::to_value(&doctor_output)?;
            output.print_data(&toon_rust::encode(json, None));
        }
        _ => {
            // Styled text output via DoctorRenderer
            use xf::theme::Theme;

            let theme = Theme::for_terminal();
            let renderer = DoctorRenderer::new(
                &all_checks,
                &summary,
                &suggestions,
                runtime_ms,
                output,
                &theme,
            );
            renderer.render();
        }
    }

    // Exit code based on severity
    if has_errors {
        std::process::exit(1);
    }
    Ok(())
}

/// Launch interactive REPL shell.
fn cmd_shell(cli: &Cli, args: &cli::ShellArgs, _output: &Output) -> Result<()> {
    let db_path = get_db_path(cli);
    let index_path = get_index_path(cli);

    // Check that DB exists
    if !db_path.exists() {
        anyhow::bail!(
            "{}",
            format_error(
                "No archive indexed yet",
                "The interactive shell requires an indexed archive.",
                &[
                    "1. Download your data from x.com/settings/download_your_data",
                    "2. Run: xf index ~/Downloads/twitter-archive",
                    "3. Then run: xf shell",
                ],
            )
        );
    }

    let storage = Storage::open(&db_path)?;
    info!(
        db = %db_path.display(),
        index = %index_path.display(),
        "Starting REPL shell"
    );

    let (mut search, _) = open_lexical_index(&index_path, || {
        // The shell can browse likes and bookmarks even when they have no text.
        let stats = storage.get_stats()?;
        Ok(stats.tweets_count
            + stats.likes_count
            + stats.dms_count
            + stats.grok_messages_count
            + stats.bookmarks_count)
    })?;

    let fuzzy = Config::load().search.fuzzy;
    if let Some(engine) = &mut search {
        engine.check_database_account(&storage)?;
        engine.set_fuzzy(fuzzy);
    } else if fuzzy {
        warn!("Typo tolerance requires a Tantivy index; using exact SQLite FTS5 search");
    }
    let config = repl::ReplConfig {
        prompt: args.prompt.clone(),
        page_size: args.page_size,
        no_history: args.no_history,
        history_file: args.history_file.clone(),
        index_path: Some(index_path),
    };

    let daemon = if args.no_daemon { Some(false) } else { args.daemon.then_some(true) };
    repl::run_with_daemon(storage, search, config, daemon)
}

fn cmd_benchmark(_cli: &Cli, args: &cli::BenchmarkArgs, output: &Output) -> Result<()> {
    let corpus = BenchmarkCorpus::load(&args.corpus)
        .with_context(|| format!("Failed to load corpus: {}", args.corpus.display()))?;
    corpus
        .validate()
        .with_context(|| "Corpus validation failed")?;

    let registry = ModelRegistry::new();
    let mut config = EmbedderConfig::new(&args.model);
    config.dimensions = args.dimensions;
    config.show_progress = true;

    let bench_cfg = BenchmarkConfig {
        warmup_iters: args.warmup_iters,
        measure_iters: args.measure_iters,
        batch_size: args.batch_size,
        ..Default::default()
    };

    let model_name = args.model.clone();
    let embedder_dim = std::cell::Cell::new(0usize);
    let mut full_result = run_full_benchmark(
        || {
            let embedder = registry.embedder(&config)?;
            embedder_dim.set(embedder.dimension());
            Ok(embedder)
        },
        &corpus,
        &bench_cfg,
    )
    .with_context(|| format!("Benchmark failed for model {model_name}"))?;

    if !args.reranker.is_empty() && !args.reranker.eq_ignore_ascii_case("none") {
        if let Some(reranker) = registry
            .reranker_by_name(&args.reranker)
            .with_context(|| format!("Failed to load reranker: {}", args.reranker))?
        {
            let embedder = registry.embedder(&config).with_context(|| {
                format!("Failed to load embedder for rerank eval: {model_name}")
            })?;
            let rerank_bench = xf::benchmark::rerank_quality::RerankQualityBenchmark::new(corpus)
                .with_embedder(embedder)
                .with_reranker(reranker);
            let reports = rerank_bench
                .run()
                .with_context(|| "Reranker quality benchmark failed")?;
            if let Some(rerank_report) = reports.iter().find(|r| r.reranker != "none") {
                full_result.reranker_lift = Some(rerank_report.lift_over_baseline.ndcg_10_lift_pct);
            }
        }
    }

    let metadata = BenchmarkMetadata {
        model: full_result.model_name.clone(),
        dimension: embedder_dim.get(),
        batch_size: args.batch_size,
        warmup_iters: args.warmup_iters,
        measure_iters: args.measure_iters,
    };

    let output_dir = &args.output_dir;
    std::fs::create_dir_all(output_dir)
        .with_context(|| format!("Failed to create output dir: {}", output_dir.display()))?;

    let timestamp = chrono::Utc::now().format("%Y%m%d_%H%M%S");
    let base = output_dir.join(format!(
        "benchmark_{}_{}",
        metadata.model.replace('/', "_"),
        timestamp
    ));
    let json_path = base.with_extension("json");
    let md_path = base.with_extension("md");
    let csv_path = base.with_extension("csv");

    reporters::write_full_json(&json_path, &metadata, &full_result)?;
    reporters::write_full_markdown(&md_path, &metadata, &full_result)?;
    reporters::write_full_csv(&csv_path, &metadata, &full_result)?;

    output.print(&format!(
        "[green]✓[/] Wrote benchmark reports:\n  {}\n  {}\n  {}",
        json_path.display(),
        md_path.display(),
        csv_path.display()
    ));

    Ok(())
}

// ============================================================================
// Robot Docs Command
// ============================================================================

fn cmd_robot_docs(args: &cli::RobotDocsArgs, output: &Output) -> Result<()> {
    if !xf::robot_docs::is_valid_topic(&args.topic) {
        output.eprint(&format!(
            "Unknown topic: '{}'. Available topics: {}",
            args.topic,
            xf::robot_docs::TOPICS.join(", ")
        ));
        std::process::exit(2);
    }

    let docs = xf::robot_docs::generate(&args.topic);
    output.print_data(&serde_json::to_string_pretty(&docs)?);
    Ok(())
}

// ============================================================================
// Models Command
// ============================================================================

#[allow(clippy::too_many_lines)]
fn cmd_models(cli: &Cli, args: &cli::ModelsArgs, output: &Output) -> Result<()> {
    use cli::{ModelType, ModelsCommand};
    use xf::model_registry::ModelInfoCategory;

    let registry = ModelRegistry::new();

    match &args.command {
        ModelsCommand::Download(download_args) => {
            let show_progress = !cli.quiet
                && matches!(cli.format, OutputFormat::Text | OutputFormat::Compact)
                && io::stderr().is_terminal();
            let result = registry.download_model(&download_args.name, show_progress)?;
            match cli.format {
                OutputFormat::Json | OutputFormat::Jsonl => output.print_json(&result)?,
                OutputFormat::JsonPretty => output.print_json_pretty(&result)?,
                OutputFormat::Toon => {
                    output.print_data(&toon_rust::encode(serde_json::to_value(&result)?, None));
                }
                OutputFormat::Csv => {
                    let csv = format_csv(std::slice::from_ref(&result))?;
                    output.print_data(csv.trim_end_matches('\n'));
                }
                OutputFormat::Text | OutputFormat::Compact => {
                    if let Some(path) = &result.path {
                        let action = if result.status == "already_installed" {
                            "Verified existing installation of"
                        } else {
                            "Installed"
                        };
                        output.print(&format!("{action} {} for offline use.", result.name));
                        output.print(&format!("  Path: {}", path.display()));
                        output.print(&format!(
                            "  Verified: {} files, {} bytes",
                            result.files, result.size_bytes
                        ));
                    } else {
                        output.print(&format!(
                            "{} is built in and ready for offline use; no download is needed.",
                            result.name
                        ));
                    }
                }
            }
        }
        ModelsCommand::List(list_args) => {
            let models = registry.list_models();

            // Filter by type if specified
            let filtered: Vec<_> = models
                .into_iter()
                .filter(|m| {
                    list_args
                        .model_type
                        .as_ref()
                        .is_none_or(|model_type| match model_type {
                            ModelType::Embedder => m.category != ModelInfoCategory::Reranker,
                            ModelType::Reranker => m.category == ModelInfoCategory::Reranker,
                        })
                })
                .filter(|m| !list_args.available || m.available)
                .collect();

            if print_list_machine_output(cli, &filtered, output)? {
                return Ok(());
            }

            // Text format
            output.print("[bold underline]Embedding Models[/]");
            output.print("");

            let embedders: Vec<_> = filtered
                .iter()
                .filter(|m| m.category != ModelInfoCategory::Reranker)
                .collect();

            if embedders.is_empty() {
                output.print("  No embedders found.");
            } else {
                for model in &embedders {
                    let status = if model.available {
                        "[green]✓[/]"
                    } else {
                        "[red]✗[/]"
                    };
                    let mrl = if model.supports_mrl { " [MRL]" } else { "" };
                    output.print(&format!(
                        "  {} {} ({}, {}d){mrl}",
                        status, model.name, model.backend, model.native_dims
                    ));
                    if let Some(reason) =
                        xf::model2vec_embedder::Model2VecEmbedder::unsupported_model_reason(
                            &model.name,
                        )
                    {
                        output.print(&format!("    {reason}"));
                    }
                }
            }

            output.print("");
            output.print("[bold underline]Reranker Models[/]");
            output.print("");

            let rerankers: Vec<_> = filtered
                .iter()
                .filter(|m| m.category == ModelInfoCategory::Reranker)
                .collect();

            if rerankers.is_empty() {
                output.print("  No rerankers found.");
            } else {
                for model in &rerankers {
                    let status = if model.available {
                        "[green]✓[/]"
                    } else {
                        "[red]✗[/]"
                    };
                    output.print(&format!("  {} {} ({})", status, model.name, model.backend));
                }
            }
            output.print("");
        }
        ModelsCommand::Info(info_args) => {
            let model = registry.model_info(&info_args.name);

            if let Some(m) = model.as_ref() {
                match cli.format {
                    OutputFormat::Json | OutputFormat::Jsonl => {
                        output.print_json(m)?;
                    }
                    OutputFormat::JsonPretty => {
                        output.print_json_pretty(m)?;
                    }
                    OutputFormat::Toon => {
                        let json = serde_json::to_value(m)?;
                        output.print_data(&toon_rust::encode(json, None));
                    }
                    OutputFormat::Csv => {
                        let csv = format_csv(std::slice::from_ref(m))?;
                        output.print_data(csv.trim_end_matches('\n'));
                    }
                    OutputFormat::Text | OutputFormat::Compact => {
                        output.print(&format!("[bold underline]Model: {}[/]", m.name));
                        output.print("");
                        output.print(&format!("  Backend:     {}", m.backend));
                        output.print(&format!("  Category:    {}", m.category));
                        if m.category != ModelInfoCategory::Reranker {
                            output.print(&format!("  Dimensions:  {}", m.native_dims));
                            output.print(&format!(
                                "  MRL Support: {}",
                                if m.supports_mrl { "yes" } else { "no" }
                            ));
                        }
                        output.print(&format!(
                            "  Size:        {}",
                            m.size_mb
                                .map_or_else(|| "unknown".to_string(), |s| format!("{s:.1} MB"))
                        ));
                        output.print(&format!(
                            "  Available:   {}",
                            if m.available { "yes" } else { "no" }
                        ));
                        output.print(&format!(
                            "  Downloaded:  {}",
                            if m.downloaded { "yes" } else { "no" }
                        ));
                        if let Some(reason) =
                            xf::model2vec_embedder::Model2VecEmbedder::unsupported_model_reason(
                                &m.name,
                            )
                        {
                            output.print(&format!("  Backend limit: {reason}"));
                        }
                        output.print("");
                    }
                }
            } else {
                // Try to suggest a close match
                let models = registry.list_models();
                let all_names: Vec<_> = models.iter().map(|m| m.name.as_str()).collect();
                if let Some(suggestion) = find_closest_match(&info_args.name, &all_names, None) {
                    output.eprint(&format!(
                        "Unknown model: '{}'. Did you mean '{}'?",
                        info_args.name, suggestion
                    ));
                } else {
                    output.eprint(&format!(
                        "Unknown model: '{}'. Run 'xf models list' to see available models.",
                        info_args.name
                    ));
                }
                std::process::exit(2);
            }
        }
    }

    Ok(())
}

/// Apply command-line overrides after resolving the daemon file and environment.
fn apply_daemon_start_args(
    start_args: &cli::DaemonStartArgs,
    mut config: xf::daemon::DaemonConfig,
) -> xf::daemon::DaemonConfig {
    if let Some(socket) = &start_args.socket {
        config.set_socket_path(socket.clone());
    }
    if let Some(timeout_secs) = start_args.idle_timeout {
        if timeout_secs > 0 {
            config.idle_timeout = Duration::from_secs(timeout_secs);
        } else {
            config.idle_timeout = Duration::MAX; // No timeout
        }
    }
    config.max_models = start_args.max_models;

    config
}

/// Resolve daemon startup configuration using the process environment.
fn resolve_daemon_start_config(
    start_args: &cli::DaemonStartArgs,
) -> Result<xf::daemon::DaemonConfig> {
    let config = xf::daemon::DaemonConfig::load(start_args.config.as_ref())?;
    Ok(apply_daemon_start_args(start_args, config))
}

/// Build child CLI arguments for spawning the daemon in background mode.
///
/// Forwards `--config` and omits `--idle-timeout` unless explicitly provided on the CLI,
/// so the background child preserves `daemon.toml` and `XF_DAEMON_TIMEOUT` settings.
fn build_daemon_spawn_args(start_args: &cli::DaemonStartArgs) -> Vec<String> {
    let mut args = vec![
        "daemon".to_string(),
        "start".to_string(),
        "--foreground".to_string(),
    ];

    if let Some(config_path) = &start_args.config {
        args.push("--config".to_string());
        args.push(config_path.to_string_lossy().into_owned());
    }
    if let Some(socket) = &start_args.socket {
        args.push("--socket".to_string());
        args.push(socket.to_string_lossy().into_owned());
    }
    if let Some(timeout_secs) = start_args.idle_timeout {
        args.push("--idle-timeout".to_string());
        args.push(timeout_secs.to_string());
    }
    args.push("--max-models".to_string());
    args.push(start_args.max_models.to_string());

    args
}

/// Handle daemon subcommand.
#[allow(clippy::too_many_lines)]
fn cmd_daemon(cli: &Cli, args: &cli::DaemonArgs, output: &Output) -> Result<()> {
    use cli::DaemonCommand;
    use xf::daemon::{DaemonClient, ModelDaemon};

    match &args.command {
        DaemonCommand::Start(start_args) => {
            let config = resolve_daemon_start_config(start_args)?;

            if start_args.foreground {
                // Run daemon in foreground
                output.print(&format!(
                    "[blue]ℹ[/] Starting daemon on {} (foreground mode)",
                    config.socket_path.display()
                ));
                output.print(&format!(
                    "[blue]ℹ[/] Idle timeout: {}s, max models: {}",
                    config.idle_timeout.as_secs(),
                    config.max_models
                ));

                let daemon = ModelDaemon::new(config);
                let runtime = tokio::runtime::Runtime::new()?;
                runtime.block_on(daemon.run())?;
            } else {
                // Spawn daemon as background process
                output.print("[blue]ℹ[/] Spawning daemon in background...");

                let mut cmd = std::process::Command::new(std::env::current_exe()?);
                cmd.args(build_daemon_spawn_args(start_args));

                let mut child = cmd
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()?;
                let pid = child.id().to_string();
                let timeout = xf::daemon::ClientConfig::default().spawn_wait;
                let started = Instant::now();
                loop {
                    if let Some(status) = child.try_wait()? {
                        anyhow::bail!(
                            "Daemon exited during startup ({status}). Check whether another daemon is running or start with --foreground for details."
                        );
                    }
                    if config.socket_path.exists()
                        && fs::read_to_string(&config.pid_path)
                            .is_ok_and(|owner| owner.trim() == pid)
                    {
                        break;
                    }
                    if started.elapsed() >= timeout {
                        anyhow::bail!(
                            "Daemon process {pid} has not reported ready on {}",
                            config.socket_path.display()
                        );
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                output.print("[green]✓[/] Daemon started");
            }
        }

        DaemonCommand::Stop => {
            output.print("[blue]ℹ[/] Stopping daemon...");

            let mut client =
                DaemonClient::with_config(xf::daemon::ClientConfig::load()?.without_auto_spawn());
            let runtime = tokio::runtime::Runtime::new()?;

            match runtime.block_on(client.shutdown()) {
                Ok(_) => output.print("[green]✓[/] Daemon stopped"),
                Err(e) => {
                    if e.to_string().contains("not running") {
                        output.eprint("[yellow]⚠[/] Daemon is not running");
                    } else {
                        return Err(e.context("Failed to stop daemon"));
                    }
                }
            }
        }

        DaemonCommand::Submit {
            model,
            fast_model,
            quality_model,
            two_tier,
            dimensions,
        } => {
            let config = Config::load();
            let embedding = xf::EmbeddingConfig {
                show_progress: false,
                model: model.clone(),
                fast_model: fast_model.clone(),
                quality_model: quality_model.clone(),
                two_tier: *two_tier,
                dimensions: *dimensions,
                ..xf::EmbeddingConfig::default()
            }
            .resolve(&config.semantic)?;
            let db_path = get_db_path(cli);
            let index_path = get_index_path(cli);
            let storage = Storage::open_existing(&db_path)?;
            if index_path.join("meta.json").try_exists()? {
                SearchEngine::open(&index_path)?.check_database_account(&storage)?;
            }
            drop(storage);
            let job = tokio::runtime::Runtime::new()?.block_on(try_background_embedding(
                &db_path,
                &index_path,
                &embedding,
            ))?;
            let result = serde_json::json!({
                "job_id": job.job_id,
                "estimated_docs": job.estimated_docs,
            });
            print_daemon_job_result(
                output,
                &cli.format,
                result,
                &format!(
                    "Queued job #{} for {} documents.",
                    job.job_id, job.estimated_docs
                ),
            )?;
        }
        DaemonCommand::Cancel { slot } => {
            // The worker observes this database transaction even if it is busy.
            // Interrupted jobs can also be cancelled after the daemon exits.
            let storage = Storage::open_existing(get_db_path(cli))?;
            let count = storage.cancel_archive_embedding_jobs(slot.as_deref())?;
            let result = serde_json::json!({ "cancelled_count": count });
            print_daemon_job_result(
                output,
                &cli.format,
                result,
                &format!("Cancelled {count} embedding job(s)."),
            )?;
        }
        DaemonCommand::Status => {
            let client_config = xf::daemon::ClientConfig::load()?.without_auto_spawn();
            if !client_config.socket_path.try_exists()? {
                return show_stopped_daemon_status(cli, output);
            }
            let mut client = DaemonClient::with_config(client_config);
            let runtime = tokio::runtime::Runtime::new()?;

            match runtime.block_on(client.status()) {
                Ok(status) => {
                    let jobs = embedding_jobs_for_status(&mut client, &runtime, &get_db_path(cli))
                        .inspect_err(|error| {
                            output.eprint(&format!("Embedding job status unavailable: {error}"));
                        })
                        .ok();
                    match cli.format {
                        OutputFormat::Json
                        | OutputFormat::Jsonl
                        | OutputFormat::JsonPretty
                        | OutputFormat::Toon => {
                            let mut json = serde_json::to_value(&status)?;
                            json["running"] = serde_json::Value::Bool(true);
                            json["embedding_jobs"] = serde_json::to_value(&jobs)?;
                            match cli.format {
                                OutputFormat::Toon => {
                                    output.print_data(&toon_rust::encode(json, None));
                                }
                                OutputFormat::JsonPretty => output.print_json_pretty(&json)?,
                                _ => output.print_json(&json)?,
                            }
                        }
                        _ => {
                            output.print("[bold underline]Daemon Status[/]");
                            output.print("");
                            output.print(&format!("  Uptime:          {}s", status.uptime_secs));
                            output.print(&format!("  Memory (RSS):    {:.1} MB", status.rss_mb));
                            output.print(&format!("  Requests served: {}", status.requests_served));
                            output.print(&format!("  In-flight:       {}", status.in_flight));
                            output.print(&format!("  Queue length:    {}", status.queue_len));
                            output.print("");
                            output.print("[bold underline]Loaded Models[/]");
                            output.print("");

                            if status.models.is_empty() {
                                output.print("  No models loaded.");
                            } else {
                                for model in &status.models {
                                    output.print(&format!(
                                        "  [cyan]{}[/] ({}) - {} requests",
                                        model.name, model.model_type, model.requests_served
                                    ));
                                }
                            }

                            if let Some(jobs) = &jobs {
                                show_embedding_job_status(jobs, output);
                            }
                        }
                    }
                }
                Err(e) => {
                    if e.downcast_ref::<std::io::Error>().is_some_and(|error| {
                        matches!(
                            error.kind(),
                            std::io::ErrorKind::NotFound | std::io::ErrorKind::ConnectionRefused
                        )
                    }) {
                        return show_stopped_daemon_status(cli, output);
                    }
                    return Err(e.context("Failed to get daemon status"));
                }
            }
        }
    }

    Ok(())
}

fn print_daemon_job_result(
    output: &Output,
    format: &OutputFormat,
    result: serde_json::Value,
    message: &str,
) -> Result<()> {
    match format {
        OutputFormat::Json | OutputFormat::Jsonl => output.print_json(&result)?,
        OutputFormat::JsonPretty => output.print_json_pretty(&result)?,
        OutputFormat::Toon => output.print_data(&toon_rust::encode(result, None)),
        _ => output.print(message),
    }
    Ok(())
}

/// A stopped daemon has no process metrics. Its archive still records job history.
fn show_stopped_daemon_status(cli: &Cli, output: &Output) -> Result<()> {
    let path = get_db_path(cli);
    let jobs: Vec<xf::daemon::EmbeddingJobInfo> = if path.try_exists()? {
        Storage::embedding_job_history(&path)?
            .into_iter()
            .map(Into::into)
            .collect()
    } else {
        Vec::new()
    };
    match cli.format {
        OutputFormat::Json
        | OutputFormat::Jsonl
        | OutputFormat::JsonPretty
        | OutputFormat::Toon => {
            let result = serde_json::json!({ "running": false, "embedding_jobs": jobs });
            print_daemon_job_result(output, &cli.format, result, "Daemon is not running")?;
        }
        _ => {
            output.eprint("[yellow]⚠[/] Daemon is not running");
            show_embedding_job_status(&jobs, output);
        }
    }
    Ok(())
}

/// Fetch jobs for the archive selected by the CLI without creating a new database.
fn embedding_jobs_for_status(
    client: &mut xf::daemon::DaemonClient,
    runtime: &tokio::runtime::Runtime,
    db_path: &Path,
) -> Result<Vec<xf::daemon::EmbeddingJobInfo>> {
    if !db_path.try_exists()? {
        return Ok(Vec::new());
    }
    let path = db_path
        .to_str()
        .context("Database path is not valid UTF-8")?;
    runtime.block_on(client.embedding_job_status(Some(path)))
}

fn show_embedding_job_status(jobs: &[xf::daemon::EmbeddingJobInfo], output: &Output) {
    if jobs.is_empty() {
        return;
    }
    output.print("");
    output.print("[bold underline]Embedding Jobs[/]");
    output.print("");

    for job in jobs {
        let status_icon = match job.status.as_str() {
            "pending" => "[yellow]○[/]",
            "in_progress" => "[cyan]⟳[/]",
            "completed" => "[green]✓[/]",
            "failed" => "[red]✗[/]",
            _ => "?",
        };

        let progress = if job.total_docs > 0 {
            format!("{:.1}%", job.progress_pct)
        } else {
            "0%".to_string()
        };

        #[allow(clippy::cast_sign_loss)]
        let completed = job.completed_docs as u64;
        #[allow(clippy::cast_sign_loss)]
        let total = job.total_docs as u64;
        output.print(&format!(
            "  {} #{} [bold]{}[/] — {} — {} ({}/{})",
            status_icon,
            job.id,
            job.model_id,
            job.status,
            progress,
            format_number_u64(completed),
            format_number_u64(total)
        ));

        if let Some(ref err) = job.error_message {
            output.print(&format!("    [red]Error:[/] {err}"));
        }
    }
}

// ============================================================================
// Vector Index Health Checks
// ============================================================================

/// Restore each populated slot independently from its own SQLite embeddings.
fn repair_vector_indexes(index_path: &Path, storage: &Storage) -> Vec<HealthCheck> {
    let mut checks = Vec::new();
    // Refuse an unidentified primary, as search would. Repairing caches must
    // never implicitly choose a different model for this archive.
    if let Err(err) = storage.primary_embedding_model_id() {
        return vec![HealthCheck {
            category: CheckCategory::Index,
            name: "Auto-fix (Vector index)".into(),
            status: CheckStatus::Error,
            message: format!("Cannot resolve primary embedding slot: {err}"),
            suggestion: Some("Reindex with a selected model or --two-tier.".into()),
        }];
    }
    for slot in ["default", "fast", "quality"] {
        let repair = (|| -> Result<Option<String>> {
            let count = usize::try_from(storage.embedding_count_for_model(slot)?)?;
            if count == 0 {
                return Ok(None);
            }
            let filename = vector_index_filename(slot)?;
            if let Ok(Some(index)) = VectorIndex::load_current_named(index_path, storage, filename, slot)
                && index.len() == count
            {
                return Ok(None);
            }
            fs::create_dir_all(index_path)?;
            let stats = write_vector_index_named(index_path, storage, filename, Some(slot))?;
            Ok(Some(format!(
                "Rebuilt {filename} from {slot} SQLite embeddings ({} records)",
                format_number_usize(stats.record_count)
            )))
        })();
        let (status, message, suggestion) = match repair {
            Ok(None) => continue,
            Ok(Some(message)) => (CheckStatus::Pass, message, None),
            Err(err) => (
                CheckStatus::Error,
                format!("Failed to repair the {slot} vector index: {err}"),
                Some("Check index permissions and the stored embeddings for this slot.".into()),
            ),
        };
        checks.push(HealthCheck {
            category: CheckCategory::Index,
            name: "Auto-fix (Vector index)".into(),
            status,
            message,
            suggestion,
        });
    }
    checks
}

/// Validate the selected slot's canonical vector file and stored record count.
///
/// Empty selected slots ignore old files. Other available tier files are checked
/// separately without checking the selected file twice.
#[allow(clippy::too_many_lines)]
fn check_vector_index_health(index_path: &Path, storage: &Storage) -> Vec<HealthCheck> {
    let selected = (|| -> Result<_> {
        let model_id = storage.primary_embedding_model_id()?;
        let filename = vector_index_filename(&model_id)?;
        let count = usize::try_from(storage.embedding_count_for_model(&model_id)?)
            .context("convert primary embedding count")?;
        Ok((model_id, filename, count))
    })();
    let (model_id, filename, count) = match selected {
        Ok(selected) => selected,
        Err(err) => {
            return vec![HealthCheck {
                category: CheckCategory::Index,
                name: "Vector Index File".into(),
                status: CheckStatus::Error,
                message: format!("Cannot resolve primary embedding slot: {err}"),
                suggestion: Some("Reindex with a selected model or --two-tier.".into()),
            }];
        }
    };

    let repair_hint = Some("Run 'xf doctor --fix' to rebuild the selected vector index.".into());
    let (status, message, suggestion) = if count == 0 {
        (
            CheckStatus::Pass,
            format!("Selected slot '{model_id}' is empty (cached {filename} is ignored)"),
            None,
        )
    } else {
        match VectorIndex::load_current_named(index_path, storage, filename, &model_id) {
            Ok(Some(index)) if index.len() == count => (
                CheckStatus::Pass,
                format!(
                    "Found {filename} for '{model_id}' ({} records)",
                    format_number_usize(count)
                ),
                None,
            ),
            Ok(Some(index)) => (
                CheckStatus::Warning,
                format!(
                    "Stale {filename}: {} records, selected '{model_id}' slot has {}",
                    format_number_usize(index.len()),
                    format_number_usize(count)
                ),
                repair_hint,
            ),
            Ok(None) => (
                CheckStatus::Warning,
                format!(
                    "Missing or stale {filename} for '{model_id}' (semantic search will load from SQLite)"
                ),
                repair_hint,
            ),
            Err(err) => (
                CheckStatus::Error,
                format!("Invalid {filename} for '{model_id}': {err}"),
                repair_hint,
            ),
        }
    };
    let mut checks = vec![HealthCheck {
        category: CheckCategory::Index,
        name: "Vector Index File".into(),
        status,
        message,
        suggestion,
    }];

    for (tier_filename, tier, label) in [
        (xf::vector::VECTOR_INDEX_FILENAME, "default", "Vector Index (default slot)"),
        (
            VECTOR_INDEX_FAST_FILENAME,
            "fast",
            "Vector Index (fast tier)",
        ),
        (
            VECTOR_INDEX_QUALITY_FILENAME,
            "quality",
            "Vector Index (quality tier)",
        ),
    ] {
        if tier_filename == filename {
            continue;
        }
        let current = (|| -> Result<_> {
            let count = usize::try_from(storage.embedding_count_for_model(tier)?)?;
            if count == 0 { return Ok((0, None)); }
            let index = VectorIndex::load_current_named(index_path, storage, tier_filename, tier)?;
            Ok((count, index))
        })();
        let (status, message, suggestion) = match current {
            Ok((0, _)) => continue,
            Ok((count, Some(index))) if index.len() == count => (
                CheckStatus::Pass,
                format!(
                    "Found {tier_filename} ({} records)",
                    format_number_usize(index.len())
                ),
                None,
            ),
            Ok((_, _)) => (
                CheckStatus::Warning,
                format!("Missing or stale {tier_filename} for '{tier}'"),
                Some("Run 'xf doctor --fix' to rebuild tier indexes from SQLite.".into()),
            ),
            Err(err) => (
                CheckStatus::Error,
                format!("Invalid {tier_filename}: {err}"),
                Some("Run 'xf doctor --fix' to rebuild tier indexes from SQLite.".into()),
            ),
        };
        checks.push(HealthCheck {
            category: CheckCategory::Index,
            name: label.into(),
            status,
            message,
            suggestion,
        });
    }

    checks
}

#[cfg(test)]
mod cache_tests {
    use super::CacheMeta;
    use super::Storage;
    use super::VectorIndexCache;
    use anyhow::{Context, Result};
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::SystemTime;
    use tempfile::tempdir;

    fn create_storage() -> Result<(tempfile::TempDir, PathBuf, PathBuf, Storage)> {
        let dir = tempdir().context("create temp dir")?;
        let db_path = dir.path().join("xf-test.db");
        let index_path = dir.path().join("index");
        std::fs::create_dir_all(&index_path).context("create index dir")?;
        let storage = Storage::open(&db_path)?;
        Ok((dir, db_path, index_path, storage))
    }

    fn build_meta(storage: &Storage, db_path: &Path) -> Result<CacheMeta> {
        let db_mtime = db_path
            .metadata()
            .and_then(|meta| meta.modified())
            .context("read database mtime")?;
        let model_id = storage.primary_embedding_model_id()?;
        let embedding_count = usize::try_from(storage.embedding_count_for_model(&model_id)?)
            .context("convert embedding count")?;
        let generation = storage.get_embedding_generation(&model_id)?;
        Ok(CacheMeta {
            db_mtime,
            embedding_count,
            type_counts: HashMap::new(),
            model_id,
            generation,
        })
    }

    fn store_sample_embedding(storage: &Storage, doc_id: &str) -> Result<()> {
        storage.store_embedding(doc_id, "tweet", &[0.1, 0.2], None)
    }

    #[test]
    fn independent_search_requests_reuse_current_snapshots_for_every_slot() -> Result<()> {
        let (_dir, db_path, index_path, storage) = create_storage()?;
        for slot in ["default", "fast", "quality"] {
            storage.store_embedding_with_model(slot, "tweet", &[1.0, 0.0], None, slot)?;
        }
        let snapshots = Arc::new(xf::vector::VectorSnapshotCache::default());
        let first = VectorIndexCache::with_snapshots(Arc::clone(&snapshots));
        let second = VectorIndexCache::with_snapshots(Arc::clone(&snapshots));
        let primary = first.load(&storage, &db_path, &index_path)?.0;
        let reused = second.load(&storage, &db_path, &index_path)?.0;
        assert!(std::ptr::eq(primary, reused));
        for slot in ["fast", "quality"] {
            let a = first.load_tier(&storage, &index_path, slot)?.unwrap();
            let b = second.load_tier(&storage, &index_path, slot)?.unwrap();
            assert!(std::ptr::eq(a, b));
            let shared = snapshots.load(&storage, Some(&index_path), slot)?;
            assert!(std::ptr::eq(a, shared.index()));
        }

        storage.store_embedding("default", "tweet", &[0.0, 1.0, 0.0], None)?;
        assert!(first.current_meta(&storage, primary).is_err());
        let next = VectorIndexCache::with_snapshots(snapshots);
        let refreshed = next.load(&storage, &db_path, &index_path)?.0;
        assert!(!std::ptr::eq(primary, refreshed));
        assert_eq!(refreshed.dimension(), 3);
        let fast = next.load_fast(&storage, &index_path)?.unwrap();
        assert!(std::ptr::eq(
            fast,
            first.load_fast(&storage, &index_path)?.unwrap()
        ));
        Ok(())
    }

    #[test]
    fn independent_empty_tier_never_promotes_its_failed_peers_previous_slot() -> Result<()> {
        let (_dir, _db, index_path, storage) = create_storage()?;
        let config = xf::EmbeddingConfig {
            show_progress: false,
            two_tier: true,
            fast_model: Some("hash".into()),
            quality_model: Some("hash".into()),
            ..xf::EmbeddingConfig::default()
        };
        let output = xf::output::Output::new_piped();
        super::generate_embeddings_sync(true, &config, &storage, &index_path, &output)?;
        assert_eq!(storage.primary_embedding_model_id()?, "fast");

        storage.store_embedding_with_model("old", "tweet", &[1.0, 0.0], None, "fast")?;
        let previous = storage.get_embedding_generation("fast")?;
        storage.connection().execute_batch(
            "CREATE TRIGGER reject_fast BEFORE INSERT ON meta
             WHEN NEW.key = 'embedding_model.fast'
             BEGIN SELECT RAISE(ABORT, 'fast metadata unavailable'); END;",
        )?;
        let error = super::generate_embeddings_sync(true, &config, &storage, &index_path, &output)
            .unwrap_err();
        assert!(error.to_string().contains("fast pass failed"), "{error}");
        assert_eq!(storage.primary_embedding_model_id()?, "quality");
        assert_eq!(storage.embedding_count_for_model("quality")?, 0);
        assert_eq!(storage.embedding_count_for_model("fast")?, 1);
        assert_eq!(storage.get_embedding_generation("fast")?, previous);
        Ok(())
    }

    #[test]
    fn test_fresh_when_no_changes() -> Result<()> {
        let (_dir, db_path, _index_path, storage) = create_storage()?;
        store_sample_embedding(&storage, "doc-1")?;
        let meta = build_meta(&storage, &db_path)?;
        assert!(!meta.is_stale(&storage, &db_path)?);
        Ok(())
    }

    #[test]
    fn test_stale_after_embedding_added() -> Result<()> {
        let (_dir, db_path, _index_path, storage) = create_storage()?;
        store_sample_embedding(&storage, "doc-1")?;
        let meta = build_meta(&storage, &db_path)?;
        store_sample_embedding(&storage, "doc-2")?;
        assert!(meta.is_stale(&storage, &db_path)?);
        Ok(())
    }

    #[test]
    fn test_stale_after_embedding_deleted() -> Result<()> {
        let (_dir, db_path, _index_path, storage) = create_storage()?;
        store_sample_embedding(&storage, "doc-1")?;
        store_sample_embedding(&storage, "doc-2")?;
        let meta = build_meta(&storage, &db_path)?;
        storage.clear_embeddings()?;
        assert!(meta.is_stale(&storage, &db_path)?);
        Ok(())
    }

    #[test]
    fn test_stale_after_db_file_modified() -> Result<()> {
        let (_dir, db_path, _index_path, storage) = create_storage()?;
        store_sample_embedding(&storage, "doc-1")?;
        let mut meta = build_meta(&storage, &db_path)?;
        meta.db_mtime = SystemTime::UNIX_EPOCH;
        assert!(meta.is_stale(&storage, &db_path)?);
        Ok(())
    }

    #[test]
    fn test_stale_with_missing_db_file() -> Result<()> {
        let (_dir, _db_path, _index_path, storage) = create_storage()?;
        let missing_path = PathBuf::from("missing-xf-db.sqlite");
        let meta = CacheMeta {
            db_mtime: SystemTime::UNIX_EPOCH,
            embedding_count: 0,
            type_counts: HashMap::new(),
            model_id: "default".to_string(),
            generation: None,
        };
        assert!(meta.is_stale(&storage, &missing_path).is_err());
        Ok(())
    }

    #[test]
    fn test_vector_index_initializes_once() -> Result<()> {
        let (_dir, db_path, index_path, storage) = create_storage()?;
        store_sample_embedding(&storage, "doc-1")?;
        let cache = VectorIndexCache::new();
        let (first, loaded_first) = cache.load(&storage, &db_path, &index_path)?;
        let (second, loaded_second) = cache.load(&storage, &db_path, &index_path)?;
        assert!(loaded_first);
        assert!(!loaded_second);
        assert!(std::ptr::eq(first, second));
        Ok(())
    }

    #[test]
    fn test_cache_tracks_selected_slot_instead_of_all_model_rows() -> Result<()> {
        let (_dir, db_path, index_path, storage) = create_storage()?;
        storage.store_embedding("default-doc", "tweet", &[1.0, 0.0], None)?;
        storage.store_embedding_with_model("quality-doc", "tweet", &[0.0, 1.0], None, "quality")?;
        storage.set_primary_embedding_model_id("quality")?;
        let cache = VectorIndexCache::new();
        let (index, _) = cache.load(&storage, &db_path, &index_path)?;
        assert_eq!(index.len(), 1);
        assert_eq!(
            index.search_top_k(&[0.0, 1.0], 2, None)[0].doc_id,
            "quality-doc"
        );
        let meta = cache.meta().context("cache metadata missing")?;
        assert_eq!(meta.model_id, "quality");
        assert!(!meta.is_stale(&storage, &db_path)?);
        storage.set_primary_embedding_model_id("default")?;
        assert!(meta.is_stale(&storage, &db_path)?);
        // A cached vector set keeps its original identity until reloaded.
        assert_eq!(meta.model_id, "quality");
        Ok(())
    }

    #[test]
    fn vector_temp_filename_recognition_is_narrow() {
        for filename in [
            "vector.idx",
            "vector.fast.idx.tmp",
            ".vector.idx.a1B2c3.tmp",
            ".vector.fast.idx.123456.tmp",
            ".vector.quality.idx.abcdef.tmp",
        ] {
            assert!(super::is_vector_cache_filename(Path::new(filename)));
        }
        for filename in [
            ".vector.idx.notes.tmp",
            ".vector.idx.1234567.tmp",
            ".vector.idx.12_456.tmp",
            ".vector.idx.123456.tmp.backup",
            ".vector.other.idx.123456.tmp",
            "nested/.vector.idx.123456.tmp",
        ] {
            assert!(!super::is_vector_cache_filename(Path::new(filename)));
        }
    }

    #[test]
    fn cache_rejects_same_size_republication_and_model_changes() -> Result<()> {
        let (_dir, db_path, index_path, storage) = create_storage()?;
        storage.store_embedding("doc", "tweet", &[1.0, 0.0], None)?;
        storage.set_embedding_model("default", "old-model")?;
        let cache = VectorIndexCache::new();
        let (index, _) = cache.load(&storage, &db_path, &index_path)?;
        storage.store_embedding("doc", "tweet", &[0.0, 1.0], None)?;
        assert!(cache.load(&storage, &db_path, &index_path).is_err());
        assert!(cache.current_meta(&storage, index).is_err());

        let refreshed = VectorIndexCache::new();
        let (index, _) = refreshed.load(&storage, &db_path, &index_path)?;
        assert!(index.search_top_k(&[0.0, 1.0], 1, None)[0].score > 0.99);
        storage.set_embedding_model("default", "new-model-same-dimensions")?;
        assert!(refreshed.current_meta(&storage, index).is_err());
        Ok(())
    }

    #[test]
    fn tier_cache_uses_current_slot_when_file_has_same_count_but_old_vectors() -> Result<()> {
        use xf::vector::{VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME};

        let (_dir, _db_path, index_path, storage) = create_storage()?;
        for (slot, filename) in [
            ("fast", VECTOR_INDEX_FAST_FILENAME),
            ("quality", VECTOR_INDEX_QUALITY_FILENAME),
        ] {
            storage.store_embedding_with_model("doc", "tweet", &[1.0, 0.0], None, slot)?;
            xf::vector::write_vector_index_named(&index_path, &storage, filename, Some(slot))?;
            storage.store_embedding_with_model("doc", "tweet", &[-1.0, 0.0], None, slot)?;

            let cache = VectorIndexCache::new();
            let index = match slot {
                "fast" => cache.load_fast(&storage, &index_path)?,
                _ => cache.load_quality(&storage, &index_path)?,
            }
            .context("current tier should load from SQLite")?;
            assert!(index.search_top_k(&[1.0, 0.0], 1, None)[0].score < -0.99);
            storage.store_embedding_with_model("doc", "tweet", &[0.0, 1.0], None, slot)?;
            assert!(cache.load_tier(&storage, &index_path, slot).is_err());
            assert!(cache.current_meta(&storage, index).is_err());
        }
        Ok(())
    }

    #[test]
    fn doctor_detects_equal_count_generation_changes_in_primary_and_tiers() -> Result<()> {
        use xf::doctor::CheckStatus;
        use xf::vector::{
            VECTOR_INDEX_FAST_FILENAME, write_primary_vector_index, write_vector_index_named,
        };

        let (_dir, _db_path, index_path, storage) = create_storage()?;
        storage.store_embedding("primary", "tweet", &[1.0, 0.0], None)?;
        storage.store_embedding_with_model("tier", "tweet", &[1.0, 0.0], None, "fast")?;
        write_primary_vector_index(&index_path, &storage, "default")?;
        write_vector_index_named(
            &index_path,
            &storage,
            VECTOR_INDEX_FAST_FILENAME,
            Some("fast"),
        )?;
        storage.store_embedding("primary", "tweet", &[0.0, 1.0], None)?;
        storage.store_embedding_with_model("tier", "tweet", &[0.0, 1.0], None, "fast")?;
        let checks = super::check_vector_index_health(&index_path, &storage);
        assert_eq!(checks[0].status, CheckStatus::Warning);
        assert!(checks.iter().any(|check| {
            check.name == "Vector Index (fast tier)" && check.status == CheckStatus::Warning
        }));
        Ok(())
    }

    #[test]
    fn doctor_repairs_other_slots_without_switching_the_primary_or_reembedding() -> Result<()> {
        use xf::doctor::CheckStatus;
        use xf::vector::{VECTOR_INDEX_FAST_FILENAME, VECTOR_INDEX_QUALITY_FILENAME, VectorIndex};

        let (_dir, _db_path, index_path, storage) = create_storage()?;
        for slot in ["default", "fast", "quality"] {
            storage.store_embedding_with_model(slot, "tweet", &[1.0, 0.0], None, slot)?;
        }
        storage.set_primary_embedding_model_id("quality")?;
        std::fs::write(index_path.join(VECTOR_INDEX_FAST_FILENAME), b"truncated")?;
        let repairs = super::repair_vector_indexes(&index_path, &storage);
        assert_eq!(repairs.len(), 3);
        assert!(repairs.iter().all(|c| c.status == CheckStatus::Pass));
        assert_eq!(storage.primary_embedding_model_id()?, "quality");
        assert!(super::repair_vector_indexes(&index_path, &storage).is_empty());

        // An equal-sized update requires rebuilding only its own generation.
        storage.store_embedding_with_model("fast", "tweet", &[0.0, 1.0], None, "fast")?;
        let repairs = super::repair_vector_indexes(&index_path, &storage);
        assert_eq!(repairs.len(), 1);
        assert!(repairs[0].message.contains(VECTOR_INDEX_FAST_FILENAME));
        for (slot, filename) in [("fast", VECTOR_INDEX_FAST_FILENAME), ("quality", VECTOR_INDEX_QUALITY_FILENAME)] {
            let index = VectorIndex::load_current_named(&index_path, &storage, filename, slot)?
                .context("repaired file must match the stored generation")?;
            assert_eq!(index.search_top_k(&[0.0, 1.0], 1, None)[0].doc_id, slot);
        }
        Ok(())
    }

    #[test]
    fn doctor_vector_health_uses_selected_slot_and_exact_count() -> Result<()> {
        use xf::doctor::CheckStatus;
        use xf::vector::{VECTOR_INDEX_QUALITY_FILENAME, write_primary_vector_index};

        let (_dir, _db_path, index_path, storage) = create_storage()?;
        for (slot, id) in [("default", "d"), ("fast", "f"), ("quality", "q")] {
            storage.store_embedding_with_model(id, "tweet", &[0.1, 0.2], None, slot)?;
        }
        write_primary_vector_index(&index_path, &storage, "quality")?;
        let checks = super::check_vector_index_health(&index_path, &storage);
        assert_eq!(checks[0].status, CheckStatus::Pass);
        assert!(checks[0].message.contains(VECTOR_INDEX_QUALITY_FILENAME));
        assert!(
            !checks
                .iter()
                .any(|check| check.name == "Vector Index (quality tier)")
        );
        storage.store_embedding_with_model("q2", "tweet", &[0.1, 0.2], None, "quality")?;
        let checks = super::check_vector_index_health(&index_path, &storage);
        assert_eq!(checks[0].status, CheckStatus::Warning);
        std::fs::write(index_path.join(VECTOR_INDEX_QUALITY_FILENAME), [0_u8; 32])?;
        let checks = super::check_vector_index_health(&index_path, &storage);
        assert_eq!(checks[0].status, CheckStatus::Error);
        Ok(())
    }

    #[test]
    fn doctor_vector_health_ignores_empty_slot_file_and_rejects_invalid_selection() -> Result<()> {
        use xf::doctor::CheckStatus;

        let (_dir, _db_path, index_path, storage) = create_storage()?;
        storage.set_primary_embedding_model_id("quality")?;
        std::fs::write(
            index_path.join(xf::vector::VECTOR_INDEX_QUALITY_FILENAME),
            [0_u8; 32],
        )?;
        let checks = super::check_vector_index_health(&index_path, &storage);
        assert_eq!(checks[0].status, CheckStatus::Pass);
        assert!(checks[0].message.contains("empty"));
        storage.set_meta("primary_embedding_model_id", "unknown")?;
        let checks = super::check_vector_index_health(&index_path, &storage);
        assert_eq!(checks[0].status, CheckStatus::Error);
        assert!(checks[0].message.contains("primary_embedding_model_id"));
        Ok(())
    }

    #[test]
    fn test_vector_index_handles_empty_embeddings() -> Result<()> {
        let (_dir, db_path, index_path, storage) = create_storage()?;
        let cache = VectorIndexCache::new();
        let (_index, loaded) = cache.load(&storage, &db_path, &index_path)?;
        assert!(loaded);
        let meta = cache.meta().context("cache meta missing")?;
        assert_eq!(meta.embedding_count, 0);
        Ok(())
    }

    #[test]
    fn test_concurrent_cache_access_after_init() -> Result<()> {
        let (_dir, db_path, index_path, storage) = create_storage()?;
        store_sample_embedding(&storage, "doc-1")?;
        let cache = Arc::new(VectorIndexCache::new());
        let _ = cache.load(&storage, &db_path, &index_path)?;

        let mut handles = Vec::new();
        for _ in 0..4 {
            let cache = Arc::clone(&cache);
            handles.push(std::thread::spawn(move || cache.index().is_some()));
        }

        for handle in handles {
            assert!(handle.join().unwrap_or(false));
        }

        Ok(())
    }

    // =========================================================================
    // Cache Performance Tests (xf-pkc)
    // =========================================================================

    /// Perf smoke check: verify second load is faster than first (cache hit).
    ///
    /// Marked as #[ignore] because timing is environment-dependent.
    /// Run manually with: `cargo test test_cache_hit_faster_than_cold -- --ignored`
    #[test]
    #[ignore = "Perf comparison is environment-dependent; run manually for validation"]
    fn test_cache_hit_faster_than_cold() -> Result<()> {
        use std::time::Instant;

        let (_dir, db_path, index_path, storage) = create_storage()?;

        // Add multiple embeddings to make the timing difference more noticeable
        for i in 0..100 {
            storage.store_embedding(&format!("doc-{i}"), "tweet", &[0.1, 0.2, 0.3], None)?;
        }

        let cache = VectorIndexCache::new();

        // First load (cold)
        let cold_start = Instant::now();
        let (_, loaded_first) = cache.load(&storage, &db_path, &index_path)?;
        let cold_duration = cold_start.elapsed();
        assert!(loaded_first, "First load should be fresh");

        // Second load (warm - should be instant)
        let warm_start = Instant::now();
        let (_, loaded_second) = cache.load(&storage, &db_path, &index_path)?;
        let warm_duration = warm_start.elapsed();
        assert!(!loaded_second, "Second load should be cached");

        eprintln!(
            "Cache perf: cold={cold_duration:?} warm={warm_duration:?} (speedup={:.1}x)",
            cold_duration.as_secs_f64() / warm_duration.as_secs_f64().max(1e-9)
        );

        // Warm should be faster - we just verify the cache is working, not a specific speedup.
        // In practice, speedup is typically 1000x+, but timing tests are environment-dependent.
        assert!(
            warm_duration < cold_duration,
            "Cached load ({warm_duration:?}) should be faster than cold load ({cold_duration:?})"
        );

        Ok(())
    }

    /// Test loading with a moderately large embedding set.
    ///
    /// This tests that the cache handles thousands of embeddings without
    /// memory issues. The size is bounded to avoid CI timeouts.
    #[test]
    fn test_large_embedding_set() -> Result<()> {
        let (_dir, db_path, index_path, storage) = create_storage()?;

        // Add 5000 embeddings - large enough to be meaningful, small enough for CI
        let embedding_count = 5000;
        for i in 0..embedding_count {
            let doc_type = match i % 4 {
                0 => "tweet",
                1 => "like",
                2 => "dm",
                _ => "grok",
            };
            storage.store_embedding(&format!("doc-{i}"), doc_type, &[0.1, 0.2, 0.3], None)?;
        }

        let cache = VectorIndexCache::new();
        let (index, loaded) = cache.load(&storage, &db_path, &index_path)?;

        assert!(loaded, "Should load fresh");
        assert_eq!(index.len(), embedding_count);

        // Verify type counts are tracked
        let meta = cache.meta().context("meta should be set")?;
        assert_eq!(meta.embedding_count, embedding_count);
        assert!(
            !meta.type_counts.is_empty(),
            "type_counts should be populated"
        );

        // Verify search still works
        let query = vec![0.1, 0.2, 0.3];
        let results = index.search_top_k(&query, 10, None);
        assert_eq!(results.len(), 10);

        Ok(())
    }

    /// Test that `loaded_now` flag is correctly set on first vs subsequent loads.
    #[test]
    fn test_loaded_now_flag_semantics() -> Result<()> {
        let (_dir, db_path, index_path, storage) = create_storage()?;
        store_sample_embedding(&storage, "doc-1")?;

        let cache = VectorIndexCache::new();

        // First load: loaded_now should be true
        let (_, loaded_now_1) = cache.load(&storage, &db_path, &index_path)?;
        assert!(loaded_now_1, "First load: loaded_now should be true");

        // Second load: loaded_now should be false
        let (_, loaded_now_2) = cache.load(&storage, &db_path, &index_path)?;
        assert!(!loaded_now_2, "Second load: loaded_now should be false");

        // Third load: still false
        let (_, loaded_now_3) = cache.load(&storage, &db_path, &index_path)?;
        assert!(!loaded_now_3, "Third load: loaded_now should be false");

        // Fourth load from a different thread: still false
        let cache = Arc::new(cache);
        let cache_clone = Arc::clone(&cache);
        let storage_clone = Storage::open(&db_path)?;
        let handle = std::thread::spawn(move || -> Result<bool> {
            let (_, loaded_now) = cache_clone.load(&storage_clone, &db_path, &index_path)?;
            Ok(loaded_now)
        });
        let loaded_now_thread = handle.join().expect("thread should complete")?;
        assert!(
            !loaded_now_thread,
            "Load from thread: loaded_now should be false"
        );

        Ok(())
    }
}

#[cfg(test)]
mod daemon_start_tests {
    use super::{Cli, Commands, apply_daemon_start_args, build_daemon_spawn_args, cli};
    use clap::Parser;
    use std::path::PathBuf;
    use std::time::Duration;

    fn resolve_daemon_start_config_with_env(
        args: &cli::DaemonStartArgs,
        get_env: impl Fn(&str) -> Option<String>,
    ) -> anyhow::Result<xf::daemon::DaemonConfig> {
        let config = xf::daemon::DaemonConfig::load_with_env(args.config.as_ref(), get_env)?;
        Ok(apply_daemon_start_args(args, config))
    }

    fn parse_start_args(tokens: &[&str]) -> cli::DaemonStartArgs {
        let parsed = Cli::parse_from(tokens);
        match parsed.command {
            Some(Commands::Daemon(cli::DaemonArgs {
                command: cli::DaemonCommand::Start(start_args),
            })) => start_args,
            other => panic!("expected Daemon::Start, got {other:?}"),
        }
    }

    #[test]
    fn test_resolve_daemon_start_config_preserves_toml_and_env_when_cli_omitted() {
        let temp_dir = tempfile::tempdir().unwrap();
        let config_path = temp_dir.path().join("daemon.toml");
        std::fs::write(
            &config_path,
            r#"
[daemon]
idle_timeout_secs = 420
memory_limit_mb = 512
socket_path = "/tmp/xf-from-toml.sock"
"#,
        )
        .unwrap();

        let path_str = config_path.to_string_lossy().to_string();
        let args = parse_start_args(&["xf", "daemon", "start", "--config", &path_str]);
        assert!(args.idle_timeout.is_none());

        // Preserves daemon.toml settings when CLI flags are at defaults
        let cfg = resolve_daemon_start_config_with_env(&args, |_| None).unwrap();
        assert_eq!(cfg.idle_timeout, Duration::from_secs(420));
        assert_eq!(cfg.resources.memory_limit_mb, 512);
        assert_eq!(cfg.socket_path, PathBuf::from("/tmp/xf-from-toml.sock"));

        // Preserves XF_DAEMON_TIMEOUT when CLI --idle-timeout is omitted
        let cfg_env = resolve_daemon_start_config_with_env(&args, |key| match key {
            "XF_DAEMON_TIMEOUT" => Some("180".to_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(cfg_env.idle_timeout, Duration::from_secs(180));
    }

    #[test]
    fn test_resolve_daemon_start_config_cli_overrides_toml_and_env() {
        let temp_dir = tempfile::tempdir().unwrap();
        let config_path = temp_dir.path().join("daemon.toml");
        std::fs::write(
            &config_path,
            r#"
[daemon]
idle_timeout_secs = 420
socket_path = "/tmp/xf-from-toml.sock"
"#,
        )
        .unwrap();
        let path_str = config_path.to_string_lossy().to_string();

        let args = parse_start_args(&[
            "xf",
            "daemon",
            "start",
            "--config",
            &path_str,
            "--idle-timeout",
            "90",
            "--socket",
            "/tmp/xf-cli-override.sock",
            "--max-models",
            "2",
        ]);
        let cfg = resolve_daemon_start_config_with_env(&args, |key| match key {
            "XF_DAEMON_TIMEOUT" => Some("180".to_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(cfg.idle_timeout, Duration::from_secs(90));
        assert_eq!(cfg.socket_path, PathBuf::from("/tmp/xf-cli-override.sock"));
        assert_eq!(cfg.max_models, 2);

        // --idle-timeout 0 disables timeout
        let zero_args = parse_start_args(&[
            "xf",
            "daemon",
            "start",
            "--config",
            &path_str,
            "--idle-timeout",
            "0",
        ]);
        let cfg_zero = resolve_daemon_start_config_with_env(&zero_args, |_| None).unwrap();
        assert_eq!(cfg_zero.idle_timeout, Duration::MAX);
    }

    #[test]
    fn test_build_daemon_spawn_args_forwards_config_and_optional_timeout() {
        let default_args = parse_start_args(&[
            "xf",
            "daemon",
            "start",
            "--config",
            "/etc/xf/custom-daemon.toml",
        ]);
        let forwarded = build_daemon_spawn_args(&default_args);
        assert_eq!(
            forwarded,
            vec![
                "daemon",
                "start",
                "--foreground",
                "--config",
                "/etc/xf/custom-daemon.toml",
                "--max-models",
                "4",
            ]
        );
        assert!(
            !forwarded.iter().any(|a| a == "--idle-timeout"),
            "default CLI spawn must not overwrite daemon.toml / XF_DAEMON_TIMEOUT"
        );

        let explicit_args = parse_start_args(&[
            "xf",
            "daemon",
            "start",
            "--config",
            "/etc/xf/custom-daemon.toml",
            "--socket",
            "/tmp/custom.sock",
            "--idle-timeout",
            "120",
            "--max-models",
            "6",
        ]);
        let forwarded_explicit = build_daemon_spawn_args(&explicit_args);
        assert_eq!(
            forwarded_explicit,
            vec![
                "daemon",
                "start",
                "--foreground",
                "--config",
                "/etc/xf/custom-daemon.toml",
                "--socket",
                "/tmp/custom.sock",
                "--idle-timeout",
                "120",
                "--max-models",
                "6",
            ]
        );
    }
}
