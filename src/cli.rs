//! CLI definitions for xf.
//!
//! Uses clap for argument parsing with derive macros.

use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use std::ffi::OsString;
use std::path::PathBuf;

/// xf - Ultra-fast X data archive search
#[derive(Parser, Debug)]
#[command(name = "xf")]
#[command(author = "Jeffrey Emanuel <jeff@jeffreyemanuel.dev>")]
#[command(version = concat!(
    env!("CARGO_PKG_VERSION"),
    "\n  Built: ", env!("VERGEN_BUILD_TIMESTAMP"),
    "\n  Rustc: ", env!("VERGEN_RUSTC_SEMVER"),
    "\n  Target: ", env!("VERGEN_CARGO_TARGET_TRIPLE"),
))]
#[command(about = "Ultra-fast CLI for searching X data archives")]
#[command(long_about = r#"
xf (x_find) - A blazingly fast command-line tool for indexing and searching
your X data archive.

Features:
  - Full-text search with BM25 ranking
  - Search tweets, likes, DMs, Grok chats, and bookmarks
  - Sub-millisecond query latency via Tantivy
  - SQLite storage for metadata queries
  - JSON and human-readable output formats

Quick start:
  1. Download your data from x.com/settings/download_your_data
  2. Run: xf index /path/to/your-archive
  3. Search: xf search "your query"
"#)]
#[command(after_help = r#"Common tasks:
  xf search "query"               # Search tweets, likes, DMs, grok, bookmarks
  xf search "query" --types dm    # Search DMs only
  xf tweet <id> --thread          # View a tweet thread
  xf export tweets --format csv   # Export tweets to CSV
  xf doctor                       # Check archive/index health
"#)]
pub struct Cli {
    /// Path to the database file
    #[arg(long, env = "XF_DB", global = true)]
    pub db: Option<PathBuf>,

    /// Path to the search index directory
    #[arg(long, env = "XF_INDEX", global = true)]
    pub index: Option<PathBuf>,

    /// Output format (env: XF_OUTPUT_FORMAT, TOON_DEFAULT_FORMAT)
    #[arg(long, short = 'f', default_value = "text", global = true)]
    pub format: OutputFormat,

    /// Increase verbosity (-v for verbose, -vv for debug)
    #[arg(long, short = 'v', global = true, action = clap::ArgAction::Count)]
    pub verbose: u8,

    /// Be quiet (suppress non-error output)
    #[arg(long, short = 'q', global = true)]
    pub quiet: bool,

    /// Disable colored output (also respects `NO_COLOR` env var)
    #[arg(long, global = true)]
    pub no_color: bool,

    #[command(subcommand)]
    pub command: Option<Commands>,
}

impl Cli {
    /// Parse global options and validate conflicts across subcommand boundaries.
    pub fn try_from_args<I, T>(args: I) -> Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<OsString> + Clone,
    {
        let mut command = Self::command();
        let mut matches = command.try_get_matches_from_mut(args)?;
        // Clap validates a subcommand before it propagates the parent's global options.
        if matches.value_source("format") == Some(clap::parser::ValueSource::CommandLine)
            && matches
                .subcommand_matches("export")
                .is_some_and(|export| export.get_one::<ReportFormat>("report").is_some())
        {
            return Err(command.error(
                clap::error::ErrorKind::ArgumentConflict,
                "--report cannot be used with an explicit --format",
            ));
        }
        Self::from_arg_matches_mut(&mut matches)
    }
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Import and index an X data archive from a zip file
    Import(ImportArgs),

    /// Index an X data archive
    Index(IndexArgs),

    /// Search the indexed archive
    Search(SearchArgs),

    /// Search multiple indexed archives and return one source-attributed page
    SearchAll(SearchAllArgs),

    /// Serve archive search as a local HTTP JSON API (requires XF_SERVE_TOKEN)
    Serve {
        /// TCP port on 127.0.0.1 (use 0 for an available port)
        #[arg(long, default_value_t = 8787)]
        port: u16,

        /// Serve these archives together. Repeat --source DATABASE INDEX for each account.
        #[arg(long = "source", value_names = ["DATABASE", "INDEX"], num_args = 2, action = clap::ArgAction::Append)]
        sources: Vec<PathBuf>,

        /// Allow a browser application at this exact origin (repeat for multiple origins)
        #[arg(long = "allow-origin", value_name = "ORIGIN", action = clap::ArgAction::Append)]
        allow_origins: Vec<String>,

        /// Concurrent searches, with the same number of additional queued requests (1–16)
        #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u16).range(1..=16))]
        workers: u16,
    },

    /// Show archive statistics
    Stats(StatsArgs),

    /// Show information about a specific tweet
    Tweet(TweetArgs),

    /// List available data in the archive
    List(ListArgs),

    /// Export data in various formats
    Export(ExportArgs),

    /// Show or manage configuration
    Config(ConfigArgs),

    /// Update xf to the latest version
    Update,

    /// Generate shell completions
    Completions(CompletionsArgs),

    /// Check archive, database, and index health
    Doctor(DoctorArgs),

    /// Launch interactive REPL mode
    Shell(ShellArgs),

    /// Run embedding/reranker benchmarks
    Benchmark(BenchmarkArgs),

    /// Show machine-readable CLI documentation (JSON)
    RobotDocs(RobotDocsArgs),

    /// Manage embedding and reranker models
    Models(ModelsArgs),

    /// Manage the warm model daemon
    Daemon(DaemonArgs),
}

#[derive(Args, Debug)]
#[command(after_help = r#"Examples:
  xf import ~/Downloads/twitter-2026-01-09-abc123.zip
  xf import archive.zip -o ~/my_x_data
  xf import archive.zip --no-index
"#)]
pub struct ImportArgs {
    /// Path to the X data archive zip file
    pub zip_file: PathBuf,

    /// Extract to this directory (default: `~/my_x_history`)
    #[arg(long, short = 'o')]
    pub output: Option<PathBuf>,

    /// Extract only, don't index
    #[arg(long)]
    pub no_index: bool,

    /// Overwrite existing extraction
    #[arg(long, short = 'F')]
    pub force: bool,
}

#[derive(Args, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct IndexArgs {
    /// Path to the X data archive directory (defaults to `/data/projects/my_twitter_data`)
    pub archive_path: Option<PathBuf>,

    /// Force full re-index (delete existing data)
    #[arg(long, short = 'F')]
    pub force: bool,

    /// Only index these data types; --skip still excludes types from this selection
    #[arg(long, value_delimiter = ',')]
    pub only: Option<Vec<DataType>>,

    /// Exclude these incoming data types, including types selected by --only
    #[arg(long, value_delimiter = ',')]
    pub skip: Option<Vec<DataType>>,

    /// Number of parallel workers
    #[arg(long, short = 'j', default_value = "0")]
    pub jobs: usize,

    /// Enable semantic embeddings (uses ML model, ~100 items/sec on CPU)
    ///
    /// Downloads the MiniLM model (~80MB) on first use. Enables true
    /// semantic search where "happy" matches "joyful".
    #[arg(long, short = 's')]
    pub semantic: bool,

    /// Generate two-tier embeddings (fast + quality) for progressive search.
    ///
    /// Defaults to a fast index (hash-based) and a quality index (MiniLM)
    /// to enable `--mode two-tier` search with score blending.
    #[arg(long)]
    pub two_tier: bool,

    /// Fast-tier embedding model (implies --two-tier; overrides config/env).
    #[arg(long, conflicts_with = "model")]
    pub fast_model: Option<String>,

    /// Quality-tier embedding model (implies --two-tier; overrides config/env).
    #[arg(long, conflicts_with = "model")]
    pub quality_model: Option<String>,

    /// Skip embedding generation entirely.
    ///
    /// Useful for quick indexing when only lexical search is needed.
    /// You can generate embeddings later with `xf daemon` background jobs.
    #[arg(long, conflicts_with_all = ["semantic", "two_tier", "fast_model", "quality_model", "model", "dimensions", "sync_embeddings"])]
    pub no_embeddings: bool,

    /// Force synchronous embedding (block until complete).
    ///
    /// By default, embeddings are generated in the background via the daemon.
    /// Use this flag to wait for embedding completion before returning.
    #[arg(long)]
    pub sync_embeddings: bool,

    /// Embedder model override (e.g., all-MiniLM-L6-v2, bge-small-en-v1.5, potion-multilingual-128M, hash-fnv1a-384)
    #[arg(long, conflicts_with = "two_tier")]
    pub model: Option<String>,

    /// MRL dimension override (128, 256, 512, 768, or 1024)
    #[arg(long, value_parser = validate_mrl_dims)]
    pub dimensions: Option<usize>,
}

#[derive(Args, Debug)]
pub struct SearchAllArgs {
    /// Search this database and its index directory. Repeat for each archive.
    #[arg(long = "source", value_names = ["DATABASE", "INDEX"], num_args = 2, required = true, action = clap::ArgAction::Append)]
    pub sources: Vec<PathBuf>,

    #[command(flatten)]
    pub search: SearchArgs,
}

#[derive(Args, Debug)]
#[command(after_help = r#"Examples:
  xf search "hello world"              # Basic full-text search
  xf search "rust" --types tweet       # Search only tweets
  xf search "meeting" --types dm       # Search DMs
  xf search "2024" --since "last week" # Recent content
  xf search "bug" --limit 50           # More results
  xf search "*" --hashtag rust --lang en --no-retweets
  xf search "holiday" --media photo    # Tweets with archived photos
"#)]
#[allow(clippy::struct_excessive_bools)]
pub struct SearchArgs {
    /// Search query
    pub query: String,

    /// Filter by data type (tweet, like, dm, grok, bookmark, all)
    #[arg(long, short = 't', value_delimiter = ',')]
    pub types: Option<Vec<SearchType>>,

    /// Maximum number of results
    #[arg(long, short = 'n', default_value = "20")]
    pub limit: usize,

    /// Skip first N results (for pagination)
    #[arg(long, default_value = "0")]
    pub offset: usize,

    /// Sort order
    #[arg(long, short = 's', default_value = "relevance")]
    pub sort: SortOrder,

    /// Show only results from this date onwards
    #[arg(
        long,
        long_help = "Show only results from this date onwards (tweets, DMs, Grok). Likes without timestamps are excluded.\n\nFormats: 2024-01-15, 2024-01, \"last week\", \"3 days ago\", \"yesterday\"\nExample: --since \"last month\""
    )]
    pub since: Option<String>,

    /// Show only results until this date
    #[arg(
        long,
        long_help = "Show only results until this date (tweets, DMs, Grok). Likes without timestamps are excluded.\n\nFormats: 2024-01-15, 2024-01, \"last week\", \"3 days ago\", \"yesterday\"\nExample: --until \"yesterday\""
    )]
    pub until: Option<String>,

    /// Search only in replies
    #[arg(long)]
    pub replies_only: bool,

    /// Exclude replies from results
    #[arg(long)]
    pub no_replies: bool,

    /// Restrict searches to tweets with matching archived metadata.
    #[command(flatten)]
    pub tweet_filters: crate::tweet_filters::TweetFilters,

    /// Search one exact archived DM conversation, or Grok chat with --types grok.
    #[arg(long, value_name = "ID", value_parser = clap::builder::NonEmptyStringValueParser::new())]
    pub conversation: Option<String>,

    /// Search one exact DM sender ID, or archived Grok sender role with --types grok.
    #[arg(long, value_name = "ID", value_parser = clap::builder::NonEmptyStringValueParser::new())]
    pub sender: Option<String>,

    /// Search both sides of DMs in rooms where this exact account was a participant.
    #[arg(long, value_name = "ID", value_parser = clap::builder::NonEmptyStringValueParser::new())]
    pub participant: Option<String>,

    /// Show the conversations containing this page's matches, oldest message first.
    ///
    /// Defaults to DMs. Use --types grok for a chat or --types tweet for an archived reply thread.
    /// Only messages matched on this page are highlighted.
    #[arg(long, short = 'c')]
    pub context: bool,

    /// Fields to include in output
    #[arg(long, value_delimiter = ',')]
    pub fields: Option<Vec<String>>,

    /// Search mode: lexical (keyword), semantic (meaning), or hybrid (both)
    #[arg(long, short = 'm', default_value = "hybrid")]
    pub mode: crate::hybrid::SearchMode,

    /// Embedder model override
    #[arg(long)]
    pub model: Option<String>,

    /// MRL dimension override (128, 256, 512, 768, or 1024)
    #[arg(long, value_parser = validate_mrl_dims)]
    pub dimensions: Option<usize>,

    /// Enable reranking stage
    #[arg(long)]
    pub rerank: bool,

    /// Reranker model override
    #[arg(long)]
    pub reranker: Option<String>,

    /// Number of candidates to rerank
    #[arg(long, default_value = "100")]
    pub rerank_top: usize,

    /// Force daemon usage
    #[arg(long, conflicts_with = "no_daemon")]
    pub daemon: bool,

    /// Force direct inference (no daemon)
    #[arg(long, conflicts_with = "daemon")]
    pub no_daemon: bool,

    /// Two-tier search: use only fast (hash) results, skip quality refinement.
    ///
    /// Equivalent to --mode two-tier with blend_factor=0.0.
    /// Fastest option, uses only hash-based similarity.
    #[arg(long, conflicts_with_all = ["quality_only", "blend_factor"])]
    pub fast_only: bool,

    /// Two-tier search: wait for quality results only, skip fast phase display.
    ///
    /// Equivalent to --mode two-tier with blend_factor=1.0.
    /// Highest quality, but no instant results.
    #[arg(long, conflicts_with_all = ["fast_only", "blend_factor"])]
    pub quality_only: bool,

    /// Two-tier search: blend factor for combining fast and quality results.
    ///
    /// Range: 0.0 (fast-only) to 1.0 (quality-only). Default: 0.7.
    /// Implies --mode two-tier if not already set.
    #[arg(long, value_parser = validate_blend_factor, conflicts_with_all = ["fast_only", "quality_only"])]
    pub blend_factor: Option<f32>,
}

#[derive(Args, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct StatsArgs {
    /// Show comprehensive analytics dashboard (temporal, engagement, content)
    #[arg(long, short = 'd')]
    pub detailed: bool,

    /// Show top hashtags with counts
    #[arg(long)]
    pub hashtags: bool,

    /// Show top mentioned users with counts
    #[arg(long)]
    pub mentions: bool,

    /// Show temporal analytics (activity patterns, gaps, sparklines)
    #[arg(long)]
    pub temporal: bool,

    /// Show engagement analytics (likes distribution, top tweets)
    #[arg(long)]
    pub engagement: bool,

    /// Show content analysis (media/link ratios, length distribution)
    #[arg(long)]
    pub content: bool,

    /// Number of top items to show
    #[arg(long, short = 'n', default_value = "10")]
    pub top: usize,
}

#[derive(Args, Debug)]
pub struct TweetArgs {
    /// Tweet ID to show
    pub id: String,

    /// Include direct archived replies to this tweet
    #[arg(long, short = 'r', conflicts_with = "thread")]
    pub replies: bool,

    /// Show the full archived conversation thread
    #[arg(long, short = 't')]
    pub thread: bool,

    /// Show engagement metrics
    #[arg(long, short = 'e')]
    pub engagement: bool,
}

#[derive(Args, Debug)]
pub struct ListArgs {
    /// What to list
    #[arg(default_value = "files")]
    pub what: ListTarget,

    /// List conversations containing this exact archived participant ID
    #[arg(long, value_name = "ID", value_parser = clap::builder::NonEmptyStringValueParser::new())]
    pub participant: Option<String>,

    /// Limit number of items
    #[arg(long, short = 'n', default_value = "50")]
    pub limit: usize,
}

#[derive(Args, Debug)]
pub struct ExportArgs {
    /// What to export
    pub what: ExportTarget,

    /// Export messages from this exact DM conversation or Grok chat, oldest first
    #[arg(long, value_name = "ID")]
    pub conversation: Option<String>,

    /// Include tweets or messages on or after this date (inclusive; natural language accepted)
    #[arg(long, value_name = "DATE")]
    pub since: Option<String>,

    /// Include tweets or messages on or before this date (inclusive; date-only values include the full day)
    #[arg(long, value_name = "DATE")]
    pub until: Option<String>,

    /// Output file path (stdout if not specified)
    #[arg(long, short = 'o')]
    pub output: Option<PathBuf>,

    /// Write a self-contained, human-readable archive report.
    #[arg(long, value_enum, conflicts_with = "format")]
    pub report: Option<ReportFormat>,

    /// Limit number of items
    #[arg(long, short = 'n')]
    pub limit: Option<usize>,
}

#[derive(Args, Debug)]
pub struct ConfigArgs {
    /// Show current configuration
    #[arg(long)]
    pub show: bool,

    /// Set a configuration value
    #[arg(long)]
    pub set: Option<String>,

    /// Path to archive (sets default)
    #[arg(long)]
    pub archive: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
pub struct CompletionsArgs {
    /// Shell to generate completions for (bash, zsh, fish, powershell, elvish)
    pub shell: crate::completions::Shell,
}

#[derive(Args, Debug)]
pub struct DoctorArgs {
    /// Path to the X data archive directory (overrides config)
    #[arg(long)]
    pub archive: Option<PathBuf>,

    /// Apply safe, idempotent repairs when issues are found
    #[arg(long)]
    pub fix: bool,
}

#[derive(Args, Debug)]
pub struct ShellArgs {
    /// Require a daemon for model inference during this shell session
    #[arg(long, conflicts_with = "no_daemon")]
    pub daemon: bool,

    /// Run model inference locally for this shell session
    #[arg(long)]
    pub no_daemon: bool,

    /// Custom prompt string (default: "xf> ")
    #[arg(long, default_value = "xf> ")]
    pub prompt: String,

    /// Number of results per page (default: 10)
    #[arg(long, default_value = "10")]
    pub page_size: usize,

    /// Disable history file
    #[arg(long)]
    pub no_history: bool,

    /// Path to history file (default: `~/.xf_history`)
    #[arg(long)]
    pub history_file: Option<PathBuf>,
}

#[derive(Args, Debug)]
#[command(after_help = r#"Examples:
  xf benchmark --corpus tests/fixtures/benchmark_corpus.json --model all-MiniLM-L6-v2
  xf benchmark --corpus tests/fixtures/benchmark_corpus.json --model bge-small-en-v1.5 --batch-size 64
  xf benchmark --corpus tests/fixtures/benchmark_corpus.json --model hash-fnv1a-384 --output-dir results/
"#)]
pub struct BenchmarkArgs {
    /// Corpus JSON file
    #[arg(long)]
    pub corpus: PathBuf,

    /// Embedder model to benchmark
    #[arg(long, default_value = "all-MiniLM-L6-v2")]
    pub model: String,

    /// Optional MRL dimension override
    #[arg(long)]
    pub dimensions: Option<usize>,

    /// Batch size per embedding call
    #[arg(long, default_value = "32")]
    pub batch_size: usize,

    /// Warmup iterations (discarded)
    #[arg(long, default_value = "10")]
    pub warmup_iters: usize,

    /// Measurement iterations
    #[arg(long, default_value = "100")]
    pub measure_iters: usize,

    /// Reranker model to benchmark for lift over embedder baseline ("none" to skip)
    #[arg(long, default_value = "none")]
    pub reranker: String,

    /// Output directory for reports
    #[arg(long, short = 'o', visible_alias = "output", default_value = "results")]
    pub output_dir: PathBuf,
}

#[derive(Args, Debug)]
pub struct RobotDocsArgs {
    /// Documentation topic (default: all)
    #[arg(default_value = "all")]
    pub topic: String,
}

#[derive(Args, Debug)]
pub struct ModelsArgs {
    #[command(subcommand)]
    pub command: ModelsCommand,
}

#[derive(Subcommand, Debug)]
pub enum ModelsCommand {
    /// List available embedding and reranker models
    List(ModelsListArgs),

    /// Show detailed information about a specific model
    Info(ModelsInfoArgs),

    /// Download and verify a model for offline indexing and search
    Download(ModelsDownloadArgs),
}

#[derive(Args, Debug)]
pub struct ModelsListArgs {
    /// Filter by model type (embedder, reranker)
    #[arg(long, short = 't')]
    pub model_type: Option<ModelType>,

    /// Show only available/downloaded models
    #[arg(long)]
    pub available: bool,
}

#[derive(Args, Debug)]
pub struct ModelsInfoArgs {
    /// Model name to show info for
    pub name: String,
}

#[derive(Args, Debug)]
#[command(after_help = r#"Examples:
  xf models download potion-multilingual-128M
  xf models download static-retrieval-mrl-en-v1
  xf models download nomic-embed-text-v1.5
  xf models download flashrank-nano

Embedders: all-MiniLM-L6-v2, bge-small-en-v1.5, nomic-embed-text-v1.5,
  multilingual-e5-small, static-retrieval-mrl-en-v1, potion-multilingual-128M,
  embeddinggemma-300m.
Rerankers: flashrank-nano, mxbai-rerank-xsmall-v1.
Aliases are accepted. Built-in hash models need no download.
Potion32M is inspectable with 'xf models info potion-retrieval-32M', but
this build's pinned Model2Vec backend does not support loading it.
Gated repositories may require license acceptance and HF_TOKEN.
Search and daemon inference use only already installed files.
"#)]
pub struct ModelsDownloadArgs {
    /// Embedding or reranker model name (aliases are accepted)
    pub name: String,
}

#[derive(Args, Debug)]
#[command(after_help = r#"Examples:
  xf daemon start                    # Start the daemon (background, auto-shutdown on idle)
  xf daemon start --foreground       # Run in foreground (blocks until shutdown)
  xf daemon stop                     # Stop the running daemon
  xf daemon status                   # Show daemon status and loaded models
  xf daemon submit --two-tier        # Embed the indexed archive in the background
  xf daemon cancel --slot quality    # Cancel only the quality embedding pass
"#)]
pub struct DaemonArgs {
    #[command(subcommand)]
    pub command: DaemonCommand,
}

#[derive(Subcommand, Debug)]
pub enum DaemonCommand {
    /// Start the model daemon
    Start(DaemonStartArgs),

    /// Stop the running daemon
    Stop,

    /// Show daemon status
    Status,

    /// Generate embeddings from the indexed database using the running daemon
    Submit {
        /// Model for a single embedding pass
        #[arg(long, conflicts_with = "two_tier")]
        model: Option<String>,

        /// Fast-tier model (implies --two-tier; overrides config/env)
        #[arg(long, conflicts_with = "model")]
        fast_model: Option<String>,

        /// Quality-tier model (implies --two-tier; overrides config/env)
        #[arg(long, conflicts_with = "model")]
        quality_model: Option<String>,

        /// Output dimensions for each embedding pass
        #[arg(long, value_parser = validate_mrl_dims)]
        dimensions: Option<usize>,

        /// Generate the configured fast and quality slots
        #[arg(long)]
        two_tier: bool,
    },

    /// Cancel queued or running embedding jobs in the selected archive
    Cancel {
        /// Cancel only this embedding slot (defaults to all slots)
        #[arg(long, value_parser = ["default", "fast", "quality"])]
        slot: Option<String>,
    },
}

#[derive(Args, Debug)]
pub struct DaemonStartArgs {
    /// Run in foreground (default: detach and exit)
    #[arg(long)]
    pub foreground: bool,

    /// Path to socket file
    #[arg(long)]
    pub socket: Option<PathBuf>,

    /// Idle timeout in seconds (0 = no timeout, defaults to daemon config or 1800s)
    #[arg(long)]
    pub idle_timeout: Option<u64>,

    /// Maximum models to keep loaded
    #[arg(long, default_value = "4")]
    pub max_models: usize,

    /// Path to config file
    #[arg(long, short = 'c')]
    pub config: Option<PathBuf>,
}

#[derive(ValueEnum, Clone, Debug)]
pub enum ModelType {
    Embedder,
    Reranker,
}

/// Validate MRL dimensions (must be a positive integer).
fn validate_mrl_dims(s: &str) -> Result<usize, String> {
    let dims: usize = s.parse().map_err(|_| format!("invalid dimension: {s}"))?;
    if dims == 0 {
        return Err("dimension must be greater than 0".to_string());
    }
    Ok(dims)
}

/// Validate blend factor (must be between 0.0 and 1.0).
fn validate_blend_factor(s: &str) -> Result<f32, String> {
    let factor: f32 = s
        .parse()
        .map_err(|_| format!("invalid blend factor: {s}"))?;
    if !(0.0..=1.0).contains(&factor) {
        return Err("blend factor must be between 0.0 and 1.0".to_string());
    }
    Ok(factor)
}

#[derive(ValueEnum, Clone, Debug, PartialEq, Eq)]
pub enum DataType {
    Tweet,
    Like,
    Dm,
    Grok,
    Bookmark,
    Follower,
    Following,
    Block,
    Mute,
    All,
}

#[derive(ValueEnum, Clone, Debug, PartialEq, Eq)]
pub enum SearchType {
    Tweet,
    Like,
    Dm,
    Grok,
    Bookmark,
    All,
}

impl SearchType {
    #[must_use]
    pub fn all_content() -> Vec<Self> {
        vec![
            Self::Tweet,
            Self::Like,
            Self::Dm,
            Self::Grok,
            Self::Bookmark,
        ]
    }
}

impl DataType {
    #[must_use]
    pub fn all() -> Vec<Self> {
        vec![
            Self::Tweet,
            Self::Like,
            Self::Dm,
            Self::Grok,
            Self::Bookmark,
            Self::Follower,
            Self::Following,
            Self::Block,
            Self::Mute,
        ]
    }
}

#[derive(ValueEnum, Clone, Debug, Default, PartialEq, Eq)]
pub enum OutputFormat {
    #[default]
    Text,
    Json,
    JsonPretty,
    Compact,
    Csv,
    /// Token-optimized output notation (40-60% fewer tokens than JSON)
    Toon,
    /// JSON Lines: one compact JSON value per line (search results, export)
    Jsonl,
}

impl OutputFormat {
    /// Get format from environment variables.
    /// Precedence: XF_OUTPUT_FORMAT > XF_FORMAT > TOON_DEFAULT_FORMAT
    #[must_use]
    pub fn from_env() -> Option<Self> {
        if let Ok(val) = std::env::var("XF_OUTPUT_FORMAT") {
            return Self::from_str(&val);
        }
        if let Ok(val) = std::env::var("XF_FORMAT") {
            return Self::from_str(&val);
        }
        if let Ok(val) = std::env::var("TOON_DEFAULT_FORMAT") {
            return Self::from_str(&val);
        }
        None
    }

    /// Parse an output format name from configuration.
    #[must_use]
    pub fn from_config_str(s: &str) -> Option<Self> {
        Self::from_str(s)
    }

    fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "text" => Some(Self::Text),
            "json" => Some(Self::Json),
            "json-pretty" | "json_pretty" | "jsonpretty" => Some(Self::JsonPretty),
            "compact" => Some(Self::Compact),
            "csv" => Some(Self::Csv),
            "toon" => Some(Self::Toon),
            "jsonl" | "ndjson" => Some(Self::Jsonl),
            _ => None,
        }
    }

    /// Resolve format: CLI explicit value wins, then env vars, then default
    #[must_use]
    pub fn resolve(cli_format: Self) -> Self {
        // If CLI specified a non-default format, use it
        if cli_format != Self::Text {
            return cli_format;
        }
        // Check environment variables
        Self::from_env().unwrap_or(Self::Text)
    }
}

#[derive(ValueEnum, Clone, Debug, Default)]
pub enum SortOrder {
    #[default]
    Relevance,
    Date,
    DateDesc,
    Engagement,
}

#[derive(ValueEnum, Clone, Debug, Default)]
pub enum ListTarget {
    #[default]
    Files,
    #[value(alias = "tweet")]
    Tweets,
    #[value(alias = "like")]
    Likes,
    #[value(alias = "dm")]
    Dms,
    #[value(alias = "conversation")]
    Conversations,
    #[value(alias = "follower")]
    Followers,
    Following,
    #[value(alias = "block")]
    Blocks,
    #[value(alias = "mute")]
    Mutes,
    #[value(alias = "bookmark")]
    Bookmarks,
    Grok,
    #[value(alias = "profile")]
    Account,
}

#[derive(ValueEnum, Clone, Debug, Default, PartialEq, Eq)]
pub enum ExportTarget {
    #[default]
    #[value(alias = "tweet")]
    Tweets,
    #[value(alias = "like")]
    Likes,
    #[value(alias = "dm")]
    Dms,
    /// DM conversation names, observed participants, and message counts
    #[value(alias = "conversation")]
    Conversations,
    #[value(alias = "bookmark")]
    Bookmarks,
    Grok,
    #[value(alias = "follower")]
    Followers,
    Following,
    #[value(alias = "block")]
    Blocks,
    #[value(alias = "mute")]
    Mutes,
    All,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportFormat {
    Html,
    Markdown,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ExportFormat {
    #[default]
    Json,
    Jsonl,
    Csv,
    Toon,
    Report(ReportFormat),
}

impl ExportFormat {
    /// Map the global `--format` to an export format. `text` (the global
    /// default) and the other JSON-like formats export JSON.
    #[must_use]
    pub const fn from_output(format: &OutputFormat) -> Self {
        match format {
            OutputFormat::Jsonl => Self::Jsonl,
            OutputFormat::Csv => Self::Csv,
            OutputFormat::Toon => Self::Toon,
            OutputFormat::Text
            | OutputFormat::Json
            | OutputFormat::JsonPretty
            | OutputFormat::Compact => Self::Json,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_definition_passes_clap_debug_asserts() {
        Cli::command().debug_assert();
    }

    #[test]
    fn index_and_daemon_accept_explicit_tier_models() {
        let cli = Cli::try_parse_from([
            "xf",
            "index",
            "archive",
            "--fast-model",
            "hash",
            "--quality-model",
            "nomic-embed-text-v1.5",
        ])
        .unwrap();
        let Some(Commands::Index(args)) = cli.command else {
            panic!("expected index command");
        };
        assert_eq!(args.fast_model.as_deref(), Some("hash"));
        assert_eq!(args.quality_model.as_deref(), Some("nomic-embed-text-v1.5"));

        let cli = Cli::try_parse_from([
            "xf",
            "daemon",
            "submit",
            "--fast-model",
            "hash",
            "--quality-model",
            "nomic-embed-text-v1.5",
        ])
        .unwrap();
        let Some(Commands::Daemon(DaemonArgs {
            command:
                DaemonCommand::Submit {
                    fast_model,
                    quality_model,
                    ..
                },
        })) = cli.command
        else {
            panic!("expected daemon submit command");
        };
        assert_eq!(fast_model.as_deref(), Some("hash"));
        assert_eq!(quality_model.as_deref(), Some("nomic-embed-text-v1.5"));
    }

    #[test]
    fn indexing_rejects_conflicting_or_ignored_embedding_flags() {
        for command in [vec!["xf", "index"], vec!["xf", "daemon", "submit"]] {
            for tier_options in [
                vec!["--two-tier"],
                vec!["--fast-model", "hash"],
                vec!["--quality-model", "hash"],
            ] {
                let mut args = command.clone();
                args.extend(["--model", "hash"]);
                args.extend(tier_options);
                assert!(Cli::try_parse_from(&args).is_err(), "{args:?}");
            }
        }
        for options in [
            vec!["--two-tier"],
            vec!["--fast-model", "hash"],
            vec!["--quality-model", "hash"],
            vec!["--model", "hash"],
            vec!["--dimensions", "128"],
            vec!["--sync-embeddings"],
            vec!["--semantic"],
        ] {
            let mut args = vec!["xf", "index", "--no-embeddings"];
            args.extend(options);
            assert!(Cli::try_parse_from(&args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn models_download_accepts_embedder_and_reranker_names() {
        for name in [
            "hash",
            "minishlab/potion-retrieval-32M",
            "nomic-embed-text-v1.5",
            "google/embeddinggemma-300m",
            "flashrank-nano",
            "mixedbread-ai/mxbai-rerank-xsmall-v1",
        ] {
            let cli = Cli::try_parse_from(["xf", "models", "download", name, "--format", "json"])
                .expect("model download arguments should parse");
            let Some(Commands::Models(args)) = cli.command else {
                panic!("expected models command");
            };
            let ModelsCommand::Download(download) = args.command else {
                panic!("expected download command");
            };
            assert_eq!(download.name, name);
            assert_eq!(cli.format, OutputFormat::Json);
        }
        assert!(Cli::try_parse_from(["xf", "models", "download"]).is_err());
    }

    #[test]
    fn reports_are_an_export_format_choice() {
        let cli = Cli::try_from_args(["xf", "export", "all", "--report", "html"]).unwrap();
        let Some(Commands::Export(args)) = cli.command else {
            panic!("expected export");
        };
        assert_eq!(args.report, Some(ReportFormat::Html));
        for args in [
            ["xf", "export", "all", "--report", "html", "--format", "csv"],
            ["xf", "--format", "csv", "export", "all", "--report", "html"],
            ["xf", "-f", "text", "export", "all", "--report", "markdown"],
        ] {
            let error = Cli::try_from_args(args).unwrap_err();
            assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
        }
    }

    #[test]
    fn export_takes_its_format_from_the_global_flag() {
        for (args, expected) in [
            (vec!["xf", "export", "tweets"], ExportFormat::Json),
            (
                vec!["xf", "export", "tweets", "--format", "csv"],
                ExportFormat::Csv,
            ),
            (
                vec!["xf", "export", "likes", "-f", "jsonl"],
                ExportFormat::Jsonl,
            ),
            (
                vec!["xf", "--format", "json-pretty", "export", "all"],
                ExportFormat::Json,
            ),
            (
                vec!["xf", "--format", "toon", "export", "tweets"],
                ExportFormat::Toon,
            ),
        ] {
            let cli = Cli::try_parse_from(&args).expect("export args should parse");
            assert!(matches!(cli.command, Some(Commands::Export(_))));
            assert_eq!(ExportFormat::from_output(&cli.format), expected, "{args:?}");
        }
    }
}
