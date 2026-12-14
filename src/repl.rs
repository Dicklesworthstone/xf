//! Interactive REPL for xf.
//!
//! Provides a command-driven shell with history, basic search, and help.
//! Supports styled prompts, history display, and status line when running in TTY.

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use colored::Colorize;
use rustyline::completion::{Completer, Pair};
use rustyline::error::ReadlineError;
use rustyline::highlight::Highlighter;
use rustyline::hint::Hinter;
use rustyline::history::DefaultHistory;
use rustyline::validate::Validator;
use rustyline::{CompletionType, Config, EditMode, Editor, Helper};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;
use tracing::{debug, info, trace, warn};

use crate::output::Output;
use crate::theme::Theme;
use crate::{
    CONTENT_DIVIDER_WIDTH, SearchEngine, SearchResult, Storage, csv_escape_text, format_number,
    format_number_usize, format_relative_date, format_short_id,
};

// =============================================================================
// Search Mode Enum
// =============================================================================

/// Search mode for the REPL (mirrors CLI search modes).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SearchMode {
    /// Hybrid search combining lexical and semantic
    #[default]
    Hybrid,
    /// Lexical search only (BM25)
    Lexical,
    /// Semantic search only (vector similarity)
    Semantic,
    /// Fast semantic results followed by optional quality refinement
    TwoTier,
}

impl std::fmt::Display for SearchMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hybrid => write!(f, "hybrid"),
            Self::Lexical => write!(f, "lexical"),
            Self::Semantic => write!(f, "semantic"),
            Self::TwoTier => write!(f, "two-tier"),
        }
    }
}

impl std::str::FromStr for SearchMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "hybrid" | "h" => Ok(Self::Hybrid),
            "lexical" | "l" | "lex" => Ok(Self::Lexical),
            "semantic" | "s" | "sem" => Ok(Self::Semantic),
            "two-tier" | "twotier" | "two_tier" | "progressive" | "2tier" => Ok(Self::TwoTier),
            _ => Err(format!(
                "Unknown search mode: '{s}'. Use 'hybrid', 'lexical', 'semantic', or 'two-tier'."
            )),
        }
    }
}

// =============================================================================
// Index Status Enum
// =============================================================================

/// Status of the search index for display in the REPL.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum IndexStatus {
    /// Index is ready and up to date
    #[default]
    Ready,
    /// Index exists but may be stale
    Stale,
    /// Index is missing or not initialized
    Missing,
}

impl IndexStatus {
    /// Get a short label for the status.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Stale => "stale",
            Self::Missing => "missing",
        }
    }
}

// =============================================================================
// REPL Prompt
// =============================================================================

/// Styled REPL prompt with mode badge and arrow.
#[derive(Clone, Debug, Default)]
pub struct ReplPrompt {
    theme: Theme,
}

impl ReplPrompt {
    /// Create a new styled prompt with the given theme.
    #[must_use]
    pub fn new(theme: &Theme) -> Self {
        Self {
            theme: theme.clone(),
        }
    }

    /// Access the theme configured for this prompt.
    #[must_use]
    pub const fn theme(&self) -> &Theme {
        &self.theme
    }

    /// Render the prompt string, styled if output supports it.
    #[must_use]
    pub fn render(&self, output: &Output, mode: SearchMode) -> String {
        if !output.is_styled() || self.theme.primary.is_empty() {
            return format!("xf ({mode})> ");
        }

        // Return plain string for rustyline (it doesn't support rich markup)
        // The actual styling happens via colored crate in the banner
        format!("xf ({mode})❯ ")
    }

    /// Render the prompt with result count context.
    #[must_use]
    pub fn render_with_results(&self, output: &Output, mode: SearchMode, count: usize) -> String {
        let count_str = format_number_usize(count);
        if !output.is_styled() {
            return format!("xf ({mode}) [{count_str}]> ");
        }

        format!("xf ({mode}) [{count_str}]❯ ")
    }

    /// Render the prompt with conversation context.
    #[must_use]
    pub fn render_in_conversation(
        &self,
        output: &Output,
        mode: SearchMode,
        conv_id: &str,
    ) -> String {
        let snippet = conv_id.get(..8.min(conv_id.len())).unwrap_or(conv_id);
        if !output.is_styled() {
            return format!("xf ({mode}) [dm:{snippet}]> ");
        }

        format!("xf ({mode}) [dm:{snippet}]❯ ")
    }
}

// =============================================================================
// History Entry and Display
// =============================================================================

/// A single entry in the REPL search history.
#[derive(Clone, Debug)]
pub struct HistoryEntry {
    /// The search query
    pub query: String,
    /// When the search was executed
    pub timestamp: DateTime<Utc>,
    /// Number of results returned
    pub result_count: usize,
    /// Search duration in milliseconds
    pub duration_ms: f64,
}

/// REPL history display renderer.
#[derive(Clone, Debug)]
pub struct ReplHistory {
    entries: Vec<HistoryEntry>,
    theme: Theme,
}

impl ReplHistory {
    /// Create a new history display with entries and theme.
    #[must_use]
    pub fn new(entries: &[HistoryEntry], theme: &Theme) -> Self {
        Self {
            entries: entries.to_vec(),
            theme: theme.clone(),
        }
    }

    /// Render the history display.
    pub fn render(&self, output: &Output) {
        if self.entries.is_empty() {
            if output.is_styled() {
                output.print(&self.theme.format_muted("No search history"));
            } else {
                println!("No search history");
            }
            return;
        }

        if !output.is_styled() {
            println!("# | Query | Results | Time");
            println!("--|-------|---------|-----");
            for (i, entry) in self.entries.iter().enumerate() {
                println!(
                    "{}: {} ({} results, {:.1}ms)",
                    i + 1,
                    entry.query,
                    entry.result_count,
                    entry.duration_ms
                );
            }
            return;
        }

        // Styled output using rich_rust Table if available
        #[cfg(feature = "rich")]
        {
            use rich_rust::prelude::*;

            let mut table = Table::new().title("📜 Search History");

            table = table
                .with_column(Column::new("#").width(4))
                .with_column(Column::new("Query"))
                .with_column(
                    Column::new("Results")
                        .justify(JustifyMethod::Right)
                        .width(8),
                )
                .with_column(Column::new("Time").justify(JustifyMethod::Right).width(10));

            for (i, entry) in self.entries.iter().enumerate() {
                let num = (i + 1).to_string();
                let results = entry.result_count.to_string();
                let time = format!("{:.1}ms", entry.duration_ms);
                table.add_row_cells([
                    num.as_str(),
                    entry.query.as_str(),
                    results.as_str(),
                    time.as_str(),
                ]);
            }

            output.print_renderable(&table);
        }

        // Fallback: simple styled output using colored crate
        #[cfg(not(feature = "rich"))]
        {
            println!("{}", "📜 Search History".bold().cyan());
            println!("{}", "─".repeat(60).dimmed());
            println!(
                "{:>4} {} {:>8} {:>10}",
                "#".dimmed(),
                "Query".dimmed(),
                "Results".dimmed(),
                "Time".dimmed()
            );
            for (i, entry) in self.entries.iter().enumerate() {
                let query_display = if entry.query.len() > 40 {
                    format!("{}...", &entry.query[..37])
                } else {
                    entry.query.clone()
                };
                println!(
                    "{:>4} {} {:>8} {:>10}",
                    (i + 1).to_string().cyan(),
                    query_display,
                    entry.result_count.to_string().green(),
                    format!("{:.1}ms", entry.duration_ms).dimmed()
                );
            }
        }
    }
}

// =============================================================================
// Status Line
// =============================================================================

/// Status line display for the REPL showing archive and index info.
#[derive(Clone, Debug)]
pub struct ReplStatusLine {
    archive_path: PathBuf,
    doc_count: usize,
    index_status: IndexStatus,
    theme: Theme,
}

impl ReplStatusLine {
    /// Create a new status line.
    #[must_use]
    pub fn new(
        archive_path: PathBuf,
        doc_count: usize,
        index_status: IndexStatus,
        theme: &Theme,
    ) -> Self {
        Self {
            archive_path,
            doc_count,
            index_status,
            theme: theme.clone(),
        }
    }

    /// Access the theme configured for this status line.
    #[must_use]
    pub const fn theme(&self) -> &Theme {
        &self.theme
    }

    /// Render the status line as a string.
    #[must_use]
    pub fn render(&self, output: &Output) -> String {
        let archive_name = self
            .archive_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy();

        if !output.is_styled() || self.theme.primary.is_empty() {
            return format!(
                "Archive: {} | {} docs | Index: {}",
                archive_name,
                self.doc_count,
                self.index_status.label()
            );
        }

        let status_icon = match self.index_status {
            IndexStatus::Ready => "●".green().to_string(),
            IndexStatus::Stale => "●".yellow().to_string(),
            IndexStatus::Missing => "●".red().to_string(),
        };

        format!(
            "{} {} | {} docs",
            status_icon,
            archive_name.dimmed(),
            format_number_usize(self.doc_count).cyan()
        )
    }
}

// =============================================================================
// Help Display
// =============================================================================

/// Render styled help for REPL commands.
pub fn render_repl_help(output: &Output) {
    if !output.is_styled() {
        println!("REPL Commands:");
        println!("  :help       - Show this help");
        println!("  :mode MODE  - Switch mode (hybrid|lexical|semantic|two-tier)");
        println!("  :history    - Show search history");
        println!("  :status     - Show archive and index status");
        println!("  :clear      - Clear screen");
        println!("  :limit N    - Set results per page");
        println!("  :type TYPE  - Filter by type (tweet|like|dm|grok|bookmark)");
        println!("  :conversation ID|all - Search one DM conversation or Grok chat");
        println!("  :sender ID|all - Search an exact DM sender or Grok role");
        println!("  :participant ID|all - Search rooms that include this account");
        println!("  :quit       - Exit REPL");
        println!();
        println!("Search Commands:");
        println!("  search <query>  - Search indexed content (s)");
        println!("  list [target]   - List tweets, likes, dms, etc (l)");
        println!("  refine <filter> - Filter current results (r)");
        println!("  more            - Show next page of results (m)");
        println!("  show <number>   - Show full result details");
        println!("  context [n]     - Read a DM conversation, Grok chat, or tweet thread");
        println!("  export [format] - Export results as json/csv (e)");
        println!("  stats           - Show archive statistics");
        return;
    }

    // Styled output
    #[cfg(feature = "rich")]
    {
        use rich_rust::prelude::*;

        let mut table = Table::new().title("🔧 REPL Commands");

        table = table
            .with_column(Column::new("Command").style(Style::new().bold()))
            .with_column(Column::new("Description"));

        let commands = [
            (":help", "Show this help message"),
            (
                ":mode <mode>",
                "Switch search mode (hybrid|lexical|semantic|two-tier)",
            ),
            (
                "context [n]",
                "Read a DM conversation, Grok chat, or tweet thread",
            ),
            (":history", "Show search history"),
            (":status", "Show archive and index status"),
            (":clear", "Clear screen"),
            (":limit <n>", "Set results per page"),
            (":conversation <id|all>", "Filter DMs or Grok by conversation"),
            (":sender <id|all>", "Filter DMs or Grok by exact sender"),
            (":participant <id|all>", "Filter rooms by exact participant ID"),
            (
                ":type <type>",
                "Filter by doc type (tweet|like|dm|grok|bookmark)",
            ),
            (":quit", "Exit REPL"),
        ];

        for (cmd, desc) in commands {
            table.add_row_cells(<[&str; 2]>::from((cmd, desc)));
        }

        output.print_renderable(&table);
    }

    // Fallback: colored crate styling
    #[cfg(not(feature = "rich"))]
    {
        println!("{}", "🔧 REPL Commands".bold().cyan());
        println!("{}", "─".repeat(60).dimmed());
        let commands = [
            (":help", "Show this help message"),
            (
                ":mode <mode>",
                "Switch search mode (hybrid|lexical|semantic|two-tier)",
            ),
            (
                "context [n]",
                "Read a DM conversation, Grok chat, or tweet thread",
            ),
            (":history", "Show search history"),
            (":status", "Show archive and index status"),
            (":clear", "Clear screen"),
            (":limit <n>", "Set results per page"),
            (":conversation <id|all>", "Filter DMs or Grok by conversation"),
            (":sender <id|all>", "Filter DMs or Grok by exact sender"),
            (":participant <id|all>", "Filter rooms by exact participant ID"),
            (
                ":type <type>",
                "Filter by doc type (tweet|like|dm|grok|bookmark)",
            ),
            (":quit", "Exit REPL"),
        ];

        for (cmd, desc) in commands {
            println!("  {} {}", cmd.cyan().bold(), desc.dimmed());
        }
    }
}

/// Clear the terminal screen.
pub fn clear_screen(output: &Output) {
    if output.stdout_is_tty() {
        print!("\x1B[2J\x1B[1;1H");
        std::io::stdout().flush().ok();
    }
}

/// Configuration for the REPL session.
#[derive(Debug, Clone)]
pub struct ReplConfig {
    /// Custom prompt string
    pub prompt: String,
    /// Number of results per page
    pub page_size: usize,
    /// Disable history file
    pub no_history: bool,
    /// Path to history file (None = use default `~/.xf_history`)
    pub history_file: Option<PathBuf>,
    /// Path to index directory (for mmap vector index loading)
    pub index_path: Option<PathBuf>,
}

impl Default for ReplConfig {
    fn default() -> Self {
        Self {
            prompt: "xf> ".to_string(),
            page_size: 10,
            no_history: false,
            history_file: None,
            index_path: None,
        }
    }
}

/// REPL session state.
pub struct ReplSession {
    storage: Storage,
    search: Option<SearchEngine>,
    index_path: Option<PathBuf>,
    vector_index: Option<crate::vector::VectorIndex>,
    embedder: Option<crate::embedder_resolution::QueryInference>,
    query_model: Option<String>,
    query_dimensions: Option<usize>,
    prefer_daemon: bool,
    require_daemon: bool,
    reranker: Option<crate::rerank_step::QueryReranker>,
    fuzzy: bool,
    min_score: f32,
    semantic_identity: Option<(String, Option<String>)>,
    two_tier_config: crate::config::TwoTierConfig,
    quality_refiner: crate::quality_deadline::QualityRefiner,
    quality_cache: std::sync::Arc<std::sync::Mutex<crate::embedder_resolution::QualityQueryCache>>,
    in_pipeline: bool,
    search_mode: SearchMode,
    type_filter: Option<crate::search::DocType>,
    conversation_filter: Option<String>,
    sender_filter: Option<String>,
    participant_filter: Option<String>,
    history_entries: Vec<HistoryEntry>,
    last_results: Vec<SearchResult>,
    last_query: Option<String>,
    result_generation: Option<String>,
    result_dates_from_index: bool,
    history_path: Option<PathBuf>,
    prompt_context: PromptContext,
    /// Current offset for pagination
    current_offset: usize,
    /// End of the last displayed page, independent of the next page's size.
    next_offset: usize,
    /// Page size for results
    page_size: usize,
    /// Custom prompt string
    prompt_str: String,
    /// Last selected result index (for $_)
    last_selected: Option<usize>,
    /// Named variables (for $name)
    named_vars: HashMap<String, String>,
}

/// One archive membership snapshot shared by lexical, fast and quality retrieval.
struct SearchScope {
    doc_type: Option<crate::search::DocType>,
    message_ids: Option<Arc<HashSet<String>>>,
}

impl SearchScope {
    fn doc_types(&self) -> Option<&[crate::search::DocType]> {
        self.doc_type.as_ref().map(std::slice::from_ref)
    }

    fn limit(&self, available: usize) -> usize {
        self.message_ids
            .as_ref()
            .map_or(available, |ids| ids.len().min(available))
    }
}

#[derive(Default)]
enum PromptContext {
    #[default]
    Normal,
    WithResults(usize),
    InConversation(String),
}

#[derive(Debug, Clone, Copy)]
enum DmFilter {
    Conversation,
    Sender,
    Participant,
}

impl DmFilter {
    fn name(self) -> &'static str {
        match self {
            Self::Conversation => "conversation",
            Self::Sender => "sender",
            Self::Participant => "participant",
        }
    }
}

#[derive(Debug)]
enum Command {
    Search {
        query: String,
    },
    List {
        target: ListTarget,
        participant: Option<String>,
    },
    Refine {
        filter: String,
    },
    More,
    Show {
        index: usize,
    },
    Context {
        index: Option<usize>,
    },
    Export {
        format: ExportFormat,
    },
    Stats,
    Help {
        command: Option<String>,
    },
    Set {
        name: String,
        value: String,
    },
    Mode {
        mode: SearchMode,
    },
    History,
    Clear,
    Status,
    Limit {
        limit: usize,
    },
    TypeFilter {
        doc_type: Option<crate::search::DocType>,
    },
    DmFilter {
        filter: DmFilter,
        id: Option<String>,
    },
    Quit,
}

#[derive(Debug, Clone, Copy)]
enum ListTarget {
    Tweets,
    Likes,
    Bookmarks,
    Dms,
    Grok,
    Conversations,
    Followers,
    Following,
    Blocks,
    Mutes,
}

#[derive(Debug, Clone, Copy)]
enum ExportFormat {
    Json,
    Jsonl,
    Csv,
    Toon,
}

/// Filters on the cached result set, using the same flags as one-shot search.
#[derive(clap::Parser, Debug)]
#[command(no_binary_name = true, disable_help_flag = true)]
struct RefineArgs {
    /// Optional case-insensitive text substring.
    text: Vec<String>,
    #[arg(long, value_name = "ID", value_parser = clap::builder::NonEmptyStringValueParser::new())]
    conversation: Option<String>,
    #[arg(long, value_name = "ID", value_parser = clap::builder::NonEmptyStringValueParser::new())]
    sender: Option<String>,
    #[arg(long, value_name = "ID", value_parser = clap::builder::NonEmptyStringValueParser::new())]
    participant: Option<String>,
    #[arg(long, short = 't', value_delimiter = ',')]
    types: Option<Vec<crate::SearchType>>,
    #[arg(long)]
    since: Option<String>,
    #[arg(long)]
    until: Option<String>,
    #[arg(long, conflicts_with = "no_replies")]
    replies_only: bool,
    #[arg(long, conflicts_with = "replies_only")]
    no_replies: bool,
    #[command(flatten)]
    tweet_filters: crate::tweet_filters::TweetFilters,
}

impl RefineArgs {
    fn has_message_filter(&self) -> bool {
        self.conversation.is_some() || self.sender.is_some() || self.participant.is_some()
    }

    fn date_bounds(&self) -> Result<(Option<DateTime<Utc>>, Option<DateTime<Utc>>)> {
        let parse_date = |value: Option<&str>, end, flag| {
            value
                .map(|value| {
                    crate::date_parser::parse_date_flexible(value, end)
                        .with_context(|| format!("Invalid {flag} date '{value}'"))
                })
                .transpose()
        };
        // Validate everything before mutating the session's cached results.
        let since = parse_date(self.since.as_deref(), false, "--since")?;
        let until = parse_date(self.until.as_deref(), true, "--until")?;
        anyhow::ensure!(
            since.zip(until).is_none_or(|(start, end)| start <= end),
            "--since must be before or equal to --until"
        );
        Ok((since, until))
    }

    fn apply(
        self,
        results: &mut Vec<SearchResult>,
        since: Option<DateTime<Utc>>,
        until: Option<DateTime<Utc>>,
        participant_rooms: Option<&HashSet<String>>,
        tweet_ids: Option<&HashSet<String>>,
    ) {
        if let Some(ids) = tweet_ids {
            results.retain(|row| {
                row.result_type == crate::SearchResultType::Tweet && ids.contains(&row.id)
            });
        }
        if self.has_message_filter() {
            let (kind, room_key, sender_key) =
                if self.types.as_deref() == Some(&[crate::SearchType::Grok][..]) {
                    (crate::SearchResultType::GrokMessage, "chat_id", "sender")
                } else {
                    (crate::SearchResultType::DirectMessage, "conversation_id", "sender_id")
                };
            results.retain(|row| {
                let room = row.metadata[room_key].as_str();
                row.result_type == kind
                    && self
                        .conversation
                        .as_deref()
                        .is_none_or(|id| room == Some(id))
                    && self
                        .sender
                        .as_deref()
                        .is_none_or(|id| row.metadata[sender_key].as_str() == Some(id))
                    && participant_rooms.is_none_or(|rooms| room.is_some_and(|id| rooms.contains(id)))
            });
        }
        crate::search_results::apply_search_filters(
            results,
            since,
            until,
            self.replies_only,
            self.no_replies,
        );
        if let Some(types) = self.types {
            if !types.contains(&crate::SearchType::All) {
                results.retain(|result| {
                    types.iter().any(|kind| {
                        matches!(
                            (kind, result.result_type),
                            (crate::SearchType::Tweet, crate::SearchResultType::Tweet)
                                | (crate::SearchType::Like, crate::SearchResultType::Like)
                                | (
                                    crate::SearchType::Dm,
                                    crate::SearchResultType::DirectMessage
                                )
                                | (
                                    crate::SearchType::Grok,
                                    crate::SearchResultType::GrokMessage
                                )
                                | (
                                    crate::SearchType::Bookmark,
                                    crate::SearchResultType::Bookmark
                                )
                        )
                    })
                });
            }
        }
        let text = self.text.join(" ").to_lowercase();
        if !text.is_empty() {
            results.retain(|result| result.text.to_lowercase().contains(&text));
        }
    }
}

/// Split a pipeline while preserving quoted queries and escaped literal pipes.
fn split_pipeline(input: &str) -> Result<Vec<&str>> {
    let mut segments = Vec::new();
    let mut start = 0;
    let mut quote = None;
    let mut escaped = false;
    let mut previous = None;
    for (index, ch) in input.char_indices() {
        if escaped {
            escaped = false;
        } else if ch == '\\' && quote != Some('\'') {
            escaped = true;
        } else if quote == Some(ch) {
            quote = None;
        } else if quote.is_none() {
            if ch == '"'
                || (ch == '\'' && previous.is_none_or(|c: char| c.is_whitespace() || c == '='))
            {
                quote = Some(ch);
            } else if ch == '|' {
                segments.push(input[start..index].trim());
                start = index + ch.len_utf8();
            }
        }
        previous = Some(ch);
    }
    anyhow::ensure!(quote.is_none(), "Unclosed quote in command");
    anyhow::ensure!(!escaped, "Incomplete escape at end of command");
    segments.push(input[start..].trim());
    Ok(segments)
}

/// Tokenize refinement flags without involving a shell or expanding input.
fn refine_tokens(input: &str) -> Result<Vec<String>> {
    let mut tokens = Vec::new();
    let mut token = String::new();
    let mut started = false;
    let mut quote = None;
    let mut escaped = false;
    for ch in input.chars() {
        if escaped {
            token.push(ch);
            escaped = false;
        } else if ch == '\\' && quote != Some('\'') {
            escaped = true;
            started = true;
        } else if quote == Some(ch) {
            quote = None;
        } else if quote.is_none()
            && (ch == '"' || (ch == '\'' && (!started || token.ends_with('='))))
        {
            quote = Some(ch);
            started = true;
        } else if ch.is_whitespace() && quote.is_none() {
            if started {
                tokens.push(std::mem::take(&mut token));
                started = false;
            }
        } else {
            token.push(ch);
            started = true;
        }
    }
    anyhow::ensure!(quote.is_none(), "Unclosed quote in refinement");
    anyhow::ensure!(!escaped, "Incomplete escape at end of refinement");
    if started {
        tokens.push(token);
    }
    Ok(tokens)
}

// =============================================================================
// Tab Completion
// =============================================================================

/// Commands available in the REPL for completion.
const COMMANDS: &[&str] = &[
    "search",
    "s",
    "list",
    "l",
    "refine",
    "r",
    "more",
    "m",
    "show",
    "context",
    "export",
    "e",
    "stats",
    "set",
    "mode",
    ":mode",
    "history",
    ":history",
    "clear",
    ":clear",
    "status",
    ":status",
    "limit",
    ":limit",
    "type",
    ":type",
    "conversation",
    ":conversation",
    "sender",
    ":sender",
    "participant",
    ":participant",
    "help",
    ":help",
    "h",
    "?",
    "quit",
    ":quit",
    "exit",
    "q",
];

/// List targets for completion.
const LIST_TARGETS: &[&str] = &[
    "tweets",
    "likes",
    "favorites",
    "bookmarks",
    "bookmark",
    "dms",
    "dm",
    "messages",
    "grok",
    "conversations",
    "convos",
    "followers",
    "following",
    "blocks",
    "blocked",
    "mutes",
    "muted",
];

/// Export formats for completion.
const EXPORT_FORMATS: &[&str] = &["json", "jsonl", "csv", "toon"];

const SEARCH_MODES: &[&str] = &["hybrid", "lexical", "semantic", "two-tier"];

/// Tab completion helper for xf REPL.
#[derive(Default)]
struct XfCompleter;

impl XfCompleter {
    /// Determine completion context from the input line and cursor position.
    fn get_completions(&self, line: &str, pos: usize) -> Vec<Pair> {
        let line_to_cursor = &line[..pos];
        trace!(line = %line_to_cursor, pos, "Computing completions");

        // Check if cursor is inside quotes - don't complete
        if self.is_inside_quotes(line_to_cursor) {
            trace!("Inside quotes, no completions");
            return Vec::new();
        }

        let parts: Vec<&str> = line_to_cursor.split_whitespace().collect();

        if parts.is_empty() || (parts.len() == 1 && !line_to_cursor.ends_with(' ')) {
            // Complete command
            let prefix = parts.first().copied().unwrap_or("");
            return self.complete_command(prefix);
        }

        let command = parts[0].to_lowercase();

        // If we just finished typing a command (ends with space), suggest next token
        if line_to_cursor.ends_with(' ') {
            return self.complete_after_command(&command, &parts[1..]);
        }

        // Complete partial token
        let partial = parts.last().copied().unwrap_or("");
        self.complete_partial(&command, partial, &parts[1..parts.len().saturating_sub(1)])
    }

    /// Check if cursor position is inside a quoted string.
    #[allow(clippy::unused_self)]
    fn is_inside_quotes(&self, text: &str) -> bool {
        let mut in_single = false;
        let mut in_double = false;
        let mut prev_char = ' ';

        for c in text.chars() {
            if c == '\'' && prev_char != '\\' && !in_double {
                in_single = !in_single;
            } else if c == '"' && prev_char != '\\' && !in_single {
                in_double = !in_double;
            }
            prev_char = c;
        }

        in_single || in_double
    }

    /// Complete a command name.
    #[allow(clippy::unused_self)]
    fn complete_command(&self, prefix: &str) -> Vec<Pair> {
        let prefix_lower = prefix.to_lowercase();
        let mut completions: Vec<Pair> = COMMANDS
            .iter()
            .filter(|cmd| cmd.starts_with(&prefix_lower))
            .map(|cmd| Pair {
                display: (*cmd).to_string(),
                replacement: (*cmd).to_string(),
            })
            .collect();

        completions.sort_by(|a, b| a.display.cmp(&b.display));
        completions.dedup_by(|a, b| a.display == b.display);

        debug!(count = completions.len(), "Command completions");
        completions
    }

    /// Complete after a command has been typed.
    fn complete_after_command(&self, command: &str, args: &[&str]) -> Vec<Pair> {
        match command {
            "list" | "l" if args.is_empty() => self.complete_list_targets(""),
            "export" | "e" if args.is_empty() => self.complete_export_formats(""),
            "mode" | ":mode" if args.is_empty() => self.complete_search_modes(""),
            "help" | "h" | "?" if args.is_empty() => self.complete_help_topics(""),
            _ => Vec::new(),
        }
    }

    /// Complete a partial token based on command context.
    fn complete_partial(&self, command: &str, partial: &str, prior_args: &[&str]) -> Vec<Pair> {
        match command {
            "list" | "l" => self.complete_list_targets(partial),
            "export" | "e" => self.complete_export_formats(partial),
            "mode" | ":mode" if prior_args.is_empty() => self.complete_search_modes(partial),
            "help" | "h" | "?" => self.complete_help_topics(partial),
            _ => Vec::new(),
        }
    }

    /// Complete list targets.
    #[allow(clippy::unused_self)]
    fn complete_list_targets(&self, prefix: &str) -> Vec<Pair> {
        let prefix_lower = prefix.to_lowercase();
        let mut completions: Vec<Pair> = LIST_TARGETS
            .iter()
            .filter(|t| t.starts_with(&prefix_lower))
            .map(|t| Pair {
                display: (*t).to_string(),
                replacement: (*t).to_string(),
            })
            .collect();

        completions.sort_by(|a, b| a.display.cmp(&b.display));
        completions.dedup_by(|a, b| a.display == b.display);
        completions
    }

    /// Complete export formats.
    #[allow(clippy::unused_self)]
    fn complete_export_formats(&self, prefix: &str) -> Vec<Pair> {
        let prefix_lower = prefix.to_lowercase();
        EXPORT_FORMATS
            .iter()
            .filter(|f| f.starts_with(&prefix_lower))
            .map(|f| Pair {
                display: (*f).to_string(),
                replacement: (*f).to_string(),
            })
            .collect()
    }

    /// Complete search modes.
    #[allow(clippy::unused_self)]
    fn complete_search_modes(&self, prefix: &str) -> Vec<Pair> {
        let prefix_lower = prefix.to_lowercase();
        SEARCH_MODES
            .iter()
            .filter(|mode| mode.starts_with(&prefix_lower))
            .map(|mode| Pair {
                display: (*mode).to_string(),
                replacement: (*mode).to_string(),
            })
            .collect()
    }

    /// Complete help topics (command names).
    #[allow(clippy::unused_self)]
    fn complete_help_topics(&self, prefix: &str) -> Vec<Pair> {
        let prefix_lower = prefix.to_lowercase();
        // Only primary commands, not aliases
        let topics = [
            "search",
            "list",
            "refine",
            "more",
            "show",
            "context",
            "conversation",
            "export",
            "stats",
            "quit",
        ];
        topics
            .iter()
            .filter(|t| t.starts_with(&prefix_lower))
            .map(|t| Pair {
                display: (*t).to_string(),
                replacement: (*t).to_string(),
            })
            .collect()
    }
}

impl Completer for XfCompleter {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &rustyline::Context<'_>,
    ) -> std::result::Result<(usize, Vec<Pair>), ReadlineError> {
        let completions = self.get_completions(line, pos);

        // Find the start of the word being completed
        let line_to_cursor = &line[..pos];
        let word_start = line_to_cursor
            .rfind(|c: char| c.is_whitespace())
            .map_or(0, |i| i + 1);

        Ok((word_start, completions))
    }
}

impl Hinter for XfCompleter {
    type Hint = String;

    fn hint(&self, _line: &str, _pos: usize, _ctx: &rustyline::Context<'_>) -> Option<String> {
        // No hints for now - could add command suggestions later
        None
    }
}

impl Highlighter for XfCompleter {
    fn highlight<'l>(&self, line: &'l str, _pos: usize) -> Cow<'l, str> {
        Cow::Borrowed(line)
    }

    fn highlight_char(
        &self,
        _line: &str,
        _pos: usize,
        _kind: rustyline::highlight::CmdKind,
    ) -> bool {
        false
    }
}

impl Validator for XfCompleter {}

impl Helper for XfCompleter {}

/// Run the REPL session.
///
/// # Errors
///
/// Returns an error if readline setup, history persistence, or command execution fails.
pub fn run(storage: Storage, search: Option<SearchEngine>, repl_config: ReplConfig) -> Result<()> {
    run_with_daemon(storage, search, repl_config, None)
}

/// Run the shell with a command-line daemon override. An explicit `true`
/// requires daemon inference, `false` uses local inference, and `None` uses
/// the configured preference with local fallback.
///
/// # Errors
///
/// Returns an error on session setup, history persistence, or command execution.
pub fn run_with_daemon(
    storage: Storage,
    search: Option<SearchEngine>,
    repl_config: ReplConfig,
    daemon: Option<bool>,
) -> Result<()> {
    anyhow::ensure!(
        repl_config.page_size > 0,
        "Page size must be greater than 0."
    );
    let rl_config = Config::builder()
        .history_ignore_space(true)
        .history_ignore_dups(true)?
        .completion_type(CompletionType::List)
        .edit_mode(EditMode::Emacs)
        .build();

    let mut rl: Editor<XfCompleter, DefaultHistory> = Editor::with_config(rl_config)?;
    rl.set_helper(Some(XfCompleter));

    // Determine history path
    let history_path = if repl_config.no_history {
        None
    } else {
        Some(repl_config.history_file.unwrap_or_else(|| {
            dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".xf_history")
        }))
    };

    debug!(
        prompt = %repl_config.prompt,
        page_size = repl_config.page_size,
        history_path = ?history_path,
        "REPL configuration"
    );

    let config = crate::config::Config::load();
    let reranker = crate::rerank_step::QueryReranker::configured(&config.semantic, false, None, None);
    let mut session = ReplSession {
        storage,
        search,
        index_path: repl_config.index_path,
        vector_index: None,
        embedder: None,
        query_model: config.semantic.model,
        query_dimensions: config.semantic.dimensions,
        prefer_daemon: daemon.unwrap_or(config.semantic.daemon),
        require_daemon: daemon == Some(true),
        reranker,
        fuzzy: config.search.fuzzy,
        min_score: config.search.min_score,
        semantic_identity: None,
        two_tier_config: config.semantic.two_tier,
        quality_refiner: crate::quality_deadline::QualityRefiner::default(),
        quality_cache: std::sync::Arc::default(),
        in_pipeline: false,
        search_mode: SearchMode::Hybrid,
        type_filter: None,
        conversation_filter: None,
        sender_filter: None,
        participant_filter: None,
        history_entries: Vec::new(),
        last_results: Vec::new(),
        last_query: None,
        result_generation: None,
        result_dates_from_index: false,
        history_path,
        prompt_context: PromptContext::Normal,
        current_offset: 0,
        next_offset: 0,
        page_size: repl_config.page_size,
        prompt_str: repl_config.prompt,
        last_selected: None,
        named_vars: HashMap::new(),
    };

    // Load history if enabled
    if let Some(ref path) = session.history_path {
        let _ = rl.load_history(path);
    }

    info!("Starting xf REPL session");
    print_startup_banner(&session.storage);

    loop {
        let prompt = session.format_prompt();
        match rl.readline(&prompt) {
            Ok(line) => {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }

                if !matches!(line, "quit" | ":quit" | "exit" | "q") {
                    rl.add_history_entry(line)?;
                }

                debug!(command = %line, "REPL command");
                match session.execute(line) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(e) => {
                        warn!(error = %e, "REPL command failed");
                        eprintln!("{}: {e:#}", "Error".red());
                    }
                }
            }
            Err(ReadlineError::Interrupted) => {
                println!("^C");
            }
            Err(ReadlineError::Eof) => {
                println!();
                break;
            }
            Err(e) => {
                return Err(anyhow::anyhow!(e)).context("Readline failed");
            }
        }
    }

    // Save history if enabled
    if let Some(ref path) = session.history_path {
        rl.save_history(path)?;
    }
    info!("Ended xf REPL session");
    println!("{}", "Session ended.".dimmed());
    Ok(())
}

impl ReplSession {
    fn format_prompt(&self) -> String {
        let mut prompt = self.format_context_prompt();
        if let Some(id) = &self.participant_filter {
            prompt = format!("[participant {id:?}] {prompt}");
        }
        if let Some(id) = &self.sender_filter {
            prompt = format!("[sender {id:?}] {prompt}");
        }
        if let Some(id) = &self.conversation_filter {
            prompt = format!("[conversation {id:?}] {prompt}");
        }
        prompt
    }

    fn format_context_prompt(&self) -> String {
        if self.prompt_str == "xf> " {
            let output = Output::new_tty();
            let theme = Theme::for_terminal();
            let prompt = ReplPrompt::new(&theme);
            return match &self.prompt_context {
                PromptContext::Normal => prompt.render(&output, self.search_mode),
                PromptContext::WithResults(n) => {
                    prompt.render_with_results(&output, self.search_mode, *n)
                }
                PromptContext::InConversation(id) => {
                    prompt.render_in_conversation(&output, self.search_mode, id)
                }
            };
        }
        // Extract the base prompt (without trailing "> " if present)
        let base = self.prompt_str.trim_end_matches("> ").trim_end_matches('>');
        match &self.prompt_context {
            PromptContext::Normal => self.prompt_str.clone(),
            PromptContext::WithResults(n) => {
                let count = format_number_usize(*n);
                format!("{base} [{count}]> ")
            }
            PromptContext::InConversation(id) => {
                let snippet = id.get(..8.min(id.len())).unwrap_or(id);
                format!("{base} [dm:{snippet}]> ")
            }
        }
    }

    /// Execute a command line, handling pipes and variable substitution.
    fn execute(&mut self, input: &str) -> Result<bool> {
        let pipe_segments = split_pipeline(input)?;
        let previous_pipeline = self.in_pipeline;
        self.in_pipeline |= pipe_segments.iter().filter(|part| !part.is_empty()).count() > 1;
        let result = (|| {
            for segment in pipe_segments {
                if segment.is_empty() {
                    continue;
                }

                // An assignment names its target; it must not read the old
                // value of that target before parsing `set $name value`.
                if segment.split_whitespace().next() == Some("set") {
                    let Command::Set { name, value } = parse_command(segment)? else {
                        unreachable!("set commands parse as assignments")
                    };
                    let value = self.substitute_vars(&value);
                    self.run_set(&name, &value);
                    continue;
                }

                // Substitute variables in the segment
                let substituted = self.substitute_vars(segment);
                debug!(original = %segment, substituted = %substituted, "Variable substitution");

                // Parse and execute
                if !self.execute_single(&substituted)? {
                    return Ok(false);
                }
            }
            Ok(true)
        })();
        self.in_pipeline = previous_pipeline;
        result
    }

    /// Execute a single command (after variable substitution).
    fn execute_single(&mut self, input: &str) -> Result<bool> {
        let command = parse_command(input)?;
        match command {
            Command::Search { query } => {
                self.run_search(&query)?;
            }
            Command::List { target, participant } => {
                self.run_list(target, participant.as_deref())?;
            }
            Command::Refine { filter } => {
                self.run_refine(&filter)?;
            }
            Command::More => {
                self.run_more()?;
            }
            Command::Show { index } => {
                self.run_show(index)?;
            }
            Command::Context { index } => {
                self.run_context(index, &mut std::io::stdout().lock())?;
            }
            Command::Export { format } => {
                self.run_export(format)?;
            }
            Command::Stats => {
                self.run_stats()?;
            }
            Command::Help { command } => {
                if command.is_none() {
                    let output = Output::new_tty();
                    render_repl_help(&output);
                } else {
                    print_help(command.as_deref());
                }
            }
            Command::Set { name, value } => {
                self.run_set(&name, &value);
            }
            Command::Mode { mode } => {
                self.search_mode = mode;
                println!("Search mode set to {}", mode.to_string().cyan().bold());
            }
            Command::History => {
                let output = Output::new_tty();
                let theme = Theme::for_terminal();
                let hist = ReplHistory::new(&self.history_entries, &theme);
                hist.render(&output);
            }
            Command::Clear => {
                let output = Output::new_tty();
                clear_screen(&output);
            }
            Command::Status => {
                let index_current = self.refresh_lexical_index()?;
                let output = Output::new_tty();
                let theme = Theme::for_terminal();
                let archive_name = self.storage.get_archive_info().ok().flatten().map_or_else(
                    || PathBuf::from("archive"),
                    |info| PathBuf::from(format!("@{}", info.username)),
                );
                let doc_count = self.search.as_ref().filter(|_| index_current).map_or_else(
                    || {
                        self.storage.get_stats().map_or(0, |s| {
                            usize::try_from(
                                s.tweets_count
                                    + s.likes_count
                                    + s.dms_count
                                    + s.grok_messages_count
                                    + s.bookmarks_count,
                            )
                            .unwrap_or(0)
                        })
                    },
                    |se| usize::try_from(se.doc_count()).unwrap_or(0),
                );
                let index_status = if index_current {
                    IndexStatus::Ready
                } else if self.search.is_some() {
                    IndexStatus::Stale
                } else {
                    IndexStatus::Missing
                };
                let status_line =
                    ReplStatusLine::new(archive_name, doc_count, index_status, &theme);
                output.print(&status_line.render(&output));
                if let Some(id) = &self.conversation_filter {
                    println!("Search conversation: {id:?}");
                }
                if let Some(id) = &self.sender_filter {
                    println!("Search sender: {id:?}");
                }
                if let Some(id) = &self.participant_filter {
                    println!("Search participant: {id:?}");
                }
            }
            Command::Limit { limit } => {
                if limit == 0 {
                    anyhow::bail!("Limit must be greater than 0.");
                }
                self.page_size = limit;
                println!(
                    "Results per page set to {}",
                    format_number_usize(limit).cyan().bold()
                );
            }
            Command::DmFilter { filter, id } => {
                let name = filter.name();
                let grok = self.type_filter == Some(crate::search::DocType::GrokMessage);
                anyhow::ensure!(
                    id.is_none()
                        || self
                            .type_filter
                            .is_none_or(|t| matches!(t, crate::search::DocType::DirectMessage | crate::search::DocType::GrokMessage)),
                    "Use ':type dm' or ':type grok' before setting a {name} filter."
                );
                anyhow::ensure!(
                    id.is_none() || !grok || !matches!(filter, DmFilter::Participant),
                    "Participant filters only support DMs; clear the Grok filters and use ':type dm'."
                );
                let selected = match filter {
                    DmFilter::Conversation => &mut self.conversation_filter,
                    DmFilter::Sender => &mut self.sender_filter,
                    DmFilter::Participant => &mut self.participant_filter,
                };
                if *selected != id {
                    *selected = id;
                    self.last_results.clear();
                    self.last_selected = None;
                    self.last_query = None;
                    self.result_generation = None;
                    self.current_offset = 0;
                    self.next_offset = 0;
                    self.prompt_context = PromptContext::Normal;
                }
                let kind = if grok { "Grok" } else { "DM" };
                match selected {
                    Some(id) => println!("{kind} {name} filter set to {id:?}"),
                    None => println!("{kind} {name} filter cleared"),
                }
            }
            Command::TypeFilter { doc_type } => {
                let scoped = self.conversation_filter.is_some() || self.sender_filter.is_some()
                    || self.participant_filter.is_some();
                let grok = self.type_filter == Some(crate::search::DocType::GrokMessage);
                anyhow::ensure!(
                    !scoped || if grok {
                        doc_type == Some(crate::search::DocType::GrokMessage)
                    } else {
                        doc_type.is_none_or(|t| t == crate::search::DocType::DirectMessage)
                    },
                    "Clear the active message filters with ':conversation all', ':sender all', or ':participant all' before searching another document type."
                );
                self.type_filter = doc_type;
                match doc_type {
                    Some(dt) => println!("Type filter set to {}", dt.as_str().cyan().bold()),
                    None if scoped => println!("Searching DMs matching the active filters"),
                    None => println!("Type filter cleared (searching all types)"),
                }
            }
            Command::Quit => return Ok(false),
        }
        Ok(true)
    }

    /// Substitute variables in input text.
    ///
    /// Supports:
    /// - `$1`, `$2`, ... = Nth result ID (1-indexed)
    /// - `$_` = last selected result ID
    /// - `$*` = all result IDs (space-separated)
    /// - `$name` = named variable value
    ///
    /// Single-quoted spans and escaped dollars are literal. Other quotes and
    /// escapes stay intact for search queries and refinement tokenization.
    fn substitute_vars(&self, input: &str) -> String {
        let mut result = String::with_capacity(input.len());
        let chars: Vec<char> = input.chars().collect();
        let mut i = 0;
        let mut quote = None;

        while i < chars.len() {
            let ch = chars[i];
            if ch == '\\' && quote != Some('\'') && i + 1 < chars.len() {
                // Consume this pair once: an escaped quote cannot open a
                // quoted span, and an escaped dollar cannot start expansion.
                if chars[i + 1] != '$' {
                    result.push(ch);
                }
                result.push(chars[i + 1]);
                i += 2;
                continue;
            }
            if quote == Some(ch) {
                quote = None;
            } else if quote.is_none()
                && (ch == '"'
                    || (ch == '\''
                        && (i == 0 || chars[i - 1].is_whitespace() || chars[i - 1] == '=')))
            {
                quote = Some(ch);
            }
            if ch == '$' && quote != Some('\'') && i + 1 < chars.len() {
                let start = i + 1;

                // Check for special cases first
                if chars[start] == '_' {
                    // Check if this is $_ alone (not $_abc which would be variable _abc)
                    let next_idx = start + 1;
                    let is_standalone = next_idx >= chars.len()
                        || (!chars[next_idx].is_alphanumeric() && chars[next_idx] != '_');

                    if is_standalone {
                        // $_ = last selected result
                        if let Some(idx) = self.last_selected {
                            if let Some(r) = self.last_results.get(idx) {
                                result.push_str(&r.id);
                            }
                        }
                        i += 2;
                        continue;
                    }
                    // Fall through to named variable handling for $_abc
                }
                if chars[start] == '*' {
                    // $* = all result IDs
                    let ids: Vec<&str> = self.last_results.iter().map(|r| r.id.as_str()).collect();
                    result.push_str(&ids.join(" "));
                    i += 2;
                    continue;
                } else if chars[start].is_ascii_digit() {
                    // $1, $2, ... = Nth result ID (1-indexed)
                    let mut end = start;
                    while end < chars.len() && chars[end].is_ascii_digit() {
                        end += 1;
                    }
                    let num_str: String = chars[start..end].iter().collect();
                    if let Ok(n) = num_str.parse::<usize>() {
                        if n > 0 {
                            if let Some(r) = self.last_results.get(n - 1) {
                                result.push_str(&r.id);
                            }
                        }
                    }
                    i = end;
                    continue;
                } else if chars[start].is_alphabetic() || chars[start] == '_' {
                    // $name = named variable
                    let mut end = start;
                    while end < chars.len() && (chars[end].is_alphanumeric() || chars[end] == '_') {
                        end += 1;
                    }
                    let name: String = chars[start..end].iter().collect();
                    if let Some(val) = self.named_vars.get(&name) {
                        result.push_str(val);
                    }
                    i = end;
                    continue;
                }
            }

            result.push(ch);
            i += 1;
        }

        result
    }

    /// Set a named variable.
    fn run_set(&mut self, name: &str, value: &str) {
        debug!(name = %name, value = %value, "Setting variable");
        self.named_vars.insert(name.to_string(), value.to_string());
        println!("{} = {}", format!("${name}").bold(), value);
    }

    fn run_search(&mut self, query: &str) -> Result<()> {
        let show_initial = std::io::stdout().is_terminal() && !self.in_pipeline;
        self.run_search_with_initial(query, |page| {
            if show_initial {
                println!("{}", "Fast results — refining with quality…".dimmed());
                print_results(page, 0, page.len());
                std::io::stdout()
                    .flush()
                    .context("Flush initial search results")?;
            }
            Ok(())
        })?;
        println!(
            "{} {}",
            format_number_usize(self.last_results.len()).bold(),
            "results".dimmed()
        );
        print_results(&self.last_results, 0, self.page_size);
        Ok(())
    }

    /// Publish one complete snapshot after refinement. The preview is only an
    /// observer: numbered selections, pagination, export, and history always
    /// refer to the final or fallback ranking.
    fn run_search_with_initial(
        &mut self,
        query: &str,
        on_initial: impl FnOnce(&[SearchResult]) -> Result<()>,
    ) -> Result<()> {
        // Capture the source before checking the index so a concurrent import
        // cannot publish a snapshot assembled from different archive versions.
        let source_generation = self.storage.lexical_generation()?;
        let index_current = self.refresh_lexical_index()?;
        let start = std::time::Instant::now();
        let message_scope = if self.type_filter == Some(crate::search::DocType::GrokMessage) {
            self.storage.grok_search_scope(
                self.conversation_filter.as_deref(),
                self.sender_filter.as_deref(),
            )?
        } else {
            self.storage.dm_search_scope(
                self.conversation_filter.as_deref(),
                self.sender_filter.as_deref(),
                self.participant_filter.as_deref(),
            )?
        };
        let message_ids = message_scope.as_ref().map(|scope| Arc::clone(&scope.message_ids));
        let scope = SearchScope {
            doc_type: message_scope.as_ref().map(crate::storage::MessageSearchScope::doc_type)
                .or(self.type_filter),
            message_ids,
        };

        // Cache one complete ranking for this query. Growing the candidate set
        // on `more` would reorder hybrid RRF results and could skip or repeat
        // documents. Refinement, export, and numbered references use this same
        // snapshot, including matches beyond the first displayed page.
        let lexical_results = match self.search_mode {
            SearchMode::Lexical | SearchMode::Hybrid | SearchMode::TwoTier => {
                if let Some(engine) = self.search.as_ref().filter(|_| index_current) {
                    let limit = usize::try_from(engine.doc_count())
                        .context("Too many indexed documents for this platform")?;
                    engine.search_date_range_in_ids(
                        query,
                        scope.doc_types(),
                        scope.limit(limit),
                        None,
                        None,
                        None,
                        scope.message_ids.as_deref(),
                    )?
                } else if let Some(messages) = &message_scope {
                    messages.search_fts(&self.storage, query, messages.message_ids.len())?
                } else {
                    let limit = usize::try_from(self.storage.indexable_document_count()?)
                        .context("Invalid searchable document count")?;
                    self.storage.search_fts(query, scope.doc_types(), limit)?
                }
            }
            SearchMode::Semantic => Vec::new(),
        };

        let results = match self.search_mode {
            _ if scope.message_ids.as_deref().is_some_and(HashSet::is_empty) => Vec::new(),
            SearchMode::Lexical => self.finish_ranking(query, lexical_results)?,
            SearchMode::Semantic | SearchMode::Hybrid => {
                self.execute_semantic_or_hybrid(query, &scope, lexical_results, index_current)?
            }
            SearchMode::TwoTier => self.execute_two_tier(
                query,
                &scope,
                lexical_results,
                index_current,
                &source_generation,
                on_initial,
            )?,
        };

        anyhow::ensure!(
            self.storage.lexical_generation()? == source_generation,
            "Archive changed during the search; retry with the current archive"
        );

        let count = results.len();
        let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
        self.history_entries.push(HistoryEntry {
            query: query.to_string(),
            timestamp: Utc::now(),
            result_count: count,
            duration_ms,
        });
        self.last_results = results;
        self.result_generation = source_generation;
        self.result_dates_from_index = index_current;
        self.last_query = Some(query.to_string());
        self.current_offset = 0;
        self.next_offset = self.page_size.min(count);
        self.last_selected = None; // Reset: new search invalidates previous selection
        self.prompt_context = PromptContext::WithResults(count);

        Ok(())
    }

    fn finish_ranking(&mut self, query: &str, mut rows: Vec<SearchResult>) -> Result<Vec<SearchResult>> {
        if self.min_score > 0.0 {
            rows.retain(|row| row.score >= self.min_score);
        }
        if let Some(reranker) = &mut self.reranker {
            reranker.rerank(query, &mut rows, self.prefer_daemon, self.require_daemon)?;
        }
        Ok(rows)
    }

    fn refresh_lexical_index(&mut self) -> Result<bool> {
        let engine = if let Some(engine) = &self.search {
            if let Err(err) = engine.reload() {
                warn!("Cannot reload keyword index ({err}); using SQLite FTS5");
                self.search = None;
                return Ok(false);
            }
            engine
        } else {
            // A session can start before its first index is built or survive
            // a repair. Read-only discovery must never create a placeholder.
            let Some(path) = self
                .index_path
                .as_ref()
                .filter(|path| path.join("meta.json").is_file())
            else {
                return Ok(false);
            };
            match SearchEngine::open_existing(path) {
                Ok(mut engine) => {
                    engine.set_fuzzy(self.fuzzy);
                    self.search.insert(engine)
                }
                Err(err) => {
                    warn!("Cannot open keyword index ({err}); using SQLite FTS5");
                    return Ok(false);
                }
            }
        };
        engine.check_database_account(&self.storage)?;
        engine.is_current_for_storage(&self.storage)
    }

    fn current_semantic_identity(&self) -> Result<(String, Option<String>)> {
        let model_id = self.storage.primary_embedding_model_id()?;
        let generation = self.storage.get_embedding_generation(&model_id)?;
        Ok((model_id, generation))
    }

    fn ensure_semantic_resources(&mut self) -> Result<()> {
        let model_id = self.storage.primary_embedding_model_id()?;
        // A two-tier query with no tier indexes uses the shared model only
        // when the primary slot has no recorded model. Single-pass searches
        // use the shared setting as an explicit model selection.
        let configured = if self.search_mode == SearchMode::TwoTier {
            None
        } else {
            self.query_model.clone()
        };
        self.ensure_semantic_resources_for_slot(&model_id, configured.as_deref())
    }

    fn ensure_semantic_resources_for_slot(
        &mut self,
        model_id: &str,
        configured_model: Option<&str>,
    ) -> Result<()> {
        let identity = (
            model_id.to_string(),
            self.storage.get_embedding_generation(model_id)?,
        );
        let reload =
            self.vector_index.is_none() || self.semantic_identity.as_ref() != Some(&identity);
        let loaded = if reload {
            Some(if let Some(ref index_path) = self.index_path {
                crate::vector::VectorIndex::load_from_file_or_storage_for_model(
                    index_path,
                    &self.storage,
                    model_id,
                )?
            } else {
                crate::vector::VectorIndex::load_from_storage_for_model(&self.storage, model_id)?
            })
        } else {
            None
        };
        let dimension = loaded
            .as_ref()
            .or(self.vector_index.as_ref())
            .context("Vector index unavailable")?
            .dimension();
        anyhow::ensure!(
            self.query_dimensions
                .is_none_or(|requested| requested == dimension),
            "Requested dimensions do not match the {model_id} index dimension ({dimension})"
        );
        // A slot can be primary in one mode and fast in another. Its vectors
        // remain reusable, but the requested model must still match the index.
        let config = crate::embedder_resolution::tier_query_config(
            &self.storage,
            model_id,
            configured_model,
            self.query_model.as_deref(),
            dimension,
        )?;
        anyhow::ensure!(
            self.storage.get_embedding_generation(model_id)? == identity.1,
            "Embeddings changed while loading; retry the search"
        );
        if reload
            || self
                .embedder
                .as_ref()
                .is_none_or(|model| !model.has_config(&config))
        {
            debug!(model_id, embedder = %config.model, "Resolved REPL query embedder");
            self.embedder = Some(crate::embedder_resolution::QueryInference::new(config));
        }
        if let Some(index) = loaded {
            self.vector_index = Some(index);
            self.semantic_identity = Some(identity);
        }
        Ok(())
    }

    fn execute_semantic_or_hybrid(
        &mut self,
        query: &str,
        scope: &SearchScope,
        lexical_results: Vec<SearchResult>,
        index_current: bool,
    ) -> Result<Vec<SearchResult>> {
        let model_id = self.storage.primary_embedding_model_id()?;
        let has_embeddings = self.storage.embedding_count_for_model(&model_id)? > 0;
        if !has_embeddings {
            self.vector_index = None;
            self.embedder = None;
            self.semantic_identity = None;
            if matches!(self.search_mode, SearchMode::Semantic) {
                anyhow::bail!(
                    "No embeddings found for semantic search. Run 'xf index <archive> --semantic' or switch ':mode lexical'."
                );
            }
            return self.finish_ranking(query, lexical_results);
        }

        self.ensure_semantic_resources()?;

        let canonical_query = crate::canonicalize::canonicalize_for_embedding(query);
        let mut semantic_hits = if canonical_query.is_empty() {
            Vec::new()
        } else if let (Some(embedder), Some(vector_index)) =
            (self.embedder.as_mut(), self.vector_index.as_ref())
        {
            match embedder.embed(&canonical_query, self.prefer_daemon, self.require_daemon) {
                Ok(query_vec) => {
                    let kind = scope.doc_type.map(crate::search::DocType::as_str);
                    vector_index.search_top_k_in_ids(
                        &query_vec,
                        scope.limit(vector_index.len()),
                        kind.as_ref().map(std::slice::from_ref),
                        scope.message_ids.as_deref(),
                    )
                }
                Err(err)
                    if !self.require_daemon
                        && matches!(self.search_mode, SearchMode::Hybrid | SearchMode::TwoTier) =>
                {
                    warn!("Semantic query embedding unavailable ({err}); using lexical results");
                    Vec::new()
                }
                Err(err) => return Err(err.context("Semantic query embedding failed")),
            }
        } else {
            Vec::new()
        };
        let results = if matches!(self.search_mode, SearchMode::Semantic) {
            let lookups: Vec<_> = semantic_hits
                .iter()
                .map(|h| crate::search::DocLookup::with_type(&h.doc_id, h.doc_type))
                .collect();
            let fetched = self.hydrate_search_results(&lookups, index_current)?;
            let mut hydrated = Vec::with_capacity(semantic_hits.len());
            for (hit, item) in semantic_hits.into_iter().zip(fetched) {
                if let Some(mut res) = item {
                    res.score = hit.score;
                    hydrated.push(res);
                }
            }
            hydrated
        } else {
            crate::hybrid::LexicalMembership::from_results(query, &lexical_results)?
                .retain(&mut semantic_hits);
            let result_limit = lexical_results.len().saturating_add(semantic_hits.len());
            crate::hybrid::fuse_and_hydrate(
                Cow::Owned(lexical_results),
                &semantic_hits,
                result_limit,
                |lookups| self.hydrate_search_results(lookups, index_current),
            )?
        };
        let results = self.finish_ranking(query, results)?;
        let current_identity = self.current_semantic_identity()?;
        anyhow::ensure!(
            self.semantic_identity.as_ref() == Some(&current_identity),
            "Embeddings changed during the search; retry with the current model"
        );
        Ok(results)
    }

    #[allow(clippy::too_many_lines)]
    fn execute_two_tier(
        &mut self,
        query: &str,
        scope: &SearchScope,
        lexical_results: Vec<SearchResult>,
        index_current: bool,
        source_generation: &Option<String>,
        on_initial: impl FnOnce(&[SearchResult]) -> Result<()>,
    ) -> Result<Vec<SearchResult>> {
        use crate::quality_deadline::{QualityOutcome, QualityPolicy};

        let blend = self.two_tier_config.blend_factor;
        anyhow::ensure!(
            blend.is_finite() && (0.0..=1.0).contains(&blend),
            "Two-tier blend must be between 0 and 1"
        );
        let fast_count = self.storage.embedding_count_for_model("fast")?;
        let quality_count = self.storage.embedding_count_for_model("quality")?;
        if fast_count == 0 && quality_count == 0 && blend > 0.0 && blend < 1.0 {
            return self.execute_semantic_or_hybrid(query, scope, lexical_results, index_current);
        }
        anyhow::ensure!(
            blend > 0.0 || fast_count > 0,
            "No fast embeddings found. Run 'xf index <archive> --semantic --two-tier' first"
        );
        anyhow::ensure!(
            blend < 1.0 || quality_count > 0,
            "No quality embeddings found. Run 'xf index <archive> --semantic --two-tier' first"
        );
        let canonical_query = crate::canonicalize::canonicalize_for_embedding(query);
        if canonical_query.is_empty() {
            return self.finish_ranking(query, lexical_results);
        }
        let membership = crate::hybrid::LexicalMembership::from_results(query, &lexical_results)?;
        let type_strs = scope.doc_type.map(|kind| vec![kind.as_str()]);
        let mut fast_hits = Vec::new();
        let mut fast_generation = None;
        if blend < 1.0 && fast_count > 0 {
            let fast_model = self.two_tier_config.fast_model.clone();
            let retrieved = (|| -> Result<_> {
                self.ensure_semantic_resources_for_slot("fast", fast_model.as_deref())?;
                let generation = self.storage.get_embedding_generation("fast")?;
                let embedder = self
                    .embedder
                    .as_mut()
                    .context("Fast query embedder unavailable")?;
                let index = self
                    .vector_index
                    .as_ref()
                    .context("Fast vector index unavailable")?;
                let query_vec = embedder.embed(&canonical_query, self.prefer_daemon, self.require_daemon)?;
                let hits = index.search_top_k_in_ids(
                    &query_vec,
                    scope.limit(index.len()),
                    type_strs.as_deref(),
                    scope.message_ids.as_deref(),
                );
                anyhow::ensure!(
                    self.semantic_identity.as_ref()
                        == Some(&("fast".to_string(), generation.clone())),
                    "Fast embeddings changed while loading; retry the search"
                );
                Ok((generation, hits))
            })();
            match retrieved {
                Ok((generation, hits)) => {
                    fast_generation = Some(generation);
                    fast_hits = hits;
                }
                Err(error)
                    if blend > 0.0
                        && quality_count > 0
                        && crate::embedder_resolution::can_retry_with_quality(&error, self.require_daemon) =>
                {
                    warn!("Fast query unavailable ({error:#}); requiring quality results");
                }
                Err(error) => return Err(error.context("Fast query embedding failed")),
            }
        }
        membership.retain(&mut fast_hits);
        let initial_page = if blend > 0.0 && quality_count > 0 && fast_generation.is_some() {
            crate::hybrid::fused_preview(
                &lexical_results,
                &fast_hits,
                self.page_size,
                self.min_score,
                |lookups| self.hydrate_search_results(lookups, index_current),
            )?
        } else {
            Vec::new()
        };
        let can_fall_back = !initial_page.is_empty();
        let mut used_quality_generation = None;
        let semantic_hits = if blend <= 0.0 {
            fast_hits
        } else if quality_count == 0 {
            anyhow::ensure!(
                fast_generation.is_some(),
                "No usable fast results or quality embeddings found"
            );
            eprintln!("Quality embeddings unavailable; keeping fast results.");
            fast_hits
        } else {
            let quality_generation = self.storage.get_embedding_generation("quality")?;
            let candidates =
                usize::try_from(quality_count).context("Invalid quality embedding count")?;
            let db_path = self
                .storage
                .connection()
                .path()
                .filter(|path| !path.is_empty())
                .map(PathBuf::from);
            let request = db_path.map(|db_path| crate::embedder_resolution::QualityQuery {
                db_path,
                index_path: self.index_path.clone(),
                query: canonical_query,
                model: self.two_tier_config.quality_model.clone(),
                shared_model: self.query_model.clone(),
                dimensions: self.query_dimensions,
                doc_types: type_strs,
                doc_ids: scope.message_ids.clone(),
                candidates: scope.limit(candidates),
                prefer_daemon: self.prefer_daemon,
                require_daemon: self.require_daemon,
                generation: quality_generation.clone(),
            });
            let policy = if can_fall_back && blend < 1.0 {
                QualityPolicy::Optional {
                    timeout: std::time::Duration::from_millis(
                        self.two_tier_config.quality_timeout_ms,
                    ),
                    fallback_on_error: !self.require_daemon,
                }
            } else {
                QualityPolicy::Required
            };
            let quality_cache = std::sync::Arc::clone(&self.quality_cache);
            let outcome = self.quality_refiner.refine(
                policy,
                move || {
                    let request = request
                        .context("Quality refinement requires a file-backed archive database")?;
                    let mut cache = quality_cache.lock().map_err(|_| {
                        anyhow::anyhow!("Quality resource cache unavailable after a worker failure")
                    })?;
                    request.run_with_cache(&mut cache)
                },
                || {
                    self.ensure_two_tier_snapshot_current(
                        source_generation,
                        fast_generation.as_ref(),
                        None,
                    )?;
                    on_initial(&initial_page)
                },
            )?;
            match outcome {
                QualityOutcome::Ready(mut quality_hits) => {
                    used_quality_generation = Some(quality_generation);
                    membership.retain(&mut quality_hits);
                    if fast_generation.is_some() && blend < 1.0 {
                        crate::hybrid::min_max_normalize(&mut fast_hits);
                        crate::hybrid::min_max_normalize(&mut quality_hits);
                        crate::hybrid::blend_two_tier(&fast_hits, &quality_hits, blend)
                    } else {
                        quality_hits
                    }
                }
                QualityOutcome::Disabled => fast_hits,
                QualityOutcome::TimedOut => {
                    eprintln!("Quality refinement timed out; keeping fast results.");
                    fast_hits
                }
                QualityOutcome::Busy => {
                    eprintln!(
                        "Previous quality refinement is still running; keeping fast results."
                    );
                    fast_hits
                }
                QualityOutcome::Unavailable(error) => {
                    eprintln!("Quality refinement unavailable ({error}); keeping fast results.");
                    fast_hits
                }
            }
        };
        let result_limit = lexical_results.len().saturating_add(semantic_hits.len());
        let results = crate::hybrid::fuse_and_hydrate(
            Cow::Owned(lexical_results),
            &semantic_hits,
            result_limit,
            |lookups| self.hydrate_search_results(lookups, index_current),
        )?;
        let results = self.finish_ranking(query, results)?;
        self.ensure_two_tier_snapshot_current(
            source_generation,
            fast_generation.as_ref(),
            used_quality_generation.as_ref(),
        )?;
        Ok(results)
    }

    fn ensure_two_tier_snapshot_current(
        &self,
        source_generation: &Option<String>,
        fast_generation: Option<&Option<String>>,
        quality_generation: Option<&Option<String>>,
    ) -> Result<()> {
        anyhow::ensure!(
            self.storage.lexical_generation()? == *source_generation,
            "Archive changed during the search; retry with the current archive"
        );
        for (slot, generation) in [("fast", fast_generation), ("quality", quality_generation)] {
            if let Some(generation) = generation {
                anyhow::ensure!(
                    self.storage.get_embedding_generation(slot)? == *generation,
                    "{slot} embeddings changed during the search; retry with the current model"
                );
            }
        }
        Ok(())
    }

    fn hydrate_search_results(
        &self,
        lookups: &[crate::search::DocLookup<'_>],
        index_current: bool,
    ) -> Result<Vec<Option<SearchResult>>> {
        let mut results = Vec::with_capacity(lookups.len());
        // Large result snapshots must not become one enormous Boolean query.
        for batch in lookups.chunks(256) {
            let fetched = if let Some(engine) = self.search.as_ref().filter(|_| index_current) {
                engine.get_by_ids(batch)?
            } else {
                self.storage.get_search_results_by_ids(batch)?
            };
            results.extend(fetched);
        }
        Ok(results)
    }

    fn format_stats_report(&self) -> Result<String> {
        use std::fmt::Write as _;

        let stats = self.storage.get_stats()?;
        let mut out = String::new();
        let _ = writeln!(out, "{}", "Archive Statistics".bold().cyan());
        let _ = writeln!(out, "{}", "─".repeat(CONTENT_DIVIDER_WIDTH));
        let _ = writeln!(
            out,
            "  {:<20} {}",
            "Tweets:",
            format_number(stats.tweets_count)
        );
        let _ = writeln!(
            out,
            "  {:<20} {}",
            "Likes:",
            format_number(stats.likes_count)
        );
        let _ = writeln!(
            out,
            "  {:<20} {}",
            "Bookmarks:",
            format_number(stats.bookmarks_count)
        );
        let _ = writeln!(
            out,
            "  {:<20} {}",
            "DM Messages:",
            format_number(stats.dms_count)
        );
        let _ = writeln!(
            out,
            "  {:<20} {}",
            "DM Conversations:",
            format_number(stats.dm_conversations_count)
        );
        let _ = writeln!(
            out,
            "  {:<20} {}",
            "Grok Messages:",
            format_number(stats.grok_messages_count)
        );
        let _ = writeln!(
            out,
            "  {:<20} {}",
            "Followers:",
            format_number(stats.followers_count)
        );
        let _ = writeln!(
            out,
            "  {:<20} {}",
            "Following:",
            format_number(stats.following_count)
        );
        let _ = writeln!(
            out,
            "  {:<20} {}",
            "Blocks:",
            format_number(stats.blocks_count)
        );
        let _ = writeln!(
            out,
            "  {:<20} {}",
            "Mutes:",
            format_number(stats.mutes_count)
        );

        if stats.tweets_count > 0 {
            if let Ok(summary) = format_repl_analytics_summary(&self.storage) {
                let _ = writeln!(out);
                out.push_str(&summary);
            }
        }
        Ok(out)
    }

    fn run_stats(&self) -> Result<()> {
        let report = self.format_stats_report()?;
        print!("{report}");
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn run_list(&self, target: ListTarget, participant: Option<&str>) -> Result<()> {
        debug!(?target, "Listing items");
        match target {
            ListTarget::Tweets => {
                let tweets = self.storage.get_all_tweets(None)?;
                println!(
                    "{} {}",
                    format_number_usize(tweets.len()).bold(),
                    "tweets".dimmed()
                );
                for tweet in tweets.iter().take(self.page_size) {
                    let text = truncate_text(&tweet.full_text, 60);
                    println!(
                        "  {} {}",
                        format_relative_date(tweet.created_at).dimmed(),
                        text
                    );
                }
                if tweets.len() > self.page_size {
                    println!(
                        "{}",
                        format!(
                            "… {} more",
                            format_number_usize(tweets.len() - self.page_size)
                        )
                        .dimmed()
                    );
                }
            }
            ListTarget::Likes => {
                let likes = self.storage.get_all_likes(None)?;
                println!(
                    "{} {}",
                    format_number_usize(likes.len()).bold(),
                    "likes".dimmed()
                );
                for like in likes.iter().take(self.page_size) {
                    let text = like.full_text.as_deref().unwrap_or("[no text]");
                    let text = truncate_text(text, 60);
                    println!("  {text}");
                }
                if likes.len() > self.page_size {
                    println!(
                        "{}",
                        format!(
                            "… {} more",
                            format_number_usize(likes.len() - self.page_size)
                        )
                        .dimmed()
                    );
                }
            }
            ListTarget::Bookmarks => {
                let bookmarks = self.storage.get_all_bookmarks(None)?;
                println!(
                    "{} {}",
                    format_number_usize(bookmarks.len()).bold(),
                    "bookmarks".dimmed()
                );
                for bm in bookmarks.iter().take(self.page_size) {
                    let text = bm.full_text.as_deref().unwrap_or(&bm.tweet_id);
                    let text = truncate_text(text, 60);
                    println!("  {} {text}", format_short_id(&bm.tweet_id).dimmed());
                }
                if bookmarks.len() > self.page_size {
                    println!(
                        "{}",
                        format!(
                            "… {} more",
                            format_number_usize(bookmarks.len() - self.page_size)
                        )
                        .dimmed()
                    );
                }
            }
            ListTarget::Dms => {
                let dms = self.storage.get_all_dms(None)?;
                println!(
                    "{} {}",
                    format_number_usize(dms.len()).bold(),
                    "DM messages".dimmed()
                );
                for dm in dms.iter().take(self.page_size) {
                    let text = truncate_text(&dm.text, 60);
                    println!(
                        "  {} {}",
                        format_relative_date(dm.created_at).dimmed(),
                        text
                    );
                    for url in &dm.media_urls {
                        let location = dm.media_paths.get(url).unwrap_or(url);
                        println!("    Attachment: {location}");
                    }
                }
                if dms.len() > self.page_size {
                    println!(
                        "{}",
                        format!("… {} more", format_number_usize(dms.len() - self.page_size))
                            .dimmed()
                    );
                }
            }
            ListTarget::Grok => {
                let grok = self.storage.get_all_grok_messages(None)?;
                println!(
                    "{} {}",
                    format_number_usize(grok.len()).bold(),
                    "Grok messages".dimmed()
                );
                for msg in grok.iter().take(self.page_size) {
                    let text = truncate_text(&msg.message, 60);
                    println!(
                        "  {} [{}] {}",
                        format_relative_date(msg.created_at).dimmed(),
                        msg.sender,
                        text
                    );
                }
                if grok.len() > self.page_size {
                    println!(
                        "{}",
                        format!(
                            "… {} more",
                            format_number_usize(grok.len() - self.page_size)
                        )
                        .dimmed()
                    );
                }
            }
            ListTarget::Conversations => {
                let rooms = self
                    .storage
                    .list_dm_conversation_summaries(participant, Some(self.page_size))?;
                println!("{} DM conversations shown", format_number_usize(rooms.len()));
                for room in rooms {
                    let name = room.name.map(|n| format!("  {n}")).unwrap_or_default();
                    println!("{}  {} messages{name}", room.conversation_id, room.message_count);
                }
            }
            ListTarget::Followers => {
                let followers = self.storage.get_all_followers(None)?;
                println!(
                    "{} {}",
                    format_number_usize(followers.len()).bold(),
                    "followers".dimmed()
                );
                for f in followers.iter().take(self.page_size) {
                    println!("  {}", format_short_id(&f.account_id));
                }
                if followers.len() > self.page_size {
                    println!(
                        "{}",
                        format!(
                            "… {} more",
                            format_number_usize(followers.len() - self.page_size)
                        )
                        .dimmed()
                    );
                }
            }
            ListTarget::Following => {
                let following = self.storage.get_all_following(None)?;
                println!(
                    "{} {}",
                    format_number_usize(following.len()).bold(),
                    "following".dimmed()
                );
                for f in following.iter().take(self.page_size) {
                    println!("  {}", format_short_id(&f.account_id));
                }
                if following.len() > self.page_size {
                    println!(
                        "{}",
                        format!(
                            "… {} more",
                            format_number_usize(following.len() - self.page_size)
                        )
                        .dimmed()
                    );
                }
            }
            ListTarget::Blocks => {
                let blocks = self.storage.get_all_blocks(None)?;
                println!(
                    "{} {}",
                    format_number_usize(blocks.len()).bold(),
                    "blocked accounts".dimmed()
                );
                for b in blocks.iter().take(self.page_size) {
                    println!("  {}", format_short_id(&b.account_id));
                }
                if blocks.len() > self.page_size {
                    println!(
                        "{}",
                        format!(
                            "… {} more",
                            format_number_usize(blocks.len() - self.page_size)
                        )
                        .dimmed()
                    );
                }
            }
            ListTarget::Mutes => {
                let mutes = self.storage.get_all_mutes(None)?;
                println!(
                    "{} {}",
                    format_number_usize(mutes.len()).bold(),
                    "muted accounts".dimmed()
                );
                for m in mutes.iter().take(self.page_size) {
                    println!("  {}", format_short_id(&m.account_id));
                }
                if mutes.len() > self.page_size {
                    println!(
                        "{}",
                        format!(
                            "… {} more",
                            format_number_usize(mutes.len() - self.page_size)
                        )
                        .dimmed()
                    );
                }
            }
        }
        Ok(())
    }

    fn run_refine(&mut self, filter: &str) -> Result<()> {
        use clap::Parser as _;

        let args = RefineArgs::try_parse_from(refine_tokens(filter)?)?;
        let (since, until) = args.date_bounds()?;
        args.tweet_filters
            .validate_scope(args.types.as_deref(), args.has_message_filter())?;
        anyhow::ensure!(
            args.participant.is_none()
                || args.types.as_deref().is_none_or(|types| types == [crate::SearchType::Dm]),
            "Participant filters only support --types dm"
        );
        anyhow::ensure!(
            !args.has_message_filter()
                || args.types.as_deref().is_none_or(|types| {
                    types == [crate::SearchType::Dm] || types == [crate::SearchType::Grok]
                }),
            "Conversation and sender filters only support --types dm or --types grok"
        );
        if self.last_results.is_empty() {
            warn!("No cached results to refine");
            println!("{}", "No results to refine. Run a search first.".yellow());
            return Ok(());
        }

        let original_count = self.last_results.len();
        // Older index metadata omits language and retweet status. Resolve tweet
        // eligibility against the same archive generation as the cached ranking.
        if args.tweet_filters.is_active() {
            anyhow::ensure!(
                self.storage.lexical_generation()? == self.result_generation,
                "Archive changed since the cached search; run the search again before refining"
            );
        }
        let tweet_scope = args.tweet_filters.resolve(&self.storage)?;
        // Sender and conversation are part of each cached hit. Participant
        // membership (including join events) and precise dates need the archive.
        let participant_rooms = args
            .participant
            .as_deref()
            .map(|id| {
                self.storage.list_dm_conversation_summaries(Some(id), None).map(|rooms| {
                    rooms.into_iter().map(|room| room.conversation_id).collect::<HashSet<_>>()
                })
            })
            .transpose()?;
        let corrections = if self.result_dates_from_index && (since.is_some() || until.is_some()) {
            crate::search_results::archive_timestamp_corrections(
                &self.storage,
                &self.last_results,
                since,
                until,
                false,
            )?
        } else {
            Vec::new()
        };
        if tweet_scope.is_some() || participant_rooms.is_some() || !corrections.is_empty() {
            anyhow::ensure!(
                self.storage.lexical_generation()? == self.result_generation,
                "Archive changed since the cached search; run the search again before refining"
            );
        }
        for (position, timestamp) in corrections {
            self.last_results[position].created_at = timestamp;
        }
        args.apply(
            &mut self.last_results,
            since,
            until,
            participant_rooms.as_ref(),
            tweet_scope.as_ref().map(|scope| scope.ids.as_ref()),
        );
        let count = self.last_results.len();
        debug!(original = original_count, filtered = count, filter = %filter, "Refined results");
        self.current_offset = 0;
        self.next_offset = self.page_size.min(count);
        self.last_selected = None; // Reset: refine changes indices, invalidating previous selection
        self.prompt_context = PromptContext::WithResults(count);

        println!(
            "{} {} (filtered by '{}')",
            format_number_usize(count).bold(),
            "results".dimmed(),
            filter.yellow()
        );
        print_results(&self.last_results, 0, self.page_size);
        Ok(())
    }

    #[allow(clippy::unnecessary_wraps)] // Consistent return type with other run_* methods
    fn run_more(&mut self) -> Result<()> {
        if self.last_results.is_empty() {
            println!("{}", "No results. Run a search first.".yellow());
            return Ok(());
        }

        let total = self.last_results.len();
        let new_offset = self.next_offset;

        if new_offset >= total {
            println!("{}", "No more results.".dimmed());
            return Ok(());
        }

        self.current_offset = new_offset;
        self.next_offset = new_offset.saturating_add(self.page_size).min(total);
        debug!(offset = new_offset, total, "Showing more results");

        print_results(&self.last_results, self.current_offset, self.page_size);
        let start = self.current_offset + 1;
        let end = self.next_offset;
        println!(
            "{}",
            format!(
                "Showing {}-{} of {}",
                format_number_usize(start),
                format_number_usize(end),
                format_number_usize(total)
            )
            .dimmed()
        );
        Ok(())
    }

    #[allow(clippy::unnecessary_wraps)] // Consistent return type with other run_* methods
    fn run_show(&mut self, index: usize) -> Result<()> {
        if self.last_results.is_empty() {
            println!("{}", "No results. Run a search first.".yellow());
            return Ok(());
        }

        if index == 0 || index > self.last_results.len() {
            println!(
                "{}",
                format!("Invalid index. Use 1-{}.", self.last_results.len()).red()
            );
            return Ok(());
        }

        // Update last_selected for $_ variable
        self.last_selected = Some(index - 1);
        debug!(last_selected = index - 1, "Updated last selected");

        let result = &self.last_results[index - 1];
        debug!(index, result_type = %result.result_type, "Showing result details");

        if result.result_type == crate::SearchResultType::DirectMessage {
            let conv_id = result
                .metadata
                .get("conversation_id")
                .and_then(|v| v.as_str())
                .unwrap_or(&result.id)
                .to_string();
            self.prompt_context = PromptContext::InConversation(conv_id);
        } else {
            self.prompt_context = PromptContext::WithResults(self.last_results.len());
        }

        println!("{}", "─".repeat(CONTENT_DIVIDER_WIDTH));
        println!("{}: {}", "Type".dimmed(), result.result_type);
        println!("{}: {}", "ID".dimmed(), result.id);
        if result.created_at.timestamp() > 0 {
            println!(
                "{}: {}",
                "Date".dimmed(),
                format_relative_date(result.created_at)
            );
        }
        println!("{}: {:.2}", "Score".dimmed(), result.score);
        println!();
        println!("{}", result.text);
        print_dm_result_attachments(result);
        println!("{}", "─".repeat(CONTENT_DIVIDER_WIDTH));
        Ok(())
    }

    fn run_context(&mut self, index: Option<usize>, out: &mut impl Write) -> Result<()> {
        let position = match index {
            Some(number) => number.checked_sub(1).context("Result numbers start at 1")?,
            None => self
                .last_selected
                .context("Choose a search result with 'context <number>' or 'show <number>'")?,
        };
        let result = self
            .last_results
            .get(position)
            .context("Result number is outside the cached search results")?;
        // Context comes from SQLite now, whereas the numbered selection can be
        // an old snapshot. Validate after the read and before any output.
        let check_generation = || -> Result<()> {
            anyhow::ensure!(
                self.storage.lexical_generation()? == self.result_generation,
                "Archive changed since the cached search; run the search again for current context"
            );
            Ok(())
        };
        self.prompt_context = match result.result_type {
            crate::SearchResultType::DirectMessage => {
                let conversation = result
                    .metadata
                    .get("conversation_id")
                    .and_then(|id| id.as_str())
                    .context("DM result has no conversation ID")?;
                let messages = self.storage.get_conversation_messages(conversation)?;
                check_generation()?;
                anyhow::ensure!(
                    messages.iter().any(|m| m.id == result.id),
                    "Selected message is missing from the archived conversation"
                );
                writeln!(out, "Conversation {conversation}")?;
                for message in messages {
                    let marker = if message.id == result.id { ">" } else { " " };
                    writeln!(
                        out,
                        "{marker} {}  {} → {}  [{}]\n  {}",
                        message.created_at.to_rfc3339(),
                        message.sender_id,
                        message.recipient_id,
                        message.id,
                        message.text
                    )?;
                    for url in &message.media_urls {
                        let location = message.media_paths.get(url).unwrap_or(url);
                        writeln!(out, "  Attachment: {location}")?;
                    }
                }
                PromptContext::InConversation(conversation.to_string())
            }
            crate::SearchResultType::GrokMessage => {
                let chat = result
                    .metadata
                    .get("chat_id")
                    .and_then(|id| id.as_str())
                    .context("Grok result has no chat ID")?;
                let mut messages = Vec::new();
                self.storage
                    .visit_grok_conversation_messages(chat, None, |message| {
                        messages.push(message);
                        Ok(())
                    })?;
                check_generation()?;
                anyhow::ensure!(
                    messages
                        .iter()
                        .any(|message| message.search_document_id() == result.id),
                    "Selected Grok message is missing from the archived chat"
                );
                writeln!(out, "Grok chat {chat}")?;
                for message in messages {
                    let id = message.search_document_id();
                    let marker = if id == result.id { ">" } else { " " };
                    write!(
                        out,
                        "{marker} {}  {}",
                        message.created_at.to_rfc3339(),
                        message.sender
                    )?;
                    if let Some(mode) = message.grok_mode.as_deref().filter(|mode| !mode.is_empty())
                    {
                        write!(out, " (mode: {mode})")?;
                    }
                    writeln!(out, "  [{id}]\n  {}", message.message)?;
                }
                PromptContext::WithResults(self.last_results.len())
            }
            crate::SearchResultType::Tweet => {
                let thread = self.storage.get_tweet_thread(&result.id)?;
                check_generation()?;
                anyhow::ensure!(
                    !thread.is_empty(),
                    "Selected tweet is missing from the archive"
                );
                writeln!(out, "Tweet thread for {}", result.id)?;
                for tweet in thread {
                    let marker = if tweet.id == result.id { ">" } else { " " };
                    writeln!(
                        out,
                        "{marker} {}  [{}]\n  {}",
                        tweet.created_at.to_rfc3339(),
                        tweet.id,
                        tweet.full_text
                    )?;
                    for reference in &tweet.referenced_tweets {
                        writeln!(out, "{}", crate::tweet_card::reference_text(reference, true))?;
                    }
                }
                PromptContext::WithResults(self.last_results.len())
            }
            _ => anyhow::bail!("Context is available for tweets, direct messages, and Grok chats"),
        };
        self.last_selected = Some(position);
        Ok(())
    }

    fn run_export(&self, format: ExportFormat) -> Result<()> {
        if self.last_results.is_empty() {
            println!("{}", "No results to export. Run a search first.".yellow());
            return Ok(());
        }

        debug!(
            ?format,
            count = self.last_results.len(),
            "Exporting results"
        );

        self.write_export(format, &mut std::io::stdout().lock())?;
        println!(
            "{}",
            format!(
                "Exported {} results",
                format_number_usize(self.last_results.len())
            )
            .dimmed()
        );
        Ok(())
    }

    /// Stream the complete snapshot without constructing a second JSON string.
    fn write_export(&self, format: ExportFormat, writer: &mut impl Write) -> Result<()> {
        match format {
            ExportFormat::Json => {
                serde_json::to_writer_pretty(&mut *writer, &self.last_results)?;
                writeln!(writer)?;
            }
            ExportFormat::Jsonl => {
                for r in &self.last_results {
                    serde_json::to_writer(&mut *writer, r)?;
                    writeln!(writer)?;
                }
            }
            ExportFormat::Csv => {
                writeln!(writer, "id,type,score,created_at,text")?;
                for r in &self.last_results {
                    let created = r.created_at.to_rfc3339();
                    // Escape quotes and replace newlines/carriage returns for valid CSV
                    let text_escaped = csv_escape_text(&r.text);
                    writeln!(
                        writer,
                        "{},{},{:.2},{},\"{}\"",
                        r.id, r.result_type, r.score, created, text_escaped
                    )?;
                }
            }
            ExportFormat::Toon => {
                let json = serde_json::to_value(&self.last_results)?;
                writeln!(writer, "{}", toon_rust::encode(json, None))?;
            }
        }
        Ok(())
    }
}

fn parse_command(input: &str) -> Result<Command> {
    let parts: Vec<&str> = input.split_whitespace().collect();
    if parts.is_empty() {
        anyhow::bail!("Empty command");
    }

    match parts[0] {
        "search" | "s" => {
            let query = input.trim_start()[parts[0].len()..].trim().to_string();
            if query.is_empty() {
                anyhow::bail!("Search query cannot be empty.");
            }
            Ok(Command::Search { query })
        }
        "list" | "l" => {
            let target = parts.get(1).copied().unwrap_or("tweets");
            let target = parse_list_target(target)?;
            let participant = if parts.len() > 2 {
                anyhow::ensure!(
                    matches!(target, ListTarget::Conversations),
                    "--participant is only supported by list conversations"
                );
                let tokens = refine_tokens(input)?;
                let id = match &tokens[2..] {
                    [flag, id] if flag == "--participant" => Some(id.as_str()),
                    [arg] => arg.strip_prefix("--participant="),
                    _ => None,
                };
                let id = id
                    .filter(|id| !id.is_empty())
                    .context("Usage: list conversations --participant ID")?;
                Some(id.to_owned())
            } else {
                None
            };
            Ok(Command::List { target, participant })
        }
        "refine" | "r" => {
            let filter = input.trim_start()[parts[0].len()..].trim().to_string();
            if filter.is_empty() {
                anyhow::bail!("Refine requires a filter term.");
            }
            Ok(Command::Refine { filter })
        }
        "more" | "m" => Ok(Command::More),
        "show" => {
            let idx_str = parts
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("Usage: show <number>"))?;
            let index: usize = idx_str
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid number: {idx_str}"))?;
            Ok(Command::Show { index })
        }
        "context" => {
            anyhow::ensure!(parts.len() <= 2, "Usage: context [result-number]");
            let index = parts
                .get(1)
                .map(|arg| arg.parse::<usize>())
                .transpose()
                .context("Usage: context [result-number]")?;
            Ok(Command::Context { index })
        }
        "export" | "e" => {
            let fmt = parts.get(1).copied().unwrap_or("json");
            let format = parse_export_format(fmt)?;
            Ok(Command::Export { format })
        }
        "stats" => match parts.get(1).copied() {
            None | Some("detailed") => Ok(Command::Stats),
            Some(other) => anyhow::bail!("Unknown stats option '{other}'. Usage: stats [detailed]"),
        },
        "set" => {
            if parts.len() < 3 {
                anyhow::bail!("Usage: set <name> <value>");
            }
            let name = parts[1].trim_start_matches('$').to_string();
            // Variable names must:
            // 1. Not be empty
            // 2. Not start with a digit (since $123 means "result index 123")
            // 3. Contain only alphanumeric chars and underscores
            if name.is_empty()
                || name.chars().next().is_some_and(|c| c.is_ascii_digit())
                || !name.chars().all(|c| c.is_alphanumeric() || c == '_')
            {
                anyhow::bail!(
                    "Invalid variable name '{}'. Names must start with a letter or underscore, and contain only alphanumeric characters and underscores.",
                    parts[1]
                );
            }
            let value = parts[2..].join(" ");
            Ok(Command::Set { name, value })
        }
        "mode" | ":mode" => {
            let mode_str = parts.get(1).copied().ok_or_else(|| {
                anyhow::anyhow!("Usage: :mode <hybrid|lexical|semantic|two-tier>")
            })?;
            let mode = mode_str
                .parse::<SearchMode>()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(Command::Mode { mode })
        }
        "history" | ":history" => Ok(Command::History),
        "clear" | ":clear" => Ok(Command::Clear),
        "status" | ":status" => Ok(Command::Status),
        "limit" | ":limit" => {
            let limit_str = parts
                .get(1)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("Usage: :limit <number>"))?;
            let limit: usize = limit_str
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid limit: {limit_str}"))?;
            Ok(Command::Limit { limit })
        }
        "conversation" | ":conversation" | "sender" | ":sender" | "participant" | ":participant" => {
            let filter = match parts[0] {
                "sender" | ":sender" => DmFilter::Sender,
                "participant" | ":participant" => DmFilter::Participant,
                _ => DmFilter::Conversation,
            };
            let value = input.trim_start()[parts[0].len()..].trim();
            let id = if value.is_empty() || value == "all" {
                None
            } else {
                let mut args = refine_tokens(value)?;
                anyhow::ensure!(
                    args.len() == 1 && !args[0].trim().is_empty(),
                    "Usage: :{} <id|all> (quote IDs containing spaces)",
                    filter.name()
                );
                args.pop()
            };
            Ok(Command::DmFilter { filter, id })
        }
        "type" | ":type" => {
            let type_str = parts.get(1).copied().unwrap_or("all");
            let doc_type = parse_type_filter(type_str)?;
            Ok(Command::TypeFilter { doc_type })
        }
        "help" | ":help" | "h" | "?" => Ok(Command::Help {
            command: parts.get(1).map(ToString::to_string),
        }),
        "quit" | ":quit" | "exit" | "q" => Ok(Command::Quit),
        _ => anyhow::bail!(
            "Unknown command: {}. Type 'help' for available commands.",
            parts[0]
        ),
    }
}

fn parse_export_format(fmt: &str) -> Result<ExportFormat> {
    match fmt {
        "json" => Ok(ExportFormat::Json),
        "jsonl" => Ok(ExportFormat::Jsonl),
        "csv" => Ok(ExportFormat::Csv),
        "toon" => Ok(ExportFormat::Toon),
        _ => anyhow::bail!("Unknown export format: {fmt}. Use 'json', 'jsonl', 'csv', or 'toon'."),
    }
}

fn parse_type_filter(type_str: &str) -> Result<Option<crate::search::DocType>> {
    match type_str {
        "all" | "none" | "clear" => Ok(None),
        "tweet" | "tweets" | "t" => Ok(Some(crate::search::DocType::Tweet)),
        "like" | "likes" => Ok(Some(crate::search::DocType::Like)),
        "dm" | "dms" => Ok(Some(crate::search::DocType::DirectMessage)),
        "grok" => Ok(Some(crate::search::DocType::GrokMessage)),
        "bookmark" | "bookmarks" | "bm" => Ok(Some(crate::search::DocType::Bookmark)),
        _ => anyhow::bail!(
            "Unknown doc type: {type_str}. Use tweet, like, dm, grok, bookmark, or all."
        ),
    }
}

fn parse_list_target(s: &str) -> Result<ListTarget> {
    match s {
        "tweets" | "t" => Ok(ListTarget::Tweets),
        "likes" | "favorites" => Ok(ListTarget::Likes),
        "bookmarks" | "bookmark" | "bm" => Ok(ListTarget::Bookmarks),
        "dms" | "dm" | "messages" => Ok(ListTarget::Dms),
        "grok" | "grok-messages" => Ok(ListTarget::Grok),
        "conversations" | "convos" => Ok(ListTarget::Conversations),
        "followers" => Ok(ListTarget::Followers),
        "following" => Ok(ListTarget::Following),
        "blocks" | "blocked" => Ok(ListTarget::Blocks),
        "mutes" | "muted" => Ok(ListTarget::Mutes),
        _ => anyhow::bail!(
            "Unknown list target: {s}. Options: tweets, likes, bookmarks, dms, grok, conversations, followers, following, blocks, mutes"
        ),
    }
}

fn print_dm_result_attachments(result: &SearchResult) {
    if result.result_type != crate::SearchResultType::DirectMessage {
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
        println!("     Attachment: {location}");
    }
}

fn print_results(results: &[SearchResult], offset: usize, page_size: usize) {
    for (idx, result) in results.iter().skip(offset).take(page_size).enumerate() {
        let text = truncate_text(&result.text, 80);
        let type_badge = match result.result_type {
            crate::SearchResultType::Tweet => result.result_type.to_string().cyan(),
            crate::SearchResultType::Like => result.result_type.to_string().magenta(),
            crate::SearchResultType::DirectMessage => result.result_type.to_string().blue(),
            crate::SearchResultType::GrokMessage => result.result_type.to_string().green(),
            crate::SearchResultType::Bookmark => result.result_type.to_string().yellow(),
        };
        println!("{:>3}. [{}] {}", offset + idx + 1, type_badge, text);
        print_dm_result_attachments(result);
    }
    let remaining = results
        .len()
        .saturating_sub(offset.saturating_add(page_size));
    if remaining > 0 {
        println!(
            "{}",
            format!(
                "… {} more results available (type 'more')",
                format_number_usize(remaining)
            )
            .dimmed()
        );
    }
}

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

/// Format rich analytics (activity sparklines, distributions, and top tags) for REPL `stats`.
fn format_repl_analytics_summary(storage: &Storage) -> Result<String> {
    use crate::stats_analytics::{
        compute_full_analytics, format_dow_distribution, format_hourly_sparkline,
        format_length_distribution, format_likes_histogram, format_top_tags, sparkline_from_daily,
        sparkline_from_monthly,
    };
    use std::fmt::Write as _;

    let analytics = compute_full_analytics(storage, 5)?;
    let temporal = analytics.temporal;
    let engagement = analytics.engagement;
    let content = analytics.content;

    let mut out = String::new();
    let _ = writeln!(out, "{}", "Activity & Engagement Analytics".bold().cyan());
    let _ = writeln!(out, "{}", "─".repeat(CONTENT_DIVIDER_WIDTH));

    let daily_spark = sparkline_from_daily(&temporal.daily_counts, 24);
    if !daily_spark.is_empty() {
        let _ = writeln!(out, "  {:<20} {daily_spark}", "Daily Trend:");
    }

    let hourly_spark = format_hourly_sparkline(&temporal.hourly_distribution);
    if !hourly_spark.is_empty() {
        let _ = writeln!(out, "  {:<20} {hourly_spark}", "Hourly (00-23h):");
    }

    let monthly_spark = sparkline_from_monthly(&engagement.monthly_trend, 24);
    if !monthly_spark.is_empty() {
        let _ = writeln!(out, "  {:<20} {monthly_spark}", "Monthly Engagement:");
    }

    let tags_line = format_top_tags(&content.top_hashtags, "#");
    if !tags_line.is_empty() {
        let _ = writeln!(out, "  {:<20} {tags_line}", "Top Hashtags:");
    }

    let mentions_line = format_top_tags(&content.top_mentions, "@");
    if !mentions_line.is_empty() {
        let _ = writeln!(out, "  {:<20} {mentions_line}", "Top Mentions:");
    }

    let dow_chart = format_dow_distribution(&temporal.dow_distribution);
    if !dow_chart.is_empty() {
        let _ = writeln!(out, "\n  {}", "Day-of-Week Activity:".bold());
        for line in dow_chart.lines() {
            let _ = writeln!(out, "    {line}");
        }
    }

    let length_chart = format_length_distribution(&content.length_distribution);
    if !length_chart.is_empty() {
        let _ = writeln!(out, "\n  {}", "Tweet Length Distribution:".bold());
        for line in length_chart.lines() {
            let _ = writeln!(out, "    {line}");
        }
    }

    let likes_chart = format_likes_histogram(&engagement.likes_histogram);
    if !likes_chart.is_empty() {
        let _ = writeln!(out, "\n  {}", "Likes Histogram:".bold());
        for line in likes_chart.lines() {
            let _ = writeln!(out, "    {line}");
        }
    }

    Ok(out)
}

/// Print the startup banner with archive statistics.
fn print_startup_banner(storage: &Storage) {
    const VERSION: &str = env!("CARGO_PKG_VERSION");

    // Get archive stats
    let stats = storage.get_stats();
    let archive_info = storage.get_archive_info().ok().flatten();

    let username = archive_info
        .as_ref()
        .map_or("unknown", |info| info.username.as_str());

    println!();
    println!(
        "{}",
        "╭────────────────────────────────────────────────────────────╮".dimmed()
    );
    // Inner width is 60 chars: "  xf shell " (11) + "vX.X.X" (1+VERSION.len()) + padding
    let header_padding = " ".repeat(60usize.saturating_sub(12 + VERSION.len()));
    println!(
        "{}  {} {}{}{}",
        "│".dimmed(),
        "xf shell".cyan().bold(),
        format!("v{VERSION}").dimmed(),
        header_padding,
        "│".dimmed()
    );
    println!(
        "{}",
        "│                                                            │".dimmed()
    );

    // Archive info
    let archive_line = format!("  Archive: @{username}");
    // Use chars().count() for proper alignment with potential non-ASCII usernames
    let padding = 60usize.saturating_sub(archive_line.chars().count());
    println!(
        "{}{}{}{}",
        "│".dimmed(),
        archive_line,
        " ".repeat(padding),
        "│".dimmed()
    );

    // Stats line
    if let Ok(ref s) = stats {
        let stats_line = format!(
            "  Tweets: {} • DMs: {} • Likes: {}",
            format_number(s.tweets_count),
            format_number(s.dms_count),
            format_number(s.likes_count)
        );
        // Use chars().count() since "•" is a multi-byte UTF-8 character
        let padding = 60usize.saturating_sub(stats_line.chars().count());
        println!(
            "{}{}{}{}",
            "│".dimmed(),
            stats_line,
            " ".repeat(padding),
            "│".dimmed()
        );
    }

    println!(
        "{}",
        "│                                                            │".dimmed()
    );
    // Inner width is 60 chars. "  " prefix (2) + text (41) = 43, need 17 spaces padding.
    println!(
        "{}  {}{}",
        "│".dimmed(),
        "Type 'help' for commands, 'quit' to exit".dimmed(),
        "                 │".dimmed()
    );
    println!(
        "{}",
        "╰────────────────────────────────────────────────────────────╯".dimmed()
    );
    println!();
}

fn print_help(command: Option<&str>) {
    match command {
        Some("search" | "s") => {
            println!("{}", "search <query>".cyan());
            println!("  Search all indexed content (tweets, DMs, likes, Grok)");
            println!("  Aliases: s");
            println!("  Example: search hello world");
        }
        Some("list" | "l") => {
            println!("{}", "list [target]".cyan());
            println!("  List items from the archive");
            println!("  Aliases: l");
            println!(
                "  Targets: tweets, likes, dms, conversations, followers, following, blocks, mutes"
            );
            println!("  Example: list conversations --participant 42");
            println!("  Example: list tweets");
        }
        Some("refine" | "r") => {
            println!(
                "{}",
                "refine [text] [--types TYPE] [--since DATE] [--until DATE]".cyan()
            );
            println!("  Filter cached results by text, type, inclusive dates, or reply status");
            println!("  Reply filters: --replies-only or --no-replies");
            println!(
                "  Tweet filters: --lang CODE, --hashtag TAG, --media any|photo|video|gif|none"
            );
            println!("  Retweet filters: --retweets-only or --no-retweets (tweets only)");
            println!("  Message filters: --conversation ID and --sender ID (DMs by default; --types grok for Grok)");
            println!("  DM participant filter: --participant ID");
            println!("  Example: refine --participant 123 --sender 456");
            println!("  Aliases: r");
            println!("  Example: refine hello");
            println!("  Example: refine --types tweet --since \"last month\" --no-replies");
            println!("  Example: refine --lang en --hashtag rust --media video --no-retweets");
        }
        Some("more" | "m") => {
            println!("{}", "more".cyan());
            println!("  Show the next page of results");
            println!("  Aliases: m");
        }
        Some("show") => {
            println!("{}", "show <number>".cyan());
            println!("  Show full details of a result by its number");
            println!("  Example: show 1");
        }
        Some("conversation" | ":conversation") => {
            println!("{}", ":conversation <id|all>".cyan());
            println!("  Search DMs in one conversation. Use 'list conversations' to find its ID.");
            println!("  After ':type grok', search one exact chat_id from a Grok result instead.");
            println!("  Use ':conversation all' to clear the filter.");
        }
        Some("participant" | ":participant") => {
            println!("{}", ":participant <id|all>".cyan());
            println!("  Search messages in rooms where this exact account was a member.");
            println!("  Combine with :sender or :conversation. Use :participant all to clear.");
        }
        Some("sender" | ":sender") => {
            println!("{}", ":sender <id|all>".cyan());
            println!("  Search DMs written by this exact sender ID, including in group conversations.");
            println!("  After ':type grok', match the exact archived sender role instead.");
            println!("  Combine with ':conversation <id>' or use ':sender all' to clear.");
        }
        Some("context") => {
            println!("{}", "context [result-number]".cyan());
            println!(
                "  Read the archived DM conversation, Grok chat, or tweet thread in chronological order."
            );
            println!("  Without a number, use the last result selected by show or context.");
            println!("  The > marker identifies the selected result.");
        }
        Some("export" | "e") => {
            println!("{}", "export [format]".cyan());
            println!("  Export current search results");
            println!("  Aliases: e");
            println!("  Formats: json (default), csv");
            println!("  Example: export csv");
        }
        Some("stats") => {
            println!("{}", "stats [detailed]".cyan());
            println!(
                "  Show archive statistics, activity sparklines, and engagement distributions"
            );
        }
        Some("set") => {
            println!("{}", "set <name> <value>".cyan());
            println!("  Set a named variable for later use");
            println!("  Example: set myquery rust programming");
            println!("  Use: search $myquery");
            println!("  Reassign: set $myquery $myquery async");
            println!(r"  Literal dollars: refine '$price' or refine \$100");
        }
        Some("quit" | "exit" | "q") => {
            println!("{}", "quit".cyan());
            println!("  Exit the REPL");
            println!("  Aliases: exit, q");
        }
        Some("help" | "h" | "?") => {
            println!("{}", "help [command]".cyan());
            println!("  Show help for all commands or a specific command");
            println!("  Aliases: h, ?");
        }
        _ => {
            println!("{}", "Commands:".bold().cyan());
            println!("  search <query>  - search indexed content (s)");
            println!("  list [target]   - list tweets, likes, dms, etc (l)");
            println!("  refine <filter> - filter current results (r)");
            println!("  more            - show next page of results (m)");
            println!("  show <number>   - show full result details");
            println!("  context [n]     - read a DM conversation, Grok chat, or tweet thread");
            println!("  export [format] - export results as json/csv (e)");
            println!("  stats           - show archive statistics");
            println!("  set <n> <val>   - set a named variable");
            println!("  help [command]  - show help (h, ?)");
            println!("  quit            - exit (exit, q)");
            println!();
            println!("{}", "Variables:".dimmed());
            println!("  {} $1, $2, ... = Nth result ID", "•".dimmed());
            println!("  {} $_ = last shown result ID", "•".dimmed());
            println!("  {} $* = all result IDs", "•".dimmed());
            println!("  {} $name = named variable", "•".dimmed());
            println!();
            println!("{}", "Pipes:".dimmed());
            println!(
                "  {} Use | to chain commands: search rust | refine async",
                "•".dimmed()
            );
            println!();
            println!("{}", "Tips:".dimmed());
            println!("  {} Use Ctrl+C to cancel, Ctrl+D to quit", "•".dimmed());
            println!("  {} Arrow keys for history navigation", "•".dimmed());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ======================== Command Parsing Tests ========================

    #[test]
    fn test_parse_search_command() {
        let cmd = parse_command("search hello world").unwrap();
        assert!(matches!(cmd, Command::Search { query } if query == "hello world"));
    }

    #[test]
    fn test_parse_search_alias() {
        let cmd = parse_command("s rust programming").unwrap();
        assert!(matches!(cmd, Command::Search { query } if query == "rust programming"));
    }

    #[test]
    fn test_parse_search_empty_query_fails() {
        let result = parse_command("search");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_list_default_target() {
        let cmd = parse_command("list").unwrap();
        assert!(matches!(
            cmd,
            Command::List {
                target: ListTarget::Tweets,
                participant: None
            }
        ));
    }

    #[test]
    fn test_parse_list_with_target() {
        let cmd = parse_command("list likes").unwrap();
        assert!(matches!(
            cmd,
            Command::List {
                target: ListTarget::Likes,
                participant: None
            }
        ));
    }

    #[test]
    fn test_parse_list_alias() {
        let cmd = parse_command("l dms").unwrap();
        assert!(matches!(
            cmd,
            Command::List {
                target: ListTarget::Dms,
                participant: None
            }
        ));
    }

    #[test]
    fn test_parse_list_target_aliases() {
        // Test various target aliases
        assert!(matches!(
            parse_command("list favorites").unwrap(),
            Command::List {
                target: ListTarget::Likes,
                participant: None
            }
        ));
        assert!(matches!(
            parse_command("list dm").unwrap(),
            Command::List {
                target: ListTarget::Dms,
                participant: None
            }
        ));
        assert!(matches!(
            parse_command("list convos").unwrap(),
            Command::List {
                target: ListTarget::Conversations,
                participant: None
            }
        ));
        assert!(matches!(
            parse_command("list blocked").unwrap(),
            Command::List {
                target: ListTarget::Blocks,
                participant: None
            }
        ));
        assert!(matches!(
            parse_command("list muted").unwrap(),
            Command::List {
                target: ListTarget::Mutes,
                participant: None
            }
        ));
    }

    #[test]
    fn test_parse_list_invalid_target() {
        let result = parse_command("list invalid_target");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_refine_command() {
        let cmd = parse_command("refine keyword").unwrap();
        assert!(matches!(cmd, Command::Refine { filter } if filter == "keyword"));
    }

    #[test]
    fn test_parse_refine_alias() {
        let cmd = parse_command("r multiple words here").unwrap();
        assert!(matches!(cmd, Command::Refine { filter } if filter == "multiple words here"));
    }

    #[test]
    fn test_parse_refine_empty_fails() {
        let result = parse_command("refine");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_more_command() {
        let cmd = parse_command("more").unwrap();
        assert!(matches!(cmd, Command::More));
    }

    #[test]
    fn test_parse_more_alias() {
        let cmd = parse_command("m").unwrap();
        assert!(matches!(cmd, Command::More));
    }

    #[test]
    fn test_parse_show_command() {
        let cmd = parse_command("show 5").unwrap();
        assert!(matches!(cmd, Command::Show { index: 5 }));
    }

    #[test]
    fn test_parse_show_no_number_fails() {
        let result = parse_command("show");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_show_invalid_number_fails() {
        let result = parse_command("show abc");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_export_default_format() {
        let cmd = parse_command("export").unwrap();
        assert!(matches!(
            cmd,
            Command::Export {
                format: ExportFormat::Json
            }
        ));
    }

    #[test]
    fn test_parse_export_csv() {
        let cmd = parse_command("export csv").unwrap();
        assert!(matches!(
            cmd,
            Command::Export {
                format: ExportFormat::Csv
            }
        ));
    }

    #[test]
    fn test_parse_export_alias() {
        let cmd = parse_command("e json").unwrap();
        assert!(matches!(
            cmd,
            Command::Export {
                format: ExportFormat::Json
            }
        ));
    }

    #[test]
    fn test_parse_export_invalid_format() {
        let result = parse_command("export xml");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_stats_command() {
        let cmd = parse_command("stats").unwrap();
        assert!(matches!(cmd, Command::Stats));
    }

    #[test]
    fn test_parse_help_command() {
        let cmd = parse_command("help").unwrap();
        assert!(matches!(cmd, Command::Help { command: None }));
    }

    #[test]
    fn test_parse_help_with_topic() {
        let cmd = parse_command("help search").unwrap();
        assert!(matches!(cmd, Command::Help { command: Some(ref c) } if c == "search"));
    }

    #[test]
    fn test_parse_help_aliases() {
        assert!(matches!(
            parse_command("h").unwrap(),
            Command::Help { command: None }
        ));
        assert!(matches!(
            parse_command("?").unwrap(),
            Command::Help { command: None }
        ));
    }

    #[test]
    fn test_parse_quit_command() {
        let cmd = parse_command("quit").unwrap();
        assert!(matches!(cmd, Command::Quit));
    }

    #[test]
    fn test_parse_quit_aliases() {
        assert!(matches!(parse_command("exit").unwrap(), Command::Quit));
        assert!(matches!(parse_command("q").unwrap(), Command::Quit));
    }

    #[test]
    fn test_parse_unknown_command() {
        let result = parse_command("unknown_command");
        assert!(result.is_err());
    }

    // ======================== Prompt Formatting Tests ========================

    #[test]
    fn test_prompt_context_normal() {
        let ctx = PromptContext::Normal;
        // We can't easily test ReplSession::format_prompt directly,
        // but we can verify the enum variants exist and are used correctly
        assert!(matches!(ctx, PromptContext::Normal));
    }

    #[test]
    fn test_prompt_context_with_results() {
        let ctx = PromptContext::WithResults(42);
        assert!(matches!(ctx, PromptContext::WithResults(42)));
    }

    #[test]
    fn test_prompt_context_in_conversation() {
        let ctx = PromptContext::InConversation("abc123".to_string());
        assert!(matches!(ctx, PromptContext::InConversation(_)));
    }

    // ======================== Helper Function Tests ========================

    #[test]
    fn test_truncate_text_short() {
        let result = truncate_text("short text", 80);
        assert_eq!(result, "short text");
    }

    #[test]
    fn test_truncate_text_long() {
        let long_text = "a".repeat(100);
        let result = truncate_text(&long_text, 50);
        assert!(result.ends_with("..."));
        assert!(result.len() <= 50);
    }

    #[test]
    fn test_truncate_text_removes_newlines() {
        let result = truncate_text("line1\nline2\rline3", 80);
        assert!(!result.contains('\n'));
        assert!(!result.contains('\r'));
    }

    #[test]
    fn test_truncate_text_exact_length() {
        let text = "exactly ten";
        let result = truncate_text(text, 11);
        assert_eq!(result, text);
    }

    #[test]
    fn test_truncate_text_very_small_max_len() {
        // When max_len <= 3, we can't fit text + "...", so just truncate
        let result = truncate_text("hello", 2);
        assert_eq!(result, "he");
        assert_eq!(result.len(), 2);

        let result = truncate_text("hello", 3);
        assert_eq!(result, "hel");
        assert_eq!(result.len(), 3);
    }

    #[test]
    fn test_truncate_text_boundary_max_len() {
        // max_len = 4: just enough for 1 char + "..."
        let result = truncate_text("hello", 4);
        assert_eq!(result, "h...");
        assert_eq!(result.len(), 4);
    }

    // ======================== ReplConfig Tests ========================

    #[test]
    fn test_repl_config_default() {
        let config = ReplConfig::default();
        assert_eq!(config.prompt, "xf> ");
        assert_eq!(config.page_size, 10);
        assert!(!config.no_history);
        assert!(config.history_file.is_none());
        assert!(config.index_path.is_none());
    }

    #[test]
    fn test_repl_config_custom_values() {
        let config = ReplConfig {
            prompt: "custom> ".to_string(),
            page_size: 25,
            no_history: true,
            history_file: Some(PathBuf::from("/tmp/test_history")),
            index_path: Some(PathBuf::from("/tmp/test_index")),
        };
        assert_eq!(config.prompt, "custom> ");
        assert_eq!(config.page_size, 25);
        assert!(config.no_history);
        assert_eq!(
            config.history_file,
            Some(PathBuf::from("/tmp/test_history"))
        );
        assert_eq!(config.index_path, Some(PathBuf::from("/tmp/test_index")));
    }

    #[test]
    fn test_repl_config_clone() {
        let config = ReplConfig {
            prompt: "test> ".to_string(),
            page_size: 15,
            no_history: false,
            history_file: None,
            index_path: None,
        };
        let cloned = config.clone();
        assert_eq!(cloned.prompt, config.prompt);
        assert_eq!(cloned.page_size, config.page_size);
        assert_eq!(cloned.no_history, config.no_history);
        assert_eq!(cloned.history_file, config.history_file);
        assert_eq!(cloned.index_path, config.index_path);
    }

    // ======================== Prompt Base Extraction Tests ========================

    /// Helper to test prompt base extraction logic (same as `format_prompt` uses).
    fn extract_prompt_base(prompt_str: &str) -> &str {
        prompt_str.trim_end_matches("> ").trim_end_matches('>')
    }

    #[test]
    fn test_extract_prompt_base_default() {
        assert_eq!(extract_prompt_base("xf> "), "xf");
    }

    #[test]
    fn test_extract_prompt_base_custom() {
        assert_eq!(extract_prompt_base("myshell> "), "myshell");
    }

    #[test]
    fn test_extract_prompt_base_with_arrow_only() {
        assert_eq!(extract_prompt_base(">"), "");
    }

    #[test]
    fn test_extract_prompt_base_no_suffix() {
        assert_eq!(extract_prompt_base("test"), "test");
    }

    #[test]
    fn test_extract_prompt_base_with_spaces() {
        assert_eq!(extract_prompt_base("my app> "), "my app");
    }

    // ======================== ListTarget Tests ========================

    #[test]
    fn test_list_target_debug() {
        // Verify Debug trait is implemented
        let target = ListTarget::Tweets;
        let debug_str = format!("{target:?}");
        assert!(debug_str.contains("Tweets"));
    }

    #[test]
    fn test_list_target_copy() {
        let target = ListTarget::Likes;
        let copied = target;
        assert!(matches!(copied, ListTarget::Likes));
    }

    // ======================== ExportFormat Tests ========================

    #[test]
    fn test_export_format_debug() {
        let format = ExportFormat::Json;
        let debug_str = format!("{format:?}");
        assert!(debug_str.contains("Json"));
    }

    #[test]
    fn test_export_format_copy() {
        let format = ExportFormat::Csv;
        let copied = format;
        assert!(matches!(copied, ExportFormat::Csv));
    }

    // ======================== Edge Case Tests ========================

    #[test]
    fn test_parse_command_whitespace_handling() {
        // Leading/trailing whitespace should be handled
        let cmd = parse_command("  search  query  ").unwrap();
        assert!(matches!(cmd, Command::Search { query } if query == "query"));
    }

    #[test]
    fn test_parse_list_requires_lowercase() {
        // Targets must be lowercase
        let result = parse_command("list TWEETS");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_export_requires_lowercase() {
        // Formats must be lowercase
        let result = parse_command("export JSON");
        assert!(result.is_err());
    }

    #[test]
    fn test_empty_input_fails() {
        let result = parse_command("");
        assert!(result.is_err());
    }

    #[test]
    fn test_whitespace_only_fails() {
        let result = parse_command("   ");
        assert!(result.is_err());
    }

    // ======================== Tab Completion Tests ========================

    #[test]
    fn test_complete_command_empty() {
        let completer = XfCompleter;
        let completions = completer.get_completions("", 0);
        // Should return all commands
        assert!(!completions.is_empty());
        assert!(completions.iter().any(|p| p.display == "search"));
        assert!(completions.iter().any(|p| p.display == "list"));
        assert!(completions.iter().any(|p| p.display == "quit"));
    }

    #[test]
    fn test_complete_command_partial() {
        let completer = XfCompleter;
        let completions = completer.get_completions("se", 2);
        assert!(completions.iter().any(|p| p.display == "search"));
        // Should not include unrelated commands
        assert!(!completions.iter().any(|p| p.display == "quit"));
    }

    #[test]
    fn test_complete_command_s_aliases() {
        let completer = XfCompleter;
        let completions = completer.get_completions("s", 1);
        // s, search, show, stats should all match
        assert!(completions.iter().any(|p| p.display == "s"));
        assert!(completions.iter().any(|p| p.display == "search"));
        assert!(completions.iter().any(|p| p.display == "show"));
        assert!(completions.iter().any(|p| p.display == "stats"));
    }

    #[test]
    fn test_complete_list_target_empty() {
        let completer = XfCompleter;
        let completions = completer.get_completions("list ", 5);
        // Should return all list targets
        assert!(completions.iter().any(|p| p.display == "tweets"));
        assert!(completions.iter().any(|p| p.display == "likes"));
        assert!(completions.iter().any(|p| p.display == "dms"));
    }

    #[test]
    fn test_complete_list_target_partial() {
        let completer = XfCompleter;
        let completions = completer.get_completions("list tw", 7);
        assert!(completions.iter().any(|p| p.display == "tweets"));
        assert!(!completions.iter().any(|p| p.display == "likes"));
    }

    #[test]
    fn test_complete_list_alias() {
        let completer = XfCompleter;
        let completions = completer.get_completions("l ", 2);
        // l is alias for list, should complete targets
        assert!(completions.iter().any(|p| p.display == "tweets"));
    }

    #[test]
    fn test_complete_export_format_empty() {
        let completer = XfCompleter;
        let completions = completer.get_completions("export ", 7);
        assert!(completions.iter().any(|p| p.display == "json"));
        assert!(completions.iter().any(|p| p.display == "csv"));
    }

    #[test]
    fn test_complete_export_format_partial() {
        let completer = XfCompleter;
        let completions = completer.get_completions("export j", 8);
        assert!(completions.iter().any(|p| p.display == "json"));
        assert!(!completions.iter().any(|p| p.display == "csv"));
    }

    #[test]
    fn test_complete_two_tier_mode() {
        let completer = XfCompleter;
        for input in ["mode ", ":mode "] {
            let completions = completer.get_completions(input, input.len());
            assert_eq!(completions.len(), 4);
            assert!(
                completions
                    .iter()
                    .any(|pair| pair.replacement == "two-tier")
            );
        }
        let input = ":mode tw";
        let completions = completer.get_completions(input, input.len());
        assert_eq!(completions.len(), 1);
        assert_eq!(completions[0].replacement, "two-tier");
        let input = ":mode two-tier extra";
        assert!(completer.get_completions(input, input.len()).is_empty());
    }

    #[test]
    fn test_complete_help_topics() {
        let completer = XfCompleter;
        let completions = completer.get_completions("help ", 5);
        assert!(completions.iter().any(|p| p.display == "search"));
        assert!(completions.iter().any(|p| p.display == "list"));
    }

    #[test]
    fn test_complete_no_completions_after_search() {
        let completer = XfCompleter;
        // After "search " we don't complete anything (query is free-form)
        let completions = completer.get_completions("search ", 7);
        assert!(completions.is_empty());
    }

    #[test]
    fn test_complete_no_completions_inside_quotes() {
        let completer = XfCompleter;
        // Inside quotes should not complete
        let completions = completer.get_completions("search \"se", 10);
        assert!(completions.is_empty());
    }

    #[test]
    fn test_complete_no_completions_inside_single_quotes() {
        let completer = XfCompleter;
        let completions = completer.get_completions("search 'se", 10);
        assert!(completions.is_empty());
    }

    #[test]
    fn test_is_inside_quotes_false() {
        let completer = XfCompleter;
        assert!(!completer.is_inside_quotes("search query"));
        assert!(!completer.is_inside_quotes("\"complete\""));
        assert!(!completer.is_inside_quotes("'complete'"));
    }

    #[test]
    fn test_is_inside_quotes_true() {
        let completer = XfCompleter;
        assert!(completer.is_inside_quotes("search \"query"));
        assert!(completer.is_inside_quotes("search 'query"));
    }

    #[test]
    fn test_completion_deterministic_order() {
        let completer = XfCompleter;
        let completions1 = completer.get_completions("", 0);
        let completions2 = completer.get_completions("", 0);
        assert_eq!(completions1.len(), completions2.len());
        for (a, b) in completions1.iter().zip(completions2.iter()) {
            assert_eq!(a.display, b.display);
        }
    }

    #[test]
    fn test_completion_no_duplicates() {
        let completer = XfCompleter;
        let completions = completer.get_completions("", 0);
        let mut seen = std::collections::HashSet::new();
        for c in &completions {
            assert!(
                seen.insert(&c.display),
                "Duplicate completion: {}",
                c.display
            );
        }
    }

    // ======================== Set Command Parsing Tests ========================

    #[test]
    fn test_parse_set_command() {
        let cmd = parse_command("set myvar hello").unwrap();
        assert!(matches!(cmd, Command::Set { name, value } if name == "myvar" && value == "hello"));
    }

    #[test]
    fn test_parse_set_with_dollar_prefix() {
        // $myvar should be stripped to myvar
        let cmd = parse_command("set $myvar hello").unwrap();
        assert!(matches!(cmd, Command::Set { name, value } if name == "myvar" && value == "hello"));
    }

    #[test]
    fn test_parse_set_multiword_value() {
        let cmd = parse_command("set query rust programming language").unwrap();
        assert!(
            matches!(cmd, Command::Set { name, value } if name == "query" && value == "rust programming language")
        );
    }

    #[test]
    fn test_parse_set_missing_value_fails() {
        let result = parse_command("set varname");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_set_missing_name_fails() {
        let result = parse_command("set");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_set_empty_name_fails() {
        // set $ value should fail since $ alone is not a valid name
        let result = parse_command("set $ value");
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Invalid variable name")
        );
    }

    #[test]
    fn test_parse_set_invalid_chars_fails() {
        // Variable names with special characters should fail
        let result = parse_command("set $a$b value");
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Invalid variable name")
        );
    }

    #[test]
    fn test_parse_set_valid_underscore_name() {
        // Underscore should be valid in variable names
        let cmd = parse_command("set my_var hello").unwrap();
        assert!(
            matches!(cmd, Command::Set { name, value } if name == "my_var" && value == "hello")
        );
    }

    #[test]
    fn test_parse_set_valid_underscore_prefix() {
        // Variable names starting with underscore should be valid
        let cmd = parse_command("set _private secret").unwrap();
        assert!(
            matches!(cmd, Command::Set { name, value } if name == "_private" && value == "secret")
        );
    }

    #[test]
    fn test_parse_set_numeric_name_fails() {
        // Variable names starting with digit should be rejected
        // because $123 is interpreted as "result index 123", not "variable named 123"
        let result = parse_command("set 123 value");
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("Invalid variable name") && err.contains("start with a letter"),
            "Expected error about invalid name starting with digit, got: {err}"
        );
    }

    #[test]
    fn test_parse_set_numeric_prefix_fails() {
        // Even partial numeric prefix should fail
        let result = parse_command("set 1abc value");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_set_valid_with_numbers() {
        // Numbers in the middle/end of name are fine
        let cmd = parse_command("set var123 test").unwrap();
        assert!(matches!(cmd, Command::Set { name, value } if name == "var123" && value == "test"));

        let cmd = parse_command("set my2cents opinion").unwrap();
        assert!(
            matches!(cmd, Command::Set { name, value } if name == "my2cents" && value == "opinion")
        );
    }

    #[test]
    fn repl_assignments_preserve_targets_and_expand_values_before_search() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_tweets(&[
            sample_stats_tweet(
                "phrase",
                "2025-01-01T00:00:00Z",
                "rust async programming",
                0,
                0,
                &[],
                &[],
            ),
            sample_stats_tweet(
                "reversed",
                "2025-01-01T00:00:00Z",
                "async rust programming",
                0,
                0,
                &[],
                &[],
            ),
        ])?;
        let mut session = make_stats_test_session(storage);
        session.search_mode = SearchMode::Lexical;

        session.execute("set $topic rust async")?;
        session.execute("set $topic $topic programming")?;
        assert_eq!(session.named_vars["topic"], "rust async programming");
        assert!(!session.named_vars.contains_key("rust"));
        session.execute(r#"set $query "$topic" | search $query | set $selected $1"#)?;
        assert_eq!(
            session.last_query.as_deref(),
            Some("\"rust async programming\"")
        );
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].id, "phrase");
        assert_eq!(session.named_vars["selected"], "phrase");
        assert!(!session.in_pipeline);

        let before = session.named_vars.clone();
        for command in [
            "set $1 invalid",
            "set $topic$bad invalid",
            "set $topic",
            "set",
        ] {
            assert!(session.execute(command).is_err(), "{command}");
            assert_eq!(session.named_vars, before, "{command}");
            assert!(!session.in_pipeline);
        }
        Ok(())
    }

    #[test]
    fn repl_refinement_distinguishes_literal_dollars_from_variable_values() -> Result<()> {
        let mut session = make_stats_test_session(Storage::open_memory()?);
        let (mut rows, _, _) = create_test_session_vars();
        rows[0].text = "Archived $price is $100".into();
        rows[1].text = "Expanded replacement value".into();
        session.named_vars.insert("price".into(), "replacement".into());

        for command in [
            "refine '$price'",
            r"refine \$price",
            r#"refine "\$price""#,
            r"refine \$100",
        ] {
            session.last_results.clone_from(&rows);
            session.execute(command)?;
            assert_eq!(session.last_results.len(), 1, "{command}");
            assert_eq!(session.last_results[0].id, "tweet_001", "{command}");
        }
        session.last_results = rows;
        session.execute(r#"refine "$price""#)?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].id, "tweet_002");
        Ok(())
    }

    #[test]
    fn repl_expansion_preserves_downstream_query_quotes_and_escapes() -> Result<()> {
        let mut session = make_stats_test_session(Storage::open_memory()?);
        session.named_vars.insert("topic".into(), "rust async".into());
        for (input, expected) in [
            (r#"search "$topic""#, r#"search "rust async""#),
            ("search '$topic'", "search '$topic'"),
            (r"search \$topic", "search $topic"),
            (r"search \\$topic", r"search \\rust async"),
            (r#"search \" $topic"#, r#"search \" rust async"#),
            ("search don't $topic", "search don't rust async"),
            (r"search rust\|async $topic", r"search rust\|async rust async"),
            (
                r#"refine --conversation='$topic' "$topic""#,
                r#"refine --conversation='$topic' "rust async""#,
            ),
        ] {
            assert_eq!(session.substitute_vars(input), expected, "{input}");
        }
        Ok(())
    }

    #[test]
    fn repl_expanded_values_cannot_add_pipeline_stages_or_expand_recursively() -> Result<()> {
        let mut session = make_stats_test_session(Storage::open_memory()?);
        let value = "$topic | set injected yes";
        session.named_vars.insert("literal".into(), value.into());
        session.named_vars.insert("topic".into(), "replacement".into());

        session.execute("set $copy $literal | set $_private complete")?;
        assert_eq!(session.named_vars["copy"], value);
        assert_eq!(session.named_vars["_private"], "complete");
        assert!(!session.named_vars.contains_key("injected"));
        assert!(!session.in_pipeline);
        Ok(())
    }

    // ======================== Variable Substitution Tests ========================

    /// Helper to create a minimal test session state for variable substitution tests.
    fn create_test_session_vars() -> (Vec<SearchResult>, HashMap<String, String>, Option<usize>) {
        use crate::model::SearchResultType;
        use chrono::Utc;

        let results = vec![
            SearchResult {
                id: "tweet_001".to_string(),
                result_type: SearchResultType::Tweet,
                text: "First tweet".to_string(),
                score: 1.0,
                created_at: Utc::now(),
                highlights: vec![],
                metadata: serde_json::json!({}),
                rerank_score: None,
            },
            SearchResult {
                id: "tweet_002".to_string(),
                result_type: SearchResultType::Tweet,
                text: "Second tweet".to_string(),
                score: 0.9,
                created_at: Utc::now(),
                highlights: vec![],
                metadata: serde_json::json!({}),
                rerank_score: None,
            },
            SearchResult {
                id: "tweet_003".to_string(),
                result_type: SearchResultType::Tweet,
                text: "Third tweet".to_string(),
                score: 0.8,
                created_at: Utc::now(),
                highlights: vec![],
                metadata: serde_json::json!({}),
                rerank_score: None,
            },
        ];

        let mut named_vars = HashMap::new();
        named_vars.insert("myquery".to_string(), "rust async".to_string());
        named_vars.insert("user".to_string(), "alice".to_string());
        named_vars.insert("_private".to_string(), "secret_value".to_string());

        (results, named_vars, Some(1)) // last_selected = index 1 (second result)
    }

    /// Exercise the production expansion logic with a real session.
    fn substitute_vars_test(
        input: &str,
        results: &[SearchResult],
        named_vars: &HashMap<String, String>,
        last_selected: Option<usize>,
    ) -> String {
        let mut session = make_stats_test_session(Storage::open_memory().unwrap());
        session.last_results = results.to_vec();
        session.named_vars.clone_from(named_vars);
        session.last_selected = last_selected;
        session.substitute_vars(input)
    }

    #[test]
    fn test_substitute_var_numeric_first() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        let result = substitute_vars_test("show $1", &results, &named_vars, last_selected);
        assert_eq!(result, "show tweet_001");
    }

    #[test]
    fn test_substitute_var_numeric_second() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        let result = substitute_vars_test("show $2", &results, &named_vars, last_selected);
        assert_eq!(result, "show tweet_002");
    }

    #[test]
    fn test_substitute_var_numeric_out_of_range() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        // $99 doesn't exist, should be empty
        let result = substitute_vars_test("show $99", &results, &named_vars, last_selected);
        assert_eq!(result, "show ");
    }

    #[test]
    fn test_substitute_var_underscore() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        // $_ = last_selected which is index 1 = tweet_002
        let result = substitute_vars_test("show $_", &results, &named_vars, last_selected);
        assert_eq!(result, "show tweet_002");
    }

    #[test]
    fn test_substitute_var_star() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        let result = substitute_vars_test("echo $*", &results, &named_vars, last_selected);
        assert_eq!(result, "echo tweet_001 tweet_002 tweet_003");
    }

    #[test]
    fn test_substitute_var_named() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        let result = substitute_vars_test("search $myquery", &results, &named_vars, last_selected);
        assert_eq!(result, "search rust async");
    }

    #[test]
    fn test_substitute_var_named_multiple() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        let result = substitute_vars_test(
            "search $myquery by $user",
            &results,
            &named_vars,
            last_selected,
        );
        assert_eq!(result, "search rust async by alice");
    }

    #[test]
    fn test_substitute_var_unknown_named() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        // $unknown should be empty since it's not defined
        let result = substitute_vars_test("search $unknown", &results, &named_vars, last_selected);
        assert_eq!(result, "search ");
    }

    #[test]
    fn test_substitute_var_underscore_prefix() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        // $_private should be the variable _private, NOT $_ + literal "private"
        let result = substitute_vars_test("search $_private", &results, &named_vars, last_selected);
        assert_eq!(result, "search secret_value");
    }

    #[test]
    fn test_substitute_underscore_alone() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        // $_ alone should be last selected (index 1 = tweet_002)
        let result = substitute_vars_test("show $_", &results, &named_vars, last_selected);
        assert_eq!(result, "show tweet_002");
    }

    #[test]
    fn test_substitute_underscore_with_space() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        // "$_ foo" should be last selected + " foo"
        let result = substitute_vars_test("show $_ foo", &results, &named_vars, last_selected);
        assert_eq!(result, "show tweet_002 foo");
    }

    #[test]
    fn test_substitute_no_vars() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        let result =
            substitute_vars_test("search plain text", &results, &named_vars, last_selected);
        assert_eq!(result, "search plain text");
    }

    #[test]
    fn test_substitute_dollar_at_end() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        // $ at end of string should be kept as-is
        let result = substitute_vars_test("search $", &results, &named_vars, last_selected);
        assert_eq!(result, "search $");
    }

    #[test]
    fn test_substitute_mixed_vars() {
        let (results, named_vars, last_selected) = create_test_session_vars();
        let result = substitute_vars_test(
            "from $1 to $2 query $myquery",
            &results,
            &named_vars,
            last_selected,
        );
        assert_eq!(result, "from tweet_001 to tweet_002 query rust async");
    }

    // ======================== Pipe Parsing Tests ========================

    #[test]
    fn test_pipe_split_simple() {
        let input = "search rust | refine async";
        let segments: Vec<&str> = input.split('|').map(str::trim).collect();
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0], "search rust");
        assert_eq!(segments[1], "refine async");
    }

    #[test]
    fn test_pipe_split_multiple() {
        let input = "search rust | refine async | export json";
        let segments: Vec<&str> = input.split('|').map(str::trim).collect();
        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0], "search rust");
        assert_eq!(segments[1], "refine async");
        assert_eq!(segments[2], "export json");
    }

    #[test]
    fn test_pipe_split_no_pipe() {
        let input = "search rust programming";
        let segments: Vec<&str> = input.split('|').map(str::trim).collect();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0], "search rust programming");
    }

    #[test]
    fn test_pipe_split_with_extra_spaces() {
        let input = "search rust  |  refine async  |  more";
        let segments: Vec<&str> = input.split('|').map(str::trim).collect();
        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0], "search rust");
        assert_eq!(segments[1], "refine async");
        assert_eq!(segments[2], "more");
    }

    // ======================== SearchMode Tests ========================

    #[test]
    fn test_search_mode_display() {
        assert_eq!(SearchMode::Hybrid.to_string(), "hybrid");
        assert_eq!(SearchMode::Lexical.to_string(), "lexical");
        assert_eq!(SearchMode::Semantic.to_string(), "semantic");
        assert_eq!(SearchMode::TwoTier.to_string(), "two-tier");
    }

    #[test]
    fn test_search_mode_default() {
        assert_eq!(SearchMode::default(), SearchMode::Hybrid);
    }

    #[test]
    fn test_search_mode_from_str() {
        assert_eq!("hybrid".parse::<SearchMode>().unwrap(), SearchMode::Hybrid);
        assert_eq!("h".parse::<SearchMode>().unwrap(), SearchMode::Hybrid);
        assert_eq!(
            "lexical".parse::<SearchMode>().unwrap(),
            SearchMode::Lexical
        );
        assert_eq!("l".parse::<SearchMode>().unwrap(), SearchMode::Lexical);
        assert_eq!("lex".parse::<SearchMode>().unwrap(), SearchMode::Lexical);
        assert_eq!(
            "semantic".parse::<SearchMode>().unwrap(),
            SearchMode::Semantic
        );
        assert_eq!("s".parse::<SearchMode>().unwrap(), SearchMode::Semantic);
        assert_eq!("sem".parse::<SearchMode>().unwrap(), SearchMode::Semantic);
        for alias in [
            "two-tier",
            "twotier",
            "two_tier",
            "progressive",
            "2tier",
            "TWO-TIER",
        ] {
            assert_eq!(alias.parse::<SearchMode>().unwrap(), SearchMode::TwoTier);
            assert!(matches!(
                parse_command(&format!(":mode {alias}")).unwrap(),
                Command::Mode {
                    mode: SearchMode::TwoTier
                }
            ));
        }
    }

    #[test]
    fn test_search_mode_from_str_case_insensitive() {
        assert_eq!("HYBRID".parse::<SearchMode>().unwrap(), SearchMode::Hybrid);
        assert_eq!(
            "Lexical".parse::<SearchMode>().unwrap(),
            SearchMode::Lexical
        );
        assert_eq!(
            "SEMANTIC".parse::<SearchMode>().unwrap(),
            SearchMode::Semantic
        );
    }

    #[test]
    fn test_search_mode_from_str_invalid() {
        assert!("unknown".parse::<SearchMode>().is_err());
        assert!("".parse::<SearchMode>().is_err());
    }

    // ======================== IndexStatus Tests ========================

    #[test]
    fn test_index_status_default() {
        assert_eq!(IndexStatus::default(), IndexStatus::Ready);
    }

    #[test]
    fn test_index_status_label() {
        assert_eq!(IndexStatus::Ready.label(), "ready");
        assert_eq!(IndexStatus::Stale.label(), "stale");
        assert_eq!(IndexStatus::Missing.label(), "missing");
    }

    // ======================== ReplPrompt Tests ========================

    #[test]
    fn test_repl_prompt_render_plain() {
        let output = Output::new_piped();
        let prompt = ReplPrompt::default();
        let rendered = prompt.render(&output, SearchMode::Hybrid);

        assert!(
            !rendered.contains('['),
            "Plain prompt should not have markup"
        );
        assert!(rendered.contains("xf"));
        assert!(rendered.contains("hybrid"));
    }

    #[test]
    fn test_repl_prompt_render_modes() {
        let output = Output::new_piped();
        let prompt = ReplPrompt::default();

        for mode in [
            SearchMode::Hybrid,
            SearchMode::Lexical,
            SearchMode::Semantic,
        ] {
            let rendered = prompt.render(&output, mode);
            assert!(rendered.contains(&mode.to_string()));
        }
    }

    #[test]
    fn test_repl_prompt_with_results() {
        let output = Output::new_piped();
        let prompt = ReplPrompt::default();
        let rendered = prompt.render_with_results(&output, SearchMode::Hybrid, 42);

        assert!(rendered.contains("42"));
        assert!(rendered.contains("hybrid"));
    }

    #[test]
    fn test_repl_prompt_in_conversation() {
        let output = Output::new_piped();
        let prompt = ReplPrompt::default();
        let rendered = prompt.render_in_conversation(&output, SearchMode::Hybrid, "conv_123456789");

        assert!(rendered.contains("dm:"));
        assert!(rendered.contains("conv_123")); // Truncated to 8 chars
    }

    // ======================== HistoryEntry Tests ========================

    #[test]
    fn test_history_entry_creation() {
        let entry = HistoryEntry {
            query: "test query".into(),
            timestamp: chrono::Utc::now(),
            result_count: 10,
            duration_ms: 5.5,
        };
        assert_eq!(entry.query, "test query");
        assert_eq!(entry.result_count, 10);
        assert!((entry.duration_ms - 5.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_repl_history_empty() {
        let history = ReplHistory::new(&[], &Theme::default());
        assert!(history.entries.is_empty());
    }

    #[test]
    fn test_repl_history_with_entries() {
        let entries = vec![
            HistoryEntry {
                query: "first".into(),
                timestamp: chrono::Utc::now(),
                result_count: 10,
                duration_ms: 5.5,
            },
            HistoryEntry {
                query: "second".into(),
                timestamp: chrono::Utc::now(),
                result_count: 20,
                duration_ms: 7.2,
            },
        ];
        let history = ReplHistory::new(&entries, &Theme::default());
        assert_eq!(history.entries.len(), 2);
    }

    // ======================== ReplStatusLine Tests ========================

    #[test]
    fn test_status_line_render_plain() {
        let status_line = ReplStatusLine::new(
            PathBuf::from("/test/archive"),
            1000,
            IndexStatus::Ready,
            &Theme::default(),
        );
        let output = Output::new_piped();
        let rendered = status_line.render(&output);

        assert!(rendered.contains("1000"));
        assert!(rendered.contains("ready"));
        assert!(rendered.contains("archive"));
    }

    #[test]
    fn test_status_line_render_variants() {
        let theme = Theme::default();
        let output = Output::new_tty();

        for status in [IndexStatus::Ready, IndexStatus::Stale, IndexStatus::Missing] {
            let status_line =
                ReplStatusLine::new(PathBuf::from("/test/archive"), 1000, status, &theme);
            let rendered = status_line.render(&output);
            assert!(rendered.contains('●'), "Status line should have indicator");
        }
    }

    #[test]
    fn test_parse_repl_colon_and_extended_commands() {
        assert!(matches!(
            parse_command(":mode semantic").unwrap(),
            Command::Mode {
                mode: SearchMode::Semantic
            }
        ));
        assert!(matches!(
            parse_command("mode lexical").unwrap(),
            Command::Mode {
                mode: SearchMode::Lexical
            }
        ));
        assert!(matches!(
            parse_command(":history").unwrap(),
            Command::History
        ));
        assert!(matches!(parse_command(":clear").unwrap(), Command::Clear));
        assert!(matches!(parse_command(":status").unwrap(), Command::Status));
        assert!(matches!(parse_command("status").unwrap(), Command::Status));
        assert!(matches!(
            parse_command(":limit 25").unwrap(),
            Command::Limit { limit: 25 }
        ));
        assert!(matches!(
            parse_command(":type bookmark").unwrap(),
            Command::TypeFilter {
                doc_type: Some(crate::search::DocType::Bookmark)
            }
        ));
        assert!(matches!(
            parse_command(":type all").unwrap(),
            Command::TypeFilter { doc_type: None }
        ));
        assert!(matches!(
            parse_command("list bookmarks").unwrap(),
            Command::List {
                target: ListTarget::Bookmarks,
                participant: None
            }
        ));
        assert!(matches!(
            parse_command("list grok").unwrap(),
            Command::List {
                target: ListTarget::Grok,
                participant: None
            }
        ));
        assert!(matches!(
            parse_command("export toon").unwrap(),
            Command::Export {
                format: ExportFormat::Toon
            }
        ));
        assert!(matches!(
            parse_command("export jsonl").unwrap(),
            Command::Export {
                format: ExportFormat::Jsonl
            }
        ));
    }

    #[test]
    fn test_repl_show_dm_sets_in_conversation_context() {
        let theme = Theme::default();
        let prompt = ReplPrompt::new(&theme);
        assert_eq!(prompt.theme().primary, theme.primary);
        let status_line = ReplStatusLine::new(
            PathBuf::from("/test/archive"),
            42,
            IndexStatus::Ready,
            &theme,
        );
        assert_eq!(status_line.theme().primary, theme.primary);

        let storage = Storage::open_memory().unwrap();
        let mut session = ReplSession {
            storage,
            search: None,
            index_path: None,
            vector_index: None,
            embedder: None,
            query_model: None,
            query_dimensions: None,
            prefer_daemon: false,
            require_daemon: false,
            reranker: None,
            fuzzy: false,
            min_score: 0.0,
            semantic_identity: None,
            two_tier_config: crate::config::TwoTierConfig::default(),
            quality_refiner: crate::quality_deadline::QualityRefiner::default(),
            quality_cache: std::sync::Arc::default(),
            in_pipeline: false,
            search_mode: SearchMode::Hybrid,
            type_filter: None,
            conversation_filter: None,
            sender_filter: None,
            participant_filter: None,
            history_entries: Vec::new(),
            last_results: vec![SearchResult {
                result_type: crate::SearchResultType::DirectMessage,
                id: "dm_999".to_string(),
                text: "Hello DM".to_string(),
                created_at: Utc::now(),
                score: 1.0,
                highlights: vec![],
                metadata: serde_json::json!({ "conversation_id": "conv_1234567890" }),
                rerank_score: None,
            }],
            last_query: None,
            result_generation: None,
            result_dates_from_index: false,
            history_path: None,
            prompt_context: PromptContext::Normal,
            current_offset: 0,
            next_offset: 0,
            page_size: 10,
            prompt_str: "xf> ".to_string(),
            last_selected: None,
            named_vars: HashMap::new(),
        };
        session.run_show(1).unwrap();
        assert!(matches!(
            session.prompt_context,
            PromptContext::InConversation(ref cid) if cid == "conv_1234567890"
        ));
        let rendered = session.format_prompt();
        assert!(rendered.contains("[dm:conv_123]"));
    }

    #[test]
    fn context_follows_selected_dm_and_tweet_without_replacing_the_ranking() -> Result<()> {
        use crate::model::{DirectMessage, DmConversation};
        let stamp = "2025-01-02T00:00:00Z";
        let mut storage = Storage::open_memory()?;
        let parent = sample_stats_tweet(
            "parent",
            "2025-01-01T00:00:00Z",
            "previous post",
            0,
            0,
            &[],
            &[],
        );
        let mut child = sample_stats_tweet("same-id", stamp, "needle tweet", 0, 0, &[], &[]);
        child.in_reply_to_status_id = Some(parent.id.clone());
        storage.store_tweets(&[child.clone(), parent])?;
        let dm = |id: &str, text: &str, day: i64| DirectMessage {
            id: id.into(),
            conversation_id: "chat".into(),
            sender_id: "a".into(),
            recipient_id: "b".into(),
            created_at: DateTime::from_timestamp(day * 86400, 0).unwrap(),
            text: text.into(),
            urls: Vec::new(),
            media_urls: vec![
                "https://media.example/photo.jpg".into(),
                "https://media.example/missing.mp4".into(),
            ],
            media_paths: [(
                "https://media.example/photo.jpg".into(),
                "data/direct_messages_media/42-photo.jpg".into(),
            )]
            .into(),
        };
        storage.store_dm_conversations(&[DmConversation {
            conversation_id: "chat".into(),
            messages: vec![
                dm("after", "tomorrow", 3),
                dm("same-id", "needle dm", 2),
                dm("before", "yesterday", 1),
            ],
        }])?;
        let mut session = make_stats_test_session(storage);
        session.search_mode = SearchMode::Lexical;
        session.page_size = 1;
        session.run_search("needle")?;
        let ranking = result_keys(&session.last_results);
        assert_eq!(ranking.len(), 2);
        let dm_pos = ranking
            .iter()
            .position(|row| row.1 == crate::SearchResultType::DirectMessage)
            .unwrap();
        let tweet_pos = 1 - dm_pos;
        assert!(session.run_context(None, &mut Vec::new()).is_err());
        let mut output = Vec::new();
        session.run_context(Some(dm_pos + 1), &mut output)?;
        let transcript = String::from_utf8(output)?;
        assert!(transcript.contains("Conversation chat"));
        assert!(transcript.contains("Attachment: data/direct_messages_media/42-photo.jpg"));
        assert!(transcript.contains("Attachment: https://media.example/missing.mp4"));
        assert!(!transcript.contains("Attachment: https://media.example/photo.jpg"));
        assert!(transcript.contains("> 1970-01-03T00:00:00+00:00  a → b  [same-id]"));
        assert!(transcript.find("yesterday").unwrap() < transcript.find("needle dm").unwrap());
        assert!(transcript.find("needle dm").unwrap() < transcript.find("tomorrow").unwrap());
        assert!(!transcript.contains("previous post"));
        assert_eq!(session.last_selected, Some(dm_pos));
        session.run_show(tweet_pos + 1)?;
        assert!(matches!(
            session.prompt_context,
            PromptContext::WithResults(2)
        ));
        let mut output = Vec::new();
        session.run_context(None, &mut output)?;
        let thread = String::from_utf8(output)?;
        assert!(thread.contains("> 2025-01-02T00:00:00+00:00  [same-id]"));
        assert!(thread.find("previous post").unwrap() < thread.find("needle tweet").unwrap());
        assert!(!thread.contains("needle dm"));
        assert_eq!(result_keys(&session.last_results), ranking);
        assert_eq!((session.current_offset, session.next_offset), (0, 1));

        child.full_text = "changed tweet".into();
        session.storage.store_tweets(&[child])?;
        let mut output = Vec::new();
        let error = session
            .run_context(Some(dm_pos + 1), &mut output)
            .unwrap_err();
        assert!(error.to_string().contains("Archive changed"));
        assert!(output.is_empty());
        assert_eq!(session.last_selected, Some(tweet_pos));
        Ok(())
    }

    #[test]
    fn grok_context_preserves_precise_identity_and_the_search_snapshot() -> Result<()> {
        use crate::model::GrokMessage;

        let chat = "grok_雪_exact";
        let messages: Vec<_> = [
            (
                chat,
                "user",
                "2025-01-02T00:00:00Z",
                "opening question",
                None,
            ),
            (
                chat,
                "user",
                "2025-01-02T00:00:00.100000001Z",
                "needle selected message",
                Some("deepsearch"),
            ),
            (
                chat,
                "assistant",
                "2025-01-02T00:00:00.100000001Z",
                "same instant other role",
                Some("think"),
            ),
            (
                chat,
                "user",
                "2025-01-02T00:00:00.100000002Z",
                "same role next nanosecond",
                None,
            ),
            (
                chat,
                "assistant",
                "2025-01-02T00:00:00.900Z",
                "closing answer",
                None,
            ),
            (
                "grok_雪_exact_more",
                "user",
                "2025-01-02T00:00:00.100000001Z",
                "needle neighboring chat",
                None,
            ),
        ]
        .into_iter()
        .map(|(chat_id, sender, created_at, message, mode)| {
            Ok(GrokMessage {
                chat_id: chat_id.into(),
                sender: sender.into(),
                created_at: created_at.parse()?,
                message: message.into(),
                grok_mode: mode.map(str::to_owned),
            })
        })
        .collect::<Result<_>>()?;
        let selected_id = messages[1].search_document_id();

        for with_index in [false, true] {
            let mut storage = Storage::open_memory()?;
            storage.store_grok_messages(&messages)?;
            let search = if with_index {
                let search = SearchEngine::open_memory()?;
                let mut writer = search.writer(15_000_000)?;
                search.index_grok_messages(&mut writer, &messages)?;
                search.commit_for_storage(&mut writer, &storage)?;
                drop(writer);
                Some(search)
            } else {
                None
            };
            let mut session = make_stats_test_session(storage);
            session.search = search;
            session.search_mode = SearchMode::Lexical;
            session.type_filter = Some(crate::search::DocType::GrokMessage);
            session.page_size = 1;
            session.run_search("needle")?;
            assert_eq!(session.last_results.len(), 2);
            let position = session
                .last_results
                .iter()
                .position(|row| row.id == selected_id)
                .unwrap();
            session.run_more()?;
            session.run_show(position + 1)?;
            let snapshot = serde_json::to_value(&session.last_results)?;
            let query = session.last_query.clone();
            let generation = session.result_generation.clone();
            let dates_from_index = session.result_dates_from_index;
            let page = (
                session.current_offset,
                session.next_offset,
                session.page_size,
            );
            let mut exported_before = Vec::new();
            session.write_export(ExportFormat::Jsonl, &mut exported_before)?;

            let mut output = Vec::new();
            session.run_context(None, &mut output)?;
            let transcript = std::str::from_utf8(&output)?;
            assert!(transcript.starts_with(&format!("Grok chat {chat}\n")));
            assert!(transcript.contains(&format!(
                "> 2025-01-02T00:00:00.100000001+00:00  user (mode: deepsearch)  [{selected_id}]"
            )));
            assert!(transcript.contains("assistant (mode: think)"));
            assert_eq!(
                transcript
                    .lines()
                    .filter(|line| line.starts_with("> "))
                    .count(),
                1
            );
            let chronological = [
                "opening question",
                "same instant other role",
                "needle selected message",
                "same role next nanosecond",
                "closing answer",
            ]
            .map(|body| transcript.find(body).unwrap());
            assert!(chronological.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(!transcript.contains("neighboring chat"));
            assert_eq!(session.last_selected, Some(position));
            assert!(matches!(
                session.prompt_context,
                PromptContext::WithResults(2)
            ));

            let mut repeated = Vec::new();
            session.run_context(Some(position + 1), &mut repeated)?;
            assert_eq!(output, repeated);
            assert_eq!(serde_json::to_value(&session.last_results)?, snapshot);
            assert_eq!(session.last_query, query);
            assert_eq!(session.result_generation, generation);
            assert_eq!(session.result_dates_from_index, dates_from_index);
            assert_eq!(
                (
                    session.current_offset,
                    session.next_offset,
                    session.page_size
                ),
                page
            );
            let mut exported_after = Vec::new();
            session.write_export(ExportFormat::Jsonl, &mut exported_after)?;
            assert_eq!(exported_before, exported_after);
        }
        Ok(())
    }

    #[test]
    fn grok_context_rejects_missing_or_stale_messages_without_output_or_state_changes() -> Result<()>
    {
        let message = crate::model::GrokMessage {
            chat_id: "chat".into(),
            sender: "user".into(),
            created_at: "2025-01-02T00:00:00.100000001Z".parse()?,
            message: "needle selected message".into(),
            grok_mode: None,
        };
        let mut storage = Storage::open_memory()?;
        storage.store_grok_messages(std::slice::from_ref(&message))?;
        let mut session = make_stats_test_session(storage);
        session.search_mode = SearchMode::Lexical;
        session.run_search("needle")?;
        let original = session.last_results[0].clone();

        for chat in [serde_json::Value::Null, serde_json::json!("missing-chat")] {
            session.last_results[0].metadata["chat_id"] = chat;
            let snapshot = serde_json::to_value(&session.last_results)?;
            let mut output = Vec::new();
            assert!(session.run_context(Some(1), &mut output).is_err());
            assert!(output.is_empty());
            assert!(session.last_selected.is_none());
            assert!(matches!(
                session.prompt_context,
                PromptContext::WithResults(1)
            ));
            assert_eq!(serde_json::to_value(&session.last_results)?, snapshot);
        }

        session.last_results[0] = original.clone();
        session.last_results[0].id = "message-no-longer-present".into();
        let missing = serde_json::to_value(&session.last_results)?;
        let mut output = Vec::new();
        let error = session.run_context(Some(1), &mut output).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Selected Grok message is missing")
        );
        assert!(output.is_empty());
        assert!(session.last_selected.is_none());
        assert_eq!(serde_json::to_value(&session.last_results)?, missing);

        session.last_results[0] = original;
        session.run_context(Some(1), &mut Vec::new())?;
        let snapshot = serde_json::to_value(&session.last_results)?;
        let page = (session.current_offset, session.next_offset);
        let mut changed = message;
        changed.message = "updated conversation body".into();
        session.storage.store_grok_messages(&[changed])?;
        let mut output = Vec::new();
        let error = session.run_context(None, &mut output).unwrap_err();
        assert!(error.to_string().contains("Archive changed"));
        assert!(output.is_empty());
        assert_eq!(session.last_selected, Some(0));
        assert!(matches!(
            session.prompt_context,
            PromptContext::WithResults(1)
        ));
        assert_eq!((session.current_offset, session.next_offset), page);
        assert_eq!(serde_json::to_value(&session.last_results)?, snapshot);
        Ok(())
    }

    #[test]
    fn context_rejects_invalid_or_unsupported_selections() -> Result<()> {
        assert!(matches!(
            parse_command("context")?,
            Command::Context { index: None }
        ));
        assert!(matches!(
            parse_command("context 2")?,
            Command::Context { index: Some(2) }
        ));
        assert!(parse_command("context one").is_err());
        assert!(parse_command("context 1 2").is_err());
        let mut session = make_stats_test_session(Storage::open_memory()?);
        session.last_results.push(refinement_result(
            "like",
            crate::SearchResultType::Like,
            "2025-01-01T00:00:00Z",
            serde_json::json!({}),
        ));
        for index in [0, 1, 2] {
            let mut out = Vec::new();
            assert!(session.run_context(Some(index), &mut out).is_err());
            assert!(session.last_selected.is_none());
            assert!(out.is_empty());
        }
        Ok(())
    }

    #[test]
    fn test_repl_semantic_search_caches_vector_index_and_embedder() {
        use crate::embedder::Embedder;

        let mut storage = Storage::open_memory().unwrap();
        let tweet = crate::model::Tweet {
            id: "tw_cache_1".to_string(),
            referenced_tweets: Vec::new(),
            created_at: Utc::now(),
            full_text: "Rust async programming and zero copy".to_string(),
            source: Some("web".to_string()),
            favorite_count: 3,
            retweet_count: 1,
            lang: Some("en".to_string()),
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec!["rust".to_string()],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
        };
        storage.store_tweets(&[tweet]).unwrap();
        let hash_embedder = crate::hash_embedder::HashEmbedder::default();
        let emb = hash_embedder
            .embed("Rust async programming and zero copy")
            .unwrap();
        storage
            .store_embedding("tw_cache_1", "tweet", &emb, None)
            .unwrap();
        storage
            .set_embedding_model("default", hash_embedder.model_name())
            .unwrap();

        let mut session = ReplSession {
            storage,
            search: None,
            index_path: None,
            vector_index: None,
            embedder: None,
            query_model: None,
            query_dimensions: None,
            prefer_daemon: false,
            require_daemon: false,
            reranker: None,
            fuzzy: false,
            min_score: 0.0,
            semantic_identity: None,
            two_tier_config: crate::config::TwoTierConfig::default(),
            quality_refiner: crate::quality_deadline::QualityRefiner::default(),
            quality_cache: std::sync::Arc::default(),
            in_pipeline: false,
            search_mode: SearchMode::Semantic,
            type_filter: None,
            conversation_filter: None,
            sender_filter: None,
            participant_filter: None,
            history_entries: Vec::new(),
            last_results: Vec::new(),
            last_query: None,
            result_generation: None,
            result_dates_from_index: false,
            history_path: None,
            prompt_context: PromptContext::Normal,
            current_offset: 0,
            next_offset: 0,
            page_size: 10,
            prompt_str: "xf> ".to_string(),
            last_selected: None,
            named_vars: HashMap::new(),
        };

        assert!(session.vector_index.is_none());
        assert!(session.embedder.is_none());

        session.run_search("Rust async").unwrap();
        assert!(session.vector_index.is_some());
        assert!(session.embedder.is_some());
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].id, "tw_cache_1");

        // Second search reuses the cached vector_index and embedder
        session.run_search("zero copy").unwrap();
        assert_eq!(session.last_results.len(), 1);
    }

    fn pagination_test_session(with_index: bool) -> Result<ReplSession> {
        use crate::embedder::Embedder;

        let mut storage = Storage::open_memory()?;
        let mut tweets: Vec<_> = (0..260)
            .map(|index| {
                sample_stats_tweet(
                    &format!("tweet-{index:04}"),
                    "2025-01-01T00:00:00Z",
                    "paginationneedle searchable post",
                    0,
                    0,
                    &[],
                    &[],
                )
            })
            .collect();
        tweets[259].full_text = "paginationneedle searchable post tailtarget".into();
        tweets[259].created_at = "2026-01-01T00:00:00Z".parse()?;
        tweets[259].in_reply_to_status_id = Some("parent".into());
        tweets.push(sample_stats_tweet(
            "semantic-only",
            "2025-01-01T00:00:00Z",
            "A document found only by vector retrieval",
            0,
            0,
            &[],
            &[],
        ));
        storage.store_tweets(&tweets)?;
        let likes: Vec<_> = (0..5)
            .map(|index| crate::model::Like {
                tweet_id: format!("tweet-{index:04}"),
                full_text: Some("paginationneedle liked content".into()),
                expanded_url: None,
            })
            .collect();
        storage.store_likes(&likes)?;

        // Equal query scores make the vector ordering deterministic. This
        // fixture exercises pagination and type identity, not model quality.
        let embedder = crate::hash_embedder::HashEmbedder::default();
        let vector = embedder.embed("paginationneedle")?;
        let embeddings: Vec<_> = tweets
            .iter()
            .map(|tweet| (tweet.id.clone(), "tweet".into(), vector.clone(), None))
            .chain(
                likes
                    .iter()
                    .map(|like| (like.tweet_id.clone(), "like".into(), vector.clone(), None)),
            )
            .collect();
        storage.store_embeddings_batch_with_model(&embeddings, "default")?;
        storage.set_embedding_model("default", embedder.model_name())?;

        let search = if with_index {
            let search = SearchEngine::open_memory()?;
            let mut writer = search.writer(15_000_000)?;
            search.index_tweets(&mut writer, &tweets)?;
            search.index_likes(&mut writer, &likes)?;
            search.commit_for_storage(&mut writer, &storage)?;
            drop(writer);
            Some(search)
        } else {
            None
        };
        let mut session = make_stats_test_session(storage);
        session.search = search;
        session.page_size = 17;
        Ok(session)
    }

    fn result_keys(results: &[SearchResult]) -> Vec<(String, crate::SearchResultType)> {
        results
            .iter()
            .map(|result| (result.id.clone(), result.result_type))
            .collect()
    }

    fn two_tier_test_session() -> Result<(tempfile::TempDir, ReplSession)> {
        use crate::embedder::Embedder;

        let temp = tempfile::tempdir()?;
        let mut storage = Storage::open(&temp.path().join("archive.db"))?;
        let mut tweets: Vec<_> = (0..18)
            .map(|index| {
                sample_stats_tweet(
                    &format!("middle-{index:02}"),
                    "2025-01-01T00:00:00Z",
                    "an unrelated archived post",
                    0,
                    0,
                    &[],
                    &[],
                )
            })
            .collect();
        for id in ["fast-doc", "quality-doc"] {
            tweets.push(sample_stats_tweet(
                id,
                "2025-01-01T00:00:00Z",
                "an unrelated archived post",
                0,
                0,
                &[],
                &[],
            ));
        }
        storage.store_tweets(&tweets)?;
        storage.store_likes(&[crate::model::Like {
            tweet_id: "fast-doc".into(),
            full_text: Some("a separate liked post".into()),
            expanded_url: None,
        }])?;
        let embedder = crate::hash_embedder::HashEmbedder::default();
        let vector = embedder.embed_query("vectorneedle")?;
        let opposite: Vec<_> = vector.iter().map(|value| -value).collect();
        let mut neutral = vec![0.0; vector.len()];
        neutral[vector
            .iter()
            .position(|value| value.abs() < f32::EPSILON)
            .unwrap()] = 1.0;
        for slot in ["fast", "quality"] {
            let embeddings: Vec<_> = tweets
                .iter()
                .map(|tweet| {
                    let embedding = match (slot, tweet.id.as_str()) {
                        ("fast", "fast-doc") | ("quality", "quality-doc") => &vector,
                        ("fast", "quality-doc") | ("quality", "fast-doc") => &opposite,
                        _ => &neutral,
                    };
                    (tweet.id.clone(), "tweet".into(), embedding.clone(), None)
                })
                .chain(std::iter::once((
                    "fast-doc".into(),
                    "like".into(),
                    neutral.clone(),
                    None,
                )))
                .collect();
            storage.store_embeddings_batch_with_model(&embeddings, slot)?;
            storage.set_embedding_model(slot, embedder.model_name())?;
        }
        // Neither tier may accidentally reuse the selected single-pass model.
        storage.set_embedding_model("default", "unused-invalid-model")?;
        storage.set_primary_embedding_model_id("default")?;
        let mut session = make_stats_test_session(storage);
        session.search_mode = SearchMode::TwoTier;
        session.page_size = 3;
        session.two_tier_config.blend_factor = 0.8;
        session.two_tier_config.quality_timeout_ms = 5_000;
        Ok((temp, session))
    }

    #[test]
    fn grok_filters_keep_typed_scopes_and_cached_refinements_across_search_modes() -> Result<()> {
        use crate::embedder::Embedder;
        use crate::model::{DirectMessage, DmConversation, GrokMessage};

        let temp = tempfile::tempdir()?;
        let mut storage = Storage::open(temp.path().join("archive.db"))?;
        let chat = "chat_%'雪_under_score";
        let message = |chat: &str, sender: &str, nanos| GrokMessage {
            chat_id: chat.into(), message: "needle".into(), sender: sender.into(),
            created_at: DateTime::from_timestamp(1_700_000_000, nanos).unwrap(),
            grok_mode: None,
        };
        let selected = [message(chat, "assistant", 1), message(chat, "assistant", 2)];
        let mut messages: Vec<_> = (0..130).map(|i| message("outside", "user", i)).collect();
        messages.extend(selected.iter().cloned());
        messages.extend([message(chat, "user", 1), message("other_chat", "assistant", 1)]);
        let dm = DmConversation {
            conversation_id: chat.into(),
            messages: vec![DirectMessage {
                id: selected[0].search_document_id(), conversation_id: chat.into(),
                sender_id: "assistant".into(), recipient_id: "recipient".into(),
                text: "needle".into(), created_at: selected[0].created_at,
                urls: vec![], media_urls: vec![],
                media_paths: Default::default(),
            }],
        };
        storage.store_grok_messages(&messages)?;
        storage.store_dm_conversations(std::slice::from_ref(&dm))?;
        let model = crate::hash_embedder::HashEmbedder::default();
        let vector = model.embed_query("vectorneedle")?;
        let distant: Vec<_> = vector.iter().map(|value| -value).collect();
        let mut vectors: Vec<_> = messages.iter().map(|message| {
            let embedding = if message.chat_id == chat { &distant } else { &vector };
            (message.search_document_id(), "grok".into(), embedding.clone(), None)
        }).collect();
        vectors.push((dm.messages[0].id.clone(), "dm".into(), vector, None));
        for slot in ["default", "fast", "quality"] {
            storage.store_embeddings_batch_with_model(&vectors, slot)?;
            storage.set_embedding_model(slot, model.model_name())?;
        }
        storage.set_primary_embedding_model_id("default")?;
        let engine = SearchEngine::open_memory()?;
        {
            let mut writer = engine.writer(15_000_000)?;
            engine.index_grok_messages(&mut writer, &messages)?;
            engine.index_dms(&mut writer, &[dm])?;
            engine.commit_for_storage(&mut writer, &storage)?;
        }
        let mut engine = Some(engine);
        let mut session = make_stats_test_session(storage);
        session.page_size = 1;
        session.two_tier_config.quality_timeout_ms = 5_000;
        session.execute_single(":type grok")?;
        session.execute_single(&format!(":conversation \"{chat}\""))?;
        session.execute_single(":sender assistant")?;
        let selected_ids: HashSet<_> = selected.iter().map(GrokMessage::search_document_id).collect();
        for indexed in [false, true] {
            if indexed {
                session.search = engine.take();
            }
            for (mode, query) in [
                (SearchMode::Lexical, "needle"),
                (SearchMode::Semantic, "vectorneedle"),
                (SearchMode::Hybrid, "vectorneedle"),
                (SearchMode::TwoTier, "vectorneedle"),
            ] {
                session.search_mode = mode;
                session.run_search_with_initial(query, |page| {
                    assert_eq!(page.len(), 1);
                    assert!(page.iter().all(|row| selected_ids.contains(&row.id)
                        && row.result_type == crate::SearchResultType::GrokMessage));
                    Ok(())
                })?;
                assert_eq!(session.last_results.len(), 2, "{mode} indexed={indexed}");
                assert!(session.last_results.iter().all(|row| selected_ids.contains(&row.id)
                    && row.result_type == crate::SearchResultType::GrokMessage));
                session.execute_single("more")?;
                assert_eq!(session.current_offset, 1);
            }
        }
        let snapshot = serde_json::to_value(&session.last_results)?;
        session.last_selected = Some(1);
        for command in [":type all", ":type dm", ":type tweet", ":participant user"] {
            assert!(session.execute_single(command).is_err(), "{command}");
            assert_eq!(serde_json::to_value(&session.last_results)?, snapshot);
            assert_eq!(session.last_selected, Some(1));
            assert_eq!(session.type_filter, Some(crate::search::DocType::GrokMessage));
        }
        // A different scope must also replace warmed quality membership.
        session.execute_single(":sender user")?;
        session.two_tier_config.blend_factor = 1.0;
        session.run_search("vectorneedle")?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].metadata["sender"], "user");
        session.execute_single(":conversation missing")?;
        session.require_daemon = true;
        session.two_tier_config.quality_model = Some("unavailable-model".into());
        session.run_search_with_initial("vectorneedle", |_| panic!("empty chat produced a preview"))?;
        assert!(session.last_results.is_empty());

        session.require_daemon = false;
        session.execute_single(":conversation all")?;
        session.execute_single(":sender all")?;
        session.execute_single(":type all")?;
        session.search_mode = SearchMode::Lexical;
        session.run_search("needle")?;
        let original = session.last_results.clone();
        for filter in [
            "--types grok --participant user",
            "--types dm,grok --conversation missing",
            "--types all --sender assistant",
        ] {
            assert!(session.run_refine(filter).is_err(), "{filter}");
            assert_eq!(serde_json::to_value(&session.last_results)?, serde_json::to_value(&original)?);
        }
        session.run_refine(&format!("--types grok --conversation \"{chat}\" --sender assistant"))?;
        assert_eq!(session.last_results.len(), 2);
        assert!(session.last_results.iter().all(|row| selected_ids.contains(&row.id)
            && row.result_type == crate::SearchResultType::GrokMessage));
        session.last_results = original;
        session.run_refine(&format!("--conversation \"{chat}\" --sender assistant"))?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].result_type, crate::SearchResultType::DirectMessage);
        Ok(())
    }

    #[test]
    fn dm_filters_intersect_before_ranking_across_search_modes() -> Result<()> {
        use crate::embedder::Embedder;
        use crate::model::{DirectMessage, DmConversation};

        let temp = tempfile::tempdir()?;
        let mut storage = Storage::open(temp.path().join("archive.db"))?;
        let conversations: Vec<_> = [
            ("first", "shared", "sender"),
            ("first", "different", "other"),
            ("second", "elsewhere", "sender"),
        ]
            .into_iter()
            .map(|(room, id, sender)| DmConversation {
                conversation_id: room.into(),
                messages: vec![DirectMessage {
                    id: id.into(),
                    conversation_id: room.into(),
                    sender_id: sender.into(),
                    recipient_id: "recipient".into(),
                    text: "needle".into(),
                    created_at: Utc::now(),
                    urls: Vec::new(),
                    media_urls: Vec::new(),
                    media_paths: Default::default(),
                }],
            })
            .collect();
        let tweet = sample_stats_tweet("shared", "2025-01-01T00:00:00Z", "needle", 0, 0, &[], &[]);
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        storage.store_dm_conversations(&conversations)?;
        let embedder = crate::hash_embedder::HashEmbedder::default();
        let vector = embedder.embed_query("vectorneedle")?;
        for slot in ["default", "fast", "quality"] {
            for (kind, id) in [
                ("dm", "shared"),
                ("dm", "different"),
                ("dm", "elsewhere"),
                ("tweet", "shared"),
            ] {
                storage.store_embedding_with_model(id, kind, &vector, None, slot)?;
            }
            storage.set_embedding_model(slot, embedder.model_name())?;
        }
        storage.set_primary_embedding_model_id("default")?;
        let engine = SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        engine.index_tweets(&mut writer, &[tweet])?;
        engine.index_dms(&mut writer, &conversations)?;
        engine.commit_for_storage(&mut writer, &storage)?;
        drop(writer);
        let mut session = make_stats_test_session(storage);
        assert!(matches!(
            parse_command(r#":conversation "room's | one""#)?,
            Command::DmFilter { filter: DmFilter::Conversation, id: Some(id) } if id == "room's | one"
        ));
        assert!(matches!(
            parse_command(r#":sender "all""#)?,
            Command::DmFilter { filter: DmFilter::Sender, id: Some(id) } if id == "all"
        ));
        assert!(parse_command(":sender two ids").is_err());
        assert!(matches!(parse_command(r#":participant "all""#)?,
            Command::DmFilter { filter: DmFilter::Participant, id: Some(id) } if id == "all"));
        assert!(parse_command(":participant two ids").is_err());
        session.execute_single(":type tweet")?;
        assert!(session.execute_single(":sender sender").is_err());
        assert!(session.execute_single(":conversation first").is_err());
        session.execute_single(":type all")?;
        session.execute_single(":sender sender")?;
        session.search_mode = SearchMode::Lexical;
        session.run_search("needle")?;
        assert_eq!(session.last_results.len(), 2);
        assert!(
            session.last_results.iter().all(|r| r.metadata["sender_id"] == "sender")
        );
        assert!(session.execute_single(":type tweet").is_err());
        session.execute_single(":participant other")?;
        assert!(session.last_results.is_empty());
        assert!(session.format_prompt().contains("[participant "));
        session.run_search("needle")?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].id, "shared");
        session.execute_single(":conversation first")?;
        assert!(session.last_results.is_empty());
        assert!(session.format_prompt().contains("[sender \"sender\"]"));
        assert!(session.format_prompt().contains("first"));
        assert!(session.execute_single(":type tweet").is_err());
        session.run_search("needle")?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].metadata["conversation_id"], "first");
        session.search = Some(engine);
        for (mode, query) in [
            (SearchMode::Lexical, "needle"),
            (SearchMode::Semantic, "vectorneedle"),
            (SearchMode::Hybrid, "vectorneedle"),
            (SearchMode::TwoTier, "vectorneedle"),
        ] {
            session.search_mode = mode;
            session.two_tier_config.blend_factor = 0.5;
            session.two_tier_config.quality_timeout_ms = 5_000;
            session.run_search_with_initial(query, |page| {
                assert!(
                    page.iter().all(|r| r.id == "shared"
                        && r.result_type == crate::SearchResultType::DirectMessage)
                );
                Ok(())
            })?;
            assert_eq!(session.last_results.len(), 1, "{mode}");
            assert_eq!(session.last_results[0].id, "shared");
            assert_eq!(session.last_results[0].metadata["sender_id"], "sender");
        }
        session.execute_single(":participant all")?;
        assert!(!session.format_prompt().contains("[participant "));
        // Warmed quality data must respect changes to the active filters.
        session.execute_single(":sender other")?;
        assert!(session.last_results.is_empty());
        session.two_tier_config.blend_factor = 1.0;
        session.run_search("vectorneedle")?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].id, "different");
        session.execute_single(":conversation second")?;
        session.run_search_with_initial("vectorneedle", |_| {
            panic!("unexpected preview for empty intersection")
        })?;
        assert!(session.last_results.is_empty());
        session.execute_single(":sender sender")?;
        assert!(session.last_results.is_empty());
        assert!(session.last_selected.is_none());
        session.two_tier_config.blend_factor = 1.0;
        session.run_search("vectorneedle")?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].id, "elsewhere");
        session.execute_single(":conversation missing")?;
        session.two_tier_config.quality_model = Some("unavailable-model".into());
        session.run_search_with_initial("vectorneedle", |_| panic!("unexpected empty-room preview"))?;
        assert!(session.last_results.is_empty());
        session.execute_single(":conversation all")?;
        session.search_mode = SearchMode::Lexical;
        session.run_search("needle")?;
        assert_eq!(session.last_results.len(), 2);
        assert!(session.format_prompt().contains("[sender "));
        session.execute_single(":sender all")?;
        assert!(!session.format_prompt().contains("[sender "));
        session.run_search("needle")?;
        assert_eq!(session.last_results.len(), 4);
        Ok(())
    }

    #[test]
    fn explicit_queries_constrain_shell_previews_and_complete_snapshots() -> Result<()> {
        for indexed in [false, true] {
            let mut session = pagination_test_session(indexed)?;
            session.search_mode = SearchMode::Hybrid;
            session.run_search("paginationneedle NOT liked")?;
            assert_eq!(session.last_results.len(), 260);
            assert!(session.last_results.iter().all(|row| {
                row.result_type == crate::SearchResultType::Tweet && row.id != "semantic-only"
            }));
            session.run_search("paginationneedle AND impossible")?;
            assert!(session.last_results.is_empty());
            session.run_search("paginationneedle")?;
            assert!(
                session
                    .last_results
                    .iter()
                    .any(|row| row.id == "semantic-only")
            );
        }

        let (_temp, mut session) = two_tier_test_session()?;
        let mut preview = Vec::new();
        session.run_search_with_initial(r#""separate liked""#, |page| {
            preview = result_keys(page);
            Ok(())
        })?;
        let expected = vec![("fast-doc".to_owned(), crate::SearchResultType::Like)];
        assert_eq!(preview, expected);
        assert_eq!(result_keys(&session.last_results), expected);
        session.two_tier_config.quality_timeout_ms = 0;
        session.run_search("type:like AND sep*")?;
        assert_eq!(result_keys(&session.last_results), expected);
        Ok(())
    }

    #[test]
    fn repl_two_tier_refines_once_and_preserves_complete_snapshot() -> Result<()> {
        let (_temp, mut session) = two_tier_test_session()?;
        let mut initial = Vec::new();
        session.run_search_with_initial("vectorneedle", |page| {
            initial = result_keys(page);
            Ok(())
        })?;
        assert_eq!(initial.len(), 3);
        assert_eq!(
            initial[0],
            ("fast-doc".into(), crate::SearchResultType::Tweet)
        );
        assert_eq!(session.last_results[0].id, "quality-doc");
        assert_eq!(session.last_results.len(), 21);
        assert_eq!(session.history_entries.len(), 1);
        assert_eq!(session.history_entries[0].result_count, 21);
        assert_eq!((session.current_offset, session.next_offset), (0, 3));
        let ranking = result_keys(&session.last_results);
        assert!(ranking.contains(&("fast-doc".into(), crate::SearchResultType::Tweet)));
        assert!(ranking.contains(&("fast-doc".into(), crate::SearchResultType::Like)));
        let mut displayed = result_keys(&session.last_results[..session.next_offset]);
        session.execute_single(":limit 5")?;
        while session.next_offset < session.last_results.len() {
            session.run_more()?;
            displayed.extend(result_keys(
                &session.last_results[session.current_offset..session.next_offset],
            ));
        }
        assert_eq!(displayed, ranking);
        session.run_show(1)?;
        assert_eq!(session.substitute_vars("$1 $_"), "quality-doc quality-doc");
        let mut exported = Vec::new();
        session.write_export(ExportFormat::Json, &mut exported)?;
        let exported: Vec<SearchResult> = serde_json::from_slice(&exported)?;
        assert_eq!(result_keys(&exported), ranking);
        session.run_refine("--types like")?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(
            session.last_results[0].result_type,
            crate::SearchResultType::Like
        );
        assert_eq!(session.history_entries.len(), 1);
        Ok(())
    }

    #[test]
    fn shell_revalidates_model_selection_when_fast_vectors_are_cached_as_primary() -> Result<()> {
        let (_temp, mut session) = two_tier_test_session()?;
        session.storage.set_primary_embedding_model_id("fast")?;
        session.query_model = Some("hash".into());
        session.search_mode = SearchMode::Semantic;
        session.run_search("vectorneedle")?;
        let primary = result_keys(&session.last_results);

        // Switching modes uses a different model setting for the same slot.
        // A warm vector cache must behave exactly like a cold one.
        session.search_mode = SearchMode::TwoTier;
        session.two_tier_config.blend_factor = 0.0;
        session.two_tier_config.fast_model = Some("all-MiniLM-L6-v2".into());
        let error = session.run_search("vectorneedle").unwrap_err();
        assert!(format!("{error:#}").contains("differs from the fast index model"));
        assert_eq!(result_keys(&session.last_results), primary);

        // Recorded tier models take precedence over the shared fallback. For
        // single-pass semantic search the shared selection must match instead.
        session.two_tier_config.fast_model = None;
        session.query_model = Some("all-MiniLM-L6-v2".into());
        session.run_search("vectorneedle")?;
        assert_eq!(session.last_results[0].id, "fast-doc");
        session.search_mode = SearchMode::Semantic;
        let error = session.run_search("vectorneedle").unwrap_err();
        assert!(format!("{error:#}").contains("differs from the fast index model"));
        Ok(())
    }

    #[test]
    fn shell_enforces_configured_dimensions_on_cached_fast_and_quality_tiers() -> Result<()> {
        let (_temp, mut session) = two_tier_test_session()?;
        session.run_search("vectorneedle")?;
        let snapshot = result_keys(&session.last_results);
        session.query_dimensions = Some(128);
        for (blend, tier) in [(0.0, "fast"), (0.5, "fast"), (1.0, "quality")] {
            session.two_tier_config.blend_factor = blend;
            let error = session.run_search("vectorneedle").unwrap_err();
            let expected = format!("do not match the {tier} index dimension");
            assert!(format!("{error:#}").contains(&expected));
            assert_eq!(result_keys(&session.last_results), snapshot);
        }
        assert_eq!(session.history_entries.len(), 1);
        Ok(())
    }

    #[test]
    fn repl_two_tier_zero_budget_skips_quality_and_refreshes_fast_slot() -> Result<()> {
        use crate::embedder::Embedder;

        let (_temp, mut session) = two_tier_test_session()?;
        session.two_tier_config.quality_timeout_ms = 0;
        session
            .storage
            .set_embedding_model("quality", "unavailable-quality-model")?;
        session.run_search_with_initial("vectorneedle", |_| {
            anyhow::bail!("zero budget must not publish an initial phase")
        })?;
        assert_eq!(session.last_results[0].id, "fast-doc");
        let identity = session.semantic_identity.clone();
        assert_eq!(identity.as_ref().unwrap().0, "fast");
        session.run_search_with_initial("vectorneedle", |_| Ok(()))?;
        assert_eq!(session.semantic_identity, identity);

        let vector = crate::hash_embedder::HashEmbedder::default().embed_query("vectorneedle")?;
        let opposite: Vec<_> = vector.iter().map(|value| -value).collect();
        session
            .storage
            .store_embedding_with_model("fast-doc", "tweet", &opposite, None, "fast")?;
        session.storage.store_embedding_with_model(
            "quality-doc",
            "tweet",
            &vector,
            None,
            "fast",
        )?;
        session.run_search_with_initial("vectorneedle", |_| Ok(()))?;
        assert_eq!(session.last_results[0].id, "quality-doc");
        assert_ne!(session.semantic_identity, identity);
        assert_eq!(session.last_results.len(), 21);
        Ok(())
    }

    #[test]
    fn repl_two_tier_unavailable_quality_preserves_fast_snapshot_or_errors_when_required()
    -> Result<()> {
        let (_temp, mut session) = two_tier_test_session()?;
        session
            .storage
            .set_embedding_model("quality", "unavailable-quality-model")?;
        let mut initial_calls = 0;
        session.run_search_with_initial("vectorneedle", |_| {
            initial_calls += 1;
            Ok(())
        })?;
        assert_eq!(initial_calls, 1);
        assert_eq!(session.last_results[0].id, "fast-doc");
        let snapshot = serde_json::to_value(&session.last_results)?;
        session.last_selected = Some(0);
        session.two_tier_config.blend_factor = 1.0;
        let error = session
            .run_search_with_initial("vectorneedle", |_| {
                anyhow::bail!("required quality must not publish a fast phase")
            })
            .unwrap_err();
        assert!(error.to_string().contains("unknown embedder"));
        assert_eq!(serde_json::to_value(&session.last_results)?, snapshot);
        assert_eq!(session.history_entries.len(), 1);
        assert_eq!(session.last_selected, Some(0));
        Ok(())
    }

    #[test]
    fn shell_score_cutoff_requires_quality_when_no_fast_rows_qualify() -> Result<()> {
        use crate::embedder::Embedder;
        let (_temp, mut session) = two_tier_test_session()?;
        let doc = sample_stats_tweet(
            "both-lanes",
            "2025-01-01T00:00:00Z",
            "vectorneedle",
            0,
            0,
            &[],
            &[],
        );
        session.storage.store_tweets(&[doc])?;
        let query = crate::hash_embedder::HashEmbedder::default().embed_query("vectorneedle")?;
        session
            .storage
            .store_embedding_with_model("both-lanes", "tweet", &query, None, "quality")?;
        // Single-lane RRF contributions are below this threshold. Only the
        // quality tier overlaps the lexical result, so quality must run.
        session.min_score = 0.025;
        session.two_tier_config.quality_timeout_ms = 0;
        session.run_search_with_initial("vectorneedle", |_| {
            anyhow::bail!("No eligible fast page")
        })?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].id, "both-lanes");
        assert!(session.last_results[0].score >= session.min_score);
        assert_eq!(session.history_entries.last().unwrap().result_count, 1);
        let mut bytes = Vec::new();
        session.write_export(ExportFormat::Json, &mut bytes)?;
        let exported: Vec<SearchResult> = serde_json::from_slice(&bytes)?;
        assert_eq!(result_keys(&exported), result_keys(&session.last_results));

        session.two_tier_config.blend_factor = 0.0;
        session.run_search("vectorneedle")?;
        assert!(session.last_results.is_empty());
        assert_eq!(session.next_offset, 0);
        Ok(())
    }

    #[test]
    fn repl_two_tier_empty_filtered_page_requires_quality_even_with_zero_budget() -> Result<()> {
        use crate::embedder::Embedder;

        let (_temp, mut session) = two_tier_test_session()?;
        session.storage.connection().execute(
            "DELETE FROM embeddings WHERE model_id = 'fast' AND doc_type = 'like'",
            [],
        )?;
        let vector = crate::hash_embedder::HashEmbedder::default().embed_query("vectorneedle")?;
        session
            .storage
            .store_embedding_with_model("fast-doc", "tweet", &vector, None, "fast")?;
        session.type_filter = Some(crate::search::DocType::Like);
        session.two_tier_config.quality_timeout_ms = 0;
        session.run_search_with_initial("vectorneedle", |_| {
            anyhow::bail!("an empty filtered fast page is not a usable fallback")
        })?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(
            session.last_results[0].result_type,
            crate::SearchResultType::Like
        );
        assert_eq!(session.last_results[0].id, "fast-doc");
        Ok(())
    }

    #[test]
    fn repl_two_tier_fileless_archive_reports_unavailable_when_quality_is_required() -> Result<()> {
        use crate::embedder::Embedder;

        let mut session = pagination_test_session(false)?;
        let embedder = crate::hash_embedder::HashEmbedder::default();
        let vector = embedder.embed_query("paginationneedle")?;
        for slot in ["fast", "quality"] {
            session.storage.store_embedding_with_model(
                "tweet-0000",
                "tweet",
                &vector,
                None,
                slot,
            )?;
            session
                .storage
                .set_embedding_model(slot, embedder.model_name())?;
        }
        session.search_mode = SearchMode::TwoTier;
        session.two_tier_config.quality_timeout_ms = 5_000;
        session.run_search_with_initial("paginationneedle", |_| Ok(()))?;
        assert_eq!(session.history_entries.len(), 1);
        let snapshot = serde_json::to_value(&session.last_results)?;
        session.two_tier_config.blend_factor = 1.0;
        let error = session
            .run_search_with_initial("paginationneedle", |_| Ok(()))
            .unwrap_err();
        assert!(error.to_string().contains("file-backed archive database"));
        assert_eq!(serde_json::to_value(&session.last_results)?, snapshot);
        assert_eq!(session.history_entries.len(), 1);
        Ok(())
    }

    #[test]
    fn repl_two_tier_pipeline_uses_final_snapshot_and_restores_context() -> Result<()> {
        let (_temp, mut session) = two_tier_test_session()?;
        assert!(session.execute(":mode two-tier | search vectorneedle | set winner $1")?);
        assert_eq!(
            session.named_vars.get("winner").map(String::as_str),
            Some("quality-doc")
        );
        assert_eq!(session.history_entries.len(), 1);
        assert!(!session.in_pipeline);
        assert!(session.execute(":mode two-tier | :limit 0").is_err());
        assert!(!session.in_pipeline);
        assert!(!session.execute(":mode two-tier | quit")?);
        assert!(!session.in_pipeline);
        Ok(())
    }

    #[test]
    fn repl_two_tier_rejects_generation_changes_after_initial_without_publishing() -> Result<()> {
        use crate::embedder::Embedder;

        for change_source in [false, true] {
            let (temp, mut session) = two_tier_test_session()?;
            session.two_tier_config.quality_timeout_ms = 0;
            session.run_search_with_initial("vectorneedle", |_| Ok(()))?;
            let snapshot = serde_json::to_value(&session.last_results)?;
            session.last_selected = Some(1);
            session.two_tier_config.quality_timeout_ms = 5_000;
            let mut writer = Storage::open_existing(&temp.path().join("archive.db"))?;
            let error = session
                .run_search_with_initial("vectorneedle", |_| {
                    if change_source {
                        writer.store_tweets(&[sample_stats_tweet(
                            "new-post",
                            "2025-01-01T00:00:00Z",
                            "new archived text",
                            0,
                            0,
                            &[],
                            &[],
                        )])?;
                    } else {
                        let vector = crate::hash_embedder::HashEmbedder::default()
                            .embed_query("replacement")?;
                        writer.store_embedding_with_model(
                            "fast-doc", "tweet", &vector, None, "fast",
                        )?;
                    }
                    Ok(())
                })
                .unwrap_err();
            assert!(error.to_string().contains("changed during the search"));
            assert_eq!(serde_json::to_value(&session.last_results)?, snapshot);
            assert_eq!(session.history_entries.len(), 1);
            assert_eq!(session.last_selected, Some(1));
        }
        Ok(())
    }

    #[test]
    fn repl_two_tier_without_slots_uses_primary_hybrid_fallback() -> Result<()> {
        let mut session = pagination_test_session(false)?;
        session.search_mode = SearchMode::Hybrid;
        session.run_search_with_initial("paginationneedle", |_| Ok(()))?;
        let ranking = result_keys(&session.last_results);
        session.search_mode = SearchMode::TwoTier;
        session.run_search_with_initial("paginationneedle", |_| {
            anyhow::bail!("single-pass fallback cannot publish a two-tier initial phase")
        })?;
        assert_eq!(result_keys(&session.last_results), ranking);
        assert_eq!(session.history_entries.len(), 2);
        assert_eq!(session.semantic_identity.as_ref().unwrap().0, "default");
        Ok(())
    }

    #[test]
    fn repl_paginates_complete_rankings_without_skipping_after_limit_changes() -> Result<()> {
        for with_index in [false, true] {
            let mut session = pagination_test_session(with_index)?;
            for mode in [
                SearchMode::Lexical,
                SearchMode::Semantic,
                SearchMode::Hybrid,
            ] {
                session.search_mode = mode;
                session.page_size = 17;
                session.run_search("paginationneedle")?;
                let expected_count = if mode == SearchMode::Lexical {
                    265
                } else {
                    266
                };
                assert_eq!(session.last_results.len(), expected_count, "{mode}");
                assert_eq!(
                    session.history_entries.last().unwrap().result_count,
                    expected_count
                );
                let ranking = result_keys(&session.last_results);
                assert!(ranking.contains(&("tweet-0000".into(), crate::SearchResultType::Tweet)));
                assert!(ranking.contains(&("tweet-0000".into(), crate::SearchResultType::Like)));
                assert!(ranking.contains(&("tweet-0259".into(), crate::SearchResultType::Tweet)));
                let mut displayed = result_keys(&session.last_results[..session.next_offset]);
                assert!(session.execute_single(":limit 0").is_err());
                assert_eq!(session.next_offset, 17);

                session.execute_single(":limit 113")?;
                session.run_more()?;
                assert_eq!((session.current_offset, session.next_offset), (17, 130));
                displayed.extend(result_keys(
                    &session.last_results[session.current_offset..session.next_offset],
                ));

                session.execute_single(":limit 7")?;
                session.run_more()?;
                assert_eq!((session.current_offset, session.next_offset), (130, 137));
                displayed.extend(result_keys(
                    &session.last_results[session.current_offset..session.next_offset],
                ));

                session.execute_single(&format!(":limit {}", usize::MAX))?;
                session.run_more()?;
                assert_eq!(session.current_offset, 137);
                assert_eq!(session.next_offset, expected_count);
                displayed.extend(result_keys(
                    &session.last_results[session.current_offset..session.next_offset],
                ));
                assert_eq!(displayed, ranking, "{mode}, Tantivy={with_index}");
                session.run_more()?;
                assert_eq!(session.current_offset, 137);

                // Page size never changes the candidate universe or hybrid ranking.
                session.page_size = 150;
                session.run_search("paginationneedle")?;
                assert_eq!(result_keys(&session.last_results), ranking);
                assert_eq!(session.next_offset, 150);
                assert_eq!(
                    session.substitute_vars("$260"),
                    session.last_results[259].id
                );
                session.run_show(260)?;
                assert_eq!(session.last_selected, Some(259));
            }
        }
        Ok(())
    }

    #[test]
    fn repl_refines_the_full_snapshot_and_keeps_type_filters_on_every_page() -> Result<()> {
        for with_index in [false, true] {
            let mut session = pagination_test_session(with_index)?;
            for mode in [
                SearchMode::Lexical,
                SearchMode::Semantic,
                SearchMode::Hybrid,
            ] {
                session.search_mode = mode;
                session.type_filter = Some(crate::search::DocType::Tweet);
                session.page_size = 11;
                session.run_search("paginationneedle")?;
                assert!(session.last_results.len() > 100);
                assert!(
                    session
                        .last_results
                        .iter()
                        .all(|result| { result.result_type == crate::SearchResultType::Tweet })
                );
                let target_rank = session
                    .last_results
                    .iter()
                    .position(|result| result.id == "tweet-0259")
                    .unwrap();
                assert!(
                    target_rank >= 100,
                    "Target must expose the old cap ({mode})"
                );
                session.run_more()?;
                session.run_show(1)?;
                session.run_refine(
                    "tailtarget --types tweet --since 2026-01-01T00:00:00Z --replies-only",
                )?;
                assert_eq!(session.last_results.len(), 1);
                assert_eq!(session.last_results[0].id, "tweet-0259");
                assert_eq!((session.current_offset, session.next_offset), (0, 1));
                assert_eq!(session.last_selected, None);
                assert_eq!(session.substitute_vars("$*"), "tweet-0259");
                session.run_more()?;
                assert_eq!(session.current_offset, 0);
            }
        }
        Ok(())
    }

    #[test]
    fn repl_exports_all_matches_before_pagination_and_only_refined_matches_afterward() -> Result<()>
    {
        for with_index in [false, true] {
            let mut session = pagination_test_session(with_index)?;
            for mode in [
                SearchMode::Lexical,
                SearchMode::Semantic,
                SearchMode::Hybrid,
            ] {
                session.search_mode = mode;
                session.run_search("paginationneedle")?;
                let expected_count = if mode == SearchMode::Lexical {
                    265
                } else {
                    266
                };
                let mut json = Vec::new();
                session.write_export(ExportFormat::Json, &mut json)?;
                let exported: Vec<SearchResult> = serde_json::from_slice(&json)?;
                assert_eq!(exported.len(), expected_count);
                assert_eq!(result_keys(&exported), result_keys(&session.last_results));

                let mut jsonl = Vec::new();
                session.write_export(ExportFormat::Jsonl, &mut jsonl)?;
                let exported: Vec<SearchResult> = String::from_utf8(jsonl)?
                    .lines()
                    .map(serde_json::from_str)
                    .collect::<serde_json::Result<_>>()?;
                assert_eq!(exported.len(), expected_count);
                assert_eq!(result_keys(&exported), result_keys(&session.last_results));

                let mut csv = Vec::new();
                session.write_export(ExportFormat::Csv, &mut csv)?;
                let csv = String::from_utf8(csv)?;
                assert_eq!(csv.lines().count(), expected_count + 1);
                assert!(csv.starts_with("id,type,score,created_at,text\n"));
                assert!(csv.contains("tweet-0259,tweet,"));

                session.run_refine("tailtarget --types tweet")?;
                let mut refined = Vec::new();
                session.write_export(ExportFormat::Json, &mut refined)?;
                let exported: Vec<SearchResult> = serde_json::from_slice(&refined)?;
                assert_eq!(exported.len(), 1);
                assert_eq!(exported[0].id, "tweet-0259");
            }
        }
        Ok(())
    }

    #[test]
    fn repl_rejects_zero_page_size_before_opening_the_terminal() -> Result<()> {
        let config = ReplConfig {
            page_size: 0,
            no_history: true,
            ..ReplConfig::default()
        };
        let error = run(Storage::open_memory()?, None, config).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Page size must be greater than 0")
        );
        Ok(())
    }

    #[test]
    fn sqlite_only_shell_returns_semantic_hits_outside_the_first_thousand_rows() -> Result<()> {
        use crate::embedder::Embedder;

        let mut storage = Storage::open_memory()?;
        let target =
            sample_stats_tweet("target", "2020-01-01T00:00:00Z", "old post", 0, 0, &[], &[]);
        let filler = sample_stats_tweet(
            "filler",
            "2025-01-01T00:00:00Z",
            "recent post",
            0,
            0,
            &[],
            &[],
        );
        storage.store_tweets(&[target])?;
        let recent = (0..1001)
            .map(|n| crate::model::Tweet {
                id: format!("filler{n}"),
                ..filler.clone()
            })
            .collect::<Vec<_>>();
        storage.store_tweets(&recent)?;
        let embedder = crate::hash_embedder::HashEmbedder::default();
        storage.store_embedding("target", "tweet", &embedder.embed("query")?, None)?;
        storage.set_embedding_model("default", embedder.model_name())?;
        let mut session = make_stats_test_session(storage);
        for mode in [SearchMode::Semantic, SearchMode::Hybrid] {
            session.search_mode = mode;
            session.run_search("query")?;
            assert_eq!(session.last_results.len(), 1);
            assert_eq!(session.last_results[0].id, "target");
        }
        Ok(())
    }

    #[test]
    fn sqlite_only_shell_refreshes_the_selected_primary_slot() -> Result<()> {
        use crate::embedder::Embedder;

        let mut storage = Storage::open_memory()?;
        storage.store_tweets(&[
            sample_stats_tweet(
                "quality-doc",
                "2025-01-01T00:00:00Z",
                "quality post",
                0,
                0,
                &[],
                &[],
            ),
            sample_stats_tweet(
                "default-doc",
                "2025-01-01T00:00:00Z",
                "default post",
                0,
                0,
                &[],
                &[],
            ),
        ])?;
        let embedder = crate::hash_embedder::HashEmbedder::default();
        let query = "unmatchedslotquery";
        let vector = embedder.embed(query)?;
        storage.store_embedding("default-doc", "tweet", &vector, None)?;
        storage.store_embedding_with_model("quality-doc", "tweet", &vector, None, "quality")?;
        storage.set_embedding_model("default", "invalid-unused-default-model")?;
        storage.set_embedding_model("quality", embedder.model_name())?;
        storage.set_primary_embedding_model_id("quality")?;
        let mut session = make_stats_test_session(storage);
        for mode in [SearchMode::Semantic, SearchMode::Hybrid] {
            session.search_mode = mode;
            session.run_search(query)?;
            assert_eq!(session.last_results.len(), 1);
            assert_eq!(session.last_results[0].id, "quality-doc");
        }
        session.storage.set_primary_embedding_model_id("default")?;
        session
            .storage
            .set_embedding_model("default", embedder.model_name())?;
        session.run_search(query)?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].id, "default-doc");
        Ok(())
    }

    #[test]
    fn repl_refreshes_vectors_after_same_size_republication() -> Result<()> {
        use crate::embedder::Embedder;

        let mut storage = Storage::open_memory()?;
        storage.store_tweets(&[sample_stats_tweet(
            "doc",
            "2025-01-01T00:00:00Z",
            "query",
            0,
            0,
            &[],
            &[],
        )])?;
        let embedder = crate::hash_embedder::HashEmbedder::default();
        let vector = embedder.embed("query")?;
        storage.store_embedding("doc", "tweet", &vector, None)?;
        storage.set_embedding_model("default", embedder.model_name())?;
        let mut session = make_stats_test_session(storage);
        session.search_mode = SearchMode::Semantic;
        session.run_search("query")?;
        assert!(session.last_results[0].score > 0.99);
        let original_identity = session.semantic_identity.clone();

        let opposite: Vec<_> = vector.iter().map(|component| -component).collect();
        session
            .storage
            .store_embedding("doc", "tweet", &opposite, None)?;
        session.run_search("query")?;
        assert!(session.last_results[0].score < -0.99);
        assert_ne!(session.semantic_identity, original_identity);
        Ok(())
    }

    #[test]
    fn repl_does_not_reuse_an_embedder_after_model_identity_changes() -> Result<()> {
        use crate::embedder::Embedder;

        let storage = Storage::open_memory()?;
        let embedder = crate::hash_embedder::HashEmbedder::default();
        storage.store_embedding("doc", "tweet", &embedder.embed("query")?, None)?;
        storage.set_embedding_model("default", embedder.model_name())?;
        let mut session = make_stats_test_session(storage);
        session.ensure_semantic_resources()?;
        session
            .storage
            .set_embedding_model("default", "unavailable-new-model")?;
        assert!(session.ensure_semantic_resources().is_err());
        Ok(())
    }

    fn refinement_result(
        id: &str,
        kind: crate::SearchResultType,
        created_at: &str,
        metadata: serde_json::Value,
    ) -> SearchResult {
        SearchResult {
            result_type: kind,
            id: id.to_string(),
            text: "Rust | async programming".to_string(),
            created_at: DateTime::parse_from_rfc3339(created_at)
                .unwrap()
                .with_timezone(&Utc),
            score: 1.0,
            highlights: Vec::new(),
            metadata,
            rerank_score: None,
        }
    }

    fn tweet_filter_test_session(indexed: bool) -> Result<ReplSession> {
        let mut session = make_stats_test_session(Storage::open_memory()?);
        let tweets: Vec<_> = [
            ("photo", Some("en"), "Rust", Some("photo"), false),
            ("video", Some("es"), "Rust", Some("video"), false),
            ("gif", Some("en"), "Rust", Some("animated_gif"), true),
            ("plain", Some("de"), "Other", None, false),
            ("unknown", None, "Other", None, false),
        ]
        .into_iter()
        .map(|(id, lang, tag, media, retweet)| {
            let mut tweet =
                sample_stats_tweet(id, "2025-01-01T00:00:00Z", "needle", 0, 0, &[tag], &[]);
            tweet.lang = lang.map(str::to_owned);
            tweet.is_retweet = retweet;
            if matches!(id, "photo" | "video") {
                tweet.in_reply_to_user_id = Some("9007199254740993".into());
                tweet.in_reply_to_screen_name =
                    Some(if id == "photo" { "Alice" } else { "renamed" }.into());
                tweet.user_mentions.push(crate::UserMention {
                    id: "000123".into(),
                    screen_name: "Bob".into(),
                    name: None,
                    indices: None,
                });
            }
            if let Some(media_type) = media {
                tweet.media.push(crate::model::TweetMedia {
                    id: format!("{id}-attachment"),
                    media_type: media_type.into(),
                    url: format!("https://media.example/{id}"),
                    local_path: None,
                    alt_text: None,
                    video_variants: Vec::new(),
                });
            }
            tweet
        })
        .collect();
        let likes = [crate::model::Like {
            tweet_id: "photo".into(),
            full_text: Some("needle".into()),
            expanded_url: None,
        }];
        session.storage.store_tweets(&tweets)?;
        session.storage.store_likes(&likes)?;
        if indexed {
            let engine = SearchEngine::open_memory()?;
            let mut writer = engine.writer(15_000_000)?;
            engine.index_tweets(&mut writer, &tweets)?;
            engine.index_likes(&mut writer, &likes)?;
            engine.commit_for_storage(&mut writer, &session.storage)?;
            drop(writer);
            session.search = Some(engine);
        }
        session.search_mode = SearchMode::Lexical;
        session.page_size = 1;
        session.run_search("needle")?;
        Ok(session)
    }

    #[test]
    fn shell_tweet_refinement_uses_archive_fields_and_preserves_cached_ranking() -> Result<()> {
        for indexed in [false, true] {
            let mut session = tweet_filter_test_session(indexed)?;
            assert_eq!(session.last_results.len(), 6);
            // A valid older index can lack language/retweet metadata entirely.
            // Resolve every tweet predicate from SQLite, without rewriting hits.
            for row in &mut session.last_results {
                row.metadata = serde_json::Value::Null;
            }
            let original = session.last_results.clone();
            for (filter, ids) in [
                (
                    "--lang EN,es --hashtag '#RUST' --media any --no-retweets",
                    vec!["photo", "video"],
                ),
                ("--retweets-only --media gif", vec!["gif"]),
                ("--lang es --media video", vec!["video"]),
                ("--media none", vec!["plain", "unknown"]),
                ("--reply-to @ALICE --mention id:000123", vec!["photo"]),
                (
                    "--reply-to id:9007199254740993 --mention bob",
                    vec!["photo", "video"],
                ),
                ("--reply-to absent", Vec::new()),
                ("--lang fr", Vec::new()),
            ] {
                session.last_results = original.clone();
                session.current_offset = 3;
                session.next_offset = 4;
                session.last_selected = Some(3);
                let expected: Vec<_> = original
                    .iter()
                    .filter(|row| {
                        row.result_type == crate::SearchResultType::Tweet
                            && ids.contains(&row.id.as_str())
                    })
                    .collect();
                session.run_refine(filter)?;
                assert_eq!(
                    serde_json::to_value(&session.last_results)?,
                    serde_json::to_value(expected)?,
                    "{filter}, indexed={indexed}"
                );
                assert_eq!(session.current_offset, 0);
                assert_eq!(session.next_offset, session.last_results.len().min(1));
                assert_eq!(session.last_selected, None);
                assert_eq!(session.history_entries.len(), 1);
            }
        }
        Ok(())
    }

    #[test]
    fn shell_tweet_filter_pipelines_do_not_persist_and_reject_changed_archives() -> Result<()> {
        let mut session = tweet_filter_test_session(true)?;
        session.execute(
            "search needle | refine --lang en --hashtag rust | refine --no-retweets | show 1",
        )?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].id, "photo");
        assert_eq!(session.last_selected, Some(0));
        assert!(!session.in_pipeline);

        // Failed stages preserve the last completed stage and restore pipeline
        // mode. A subsequent search still searches the original broad scope.
        assert!(
            session
                .execute("search needle | refine --lang es --media video | refine --media audio")
                .is_err()
        );
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].id, "video");
        assert!(!session.in_pipeline);
        session.run_search("needle")?;
        assert_eq!(session.last_results.len(), 6);
        session.run_more()?;
        session.run_show(2)?;
        let snapshot = serde_json::to_value(&session.last_results)?;
        let paging = (
            session.current_offset,
            session.next_offset,
            session.last_selected,
        );
        let history_count = session.history_entries.len();

        let mut changed = session.storage.get_tweet("video")?.unwrap();
        changed.lang = Some("en".into());
        session.storage.store_tweets(&[changed])?;
        for filter in ["--lang en", "--reply-to alice", "--mention id:000123"] {
            let error = session.run_refine(filter).unwrap_err();
            assert!(error.to_string().contains("Archive changed"));
        }
        assert_eq!(serde_json::to_value(&session.last_results)?, snapshot);
        assert_eq!(
            (
                session.current_offset,
                session.next_offset,
                session.last_selected
            ),
            paging
        );
        assert_eq!(session.history_entries.len(), history_count);

        session.execute("search needle | refine --lang en")?;
        assert_eq!(session.last_results.len(), 3);
        assert!(session.last_results.iter().all(|row| {
            row.result_type == crate::SearchResultType::Tweet
                && matches!(row.id.as_str(), "photo" | "video" | "gif")
        }));
        assert!(!session.in_pipeline);
        Ok(())
    }

    #[test]
    fn shell_refines_same_second_messages_at_archive_precision() -> Result<()> {
        use crate::model::{DirectMessage, DmConversation};
        let conv = DmConversation {
            conversation_id: "chat".into(),
            messages: [("early", 100), ("equal", 500), ("late", 900)]
                .into_iter()
                .map(|(id, ms)| DirectMessage {
                    id: id.into(),
                    conversation_id: "chat".into(),
                    sender_id: "alice".into(),
                    recipient_id: "bob".into(),
                    text: "needle".into(),
                    created_at: DateTime::parse_from_rfc3339(&format!(
                        "2025-01-01T10:00:00.{ms:03}Z"
                    ))
                    .unwrap()
                    .with_timezone(&Utc),
                    urls: Vec::new(),
                    media_urls: Vec::new(),
                    media_paths: Default::default(),
                })
                .collect(),
        };
        let filter = "--since 2025-01-01T10:00:00.500Z --until 2025-01-01T10:00:00.500Z";
        for indexed in [false, true] {
            let mut session = make_stats_test_session(Storage::open_memory()?);
            session
                .storage
                .store_dm_conversations(std::slice::from_ref(&conv))?;
            if indexed {
                let engine = SearchEngine::open_memory()?;
                let mut writer = engine.writer(15_000_000)?;
                engine.index_dms(&mut writer, std::slice::from_ref(&conv))?;
                engine.commit_for_storage(&mut writer, &session.storage)?;
                drop(writer);
                session.search = Some(engine);
            }
            session.search_mode = SearchMode::Lexical;
            session.page_size = 1;
            session.run_search("needle")?;
            assert_eq!(session.last_results.len(), 3);
            session.run_refine(filter)?;
            assert_eq!(session.last_results.len(), 1);
            assert_eq!(session.last_results[0].id, "equal");
            assert_eq!(
                session.last_results[0].created_at.timestamp_subsec_millis(),
                500
            );
            session.run_search("needle")?;
            session.run_show(2)?;
            let before = serde_json::to_value(&session.last_results)?;
            let mut changed = conv.clone();
            changed.messages[0].text = "revised".into();
            session.storage.store_dm_conversations(&[changed])?;
            if indexed {
                assert!(
                    session
                        .run_refine(filter)
                        .unwrap_err()
                        .to_string()
                        .contains("Archive changed")
                );
                assert_eq!(serde_json::to_value(&session.last_results)?, before);
                assert_eq!(session.last_selected, Some(1));
                assert_eq!((session.current_offset, session.next_offset), (0, 1));
            } else {
                session.run_refine(filter)?;
                assert_eq!(session.last_results[0].id, "equal");
            }
        }
        Ok(())
    }

    #[test]
    fn repl_refinement_combines_types_inclusive_dates_text_and_reply_filters() -> Result<()> {
        use crate::SearchResultType::{Bookmark, DirectMessage, Like, Tweet};

        let mut session = make_stats_test_session(Storage::open_memory()?);
        let start = "2025-01-01T00:00:00Z";
        let end = "2025-01-31T23:59:59Z";
        session.last_results = vec![
            refinement_result(
                "old",
                Tweet,
                "2024-12-31T23:59:59Z",
                serde_json::Value::Null,
            ),
            refinement_result("post", Tweet, start, serde_json::Value::Null),
            refinement_result(
                "reply",
                Tweet,
                end,
                serde_json::json!({"in_reply_to_user_id": "account"}),
            ),
            refinement_result("dm", DirectMessage, start, serde_json::Value::Null),
            refinement_result("liked", Like, start, serde_json::Value::Null),
            refinement_result("saved", Bookmark, start, serde_json::Value::Null),
        ];
        let original = session.last_results.clone();
        session.current_offset = 20;
        session.last_selected = Some(4);
        session.last_query = Some("rust".to_string());

        session.run_refine(&format!(
            "RUST --types=tweet,dm --since {start} --until {end}"
        ))?;
        assert_eq!(
            session
                .last_results
                .iter()
                .map(|r| r.id.as_str())
                .collect::<Vec<_>>(),
            ["post", "reply", "dm"]
        );
        assert_eq!(session.current_offset, 0);
        assert_eq!(session.last_selected, None);
        assert_eq!(session.last_query.as_deref(), Some("rust"));
        session.run_refine("--replies-only")?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].id, "reply");

        session.last_results = original;
        session.run_refine(&format!("--types all --since {start} --no-replies"))?;
        assert_eq!(
            session
                .last_results
                .iter()
                .map(|r| r.id.as_str())
                .collect::<Vec<_>>(),
            ["post", "dm"]
        );
        Ok(())
    }

    #[test]
    fn refine_dm_scope_uses_the_cached_ranking_and_detects_membership_changes() -> Result<()> {
        use crate::model::{DirectMessage, DmArchive, DmConversation, DmGroupDetails};

        let mut session = make_stats_test_session(Storage::open_memory()?);
        let room = "group | room";
        let rows = [
            (room, "shared", "author"),
            (room, "also", "author"),
            (room, "reply", "other"),
            ("second", "elsewhere", "author"),
        ];
        let conversations = rows.into_iter().map(|(room, id, sender)| DmConversation {
            conversation_id: room.to_owned(),
            messages: vec![DirectMessage {
                id: id.to_owned(),
                conversation_id: room.to_owned(),
                sender_id: sender.to_owned(),
                recipient_id: "group".into(),
                text: "needle".into(),
                created_at: Utc::now(),
                urls: Vec::new(),
                media_urls: Vec::new(),
                media_paths: Default::default(),
            }],
        }).collect();
        let group = |id: &str| DmGroupDetails {
            participant_ids: [id.to_owned()].into_iter().collect(),
            ..Default::default()
        };
        session.storage.store_dm_archive(&DmArchive {
            conversations,
            groups: [(room.to_owned(), group("silent guest"))].into_iter().collect(),
        })?;
        let tweet = sample_stats_tweet("shared", "2025-01-01T00:00:00Z", "needle", 0, 0, &[], &[]);
        session.storage.store_tweets(&[tweet])?;
        session.search_mode = SearchMode::Lexical;
        session.page_size = 1;
        session.run_search("needle")?;
        let ranking = session.last_results.clone();
        assert_eq!(ranking.len(), 5);
        let expected: Vec<_> = ranking.iter()
            .filter(|r| r.result_type == crate::SearchResultType::DirectMessage
                && matches!(r.id.as_str(), "shared" | "also"))
            .map(|r| r.id.clone()).collect();
        session.execute(r#"refine --participant "silent guest" | refine --conversation "group | room" --sender author --types dm"#)?;
        assert_eq!(session.last_results.iter().map(|r| &r.id).collect::<Vec<_>>(), expected.iter().collect::<Vec<_>>());
        assert_eq!(session.last_results.len(), 2);
        assert_eq!(session.next_offset, 1);
        session.run_more()?;
        session.run_show(2)?;
        assert_eq!(session.last_selected, Some(1));
        assert_eq!(session.history_entries.len(), 1);

        // A membership event from another import must not silently change the
        // selected room or mutate pages before the user reruns the search.
        session.storage.store_dm_archive(&DmArchive {
            conversations: vec![DmConversation { conversation_id: "second".into(), messages: Vec::new() }],
            groups: [("second".into(), group("silent guest"))].into_iter().collect(),
        })?;
        let cached = serde_json::to_value(&session.last_results)?;
        assert!(session.run_refine("--participant unknown") .unwrap_err().to_string().contains("Archive changed"));
        assert_eq!(serde_json::to_value(&session.last_results)?, cached);
        assert_eq!((session.current_offset, session.next_offset, session.last_selected), (1, 2, Some(1)));
        // Exact sender and room are already present in the cached records.
        session.run_refine(r#"--sender author --conversation "group | room""#)?;
        assert_eq!(session.last_results.len(), 2);
        session.execute(r#"search needle | refine --participant "silent guest""#)?;
        assert_eq!(session.last_results.len(), 4);
        assert!(session.last_results.iter().all(|r| r.result_type == crate::SearchResultType::DirectMessage));
        session.run_refine("--participant unknown")?;
        assert!(session.last_results.is_empty());
        Ok(())
    }

    #[test]
    fn invalid_refinement_preserves_cached_results_and_selection() -> Result<()> {
        let mut session = make_stats_test_session(Storage::open_memory()?);
        session.last_results = vec![refinement_result(
            "post",
            crate::SearchResultType::Tweet,
            "2025-01-01T00:00:00Z",
            serde_json::Value::Null,
        )];
        session.current_offset = 7;
        session.last_selected = Some(0);
        for filter in [
            "--types invalid",
            "--participant 123 --types tweet,dm",
            "--types all --conversation room",
            "--sender",
            "--conversation ''",
            "--since invalid-date",
            "--since 2025-02 --until 2025-01",
            "--replies-only --no-replies",
            "--lang en --types like",
            "--lang en --types all",
            "--hashtag rust --sender author",
            "--lang ''",
            "--hashtag '#'",
            "--media audio",
            "--retweets-only --no-retweets",
            "--since",
            "--until \"unfinished",
            "--unknown-flag",
        ] {
            assert!(session.run_refine(filter).is_err(), "{filter}");
            assert_eq!(session.last_results.len(), 1, "{filter}");
            assert_eq!(session.last_results[0].id, "post", "{filter}");
            assert_eq!(session.current_offset, 7, "{filter}");
            assert_eq!(session.last_selected, Some(0), "{filter}");
        }
        Ok(())
    }

    #[test]
    fn repl_pipelines_preserve_quoted_text_dates_and_literal_pipes() -> Result<()> {
        use clap::Parser as _;

        let command = "search \"rust  | async\" | refine --since 'last month'";
        assert_eq!(
            split_pipeline(command)?,
            ["search \"rust  | async\"", "refine --since 'last month'"]
        );
        assert!(matches!(
            parse_command(split_pipeline(command)?[0])?,
            Command::Search { query } if query == "\"rust  | async\""
        ));
        let args = RefineArgs::try_parse_from(refine_tokens("--since='last month' don't")?)?;
        assert_eq!(args.since.as_deref(), Some("last month"));
        assert_eq!(args.text, ["don't"]);
        assert_eq!(split_pipeline(r"refine rust\|async | more")?.len(), 2);
        assert_eq!(refine_tokens(r"rust\|async")?, ["rust|async"]);
        assert!(split_pipeline("search \"unfinished | more").is_err());
        assert!(split_pipeline("refine unfinished\\").is_err());

        let mut session = make_stats_test_session(Storage::open_memory()?);
        session.last_results = vec![
            refinement_result(
                "one",
                crate::SearchResultType::Tweet,
                "2025-01-01T00:00:00Z",
                serde_json::Value::Null,
            ),
            refinement_result(
                "two",
                crate::SearchResultType::Tweet,
                "2025-01-02T00:00:00Z",
                serde_json::Value::Null,
            ),
        ];
        session.page_size = 1;
        session.execute("refine \"rust | async\" --types tweet | more | show 2")?;
        assert_eq!(session.last_results.len(), 2);
        assert_eq!(session.current_offset, 1);
        assert_eq!(session.last_selected, Some(1));
        Ok(())
    }

    #[test]
    fn shell_discovers_and_recovers_a_disk_index_while_preserving_account_checks() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("index");
        let tweet = sample_stats_tweet(
            "one",
            "2025-01-01T00:00:00Z",
            "Rust indexing",
            0,
            0,
            &[],
            &[],
        );
        let mut session = make_stats_test_session(Storage::open_memory()?);
        session.storage.store_tweets(std::slice::from_ref(&tweet))?;
        session.search_mode = SearchMode::Lexical;
        session.fuzzy = true;
        session.index_path = Some(path.clone());
        session.run_search("Rust")?;
        assert_eq!(session.last_results[0].id, "one");
        session.run_search("Ruts")?;
        assert!(session.last_results.is_empty());
        assert!(SearchEngine::open_existing(&path).is_err());
        assert!(!path.exists());

        {
            let engine = SearchEngine::open(&path)?;
            let mut writer = engine.writer(15_000_000)?;
            engine.index_tweets(&mut writer, std::slice::from_ref(&tweet))?;
            engine.commit_for_storage(&mut writer, &session.storage)?;
        }
        session.run_search("Ruts")?;
        assert_eq!(session.last_results[0].id, "one");

        let meta = path.join("meta.json");
        let backup = dir.path().join("saved-meta.json");
        std::fs::rename(&meta, &backup)?;
        std::fs::write(&meta, "interrupted publication")?;
        session.run_search("Rust")?;
        assert_eq!(session.last_results[0].id, "one");
        assert!(session.search.is_none());
        session.run_search("Ruts")?;
        assert!(session.last_results.is_empty());
        std::fs::rename(&meta, dir.path().join("invalid-meta.json"))?;
        std::fs::rename(&backup, &meta)?;
        session.run_search("Ruts")?;
        assert_eq!(session.last_results[0].id, "one");

        let mut other = Storage::open_memory()?;
        other.store_archive_info(&crate::model::ArchiveInfo {
            account_id: "other".into(),
            username: "other".into(),
            display_name: None,
            archive_size_bytes: 0,
            generation_date: Utc::now(),
            is_partial: false,
        })?;
        other.store_tweets(&[tweet])?;
        let engine = SearchEngine::open_existing(&path)?;
        let mut writer = engine.writer(15_000_000)?;
        engine.commit_for_storage(&mut writer, &other)?;
        let error = session.run_search("Rust").unwrap_err();
        assert!(error.to_string().contains("different accounts"));
        assert_eq!(session.last_query.as_deref(), Some("Ruts"));
        Ok(())
    }

    #[test]
    fn repl_falls_back_from_stale_index_and_recovers_after_reindex() -> Result<()> {
        use crate::embedder::Embedder;

        let mut storage = Storage::open_memory()?;
        let original = sample_stats_tweet(
            "live",
            "2025-01-01T00:00:00Z",
            "beforeimport original body",
            0,
            0,
            &[],
            &[],
        );
        storage.store_tweets(std::slice::from_ref(&original))?;
        let search = SearchEngine::open_memory()?;
        let mut writer = search.writer(15_000_000)?;
        search.index_tweets(&mut writer, std::slice::from_ref(&original))?;
        search.commit_for_storage(&mut writer, &storage)?;
        drop(writer);
        let mut session = make_stats_test_session(storage);
        session.search = Some(search);
        session.search_mode = SearchMode::Lexical;
        assert!(session.refresh_lexical_index()?);
        session.run_search("beforeimport")?;
        assert_eq!(session.last_results[0].text, original.full_text);

        // Same document count, different body: count equality cannot establish
        // index currency, and both retrieval and hydration must use SQLite.
        let revised = crate::model::Tweet {
            full_text: "afterimport current body".into(),
            ..original
        };
        session
            .storage
            .store_tweets(std::slice::from_ref(&revised))?;
        assert!(!session.refresh_lexical_index()?);
        session.run_search("beforeimport")?;
        assert!(session.last_results.is_empty());
        session.run_search("afterimport")?;
        assert_eq!(session.last_results.len(), 1);
        assert_eq!(session.last_results[0].text, revised.full_text);

        let added = sample_stats_tweet(
            "added",
            "2025-01-02T00:00:00Z",
            "a new document absent from the stale index",
            0,
            0,
            &[],
            &[],
        );
        session.storage.store_tweets(std::slice::from_ref(&added))?;
        let embedder = crate::hash_embedder::HashEmbedder::default();
        let vector = embedder.embed("vectorquery")?;
        for id in ["live", "added", "missing-source"] {
            session
                .storage
                .store_embedding(id, "tweet", &vector, None)?;
        }
        session
            .storage
            .set_embedding_model("default", embedder.model_name())?;
        for mode in [SearchMode::Semantic, SearchMode::Hybrid] {
            session.search_mode = mode;
            session.run_search("vectorquery")?;
            assert_eq!(session.last_results.len(), 2, "{mode}");
            assert!(
                session
                    .last_results
                    .iter()
                    .any(|result| result.id == "live" && result.text == revised.full_text)
            );
            assert!(
                session
                    .last_results
                    .iter()
                    .any(|result| result.id == "added" && result.text == added.full_text)
            );
            assert!(
                session
                    .last_results
                    .iter()
                    .all(|result| result.id != "missing-source")
            );
        }

        // The same retained engine becomes usable after a successful rebuild.
        let engine = session.search.as_ref().unwrap();
        let mut writer = engine.writer(15_000_000)?;
        engine.index_tweets(&mut writer, &[revised, added])?;
        engine.commit_for_storage(&mut writer, &session.storage)?;
        drop(writer);
        assert!(session.refresh_lexical_index()?);
        assert_eq!(session.search.as_ref().unwrap().doc_count(), 2);
        for mode in [
            SearchMode::Lexical,
            SearchMode::Semantic,
            SearchMode::Hybrid,
        ] {
            session.search_mode = mode;
            session.run_search("afterimport")?;
            let live = session
                .last_results
                .iter()
                .find(|result| result.id == "live")
                .unwrap();
            assert_eq!(live.text, "afterimport current body", "{mode}");
            assert!(
                session
                    .last_results
                    .iter()
                    .all(|result| result.id != "missing-source")
            );
        }
        Ok(())
    }

    #[test]
    fn repl_rejects_archive_changes_during_search_without_replacing_snapshot() -> Result<()> {
        use crate::embedder::{Embedder, EmbedderError, EmbedderResult};

        struct ArchiveChangingEmbedder {
            database_path: PathBuf,
            revised: crate::model::Tweet,
            inner: crate::hash_embedder::HashEmbedder,
        }

        impl Embedder for ArchiveChangingEmbedder {
            fn embed(&self, text: &str) -> EmbedderResult<Vec<f32>> {
                let mut storage = Storage::open(&self.database_path)
                    .map_err(|error| EmbedderError::Internal(error.to_string()))?;
                storage
                    .store_tweets(std::slice::from_ref(&self.revised))
                    .map_err(|error| EmbedderError::Internal(error.to_string()))?;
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
                self.inner.is_semantic()
            }
        }

        let temp = tempfile::tempdir()?;
        let database_path = temp.path().join("archive.db");
        let mut storage = Storage::open(&database_path)?;
        let original = sample_stats_tweet(
            "live",
            "2025-01-01T00:00:00Z",
            "stablequery original body",
            0,
            0,
            &[],
            &[],
        );
        storage.store_tweets(std::slice::from_ref(&original))?;
        let embedder = crate::hash_embedder::HashEmbedder::default();
        storage.store_embedding("live", "tweet", &embedder.embed("stablequery")?, None)?;
        storage.set_embedding_model("default", embedder.model_name())?;
        let search = SearchEngine::open_memory()?;
        let mut writer = search.writer(15_000_000)?;
        search.index_tweets(&mut writer, std::slice::from_ref(&original))?;
        search.commit_for_storage(&mut writer, &storage)?;
        drop(writer);
        let mut session = make_stats_test_session(storage);
        session.search = Some(search);
        session.search_mode = SearchMode::Hybrid;
        session.run_search("stablequery")?;
        session.last_selected = Some(0);
        let snapshot = serde_json::to_value(&session.last_results)?;
        let history_len = session.history_entries.len();
        let source_generation = session.storage.lexical_generation()?;
        let semantic_identity = session.current_semantic_identity()?;

        // Changing metadata leaves the embedding generation intact. Only the
        // archive-generation check can reject the mixed-version query.
        let revised = crate::model::Tweet {
            favorite_count: 42,
            ..original
        };
        session.embedder.as_mut().unwrap().local = Some(Box::new(ArchiveChangingEmbedder {
            database_path,
            revised,
            inner: embedder,
        }));
        let error = session.run_search("nextquery").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Archive changed during the search")
        );
        assert_ne!(session.storage.lexical_generation()?, source_generation);
        assert_eq!(session.current_semantic_identity()?, semantic_identity);
        assert_eq!(serde_json::to_value(&session.last_results)?, snapshot);
        assert_eq!(session.history_entries.len(), history_len);
        assert_eq!(session.last_query.as_deref(), Some("stablequery"));
        assert_eq!((session.current_offset, session.next_offset), (0, 1));
        assert_eq!(session.last_selected, Some(0));
        assert!(matches!(
            session.prompt_context,
            PromptContext::WithResults(1)
        ));
        Ok(())
    }

    #[test]
    fn repl_refreshes_committed_documents_before_search_and_hydration() -> Result<()> {
        use crate::embedder::Embedder;

        let temp = tempfile::tempdir()?;
        let index_path = temp.path().join("index");
        let mut session = make_stats_test_session(Storage::open_memory()?);
        session.search = Some(SearchEngine::open(&index_path)?);
        session.search_mode = SearchMode::Lexical;
        session.run_search("newlyimported")?;
        assert!(session.last_results.is_empty());

        let tweet = sample_stats_tweet(
            "imported",
            "2025-01-01T00:00:00Z",
            "newlyimported text",
            0,
            0,
            &[],
            &[],
        );
        session.storage.store_tweets(std::slice::from_ref(&tweet))?;
        let engine = SearchEngine::open(&index_path)?;
        let mut writer = engine.writer(15_000_000)?;
        engine.index_tweets(&mut writer, std::slice::from_ref(&tweet))?;
        engine.commit_for_storage(&mut writer, &session.storage)?;
        drop(writer);
        // Publication reloads only the separate writer's reader. The session
        // must refresh its own reader before selecting the Tantivy path.
        assert_eq!(session.search.as_ref().unwrap().doc_count(), 0);
        session.run_search("newlyimported")?;
        assert_eq!(session.last_results[0].id, "imported");
        assert!(
            session
                .search
                .as_ref()
                .unwrap()
                .is_current_for_storage(&session.storage)?
        );

        let revised = crate::model::Tweet {
            full_text: "updated body".to_string(),
            ..tweet
        };
        session
            .storage
            .store_tweets(std::slice::from_ref(&revised))?;
        let engine = SearchEngine::open(&index_path)?;
        let mut writer = engine.writer(15_000_000)?;
        engine.index_tweets(&mut writer, &[revised])?;
        engine.commit_for_storage(&mut writer, &session.storage)?;
        drop(writer);
        assert_eq!(
            session
                .search
                .as_ref()
                .unwrap()
                .search("newlyimported", None, 1)?[0]
                .text,
            "newlyimported text"
        );
        let embedder = crate::hash_embedder::HashEmbedder::default();
        session
            .storage
            .store_embedding("imported", "tweet", &embedder.embed("query")?, None)?;
        session
            .storage
            .set_embedding_model("default", embedder.model_name())?;
        session.search_mode = SearchMode::Semantic;
        session.run_search("query")?;
        assert_eq!(session.last_results[0].text, "updated body");
        assert!(
            session
                .search
                .as_ref()
                .unwrap()
                .is_current_for_storage(&session.storage)?
        );
        Ok(())
    }

    #[test]
    fn test_repl_stats_with_analytics() {
        let mut storage = Storage::open_memory().unwrap();
        storage
            .store_tweets(&[crate::model::Tweet {
                id: "tw_stats_1".to_string(),
                referenced_tweets: Vec::new(),
                created_at: Utc::now(),
                full_text: "Testing #rustlang analytics with @alice".to_string(),
                source: None,
                favorite_count: 12,
                retweet_count: 3,
                lang: Some("en".to_string()),
                in_reply_to_status_id: None,
                in_reply_to_user_id: None,
                in_reply_to_screen_name: None,
                is_retweet: false,
                hashtags: vec!["rustlang".to_string()],
                user_mentions: vec![crate::model::UserMention {
                    id: "u1".to_string(),
                    screen_name: "alice".to_string(),
                    name: Some("Alice".to_string()),
                    indices: None,
                }],
                urls: Vec::new(),
                media: Vec::new(),
            }])
            .unwrap();

        let summary = format_repl_analytics_summary(&storage).unwrap();
        assert!(summary.contains("Daily Trend:"));
        assert!(summary.contains("Hourly (00-23h):"));
        assert!(summary.contains("Monthly Engagement:"));
        assert!(summary.contains("#rustlang"));
        assert!(summary.contains("@alice"));
        assert!(summary.contains("Day-of-Week Activity:"));
        assert!(summary.contains("Tweet Length Distribution:"));
        assert!(summary.contains("Likes Histogram:"));
    }

    #[test]
    fn test_parse_stats_detailed_command() {
        assert!(matches!(parse_command("stats").unwrap(), Command::Stats));
        assert!(matches!(
            parse_command("stats detailed").unwrap(),
            Command::Stats
        ));
        assert!(parse_command("stats bogus").is_err());
    }

    fn make_stats_test_session(storage: Storage) -> ReplSession {
        ReplSession {
            storage,
            search: None,
            index_path: None,
            vector_index: None,
            embedder: None,
            query_model: None,
            query_dimensions: None,
            prefer_daemon: false,
            require_daemon: false,
            reranker: None,
            fuzzy: false,
            min_score: 0.0,
            semantic_identity: None,
            two_tier_config: crate::config::TwoTierConfig::default(),
            quality_refiner: crate::quality_deadline::QualityRefiner::default(),
            quality_cache: std::sync::Arc::default(),
            in_pipeline: false,
            search_mode: SearchMode::Hybrid,
            type_filter: None,
            conversation_filter: None,
            sender_filter: None,
            participant_filter: None,
            history_entries: Vec::new(),
            last_results: Vec::new(),
            last_query: None,
            result_generation: None,
            result_dates_from_index: false,
            history_path: None,
            prompt_context: PromptContext::Normal,
            current_offset: 0,
            next_offset: 0,
            page_size: 10,
            prompt_str: "xf> ".to_string(),
            last_selected: None,
            named_vars: HashMap::new(),
        }
    }

    fn sample_stats_tweet(
        id: &str,
        rfc3339: &str,
        text: &str,
        likes: i64,
        retweets: i64,
        hashtags: &[&str],
        mentions: &[(&str, &str)],
    ) -> crate::model::Tweet {
        let created_at = chrono::DateTime::parse_from_rfc3339(rfc3339)
            .unwrap()
            .with_timezone(&Utc);
        crate::model::Tweet {
            id: id.to_string(),
            referenced_tweets: Vec::new(),
            created_at,
            full_text: text.to_string(),
            source: None,
            favorite_count: likes,
            retweet_count: retweets,
            lang: Some("en".to_string()),
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: hashtags.iter().map(|h| (*h).to_string()).collect(),
            user_mentions: mentions
                .iter()
                .map(|(uid, handle)| crate::model::UserMention {
                    id: (*uid).to_string(),
                    screen_name: (*handle).to_string(),
                    name: None,
                    indices: None,
                })
                .collect(),
            urls: Vec::new(),
            media: Vec::new(),
        }
    }

    #[test]
    fn test_repl_run_stats_empty_archive() {
        let session = make_stats_test_session(Storage::open_memory().unwrap());
        let report = session.format_stats_report().unwrap();
        assert!(report.contains("Archive Statistics"));
        assert!(report.contains("Tweets:"));
        assert!(!report.contains("Activity & Engagement Analytics"));
        session.run_stats().unwrap();
    }

    #[test]
    fn test_repl_run_stats_populated_archive() {
        let mut storage = Storage::open_memory().unwrap();
        storage
            .store_tweets(&[
                sample_stats_tweet(
                    "rs_1",
                    "2025-01-13T08:15:00Z",
                    "Short #rustlang post @alice",
                    5,
                    1,
                    &["rustlang"],
                    &[("u1", "alice")],
                ),
                sample_stats_tweet(
                    "rs_2",
                    "2025-02-19T14:45:00Z",
                    "A much longer engineering update about #rustlang and #cli performance benchmarks with @alice and @bob covering indexing throughput and latency",
                    85,
                    19,
                    &["rustlang", "cli"],
                    &[("u1", "alice"), ("u2", "bob")],
                ),
                sample_stats_tweet(
                    "rs_3",
                    "2025-03-22T21:05:00Z",
                    "Weekend release notes for #cli tools",
                    250,
                    40,
                    &["cli"],
                    &[],
                ),
            ])
            .unwrap();

        let session = make_stats_test_session(storage);
        let report = session.format_stats_report().unwrap();
        for expected in [
            "Archive Statistics",
            "Tweets:",
            "Activity & Engagement Analytics",
            "Daily Trend:",
            "Hourly (00-23h):",
            "Monthly Engagement:",
            "Top Hashtags:",
            "#rustlang",
            "#cli",
            "Top Mentions:",
            "@alice",
            "Day-of-Week Activity:",
            "Mon:",
            "Tweet Length Distribution:",
            "Likes Histogram:",
        ] {
            assert!(
                report.contains(expected),
                "missing '{expected}' in report:
{report}"
            );
        }

        session.run_stats().unwrap();
    }
}
