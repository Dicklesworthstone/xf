//! Output abstraction module for terminal output.
//!
//! Provides conditional compilation between rich_rust styled output
//! and fallback colored crate implementations. Handles TTY detection,
//! color environment variables, format switching, and verbosity control.
//!
//! # Feature Flags
//!
//! - `rich` - Enable rich_rust styled output
//! - `legacy-colors` - Use colored crate explicitly
//!
//! # Example
//!
//! ```rust,ignore
//! use xf::output::{Output, OutputFormat, Verbosity};
//!
//! let output = Output::new(OutputFormat::Text);
//! if output.is_styled() {
//!     output.print("[bold green]Success![/]");
//! } else {
//!     output.print("Success!");
//! }
//! ```

use regex::Regex;
use serde::Serialize;
use std::collections::BTreeMap;
use std::io::{self, IsTerminal, Write};
use std::sync::LazyLock;

#[cfg(feature = "rich")]
pub use rich_rust::prelude::*;
#[cfg(feature = "rich")]
use rich_rust::renderables::Renderable;

/// Regex for candidate bracketed spans - compiled once at startup.
/// Matches innermost `[...]` spans (containing no nested `[` or `]`).
static MARKUP_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[([^\[\]]*)\]").expect("Invalid markup regex"));

fn is_style_token(tok: &str) -> bool {
    if matches!(
        tok,
        "bold"
            | "b"
            | "dim"
            | "d"
            | "italic"
            | "i"
            | "underline"
            | "u"
            | "blink"
            | "reverse"
            | "r"
            | "conceal"
            | "strike"
            | "s"
            | "strikethrough"
            | "not"
            | "on"
            | "default"
            | "a"
            | "black"
            | "red"
            | "green"
            | "yellow"
            | "blue"
            | "magenta"
            | "cyan"
            | "white"
            | "grey"
            | "gray"
            | "bright_black"
            | "bright_red"
            | "bright_green"
            | "bright_yellow"
            | "bright_blue"
            | "bright_magenta"
            | "bright_cyan"
            | "bright_white"
            | "dark_red"
            | "dark_green"
            | "dark_yellow"
            | "dark_blue"
            | "dark_magenta"
            | "dark_cyan"
    ) {
        return true;
    }

    if let Some(hex) = tok.strip_prefix('#') {
        if matches!(hex.len(), 3 | 6 | 8) && hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return true;
        }
    }

    (tok.starts_with("color(") || tok.starts_with("rgb(")) && tok.ends_with(')')
}

fn is_markup_tag(inner: &str) -> bool {
    if inner.is_empty() {
        return true;
    }
    let body = inner.strip_prefix('/').unwrap_or(inner).trim();
    if body.is_empty() {
        return inner.starts_with('/');
    }
    body.split_whitespace().all(is_style_token)
}

/// Returns true if the rich_rust feature is enabled.
///
/// Use this for runtime feature detection to select between
/// rich_rust styled output and fallback implementations.
#[must_use]
pub const fn is_rich_available() -> bool {
    cfg!(feature = "rich")
}

/// Returns the terminal dimensions (columns, rows) if available.
///
/// Falls back to (80, 24) if terminal size cannot be determined.
#[must_use]
pub fn terminal_dimensions() -> (u16, u16) {
    terminal_size::terminal_size().map_or((80, 24), |(w, h)| (w.0, h.0))
}

/// Output format selection
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum OutputFormat {
    #[default]
    Text,
    Json,
    Csv,
}

/// Successful archive operation, emitted as one machine-readable report.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
pub enum OperationReport {
    Index(IndexReport),
    Import(ImportReport),
}

/// Committed archive and search-index state after an indexing command.
///
/// Paths use their display strings so a valid non-UTF-8 filesystem path cannot
/// turn a completed operation into a serialization failure.
#[derive(Debug, Clone, Serialize)]
pub struct IndexReport {
    pub archive_path: String,
    pub database_path: String,
    pub index_path: String,
    pub account_id: String,
    pub username: String,
    pub documents_indexed: u64,
    pub stats: crate::model::ArchiveStats,
    pub embeddings: EmbeddingReport,
    pub elapsed_ms: u64,
}

/// Embedding work performed or accepted during the operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum EmbeddingReport {
    Skipped,
    Completed,
    Queued { job_id: i64, estimated_docs: i64 },
}

/// Published extraction and its optional indexing result.
#[derive(Debug, Clone, Serialize)]
pub struct ImportReport {
    pub archive_path: String,
    pub output_path: String,
    pub extracted_files: u64,
    pub extracted_bytes: u64,
    pub index: Option<IndexReport>,
}

/// Serialize one completed operation without writing or adding a final newline.
///
/// Text and compact modes return `None` to preserve the command's human output.
/// CSV uses one header and one record with sorted, dotted field names for nested
/// objects; absent values are empty cells. JSON Lines emits one compact object.
///
/// # Errors
/// Returns an error if the report cannot be serialized.
pub fn format_operation_report(
    report: &OperationReport,
    format: &crate::cli::OutputFormat,
) -> anyhow::Result<Option<String>> {
    use crate::cli::OutputFormat as CliFormat;

    if matches!(format, CliFormat::Text | CliFormat::Compact) {
        return Ok(None);
    }
    let value = serde_json::to_value(report)?;
    let formatted = match format {
        CliFormat::Json | CliFormat::Jsonl => serde_json::to_string(&value)?,
        CliFormat::JsonPretty => serde_json::to_string_pretty(&value)?,
        CliFormat::Toon => toon_rust::encode(value, None),
        CliFormat::Csv => {
            let mut fields = BTreeMap::new();
            flatten_report_csv_fields("", &value, &mut fields);
            let header = fields
                .keys()
                .map(|key| report_csv_cell(key))
                .collect::<Vec<_>>()
                .join(",");
            let record = fields
                .values()
                .map(|value| report_csv_cell(value))
                .collect::<Vec<_>>()
                .join(",");
            format!("{header}\n{record}")
        }
        CliFormat::Text | CliFormat::Compact => return Ok(None),
    };
    Ok(Some(formatted))
}

fn flatten_report_csv_fields(
    prefix: &str,
    value: &serde_json::Value,
    fields: &mut BTreeMap<String, String>,
) {
    if let serde_json::Value::Object(object) = value {
        for (key, value) in object {
            let path = if prefix.is_empty() {
                key.clone()
            } else {
                format!("{prefix}.{key}")
            };
            flatten_report_csv_fields(&path, value, fields);
        }
    } else {
        let cell = match value {
            serde_json::Value::Null => String::new(),
            serde_json::Value::String(text) => text.clone(),
            _ => value.to_string(),
        };
        fields.insert(prefix.to_string(), cell);
    }
}

fn report_csv_cell(value: &str) -> String {
    if value
        .chars()
        .any(|ch| matches!(ch, ',' | '"' | '\n' | '\r'))
    {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

/// Verbosity level for output control
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub enum Verbosity {
    Quiet,
    #[default]
    Normal,
    Verbose,
    Debug,
}

impl Verbosity {
    /// Create verbosity from CLI flags.
    ///
    /// `quiet` takes precedence over `verbose_count`.
    /// `verbose_count` of 1 => Verbose, 2+ => Debug.
    #[must_use]
    pub const fn from_flags(quiet: bool, verbose_count: u8) -> Self {
        if quiet {
            Self::Quiet
        } else {
            match verbose_count {
                0 => Self::Normal,
                1 => Self::Verbose,
                _ => Self::Debug,
            }
        }
    }

    /// Returns the tracing log filter directive string
    #[must_use]
    pub const fn log_filter(&self) -> &'static str {
        match self {
            Self::Quiet => "error",
            Self::Normal => "warn",
            Self::Verbose => "info",
            Self::Debug => "debug",
        }
    }
}

/// Color support level detection
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ColorSupport {
    #[default]
    None,
    Basic,     // 16 colors
    Extended,  // 256 colors
    TrueColor, // 24-bit
}

impl ColorSupport {
    /// Detect color support from environment
    #[must_use]
    pub fn detect() -> Self {
        // Check COLORTERM for true color support
        if let Ok(ct) = std::env::var("COLORTERM") {
            if ct == "truecolor" || ct == "24bit" {
                return Self::TrueColor;
            }
        }

        // Check TERM for color capability
        if let Ok(term) = std::env::var("TERM") {
            if term.contains("256color") {
                return Self::Extended;
            }
            if term.contains("color") || term == "xterm" || term.starts_with("screen") {
                return Self::Basic;
            }
        }

        Self::None
    }
}

/// Simple theme for consistent styling
#[derive(Clone, Debug, Default)]
pub struct Theme {
    pub color_support: ColorSupport,
}

impl Theme {
    /// Create theme for specific color support level
    #[must_use]
    pub const fn for_color_support(support: ColorSupport) -> Self {
        Self {
            color_support: support,
        }
    }

    /// Detect color support from environment
    #[must_use]
    pub fn detect_color_support() -> ColorSupport {
        ColorSupport::detect()
    }
}

/// Central output abstraction for all CLI output
#[allow(clippy::struct_excessive_bools)]
pub struct Output {
    format: OutputFormat,
    stdout_is_tty: bool,
    stderr_is_tty: bool,
    force_color: bool,
    no_color: bool,
    clicolor: Option<bool>,
    #[cfg(feature = "rich")]
    console: Option<Console>,
    pub theme: Theme,
    terminal_width: usize,
    verbosity: Verbosity,
}

impl Output {
    /// Write a line to stdout, exiting cleanly with status 0 on `BrokenPipe` (EPIPE).
    pub fn write_stdout_line(text: &str) {
        let mut stdout = io::stdout().lock();
        if let Err(err) = writeln!(stdout, "{text}") {
            if err.kind() == io::ErrorKind::BrokenPipe {
                std::process::exit(0);
            }
        }
    }

    /// Write a string to stdout without trailing newline, exiting cleanly with status 0 on `BrokenPipe` (EPIPE).
    pub fn write_stdout_str(text: &str) {
        let mut stdout = io::stdout().lock();
        if let Err(err) = write!(stdout, "{text}") {
            if err.kind() == io::ErrorKind::BrokenPipe {
                std::process::exit(0);
            }
        }
    }

    fn write_stderr_line(text: &str) {
        let mut stderr = io::stderr().lock();
        let _ = writeln!(stderr, "{text}");
    }

    /// Create new Output with TTY auto-detection
    #[must_use]
    pub fn new(format: OutputFormat) -> Self {
        let stdout_is_tty = io::stdout().is_terminal();
        let stderr_is_tty = io::stderr().is_terminal();
        Self::new_with_tty(format, stdout_is_tty, stderr_is_tty)
    }

    /// Create with explicit TTY state (for testing)
    #[must_use]
    pub fn new_with_tty(format: OutputFormat, stdout_tty: bool, stderr_tty: bool) -> Self {
        let force_color = std::env::var("FORCE_COLOR").is_ok_and(|v| !v.is_empty() && v != "0")
            || std::env::var("CLICOLOR_FORCE").is_ok_and(|v| !v.is_empty() && v != "0");
        let no_color = std::env::var("NO_COLOR").is_ok();
        let clicolor = std::env::var("CLICOLOR").ok().map(|v| v != "0");

        let terminal_width = terminal_size::terminal_size()
            .map_or(80, |(w, _)| w.0 as usize)
            .clamp(40, 300); // Sensible bounds

        let color_support = if no_color || clicolor == Some(false) {
            ColorSupport::None
        } else {
            Theme::detect_color_support()
        };

        #[cfg(feature = "rich")]
        let console = if (stdout_tty || force_color) && format == OutputFormat::Text {
            Some(Console::new())
        } else {
            None
        };

        Self {
            format,
            stdout_is_tty: stdout_tty,
            stderr_is_tty: stderr_tty,
            force_color,
            no_color,
            clicolor,
            #[cfg(feature = "rich")]
            console,
            theme: Theme::for_color_support(color_support),
            terminal_width,
            verbosity: Verbosity::Normal,
        }
    }

    /// Create for TTY (testing helper)
    #[must_use]
    pub fn new_tty() -> Self {
        Self::new_with_tty(OutputFormat::Text, true, true)
    }

    /// Create for piped/non-TTY (testing helper)
    #[must_use]
    pub fn new_piped() -> Self {
        Self::new_with_tty(OutputFormat::Text, false, false)
    }

    /// Set verbosity level
    #[must_use]
    pub const fn with_verbosity(mut self, verbosity: Verbosity) -> Self {
        self.verbosity = verbosity;
        self
    }

    /// Override terminal width (for testing)
    #[must_use]
    pub fn with_width(mut self, width: usize) -> Self {
        self.terminal_width = width.clamp(40, 300);
        self
    }

    /// Check if styled output should be used
    #[must_use]
    pub fn is_styled(&self) -> bool {
        if !cfg!(feature = "rich") {
            return false;
        }
        if self.format != OutputFormat::Text {
            return false;
        }
        if self.no_color && !self.force_color {
            return false;
        }
        if self.clicolor == Some(false) && !self.force_color {
            return false;
        }
        self.stdout_is_tty || self.force_color
    }

    /// Check if stderr is styled
    #[must_use]
    pub fn is_stderr_styled(&self) -> bool {
        if self.format != OutputFormat::Text {
            return false;
        }
        if self.no_color && !self.force_color {
            return false;
        }
        self.stderr_is_tty || self.force_color
    }

    /// Get output format
    #[must_use]
    pub const fn format(&self) -> OutputFormat {
        self.format
    }

    /// Get terminal width
    #[must_use]
    pub const fn width(&self) -> usize {
        self.terminal_width
    }

    /// Get current verbosity
    #[must_use]
    pub const fn verbosity(&self) -> Verbosity {
        self.verbosity
    }

    /// Check if stdout is a TTY (for progress bars that need cursor control)
    #[must_use]
    pub const fn stdout_is_tty(&self) -> bool {
        self.stdout_is_tty
    }

    /// Check if stderr is a TTY
    #[must_use]
    pub const fn stderr_is_tty(&self) -> bool {
        self.stderr_is_tty
    }

    /// Check verbosity level - quiet mode
    #[must_use]
    pub fn is_quiet(&self) -> bool {
        self.verbosity == Verbosity::Quiet
    }

    /// Check verbosity level - verbose or debug mode
    #[must_use]
    pub const fn is_verbose(&self) -> bool {
        matches!(self.verbosity, Verbosity::Verbose | Verbosity::Debug)
    }

    /// Check verbosity level - debug mode only
    #[must_use]
    pub fn is_debug(&self) -> bool {
        self.verbosity == Verbosity::Debug
    }

    /// Print text (styled if TTY, plain otherwise)
    pub fn print(&self, text: &str) {
        if self.is_quiet() {
            return;
        }

        if self.is_styled() {
            #[cfg(feature = "rich")]
            if let Some(ref console) = self.console {
                console.print(text);
                return;
            }
        }

        // Plain output - strip any markup
        Self::write_stdout_line(&Self::strip_markup(text));
    }

    /// Print text without newline
    pub fn print_inline(&self, text: &str) {
        if self.is_quiet() {
            return;
        }

        if self.is_styled() {
            #[cfg(feature = "rich")]
            if let Some(ref console) = self.console {
                console.print(text);
                return;
            }
        }

        Self::write_stdout_str(&Self::strip_markup(text));
    }

    /// Print to stderr (styled if stderr TTY)
    pub fn eprint(&self, text: &str) {
        // rich_rust Console doesn't support stderr, so we always strip markup for stderr
        Self::write_stderr_line(&Self::strip_markup(text));
    }

    /// Print only in verbose mode
    pub fn print_verbose(&self, text: &str) {
        if self.is_verbose() {
            self.print(text);
        }
    }

    /// Print only in debug mode
    pub fn print_debug(&self, text: &str) {
        if self.is_debug() {
            self.print(&format!("[dim]DEBUG:[/] {text}"));
        }
    }

    /// Print a renderable (table, panel, etc.) when rich feature is enabled
    #[cfg(feature = "rich")]
    pub fn print_renderable<R: Renderable>(&self, renderable: &R) {
        if self.is_quiet() {
            return;
        }

        if self.is_styled() {
            if let Some(ref console) = self.console {
                console.print_renderable(renderable);
                return;
            }
        }

        // Fallback: use a default console for rendering
        let fallback_console = Console::new();
        fallback_console.print_renderable(renderable);
    }

    /// Print data output (always prints, ignoring quiet mode).
    ///
    /// Use this for actual command output (JSON, CSV, TOON data) that should
    /// never be suppressed. Quiet mode should only suppress diagnostic messages,
    /// not the data output of a command.
    ///
    /// Note: This does NOT call strip_markup() because data formats (JSON, TOON)
    /// contain valid brackets that would be incorrectly stripped by the markup regex.
    pub fn print_data(&self, text: &str) {
        Self::write_stdout_line(text);
    }

    /// Print JSON (always unformatted, no styling)
    pub fn print_json<T: serde::Serialize>(&self, value: &T) -> Result<(), serde_json::Error> {
        let json = serde_json::to_string(value)?;
        Self::write_stdout_line(&json);
        Ok(())
    }

    /// Print JSON pretty-printed
    pub fn print_json_pretty<T: serde::Serialize>(
        &self,
        value: &T,
    ) -> Result<(), serde_json::Error> {
        let json = serde_json::to_string_pretty(value)?;
        Self::write_stdout_line(&json);
        Ok(())
    }

    /// Print CSV row
    pub fn print_csv(&self, fields: &[&str]) {
        let escaped: Vec<String> = fields
            .iter()
            .map(|f| {
                if f.contains(',') || f.contains('"') || f.contains('\n') {
                    format!("\"{}\"", f.replace('"', "\"\""))
                } else {
                    (*f).to_string()
                }
            })
            .collect();
        Self::write_stdout_line(&escaped.join(","));
    }

    /// Strip markup tags for plain output - only removes valid rich_rust style tags,
    /// preserving non-markup brackets like `[tweet]`, `[No text]`, `[1/5]`, and `[[bold]10[/]]`.
    #[must_use]
    pub fn strip_markup(text: &str) -> String {
        MARKUP_REGEX
            .replace_all(text, |caps: &regex::Captures<'_>| {
                if is_markup_tag(&caps[1]) {
                    String::new()
                } else {
                    caps[0].to_string()
                }
            })
            .into_owned()
    }

    /// Flush stdout
    pub fn flush(&self) {
        let _ = io::stdout().flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index_report(embeddings: EmbeddingReport) -> IndexReport {
        let time = chrono::DateTime::from_timestamp(1_704_067_200, 0).unwrap();
        IndexReport {
            archive_path: "archive/雲".into(),
            database_path: "data/xf.db".into(),
            index_path: "data/index".into(),
            account_id: "900719925474099312345".into(),
            username: "archivist_雲".into(),
            documents_indexed: 15,
            stats: crate::model::ArchiveStats {
                tweets_count: 3,
                likes_count: 2,
                dms_count: 1,
                dm_conversations_count: 1,
                followers_count: 0,
                following_count: 7,
                blocks_count: 0,
                mutes_count: 0,
                grok_messages_count: 4,
                bookmarks_count: 5,
                first_tweet_date: Some(time),
                last_tweet_date: Some(time),
                index_built_at: time,
            },
            embeddings,
            elapsed_ms: 42,
        }
    }

    #[test]
    fn operation_report_json_preserves_types_status_and_one_document() {
        use crate::cli::OutputFormat as CliFormat;

        for (embeddings, status) in [
            (EmbeddingReport::Skipped, "skipped"),
            (EmbeddingReport::Completed, "completed"),
            (
                EmbeddingReport::Queued {
                    job_id: 9_007_199_254_740_993,
                    estimated_docs: 15,
                },
                "queued",
            ),
        ] {
            let report = OperationReport::Index(index_report(embeddings));
            for format in [CliFormat::Json, CliFormat::JsonPretty, CliFormat::Jsonl] {
                let text = format_operation_report(&report, &format).unwrap().unwrap();
                let values = serde_json::Deserializer::from_str(&text)
                    .into_iter::<serde_json::Value>()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
                assert_eq!(values.len(), 1);
                let value = &values[0];
                assert_eq!(value["operation"], "index");
                assert_eq!(value["archive_path"], "archive/雲");
                assert_eq!(value["database_path"], "data/xf.db");
                assert_eq!(value["index_path"], "data/index");
                assert_eq!(value["account_id"].as_str(), Some("900719925474099312345"));
                assert_eq!(value["username"], "archivist_雲");
                assert_eq!(value["documents_indexed"].as_u64(), Some(15));
                assert_eq!(value["elapsed_ms"].as_u64(), Some(42));
                assert_eq!(value["stats"]["tweets_count"].as_i64(), Some(3));
                assert_eq!(value["stats"]["dm_conversations_count"].as_i64(), Some(1));
                assert_eq!(value["stats"]["first_tweet_date"], "2024-01-01T00:00:00Z");
                assert_eq!(value["embeddings"]["status"], status);
                if let EmbeddingReport::Queued {
                    job_id,
                    estimated_docs,
                } = embeddings
                {
                    assert_eq!(value["embeddings"]["job_id"].as_i64(), Some(job_id));
                    assert_eq!(
                        value["embeddings"]["estimated_docs"].as_i64(),
                        Some(estimated_docs)
                    );
                } else {
                    assert!(value["embeddings"].get("job_id").is_none());
                    assert!(value["embeddings"].get("estimated_docs").is_none());
                }
                assert!(!text.contains('\u{1b}'));
                if matches!(format, CliFormat::Jsonl) {
                    assert_eq!(text.lines().count(), 1);
                }
                if matches!(format, CliFormat::JsonPretty) {
                    assert!(text.contains('\n'));
                }
            }
        }
    }

    #[test]
    fn import_report_has_one_nested_index_or_explicit_null() {
        use crate::cli::OutputFormat as CliFormat;

        for index in [None, Some(index_report(EmbeddingReport::Completed))] {
            let indexed = index.is_some();
            let report = OperationReport::Import(ImportReport {
                archive_path: "download.zip".into(),
                output_path: "archive/雲".into(),
                extracted_files: 3,
                extracted_bytes: 4096,
                index,
            });
            for format in [CliFormat::Json, CliFormat::JsonPretty, CliFormat::Jsonl] {
                let text = format_operation_report(&report, &format).unwrap().unwrap();
                // from_str rejects a second standalone document after the report.
                let value: serde_json::Value = serde_json::from_str(&text).unwrap();
                assert_eq!(value["operation"], "import");
                assert_eq!(value["archive_path"], "download.zip");
                assert_eq!(value["output_path"], "archive/雲");
                assert_eq!(value["extracted_files"].as_u64(), Some(3));
                assert_eq!(value["extracted_bytes"].as_u64(), Some(4096));
                assert!(value.get("index").is_some());
                if indexed {
                    assert_eq!(value["index"]["documents_indexed"], 15);
                    assert_eq!(value["index"]["embeddings"]["status"], "completed");
                    assert_eq!(value["index"]["account_id"], "900719925474099312345");
                    assert!(value["index"].get("operation").is_none());
                } else {
                    assert!(value["index"].is_null());
                }
            }
        }
    }

    #[test]
    fn operation_report_csv_escapes_paths_and_flattens_nested_fields() {
        use crate::cli::OutputFormat as CliFormat;

        let extraction = OperationReport::Import(ImportReport {
            archive_path: "archive,\"雪\"\r\nbundle.zip".into(),
            output_path: "extracted,\"雲\"\nfolder".into(),
            extracted_files: 3,
            extracted_bytes: 4096,
            index: None,
        });
        assert_eq!(
            format_operation_report(&extraction, &CliFormat::Csv)
                .unwrap()
                .unwrap(),
            "archive_path,extracted_bytes,extracted_files,index,operation,output_path\n\"archive,\"\"雪\"\"\r\nbundle.zip\",4096,3,,import,\"extracted,\"\"雲\"\"\nfolder\""
        );

        let report = OperationReport::Import(ImportReport {
            archive_path: "download.zip".into(),
            output_path: "archive/雲".into(),
            extracted_files: 3,
            extracted_bytes: 4096,
            index: Some(index_report(EmbeddingReport::Queued {
                job_id: 42,
                estimated_docs: 15,
            })),
        });
        let text = format_operation_report(&report, &CliFormat::Csv)
            .unwrap()
            .unwrap();
        assert_eq!(text.lines().count(), 2);
        let (header, record) = text.split_once('\n').unwrap();
        let columns: BTreeMap<_, _> = header.split(',').zip(record.split(',')).collect();
        assert_eq!(header.split(',').count(), record.split(',').count());
        assert_eq!(columns["operation"], "import");
        assert_eq!(columns["index.account_id"], "900719925474099312345");
        assert_eq!(columns["index.embeddings.status"], "queued");
        assert_eq!(columns["index.embeddings.job_id"], "42");
        assert_eq!(columns["index.embeddings.estimated_docs"], "15");
        assert_eq!(columns["index.stats.tweets_count"], "3");
        assert_eq!(
            columns["index.stats.first_tweet_date"],
            "2024-01-01T00:00:00Z"
        );
    }

    #[test]
    fn operation_report_toon_keeps_nested_status_and_string_account_ids() {
        let report = OperationReport::Index(index_report(EmbeddingReport::Queued {
            job_id: 42,
            estimated_docs: 15,
        }));
        let text = format_operation_report(&report, &crate::cli::OutputFormat::Toon)
            .unwrap()
            .unwrap();
        let value = serde_json::Value::from(toon_rust::try_decode(&text, None).unwrap());
        assert_eq!(value["operation"], "index");
        assert_eq!(value["account_id"].as_str(), Some("900719925474099312345"));
        assert_eq!(value["embeddings"]["status"], "queued");
        assert_eq!(value["embeddings"]["estimated_docs"].as_f64(), Some(15.0));
        assert_eq!(value["stats"]["tweets_count"].as_f64(), Some(3.0));
        assert!(!text.contains('\u{1b}'));
    }

    #[test]
    fn operation_report_preserves_existing_text_and_compact_output() {
        for format in [
            crate::cli::OutputFormat::Text,
            crate::cli::OutputFormat::Compact,
        ] {
            let report = OperationReport::Index(index_report(EmbeddingReport::Skipped));
            assert!(format_operation_report(&report, &format).unwrap().is_none());
        }
    }

    #[test]
    fn test_is_rich_available_returns_correct_value() {
        let available = is_rich_available();

        #[cfg(feature = "rich")]
        assert!(available, "Should be true when rich feature is enabled");

        #[cfg(not(feature = "rich"))]
        assert!(!available, "Should be false when rich feature is disabled");
    }

    #[test]
    fn test_terminal_dimensions_returns_reasonable_values() {
        let (cols, rows) = terminal_dimensions();
        assert!(cols > 0, "Columns should be positive");
        assert!(rows > 0, "Rows should be positive");
    }

    #[test]
    fn test_tty_detection_returns_styled() {
        let output = Output::new_tty();
        assert_eq!(output.is_styled(), cfg!(feature = "rich"));
    }

    #[test]
    fn test_piped_detection_not_styled() {
        let output = Output::new_piped();
        assert!(!output.is_styled());
    }

    #[test]
    fn test_json_format_never_styled() {
        let output = Output::new_with_tty(OutputFormat::Json, true, true);
        assert!(!output.is_styled());
    }

    #[test]
    fn test_csv_format_never_styled() {
        let output = Output::new_with_tty(OutputFormat::Csv, true, true);
        assert!(!output.is_styled());
    }

    #[test]
    fn test_strip_markup_removes_tags() {
        assert_eq!(Output::strip_markup("[bold]text[/]"), "text");
        assert_eq!(Output::strip_markup("[red on white]colored[/]"), "colored");
        assert_eq!(Output::strip_markup("no markup"), "no markup");
        assert_eq!(Output::strip_markup("[a][b]nested[/][/]"), "nested");
    }

    #[test]
    fn test_strip_markup_handles_empty_tags() {
        assert_eq!(Output::strip_markup("[]empty[]"), "empty");
        assert_eq!(Output::strip_markup("[/]close only"), "close only");
    }

    #[test]
    fn test_strip_markup_preserves_non_markup_brackets() {
        assert_eq!(
            Output::strip_markup("[tweet] 12345 | Hello [world] [1/5]"),
            "[tweet] 12345 | Hello [world] [1/5]"
        );
        assert_eq!(
            Output::strip_markup("[[bold]10[/] [dim]♥[/] [bold]5[/]]"),
            "[10 ♥ 5]"
        );
        assert_eq!(
            Output::strip_markup("[No text] [unknown] [no link] [MRL]"),
            "[No text] [unknown] [no link] [MRL]"
        );
        assert_eq!(
            Output::strip_markup(r#"[{"id": "123", "tags": ["rust"]}]"#),
            r#"[{"id": "123", "tags": ["rust"]}]"#
        );
    }

    #[test]
    fn test_terminal_width_has_sane_bounds() {
        let output = Output::new_piped();
        assert!(output.width() >= 40);
        assert!(output.width() <= 300);
    }

    #[test]
    fn test_terminal_width_override() {
        let output = Output::new_piped().with_width(120);
        assert_eq!(output.width(), 120);
    }

    #[test]
    fn test_width_clamped_to_bounds() {
        let output = Output::new_piped().with_width(10);
        assert_eq!(output.width(), 40); // Clamped to minimum

        let output = Output::new_piped().with_width(1000);
        assert_eq!(output.width(), 300); // Clamped to maximum
    }

    #[test]
    fn test_verbosity_methods() {
        let quiet = Output::new_piped().with_verbosity(Verbosity::Quiet);
        assert!(quiet.is_quiet());
        assert!(!quiet.is_verbose());
        assert!(!quiet.is_debug());

        let verbose = Output::new_piped().with_verbosity(Verbosity::Verbose);
        assert!(!verbose.is_quiet());
        assert!(verbose.is_verbose());
        assert!(!verbose.is_debug());

        let debug = Output::new_piped().with_verbosity(Verbosity::Debug);
        assert!(!debug.is_quiet());
        assert!(debug.is_verbose()); // Debug implies verbose
        assert!(debug.is_debug());
    }

    #[test]
    fn test_csv_escaping_needs_escape() {
        // Verify the escaping logic detects fields needing escape
        let needs_escape = "field,with,commas";
        assert!(needs_escape.contains(','));

        let needs_quote_escape = "field with \"quotes\"";
        assert!(needs_quote_escape.contains('"'));

        let needs_newline_escape = "field\nwith\nnewlines";
        assert!(needs_newline_escape.contains('\n'));
    }

    #[test]
    fn test_stderr_styled_independent() {
        // stderr TTY is checked independently
        let output = Output::new_with_tty(OutputFormat::Text, false, true);
        assert!(!output.is_styled()); // stdout not TTY
        assert!(output.is_stderr_styled()); // stderr is TTY
    }

    #[test]
    fn test_output_format_default() {
        let format = OutputFormat::default();
        assert_eq!(format, OutputFormat::Text);
    }

    #[test]
    fn test_verbosity_default() {
        let verbosity = Verbosity::default();
        assert_eq!(verbosity, Verbosity::Normal);
    }

    #[test]
    fn test_verbosity_from_flags() {
        assert_eq!(Verbosity::from_flags(true, 0), Verbosity::Quiet);
        assert_eq!(Verbosity::from_flags(false, 0), Verbosity::Normal);
        assert_eq!(Verbosity::from_flags(false, 1), Verbosity::Verbose);
        assert_eq!(Verbosity::from_flags(false, 2), Verbosity::Debug);
        assert_eq!(Verbosity::from_flags(false, 5), Verbosity::Debug); // Caps at Debug
    }

    #[test]
    fn test_quiet_flag_wins_over_verbose() {
        // -q takes precedence over -v
        assert_eq!(Verbosity::from_flags(true, 2), Verbosity::Quiet);
    }

    #[test]
    fn test_verbosity_ordering() {
        assert!(Verbosity::Quiet < Verbosity::Normal);
        assert!(Verbosity::Normal < Verbosity::Verbose);
        assert!(Verbosity::Verbose < Verbosity::Debug);
    }

    #[test]
    fn test_log_filter_strings() {
        assert_eq!(Verbosity::Quiet.log_filter(), "error");
        assert_eq!(Verbosity::Normal.log_filter(), "warn");
        assert_eq!(Verbosity::Verbose.log_filter(), "info");
        assert_eq!(Verbosity::Debug.log_filter(), "debug");
    }

    #[test]
    fn test_color_support_detect_returns_valid() {
        let support = ColorSupport::detect();
        // Should return a valid variant without panicking
        match support {
            ColorSupport::None
            | ColorSupport::Basic
            | ColorSupport::Extended
            | ColorSupport::TrueColor => {}
        }
    }

    #[test]
    fn test_theme_default_does_not_panic() {
        let theme = Theme::default();
        // Just verify it creates without panicking
        let _ = theme.color_support;
    }

    #[test]
    fn test_format_getter() {
        let output = Output::new_with_tty(OutputFormat::Json, true, true);
        assert_eq!(output.format(), OutputFormat::Json);
    }
}
