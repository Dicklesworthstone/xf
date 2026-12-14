//! `SQLite` storage for X archive data.
//!
//! Provides persistent storage with optimized schema for fast queries.

mod notes;
mod records;
pub use records::ArchiveRecord;

use crate::doctor::{CheckCategory, CheckStatus, HealthCheck, TableStat};
use crate::model::{
    Account, ArchiveInfo, ArchiveStats, Block, Bookmark, DirectMessage, DmArchive, DmConversation,
    DmConversationSummary, DmGroupDetails, Follower, Following, GrokMessage, Like, Mute, Profile,
    Tweet, TweetArchive, TweetMedia, TweetReference, TweetUrl, dm_searchable_text, tweet_searchable_text,
};
use crate::{format_bytes_i64, format_number};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, Transaction, TransactionBehavior, params,
};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use tantivy::query_grammar::{Delimiter, Occur, UserInputAst, UserInputLeaf};
use tracing::info;

const SCHEMA_VERSION: i32 = 20;

/// Input preparation and vector geometry used by newly published embeddings.
pub const EMBEDDING_PIPELINE_REVISION: &str = "retrieval-v3";

// SQLite default limit on host parameters is usually 999 or 32766.
// We use a safe batch size to avoid "too many SQL variables" errors.
const SQLITE_BATCH_SIZE: usize = 900;

const fn epoch_utc() -> DateTime<Utc> {
    DateTime::<Utc>::from_timestamp(0, 0).unwrap()
}

fn parse_rfc3339_or_epoch(value: Option<String>) -> DateTime<Utc> {
    value
        .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
        .map_or_else(epoch_utc, |dt| dt.with_timezone(&Utc))
}

fn parse_rfc3339_opt(value: Option<String>) -> Option<DateTime<Utc>> {
    value
        .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
        .map(|dt| dt.with_timezone(&Utc))
}

fn stored_tweet_media(media_json: Option<&str>) -> Vec<TweetMedia> {
    // Match ArchiveRecord's treatment of legacy optional JSON arrays. Reading
    // a SQL value of the wrong type still fails at the caller's row.get().
    media_json
        .and_then(|text| serde_json::from_str(text).ok())
        .unwrap_or_default()
}

fn stored_urls(urls_json: Option<&str>) -> Vec<TweetUrl> {
    urls_json
        .and_then(|text| serde_json::from_str(text).ok())
        .unwrap_or_default()
}

fn stored_tweet_references(references_json: Option<&str>) -> Vec<TweetReference> {
    references_json
        .and_then(|text| serde_json::from_str(text).ok())
        .unwrap_or_default()
}

fn stored_tweet_searchable_text(
    body: String,
    media_json: Option<&str>,
    urls_json: Option<&str>,
    references_json: Option<&str>,
) -> String {
    let media = stored_tweet_media(media_json);
    let urls = stored_urls(urls_json);
    let references = stored_tweet_references(references_json);
    match tweet_searchable_text(&body, &media, &urls, &references) {
        std::borrow::Cow::Borrowed(_) => body,
        std::borrow::Cow::Owned(text) => text,
    }
}

/// Resolve one bookmark's local sources without confusing an absent source
/// with an explicitly emptied record. Every caller uses the same tweet input
/// as lexical search and embeddings, then falls back to archived like text.
fn stored_bookmark_source(row: &rusqlite::Row<'_>) -> rusqlite::Result<(bool, Option<String>)> {
    let body: Option<String> = row.get("tweet_body")?;
    let has_tweet = body.is_some();
    if let Some(body) = body {
        let text = stored_tweet_searchable_text(
            body,
            row.get::<_, Option<String>>("tweet_media")?.as_deref(),
            row.get::<_, Option<String>>("tweet_urls")?.as_deref(),
            row.get::<_, Option<String>>("tweet_references")?.as_deref(),
        );
        if !text.is_empty() {
            return Ok((true, Some(text)));
        }
    }
    let has_like = row.get::<_, Option<String>>("like_id")?.is_some();
    let text = row
        .get::<_, Option<String>>("like_body")?
        .filter(|text| !text.is_empty());
    Ok((has_tweet || has_like, text))
}

fn stored_dm_searchable_text(body: String, urls_json: Option<&str>) -> String {
    let urls = stored_urls(urls_json);
    match dm_searchable_text(&body, &urls) {
        std::borrow::Cow::Borrowed(_) => body,
        std::borrow::Cow::Owned(text) => text,
    }
}

/// A text predicate after evaluating `type:` clauses for one FTS table.
/// A complemented expression excludes the FTS matches from the typed source table.
enum FtsQuery {
    All,
    Empty,
    Text { expression: String, excluded: bool },
}

impl FtsQuery {
    fn negate(self) -> Self {
        match self {
            Self::All => Self::Empty,
            Self::Empty => Self::All,
            Self::Text {
                expression,
                excluded,
            } => Self::Text {
                expression,
                excluded: !excluded,
            },
        }
    }

    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::All, _) | (_, Self::All) => Self::All,
            (Self::Empty, query) | (query, Self::Empty) => query,
            (
                Self::Text {
                    expression: left,
                    excluded: a,
                },
                Self::Text {
                    expression: right,
                    excluded: b,
                },
            ) => {
                let expression = match (a, b) {
                    (false, false) => format!("({left} OR {right})"),
                    (true, true) => format!("({left} AND {right})"),
                    (false, true) => format!("({right} NOT {left})"),
                    (true, false) => format!("({left} NOT {right})"),
                };
                Self::Text {
                    expression,
                    excluded: a || b,
                }
            }
        }
    }

    fn intersect(self, other: Self) -> Self {
        self.negate().union(other.negate()).negate()
    }
}

fn fts_has_positive_clause(ast: &UserInputAst) -> bool {
    match ast {
        UserInputAst::Clause(clauses) => clauses
            .iter()
            .any(|(occur, child)| *occur != Some(Occur::MustNot) && fts_has_positive_clause(child)),
        UserInputAst::Boost(child, _) => fts_has_positive_clause(child),
        UserInputAst::Leaf(_) => true,
    }
}

/// Use the same query grammar as Tantivy, then emit safely quoted FTS terms.
/// In particular, implicit terms are OR clauses, and punctuation is text rather
/// than SQLite column/operator syntax. Unsupported syntax is never reinterpreted
/// as a different literal query after an execution error.
fn prepare_fts_query(
    ast: &UserInputAst,
    doc_type: crate::search::DocType,
    within_clause: bool,
) -> Result<FtsQuery> {
    match ast {
        UserInputAst::Clause(clauses) => {
            if clauses.is_empty() {
                return Ok(FtsQuery::Empty);
            }
            let mut required = Vec::new();
            let mut optional = Vec::new();
            let mut excluded = Vec::new();
            for (occur, child) in clauses {
                // Validate every branch, including optional clauses which do
                // not constrain the result set when required clauses exist.
                let query = prepare_fts_query(child, doc_type, true)?;
                match occur.unwrap_or(Occur::Should) {
                    Occur::Must => required.push(query),
                    Occur::Should => optional.push(query),
                    Occur::MustNot => excluded.push(query),
                }
            }
            let included = if !required.is_empty() {
                required
                    .into_iter()
                    .fold(FtsQuery::All, FtsQuery::intersect)
            } else if !optional.is_empty() {
                optional.into_iter().fold(FtsQuery::Empty, FtsQuery::union)
            } else {
                // Tantivy's nested Boolean queries need a positive clause.
                // A negative-only group is empty, not an implicit match-all.
                FtsQuery::Empty
            };
            Ok(excluded
                .into_iter()
                .fold(included, |query, exclude| query.intersect(exclude.negate())))
        }
        UserInputAst::Leaf(leaf) => match leaf.as_ref() {
            UserInputLeaf::All => Ok(FtsQuery::All),
            UserInputLeaf::Literal(literal) => {
                anyhow::ensure!(literal.slop == 0, "Phrase slop requires a Tantivy index");
                match literal.field_name.as_deref() {
                    Some("type") => {
                        anyhow::ensure!(!literal.prefix, "Type prefixes require a Tantivy index");
                        return Ok(if literal.phrase == doc_type.as_str() {
                            FtsQuery::All
                        } else {
                            FtsQuery::Empty
                        });
                    }
                    None | Some("text") => {}
                    Some(field) => anyhow::bail!("Field '{field}' requires a Tantivy index"),
                }
                anyhow::ensure!(
                    !within_clause || literal.phrase.chars().any(char::is_alphanumeric),
                    "Combining empty or punctuation-only text clauses requires a Tantivy index"
                );
                anyhow::ensure!(
                    !literal.prefix
                        || literal
                            .phrase
                            .split(|c: char| !c.is_alphanumeric())
                            .filter(|term| !term.is_empty())
                            .count()
                            >= 2,
                    "Phrase prefixes require at least two text terms"
                );
                // Bare `rust*` is a literal in the shared grammar. Both search
                // backends interpret its trailing star as a full-text prefix;
                // quoted phrase prefixes use the separate `prefix` flag.
                let (phrase, prefix) = if literal.delimiter == Delimiter::None {
                    literal
                        .phrase
                        .strip_suffix('*')
                        .filter(|phrase| !phrase.ends_with('\\'))
                        .map_or((literal.phrase.as_str(), literal.prefix), |phrase| {
                            (phrase, true)
                        })
                } else {
                    (literal.phrase.as_str(), literal.prefix)
                };
                anyhow::ensure!(
                    literal.delimiter != Delimiter::None || !phrase.contains('*'),
                    "Only trailing text prefixes are supported by SQLite fallback"
                );
                Ok(FtsQuery::Text {
                    expression: format!(
                        "\"{}\"{}",
                        phrase.replace('"', "\"\""),
                        if prefix { "*" } else { "" }
                    ),
                    excluded: false,
                })
            }
            _ => anyhow::bail!("This query syntax requires a Tantivy index"),
        },
        UserInputAst::Boost(_, _) => anyhow::bail!("Query boosts require a Tantivy index"),
    }
}

/// `SQLite` storage manager
pub struct Storage {
    conn: Connection,
}

/// Exact message membership used by keyword retrieval and every embedding tier.
pub struct MessageSearchScope<'a> {
    doc_type: crate::search::DocType,
    conversation_id: Option<&'a str>,
    sender_id: Option<&'a str>,
    participant_rooms: Option<String>,
    pub message_ids: std::sync::Arc<HashSet<String>>,
}

impl MessageSearchScope<'_> {
    /// The collection belonging to every ID in this membership snapshot.
    #[must_use]
    pub const fn doc_type(&self) -> crate::search::DocType {
        self.doc_type
    }

    /// Execute the same restrictions in SQLite before ranking or limiting the query.
    pub fn search_fts(
        &self,
        storage: &Storage,
        query: &str,
        limit: usize,
    ) -> Result<Vec<crate::model::SearchResult>> {
        storage.search_fts_scoped(
            query,
            Some(&[self.doc_type]),
            self.conversation_id,
            self.sender_id,
            self.participant_rooms.as_deref(),
            limit,
        )
    }
}

/// Roll back every collection together if importing or publishing fails.
struct ArchiveTransaction<'a> {
    storage: &'a mut Storage,
    committed: bool,
}

impl Drop for ArchiveTransaction<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let _ = self.storage.conn.execute_batch("ROLLBACK");
        }
    }
}

/// Identifies queued passes in the archive that registered them. Rebuilding an
/// archive at the same path can reuse SQLite row IDs.
#[derive(Clone, Debug)]
pub struct EmbeddingSubmission {
    pub(crate) archive_id: String,
    pub(crate) job_ids: Vec<i64>,
}

/// A concurrent write made the staged view of the archive obsolete.
#[derive(Debug, thiserror::Error)]
#[error("Archive changed during embedding generation; retry embedding generation")]
pub(crate) struct EmbeddingSourceChanged;

/// Only a finished scan can establish that a slot covers the entire archive.
/// Counts alone cannot distinguish missing records from additional chunks.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct CompleteEmbeddingSlot {
    source: String,
    generation: String,
    model: String,
    dimensions: usize,
    pipeline: String,
    inputs: [u8; 32],
    vectors: i64,
}

/// Private, disk-backed work area for one embedding generation.
/// Dropping it without publication leaves the source slot untouched.
pub(crate) struct EmbeddingStage<'a> {
    source: &'a Storage,
    storage: Storage,
    model_id: String,
    source_generation: String,
    slot_generation: Option<String>,
    has_reusable_vectors: bool,
    completed_scan: Option<(usize, [u8; 32])>,
}

impl EmbeddingStage<'_> {
    pub(crate) const fn storage(&self) -> &Storage {
        &self.storage
    }

    /// Check the complete, typed input in the copied slot by its primary key.
    /// A ranged head or tail cannot prove a whole document is unchanged.
    pub(crate) fn whole_document_matches(
        &self,
        doc_id: &str,
        doc_type: &str,
        hash: &[u8; 32],
    ) -> Result<bool> {
        if !self.has_reusable_vectors {
            return Ok(false);
        }
        let mut query = self.storage.conn.prepare_cached(
            "SELECT EXISTS(SELECT 1 FROM embeddings
             WHERE doc_id=?1 AND doc_type=?2 AND model_id=?3 AND chunk_index=0
               AND chunk_start IS NULL AND chunk_end IS NULL AND content_hash=?4)",
        )?;
        Ok(query.query_row(params![doc_id, doc_type, self.model_id, hash.as_slice()], |r| r.get(0))?)
    }

    /// Record the source identities retained by one page of this private rebuild.
    /// The staging database keeps the manifest off the Rust heap for large archives.
    pub(crate) fn record_documents(&self, documents: &[(&str, &str, bool)]) -> Result<()> {
        if !self.has_reusable_vectors {
            return Ok(());
        }
        let tx = self.storage.conn.unchecked_transaction()?;
        {
            let mut insert = tx.prepare_cached(
                "INSERT OR REPLACE INTO embedding_source_documents (doc_id, doc_type, chunked)
                 VALUES (?, ?, ?)",
            )?;
            for &(id, kind, chunked) in documents {
                insert.execute(params![id, kind, chunked])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Only a full pass, including an empty archive, can enable future reuse.
    pub(crate) fn finish_scan(
        mut self,
        mut documents: EmbeddingDocuments<'_>,
        dimensions: usize,
    ) -> Result<Self> {
        anyhow::ensure!(
            std::ptr::eq(self.source, documents.storage) && documents.next_batch()?.is_none(),
            EmbeddingSourceChanged
        );
        self.prune_unseen_embeddings()?;
        self.completed_scan = Some((dimensions, documents.fingerprint()));
        Ok(self)
    }

    /// Remove copied vectors which this completed scan did not produce or reuse.
    /// Run before building the daemon's vector file so it gets the same rows as SQLite.
    fn prune_unseen_embeddings(&self) -> Result<()> {
        if !self.has_reusable_vectors {
            return Ok(());
        }
        let tx = self.storage.conn.unchecked_transaction()?;
        let removed = tx.execute(
            "DELETE FROM embeddings WHERE model_id = ?1 AND NOT EXISTS (
                 SELECT 1 FROM embedding_source_documents d
                 WHERE d.doc_id = embeddings.doc_id AND d.doc_type = embeddings.doc_type
                   AND (d.chunked OR embeddings.chunk_index = 0)
             )",
            [&self.model_id],
        )?;
        if removed != 0 {
            Storage::invalidate_embedding_generation_on(&tx, &self.model_id)?;
        }
        tx.commit()?;
        Ok(())
    }
}

/// Identifier, source text and archive document type.
type EmbeddingDocument = (String, String, &'static str);

/// Read one page at a time without holding a `SQLite` read transaction during inference.
pub(crate) struct EmbeddingDocuments<'a> {
    storage: &'a Storage,
    source: usize,
    next_rowid: i64,
    digest: ring::digest::Context,
}

impl EmbeddingDocuments<'_> {
    fn fingerprint(self) -> [u8; 32] {
        let mut fingerprint = [0; 32];
        fingerprint.copy_from_slice(self.digest.finish().as_ref());
        fingerprint
    }

    pub(crate) fn next_batch(&mut self) -> Result<Option<Vec<EmbeddingDocument>>> {
        const BATCH_SIZE: usize = 1000;
        // Scan rowids directly so later pages never walk earlier rows again.
        const SOURCES: &[(&str, &str)] = &[
            (
                "tweet",
                "SELECT rowid, id, full_text, media_json, urls_json, referenced_tweets_json FROM tweets
                       WHERE rowid >= ?1 ORDER BY rowid LIMIT ?2",
            ),
            (
                "like",
                "SELECT rowid, tweet_id, full_text FROM likes
                      WHERE rowid >= ?1 AND full_text != '' ORDER BY rowid LIMIT ?2",
            ),
            (
                "dm",
                "SELECT rowid, id, text, urls_json FROM direct_messages
                    WHERE rowid >= ?1 ORDER BY rowid LIMIT ?2",
            ),
            (
                "grok",
                "SELECT rowid, chat_id, message, created_at, sender FROM grok_messages
                      WHERE rowid >= ?1 AND message != '' ORDER BY rowid LIMIT ?2",
            ),
            (
                "bookmark",
                "SELECT rowid, 'bm_' || tweet_id, full_text FROM bookmarks
                          WHERE rowid >= ?1 AND full_text != '' ORDER BY rowid LIMIT ?2",
            ),
        ];
        while let Some(&(kind, query)) = SOURCES.get(self.source) {
            let mut stmt = self.storage.conn.prepare_cached(query)?;
            let mut rows = stmt.query(params![self.next_rowid, i64::try_from(BATCH_SIZE)?])?;
            let mut page = Vec::new();
            let mut last = self.next_rowid;
            while let Some(row) = rows.next()? {
                last = row.get(0)?;
                let mut id: String = row.get(1)?;
                if kind == "grok" {
                    let time = parse_rfc3339_or_epoch(row.get(3)?);
                    let sender: String = row.get(4)?;
                    id = GrokMessage::document_id(&id, time, &sender);
                }
                let text = if kind == "tweet" {
                    stored_tweet_searchable_text(
                        row.get(2)?,
                        row.get::<_, Option<String>>(3)?.as_deref(),
                        row.get::<_, Option<String>>(4)?.as_deref(),
                        row.get::<_, Option<String>>(5)?.as_deref(),
                    )
                } else if kind == "dm" {
                    stored_dm_searchable_text(
                        row.get(2)?,
                        row.get::<_, Option<String>>(3)?.as_deref(),
                    )
                } else {
                    row.get(2)?
                };
                // Length-prefix all fields so arbitrary UTF-8 (including NUL)
                // and cross-type ID collisions cannot alias another record.
                for field in [kind, id.as_str(), text.as_str()] {
                    self.digest.update(&u64::try_from(field.len())?.to_le_bytes());
                    self.digest.update(field.as_bytes());
                }
                page.push((id, text, kind));
            }
            if page.len() == BATCH_SIZE && last < i64::MAX {
                self.next_rowid = last + 1;
            } else {
                self.source += 1;
                self.next_rowid = i64::MIN;
            }
            if !page.is_empty() {
                return Ok(Some(page));
            }
        }
        Ok(None)
    }
}

/// Embedding record: (doc_id, doc_type, embedding, content_hash).
type EmbeddingRecord = (String, String, Vec<f32>, Option<[u8; 32]>);

/// Summary of FTS rebuild results.
#[derive(Debug, Clone, Copy)]
pub struct FtsRebuildStats {
    pub tweets: usize,
    pub likes: usize,
    pub dms: usize,
    pub grok: usize,
    pub bookmarks: usize,
}

/// Status of an embedding job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingJobStatus {
    Pending,
    InProgress,
    Completed,
    Failed,
}

impl EmbeddingJobStatus {
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }

    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s {
            "in_progress" => Self::InProgress,
            "completed" => Self::Completed,
            "failed" => Self::Failed,
            _ => Self::Pending,
        }
    }
}

/// Information about an embedding job.
#[derive(Debug, Clone)]
pub struct EmbeddingJob {
    pub id: i64,
    pub db_path: String,
    pub model_id: String,
    pub status: EmbeddingJobStatus,
    pub total_docs: i64,
    pub completed_docs: i64,
    pub created_at: DateTime<Utc>,
    pub started_at: Option<DateTime<Utc>>,
    pub completed_at: Option<DateTime<Utc>>,
    pub error_message: Option<String>,
}

/// Aggregate counts and date bounds for archive tables.
#[derive(Debug, Clone)]
pub struct AllCounts {
    pub tweets_count: i64,
    pub likes_count: i64,
    pub dms_count: i64,
    pub dm_conversations_count: i64,
    pub followers_count: i64,
    pub following_count: i64,
    pub blocks_count: i64,
    pub mutes_count: i64,
    pub grok_messages_count: i64,
    pub bookmarks_count: i64,
    pub first_tweet_date: Option<DateTime<Utc>>,
    pub last_tweet_date: Option<DateTime<Utc>>,
}

impl From<&crate::ArchiveStats> for AllCounts {
    fn from(stats: &crate::ArchiveStats) -> Self {
        Self {
            tweets_count: stats.tweets_count,
            likes_count: stats.likes_count,
            dms_count: stats.dms_count,
            dm_conversations_count: stats.dm_conversations_count,
            followers_count: stats.followers_count,
            following_count: stats.following_count,
            blocks_count: stats.blocks_count,
            mutes_count: stats.mutes_count,
            grok_messages_count: stats.grok_messages_count,
            bookmarks_count: stats.bookmarks_count,
            first_tweet_date: stats.first_tweet_date,
            last_tweet_date: stats.last_tweet_date,
        }
    }
}

impl Storage {
    /// Open or create the database at the given path.
    ///
    /// # Errors
    ///
    /// Returns an error if the database cannot be opened or initialized.
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self> {
        let path = db_path.as_ref();
        let conn = Connection::open(path)
            .with_context(|| format!("Failed to open database at {}", path.display()))?;
        Self::initialize(conn)
    }

    /// Open an existing archive database read/write without creating a missing file.
    ///
    /// # Errors
    ///
    /// Returns an error if the file is missing, cannot be opened or cannot be initialized.
    pub fn open_existing(db_path: impl AsRef<Path>) -> Result<Self> {
        let path = db_path.as_ref();
        anyhow::ensure!(
            path.is_file(),
            "Database file not found: {}",
            path.display()
        );
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("Failed to open database at {}", path.display()))?;
        Self::initialize(conn)
    }

    fn initialize(conn: Connection) -> Result<Self> {
        // Set pragmas for performance
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;
            PRAGMA cache_size = -64000;
            PRAGMA temp_store = MEMORY;
            ",
        )?;

        let storage = Self { conn };
        storage.migrate()?;
        Ok(storage)
    }

    /// Open an in-memory database (for testing).
    ///
    /// # Errors
    ///
    /// Returns an error if the in-memory database cannot be initialized.
    pub fn open_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(
            "
            PRAGMA foreign_keys = ON;
            PRAGMA temp_store = MEMORY;
            ",
        )?;
        let storage = Self { conn };
        storage.migrate()?;
        Ok(storage)
    }

    /// Get a reference to the underlying database connection.
    ///
    /// This is useful for modules that need to execute custom queries.
    #[must_use]
    pub const fn connection(&self) -> &Connection {
        &self.conn
    }

    /// Update an archive atomically, including its FTS and generation metadata.
    /// Collection writers use savepoints so their standalone guarantees also
    /// hold inside this transaction. The callback may publish a derived index
    /// before returning; its generation remains untrusted until SQLite commits.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer lock, import, or commit fails.
    pub fn with_archive_transaction<T>(
        &mut self,
        import: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        let mut transaction = ArchiveTransaction {
            storage: self,
            committed: false,
        };
        let result = import(transaction.storage)?;
        transaction.storage.conn.execute_batch("COMMIT")?;
        transaction.committed = true;
        Ok(result)
    }

    /// Run database migrations
    fn migrate(&self) -> Result<()> {
        if self.get_schema_version()? == SCHEMA_VERSION {
            return Ok(());
        }

        // Another xf process can finish the upgrade while this one waits for
        // the writer lock. Read the version again inside the same transaction
        // that changes the tables and stamps the new version.
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        let current_version = self.get_schema_version()?;
        anyhow::ensure!(
            current_version <= SCHEMA_VERSION,
            "Database schema {current_version} is newer than supported schema {SCHEMA_VERSION}"
        );

        if current_version < SCHEMA_VERSION {
            info!(
                "Migrating database from version {} to {}",
                current_version, SCHEMA_VERSION
            );

            // Embeddings are derived data. For schema updates we drop/recreate to
            // guarantee a clean, consistent layout.
            if current_version < 3 {
                tx.execute("DROP TABLE IF EXISTS embeddings", [])?;
            }

            // v4: Add model_id column to embeddings table BEFORE create_schema(),
            // so the column exists when we try to create indexes on it.
            if (3..4).contains(&current_version) {
                self.migrate_v4_add_model_id()?;
            }

            self.create_schema()?;

            if (3..7).contains(&current_version) {
                self.migrate_v7_embedding_chunks()?;
            }

            if current_version < 11 {
                self.migrate_v11_grok_identities()?;
            }
            if current_version < 13 {
                self.migrate_v13_tweet_descriptions()?;
            }
            // Pre-v14 Notes retain their original body and gain URL evidence
            // when the same export is read again.
            if self.conn.prepare("SELECT url_aliases FROM archive_note_variants LIMIT 0").is_err() {
                self.conn.execute(
                    "ALTER TABLE archive_note_variants ADD COLUMN url_aliases TEXT NOT NULL DEFAULT '[]'", []
                )?;
            }
            if current_version < 15 {
                self.migrate_v15_shared_urls()?;
            }
            if current_version < 16 {
                self.migrate_v16_grok_document_ids()?;
            }
            if current_version < 17 {
                self.migrate_v17_note_urls()?;
            }
            if current_version < 18 {
                self.migrate_v18_tweet_references()?;
            }
            if current_version < 19 {
                self.migrate_v19_dm_media_paths()?;
            }
            if current_version < 20 {
                self.migrate_v20_dm_search_metadata()?;
            }
            self.set_schema_version(SCHEMA_VERSION)?;
        }
        tx.commit()?;
        Ok(())
    }

    fn get_schema_version(&self) -> Result<i32> {
        let (has_meta, empty): (bool, bool) = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'meta'),
                    NOT EXISTS(SELECT 1 FROM sqlite_schema WHERE name NOT GLOB 'sqlite_*')",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        if !has_meta {
            anyhow::ensure!(empty, "Existing database has no xf schema metadata");
            return Ok(0);
        }
        let value = self
            .get_meta("schema_version")?
            .context("Database is missing its schema_version")?;
        let version: i32 = value.parse().context("Invalid database schema_version")?;
        anyhow::ensure!(version >= 0, "Invalid database schema_version {version}");
        Ok(version)
    }

    fn set_schema_version(&self, version: i32) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            params![version.to_string()],
        )?;
        Ok(())
    }

    /// Store an arbitrary key/value pair in the `meta` table.
    ///
    /// # Errors
    ///
    /// Returns an error if the database insert fails.
    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            params![key, value],
        )?;
        Ok(())
    }

    /// Read a value from the `meta` table.
    ///
    /// Returns `None` if the key is not present.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_meta(&self, key: &str) -> Result<Option<String>> {
        let result = self
            .conn
            .query_row(
                "SELECT value FROM meta WHERE key = ?",
                params![key],
                |row| row.get::<_, String>(0),
            )
            .optional()?;
        Ok(result)
    }

    /// Clear the previous archive inside a forced import. Existing readers
    /// finish their snapshot. A failed import rolls back the reset with it.
    ///
    /// # Errors
    ///
    /// Returns an error outside a transaction or when a table cannot be reset.
    pub fn clear_archive_for_rebuild(&self) -> Result<()> {
        anyhow::ensure!(
            !self.conn.is_autocommit(),
            "Force rebuild requires an archive transaction"
        );
        self.conn.execute_batch(
            "DELETE FROM direct_messages;
             DELETE FROM dm_group_metadata;
             DELETE FROM dm_conversations;
             DELETE FROM archive_note_variants;
             DELETE FROM archive_note_sources;
             DELETE FROM confirmed_note_tweets;
             DELETE FROM tweets;
             DELETE FROM likes;
             DELETE FROM bookmarks;
             DELETE FROM grok_messages;
             DELETE FROM followers;
             DELETE FROM following;
             DELETE FROM blocks;
             DELETE FROM mutes;
             DELETE FROM fts_tweets;
             DELETE FROM fts_likes;
             DELETE FROM fts_dms;
             DELETE FROM fts_grok;
             DELETE FROM fts_bookmarks;
             DELETE FROM embeddings;
             DELETE FROM embedding_jobs;
             DELETE FROM archive_info;
             DELETE FROM meta WHERE key != 'schema_version';",
        )?;
        self.ensure_lexical_generation()?;
        for slot in ["default", "fast", "quality"] {
            Self::invalidate_embedding_generation_on(&self.conn, slot)?;
        }
        Ok(())
    }

    /// Identity of the searchable source records, independent of vector slots.
    ///
    /// # Errors
    ///
    /// Returns an error if source generation metadata cannot be read.
    pub fn lexical_generation(&self) -> Result<Option<String>> {
        self.get_meta("lexical_generation")
    }

    /// Assign an identity to an older or empty archive before indexing it.
    ///
    /// # Errors
    ///
    /// Returns an error if the identity cannot be initialized or read.
    pub fn ensure_lexical_generation(&self) -> Result<String> {
        self.conn.execute(
            "INSERT OR IGNORE INTO meta (key, value)
             VALUES ('lexical_generation', lower(hex(randomblob(16))))",
            [],
        )?;
        self.lexical_generation()?
            .context("Missing lexical generation after initialization")
    }

    // A metadata-only refresh must keep rowids stable: embedding workers
    // page by rowid across transactions while expensive inference runs.
    // Lexical readers compare the entire opaque identity. A metadata-only
    // revision keeps the source identity before the separator. Older writers
    // issue a fresh, unsuffixed identity and conservatively invalidate both.
    fn embedding_source_id(generation: &str) -> &str {
        generation.split_once(':').map_or(generation, |(source, _)| source)
    }

    fn invalidate_lexical_generation(
        conn: &Connection,
        changed: usize,
        embedding_inputs_changed: bool,
    ) -> Result<()> {
        if changed == 0 {
            return Ok(());
        }
        let mut identity: String =
            conn.query_row("SELECT lower(hex(randomblob(16)))", [], |row| row.get(0))?;
        if !embedding_inputs_changed {
            let previous: Option<String> = conn
                .query_row("SELECT value FROM meta WHERE key = 'lexical_generation'", [], |r| r.get(0))
                .optional()?;
            if let Some(previous) = previous {
                identity = format!("{}:{identity}", Self::embedding_source_id(&previous));
            }
        }
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('lexical_generation', ?)",
            [&identity],
        )?;
        Ok(())
    }

    /// Meta key under which the embedder model for a given embedding
    /// `model_id` pass is recorded (e.g. `embedding_model.default`).
    fn embedding_model_meta_key(model_id: &str) -> String {
        format!("embedding_model.{model_id}")
    }

    fn embedding_pipeline_meta_key(model_id: &str) -> String {
        format!("embedding_pipeline.{model_id}")
    }

    fn complete_slot_key(model_id: &str) -> String {
        format!("embedding_complete.{model_id}")
    }

    /// Record which embedder model produced the embeddings stored under
    /// `model_id` (e.g. "default", "fast", "quality").
    ///
    /// Search-time code reads this back so that queries are embedded in the
    /// same vector space as the stored documents.
    ///
    /// # Errors
    ///
    /// Returns an error if the database insert fails.
    pub fn set_embedding_model(&self, model_id: &str, model_name: &str) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        if self.get_embedding_model(model_id)?.as_deref() != Some(model_name) {
            self.set_meta(&Self::embedding_model_meta_key(model_id), model_name)?;
            // Changing a label does not regenerate its vectors. Only a
            // completed publication can certify the current pipeline.
            tx.execute(
                "DELETE FROM meta WHERE key = ?",
                params![Self::embedding_pipeline_meta_key(model_id)],
            )?;
            self.invalidate_embedding_generation(model_id)?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Read back which embedder model produced the embeddings stored under
    /// `model_id`, if it was recorded at index time.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_embedding_model(&self, model_id: &str) -> Result<Option<String>> {
        self.get_meta(&Self::embedding_model_meta_key(model_id))
    }

    /// Pipeline revision recorded when this slot was successfully published.
    /// Legacy vectors have no revision until they are regenerated and published.
    ///
    /// # Errors
    ///
    /// Returns an error if the metadata query fails.
    pub fn get_embedding_pipeline_revision(&self, model_id: &str) -> Result<Option<String>> {
        self.get_meta(&Self::embedding_pipeline_meta_key(model_id))
    }

    /// Identity of the vectors currently stored in one slot.
    ///
    /// Every write assigns a fresh token, including after a database rebuild,
    /// so an older vector cache can never match merely by reusing a counter.
    ///
    /// # Errors
    ///
    /// Returns an error if generation metadata cannot be read.
    pub fn get_embedding_generation(&self, model_id: &str) -> Result<Option<String>> {
        self.get_meta(&format!("embedding_generation.{model_id}"))
    }

    /// Give legacy vectors a persistent identity before caching them.
    /// Existing identities are preserved, including when called concurrently.
    pub(crate) fn ensure_embedding_generation(&self, model_id: &str) -> Result<String> {
        let tx = rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )?;
        let generation = if let Some(generation) = self.get_embedding_generation(model_id)? {
            generation
        } else {
            self.invalidate_embedding_generation(model_id)?;
            self.get_embedding_generation(model_id)?
                .context("Missing embedding generation after initialization")?
        };
        tx.commit()?;
        Ok(generation)
    }

    fn invalidate_embedding_generation(&self, model_id: &str) -> Result<()> {
        Self::invalidate_embedding_generation_on(&self.conn, model_id)
    }

    fn invalidate_embedding_generation_on(conn: &Connection, model_id: &str) -> Result<()> {
        use ring::rand::{SecureRandom, SystemRandom};

        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut bytes = [0_u8; 16];
        SystemRandom::new()
            .fill(&mut bytes)
            .map_err(|_| anyhow::anyhow!("Could not generate an embedding generation token"))?;
        let mut generation = String::with_capacity(32);
        for byte in bytes {
            generation.push(char::from(HEX[usize::from(byte >> 4)]));
            generation.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            params![format!("embedding_generation.{model_id}"), generation],
        )?;
        Ok(())
    }

    /// Run a content-aware delete before replacing a source document. The
    /// caller keeps source, FTS, vectors, and cache identities in one transaction.
    fn invalidate_changed_embeddings(
        statement: &mut rusqlite::Statement<'_>,
        params: impl rusqlite::Params,
        invalidated_slots: &mut HashSet<String>,
    ) -> Result<()> {
        for slot in statement.query_map(params, |row| row.get::<_, String>(0))? {
            invalidated_slots.insert(slot?);
        }
        Ok(())
    }

    fn invalidate_embedding_slots(conn: &Connection, slots: &HashSet<String>) -> Result<()> {
        for slot in slots {
            Self::invalidate_embedding_generation_on(conn, slot)?;
        }
        Ok(())
    }

    /// Verify that the recorded full pass still describes this source and slot.
    /// The caller holds a read snapshot or the publication lock.
    fn complete_slot_is_current(
        &self,
        slot: &str,
        complete: &CompleteEmbeddingSlot,
    ) -> Result<bool> {
        Ok(complete.pipeline == EMBEDDING_PIPELINE_REVISION
            && self.get_embedding_pipeline_revision(slot)?.as_deref()
                == Some(EMBEDDING_PIPELINE_REVISION)
            && self.get_embedding_model(slot)?.as_deref() == Some(complete.model.as_str())
            && self.get_embedding_generation(slot)?.as_deref()
                == Some(complete.generation.as_str())
            && self.lexical_generation()?.as_deref().map(Self::embedding_source_id)
                == Some(complete.source.as_str())
            && self.embedding_count_for_model(slot)? == complete.vectors)
    }

    /// Test for a complete pass before copying vectors or loading a model.
    /// An older importer may have edited rows without advancing generations.
    /// Recheck the exact typed inputs, streaming the same pages as inference.
    pub(crate) fn reusable_embedding_slot(
        &self,
        slot: &str,
        model: &str,
        dimensions: usize,
        job_id: Option<i64>,
    ) -> Result<Option<CompleteEmbeddingSlot>> {
        let snapshot = self.conn.unchecked_transaction()?;
        let Some(complete) = self
            .get_meta(&Self::complete_slot_key(slot))?
            .and_then(|value| serde_json::from_str::<CompleteEmbeddingSlot>(&value).ok())
        else {
            return Ok(None);
        };
        if complete.model != model
            || complete.dimensions != dimensions
            || !self.complete_slot_is_current(slot, &complete)?
        {
            return Ok(None);
        }
        snapshot.commit()?;

        let mut documents = self.embedding_documents();
        while documents.next_batch()?.is_some() {
            if let Some(id) = job_id
                && !self.embedding_job_is_running(id)?
            {
                return Ok(None);
            }
        }
        if documents.fingerprint() != complete.inputs {
            return Ok(None);
        }
        let snapshot = self.conn.unchecked_transaction()?;
        anyhow::ensure!(
            self.complete_slot_is_current(slot, &complete)?,
            EmbeddingSourceChanged
        );
        snapshot.commit()?;
        Ok(Some(complete))
    }

    /// Start a private generation before reading the source documents.
    /// Existing vectors can be copied for reuse without exposing partial writes.
    pub(crate) fn stage_embedding_slot(
        &self,
        model_id: &str,
        reuse_existing: bool,
    ) -> Result<EmbeddingStage<'_>> {
        anyhow::ensure!(
            matches!(model_id, "default" | "fast" | "quality"),
            "Invalid embedding slot {model_id:?}"
        );
        // Job progress and other model slots may change during long inference.
        // Only the input records and the destination slot determine validity.
        let source_generation = Self::embedding_source_id(&self.ensure_lexical_generation()?).to_owned();
        let slot_generation = self.get_embedding_generation(model_id)?;
        // An empty SQLite filename creates a private temporary database that is
        // removed by SQLite on close. Its vectors need not all fit in memory.
        let storage = Self::open("")?;
        if reuse_existing {
            let tx = storage.conn.unchecked_transaction()?;
            self.copy_embedding_slot_into(&tx, model_id)?;
            if let Some(model) = self.get_embedding_model(model_id)? {
                storage.set_meta(&Self::embedding_model_meta_key(model_id), &model)?;
            }
            tx.commit()?;
        }
        let has_reusable_vectors = reuse_existing
            && storage
                .conn
                .query_row("SELECT EXISTS(SELECT 1 FROM embeddings)", [], |row| {
                    row.get::<_, bool>(0)
                })?;
        if has_reusable_vectors {
            storage.conn.execute_batch(
                "CREATE TABLE embedding_source_documents (
                    doc_id TEXT NOT NULL, doc_type TEXT NOT NULL, chunked INTEGER NOT NULL,
                    PRIMARY KEY (doc_id, doc_type)
                ) WITHOUT ROWID",
            )?;
        }
        anyhow::ensure!(
            self.lexical_generation()?.as_deref().map(Self::embedding_source_id)
                == Some(source_generation.as_str())
                && self.get_embedding_generation(model_id)? == slot_generation,
            EmbeddingSourceChanged
        );
        Ok(EmbeddingStage {
            source: self,
            storage,
            model_id: model_id.to_string(),
            source_generation,
            slot_generation,
            has_reusable_vectors,
            completed_scan: None,
        })
    }

    /// Publish a fully generated slot and its model identity in one transaction.
    /// Concurrent source changes abort publication instead of overwriting them.
    pub(crate) fn publish_embedding_slot(
        &self,
        stage: EmbeddingStage<'_>,
        model_id: &str,
        model_name: &str,
    ) -> Result<()> {
        self.publish_staged_slot(stage, model_id, model_name, None, || Ok(()))?;
        Ok(())
    }

    /// Publish a worker's prepared vectors and finish its exact submission while
    /// holding the same lock as cancellation and replacement. A stale job skips
    /// both the slot write and the callback.
    pub(crate) fn publish_embedding_job_slot(
        &self,
        stage: EmbeddingStage<'_>,
        model_id: &str,
        model_name: &str,
        job_id: i64,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<bool> {
        self.publish_staged_slot(stage, model_id, model_name, Some(job_id), publish)
    }

    fn owns_embedding_job(&self, id: i64, model_id: &str) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM embedding_jobs
              WHERE id = ? AND model_id = ? AND status = 'in_progress')",
            params![id, model_id],
            |row| row.get(0),
        )?)
    }

    /// Complete a cache hit with the same cancellation and publication
    /// guarantees as a fresh generation. Keep file work outside the lock.
    pub(crate) fn complete_reused_embedding_job(
        &self,
        slot: &str,
        job_id: i64,
        complete: &CompleteEmbeddingSlot,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        if !self.owns_embedding_job(job_id, slot)? {
            return Ok(());
        }
        anyhow::ensure!(
            self.complete_slot_is_current(slot, complete)?,
            EmbeddingSourceChanged
        );
        self.complete_embedding_job(job_id)?;
        publish()?;
        tx.commit()?;
        Ok(())
    }

    fn publish_staged_slot(
        &self,
        stage: EmbeddingStage<'_>,
        model_id: &str,
        model_name: &str,
        job_id: Option<i64>,
        publish: impl FnOnce() -> Result<()>,
    ) -> Result<bool> {
        anyhow::ensure!(
            std::ptr::eq(self, stage.source) && stage.model_id == model_id,
            "Embedding stage belongs to a different storage connection or slot"
        );
        let vectors = stage.storage.validate_embedding_slot(
            model_id,
            stage.completed_scan.map(|(dimensions, _)| dimensions),
        )?;
        let generation = stage.storage.ensure_embedding_generation(model_id)?;
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        if let Some(id) = job_id
            && !self.owns_embedding_job(id, model_id)?
        {
            return Ok(false);
        }
        anyhow::ensure!(
            self.lexical_generation()?.as_deref().map(Self::embedding_source_id)
                == Some(stage.source_generation.as_str())
                && self.get_embedding_generation(model_id)? == stage.slot_generation,
            EmbeddingSourceChanged
        );
        tx.execute(
            "DELETE FROM embeddings WHERE model_id = ?",
            params![model_id],
        )?;
        stage.storage.copy_embedding_slot_into(&tx, model_id)?;
        self.set_meta(&Self::embedding_model_meta_key(model_id), model_name)?;
        self.set_meta(&format!("embedding_generation.{model_id}"), &generation)?;
        self.set_meta(
            &Self::embedding_pipeline_meta_key(model_id),
            EMBEDDING_PIPELINE_REVISION,
        )?;
        if let Some((dimensions, inputs)) = stage.completed_scan {
            let complete = CompleteEmbeddingSlot {
                source: stage.source_generation,
                generation,
                model: model_name.to_owned(),
                dimensions,
                pipeline: EMBEDDING_PIPELINE_REVISION.to_owned(),
                inputs,
                vectors,
            };
            self.set_meta(
                &Self::complete_slot_key(model_id),
                &serde_json::to_string(&complete)?,
            )?;
        }
        if let Some(id) = job_id {
            self.complete_embedding_job(id)?;
        }
        publish()?;
        tx.commit()?;
        Ok(true)
    }

    fn copy_embedding_slot_into(&self, destination: &Connection, model_id: &str) -> Result<()> {
        let mut source = self.conn.prepare(
            "SELECT doc_id,doc_type,embedding,content_hash,created_at,
                    chunk_index,chunk_start,chunk_end
             FROM embeddings WHERE model_id = ?",
        )?;
        let mut rows = source.query(params![model_id])?;
        let mut insert = destination.prepare(
            "INSERT INTO embeddings
             (doc_id,doc_type,embedding,content_hash,created_at,model_id,
              chunk_index,chunk_start,chunk_end) VALUES (?,?,?,?,?,?,?,?,?)",
        )?;
        while let Some(row) = rows.next()? {
            insert.execute(params![
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Vec<u8>>(2)?,
                row.get::<_, Option<Vec<u8>>>(3)?,
                row.get::<_, String>(4)?,
                model_id,
                row.get::<_, i64>(5)?,
                row.get::<_, Option<i64>>(6)?,
                row.get::<_, Option<i64>>(7)?,
            ])?;
        }
        Ok(())
    }

    fn validate_embedding_slot(&self, model_id: &str, dimensions: Option<usize>) -> Result<i64> {
        let mut stmt = self
            .conn
            .prepare("SELECT embedding FROM embeddings WHERE model_id = ?")?;
        let mut rows = stmt.query(params![model_id])?;
        let mut byte_length = dimensions.map(|width| width.saturating_mul(2));
        let mut count = 0;
        while let Some(row) = rows.next()? {
            count += 1;
            let bytes: Vec<u8> = row.get(0)?;
            anyhow::ensure!(
                !bytes.is_empty() && bytes.len().is_multiple_of(2),
                "Invalid embedding byte length in slot {model_id}"
            );
            if let Some(expected) = byte_length {
                anyhow::ensure!(
                    bytes.len() == expected,
                    "Mixed embedding dimensions in slot {model_id}"
                );
            } else {
                byte_length = Some(bytes.len());
            }
            anyhow::ensure!(
                bytes
                    .chunks_exact(2)
                    .all(|pair| { half::f16::from_le_bytes([pair[0], pair[1]]).is_finite() }),
                "Non-finite embedding in slot {model_id}"
            );
        }
        Ok(count)
    }

    /// Record which embedding slot the primary vector index represents.
    ///
    /// This pointer is independent of the embedder name recorded for each slot.
    /// It remains authoritative when the selected slot has no stored vectors.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported slot or if the database write fails.
    pub fn set_primary_embedding_model_id(&self, model_id: &str) -> Result<()> {
        anyhow::ensure!(
            matches!(model_id, "default" | "fast" | "quality"),
            "Invalid primary embedding model slot {model_id:?}; expected default, fast, or quality"
        );
        self.set_meta("primary_embedding_model_id", model_id)
    }

    /// Resolve the embedding slot represented by the primary vector index.
    ///
    /// An explicit pointer takes precedence. For older databases, a sole populated
    /// slot is unambiguous, and a fast/quality pair uses quality. Legacy rows with
    /// an empty slot name are ignored. A mixture of default and tier slots requires
    /// an explicit selection so that vectors from different models are never mixed.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid or ambiguous slot metadata, or if a database
    /// query fails.
    pub fn primary_embedding_model_id(&self) -> Result<String> {
        if let Some(model_id) = self.get_meta("primary_embedding_model_id")? {
            anyhow::ensure!(
                matches!(model_id.as_str(), "default" | "fast" | "quality"),
                "Invalid primary_embedding_model_id metadata {model_id:?}; reindex with a selected model or --two-tier"
            );
            return Ok(model_id);
        }

        let mut stmt = self
            .conn
            .prepare_cached("SELECT DISTINCT model_id FROM embeddings ORDER BY model_id")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        let mut populated_slots = Vec::new();
        for row in rows {
            let model_id = row?;
            match model_id.as_str() {
                "" => {}
                "default" | "fast" | "quality" => populated_slots.push(model_id),
                _ => anyhow::bail!(
                    "Unknown embedding model slot {model_id:?}; reindex with a selected model or --two-tier"
                ),
            }
        }

        match populated_slots.as_slice() {
            [] => Ok("default".to_string()),
            [model_id] => Ok(model_id.clone()),
            [fast, quality] if fast == "fast" && quality == "quality" => Ok("quality".to_string()),
            _ => anyhow::bail!(
                "Ambiguous primary embedding model slot: {} are populated; reindex with a selected model or --two-tier",
                populated_slots.join(", ")
            ),
        }
    }

    /// Load a single stored embedding for the given `model_id` pass, decoded
    /// to f32. Used to infer the embedder family for databases created before
    /// the embedder model was recorded in `meta`.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    ///
    /// # Panics
    ///
    /// Does not panic in practice: the `expect` converts `chunks_exact(2)`
    /// output, which is guaranteed to yield exactly 2-byte chunks.
    pub fn sample_embedding(&self, model_id: &str) -> Result<Option<Vec<f32>>> {
        use half::f16;

        let bytes: Option<Vec<u8>> = self
            .conn
            .query_row(
                "SELECT embedding FROM embeddings WHERE model_id = ? LIMIT 1",
                params![model_id],
                |row| row.get::<_, Vec<u8>>(0),
            )
            .optional()?;

        Ok(bytes.map(|bytes| {
            bytes
                .chunks_exact(2)
                .map(|chunk| {
                    let arr: [u8; 2] = chunk.try_into().expect("chunks_exact yields 2-byte chunks");
                    f16::from_le_bytes(arr).to_f32()
                })
                .collect()
        }))
    }

    /// Migrate from schema v3 to v4: add model_id column to embeddings.
    fn migrate_v4_add_model_id(&self) -> Result<()> {
        // Check if model_id column already exists (idempotent)
        let has_model_id: bool = self
            .conn
            .prepare("SELECT model_id FROM embeddings LIMIT 0")
            .is_ok();

        if has_model_id {
            return Ok(());
        }

        info!("Migrating embeddings table: adding model_id column");
        // The v7 table rebuild below installs the final composite key.
        self.conn.execute_batch(
            "ALTER TABLE embeddings ADD COLUMN model_id TEXT NOT NULL DEFAULT 'default';",
        )?;

        Ok(())
    }

    /// Preserve existing vectors as chunk zero while extending their key.
    fn migrate_v7_embedding_chunks(&self) -> Result<()> {
        self.conn.execute_batch(
            "CREATE TABLE embeddings_v7 (
                doc_id TEXT NOT NULL, doc_type TEXT NOT NULL,
                embedding BLOB NOT NULL, content_hash BLOB, created_at TEXT NOT NULL,
                model_id TEXT NOT NULL DEFAULT 'default',
                chunk_index INTEGER NOT NULL DEFAULT 0,
                chunk_start INTEGER, chunk_end INTEGER,
                PRIMARY KEY (doc_id, doc_type, model_id, chunk_index)
            );
            INSERT INTO embeddings_v7 (doc_id,doc_type,embedding,content_hash,created_at,model_id)
                SELECT doc_id,doc_type,embedding,content_hash,created_at,model_id FROM embeddings;
            DROP TABLE embeddings;
            ALTER TABLE embeddings_v7 RENAME TO embeddings;
            CREATE INDEX idx_embeddings_type ON embeddings(doc_type);
            CREATE INDEX idx_embeddings_hash ON embeddings(content_hash);
            CREATE INDEX idx_embeddings_model ON embeddings(model_id);",
        )?;
        Ok(())
    }

    /// Early importers appended messages on each import. Retain MAX(id), the
    /// row subsequently updated by the incremental importer. Identical copies
    /// share valid embeddings, but conflicting bodies do not.
    fn migrate_v11_grok_identities(&self) -> Result<()> {
        let mut invalidated_slots = HashSet::new();
        {
            let mut conflicts = self.conn.prepare(
                "SELECT chat_id, created_at, sender FROM grok_messages
                 GROUP BY chat_id, created_at, sender
                 HAVING COUNT(*) > 1 AND (MIN(message) != MAX(message) OR MAX(message) = '')",
            )?;
            let mut invalidate = self.conn.prepare(
                "DELETE FROM embeddings WHERE doc_id = ? AND doc_type = 'grok' RETURNING model_id",
            )?;
            let mut rows = conflicts.query([])?;
            while let Some(row) = rows.next()? {
                let chat: String = row.get(0)?;
                let time = parse_rfc3339_or_epoch(row.get(1)?);
                let sender: String = row.get(2)?;
                let id = format!(
                    "{chat}_{}_{}_{sender}",
                    time.timestamp(),
                    time.timestamp_subsec_nanos()
                );
                Self::invalidate_changed_embeddings(
                    &mut invalidate,
                    [&id],
                    &mut invalidated_slots,
                )?;
            }
        }
        let removed = self.conn.execute(
            "DELETE FROM grok_messages WHERE id NOT IN (
                 SELECT MAX(id) FROM grok_messages GROUP BY chat_id, created_at, sender
             )",
            [],
        )?;
        if removed != 0 {
            // Older FTS rowids can differ from the stored integer IDs. Rebuild
            // from the surviving rows and invalidate the corresponding Tantivy snapshot.
            self.conn.execute_batch(
                "DELETE FROM fts_grok;
                 INSERT INTO fts_grok (grok_id, message)
                 SELECT CAST(id AS TEXT), message FROM grok_messages;",
            )?;
            Self::invalidate_embedding_slots(&self.conn, &invalidated_slots)?;
            Self::invalidate_lexical_generation(&self.conn, removed, true)?;
        }
        self.conn.execute_batch(
            "DROP INDEX IF EXISTS idx_grok_identity;
             CREATE UNIQUE INDEX idx_grok_identity ON grok_messages(chat_id, created_at, sender);",
        )?;
        Ok(())
    }

    /// Preserve uniquely associated vectors under the escaped Grok identity.
    /// Legacy IDs can name multiple distinct messages; those vectors cannot
    /// safely be attributed to either source and must be generated again.
    fn migrate_v16_grok_document_ids(&self) -> Result<()> {
        // This database uses temp_store=MEMORY. Transaction-owned staging
        // tables keep large identity maps and vector blobs on disk instead.
        self.conn.execute_batch(
            "CREATE TABLE grok_document_ids_v16 (
                old_id TEXT PRIMARY KEY NOT NULL,
                new_id TEXT
             );",
        )?;
        let mut identities_changed = false;
        {
            let mut source = self
                .conn
                .prepare("SELECT chat_id, created_at, sender FROM grok_messages")?;
            let mut insert = self.conn.prepare(
                "INSERT INTO grok_document_ids_v16 (old_id, new_id) VALUES (?1, ?2)
                 ON CONFLICT(old_id) DO UPDATE SET new_id = NULL",
            )?;
            let mut rows = source.query([])?;
            while let Some(row) = rows.next()? {
                let chat: String = row.get(0)?;
                let time = parse_rfc3339_or_epoch(row.get(1)?);
                let sender: String = row.get(2)?;
                let old_id = format!(
                    "{chat}_{}_{}_{sender}",
                    time.timestamp(),
                    time.timestamp_subsec_nanos()
                );
                let new_id = GrokMessage::document_id(&chat, time, &sender);
                identities_changed |= old_id != new_id;
                insert.execute(params![old_id, new_id])?;
            }
        }
        let invalidated_slots: HashSet<String> = self
            .conn
            .prepare(
                "SELECT DISTINCT e.model_id FROM embeddings e
                 LEFT JOIN grok_document_ids_v16 m ON m.old_id = e.doc_id
                 WHERE e.doc_type = 'grok' AND m.new_id IS NOT e.doc_id",
            )?
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        if !invalidated_slots.is_empty() {
            // A new key can equal another message's old key (for example,
            // sender `user_name` and literal `user%5Fname`). Stage every move
            // before removing old rows so neither vector can replace another.
            self.conn.execute_batch(
                "CREATE TABLE grok_embeddings_v16 AS
                 SELECT m.new_id AS doc_id, e.doc_type, e.embedding, e.content_hash,
                        e.created_at, e.model_id, e.chunk_index, e.chunk_start, e.chunk_end
                 FROM embeddings e JOIN grok_document_ids_v16 m ON m.old_id = e.doc_id
                 WHERE e.doc_type = 'grok' AND m.new_id IS NOT NULL AND m.new_id != e.doc_id;
                 DELETE FROM embeddings
                 WHERE doc_type = 'grok' AND NOT EXISTS (
                     SELECT 1 FROM grok_document_ids_v16 m
                     WHERE m.old_id = embeddings.doc_id AND m.new_id = embeddings.doc_id
                 );
                 INSERT INTO embeddings
                     (doc_id, doc_type, embedding, content_hash, created_at,
                      model_id, chunk_index, chunk_start, chunk_end)
                 SELECT doc_id, doc_type, embedding, content_hash, created_at,
                        model_id, chunk_index, chunk_start, chunk_end
                 FROM grok_embeddings_v16;
                 DROP TABLE grok_embeddings_v16;",
            )?;
            Self::invalidate_embedding_slots(&self.conn, &invalidated_slots)?;
        }
        self.conn
            .execute_batch("DROP TABLE grok_document_ids_v16;")?;
        Self::invalidate_lexical_generation(
            &self.conn,
            usize::from(identities_changed || !invalidated_slots.is_empty()),
            true,
        )?;
        Ok(())
    }

    /// Existing vectors and Tantivy documents omitted authored attachment text.
    /// Rebuild only the affected tweet FTS rows and retire their old vectors.
    fn migrate_v13_tweet_descriptions(&self) -> Result<()> {
        let mut changed = 0;
        let mut invalidated_slots = HashSet::new();
        {
            let mut source = self
                .conn
                .prepare("SELECT id, full_text, media_json FROM tweets")?;
            let mut rows = source.query([])?;
            let mut delete = self
                .conn
                .prepare("DELETE FROM fts_tweets WHERE tweet_id = ?")?;
            let mut insert = self
                .conn
                .prepare("INSERT INTO fts_tweets (tweet_id, full_text) VALUES (?, ?)")?;
            let mut invalidate = self.conn.prepare(
                "DELETE FROM embeddings WHERE doc_id = ? AND doc_type = 'tweet' RETURNING model_id",
            )?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let body: String = row.get(1)?;
                let text = stored_tweet_searchable_text(
                    body.clone(),
                    row.get::<_, Option<String>>(2)?.as_deref(),
                    None,
                    None,
                );
                if text == body {
                    continue;
                }
                delete.execute([&id])?;
                insert.execute(params![id, text])?;
                Self::invalidate_changed_embeddings(
                    &mut invalidate,
                    [&id],
                    &mut invalidated_slots,
                )?;
                changed += 1;
            }
        }
        Self::invalidate_embedding_slots(&self.conn, &invalidated_slots)?;
        Self::invalidate_lexical_generation(&self.conn, changed, true)?;
        Ok(())
    }

    /// Shared destinations were previously absent from every search input.
    /// Retire typed vectors only when effective text changes. Existing Tantivy
    /// snapshots must also reload the newly exposed URL metadata on unchanged
    /// bodies, without invalidating their embedding source identity.
    fn migrate_v15_shared_urls(&self) -> Result<()> {
        let mut visited = 0;
        let mut inputs_changed = false;
        let mut invalidated_slots = HashSet::new();
        for (kind, source, remove, insert) in [
            (
                "tweet",
                "SELECT id, full_text, media_json, urls_json FROM tweets",
                "DELETE FROM fts_tweets WHERE tweet_id = ?",
                "INSERT INTO fts_tweets (tweet_id, full_text) VALUES (?, ?)",
            ),
            (
                "dm",
                "SELECT id, text, NULL, urls_json FROM direct_messages",
                "DELETE FROM fts_dms WHERE dm_id = ?",
                "INSERT INTO fts_dms (dm_id, text) VALUES (?, ?)",
            ),
        ] {
            let mut source = self.conn.prepare(source)?;
            let mut rows = source.query([])?;
            let mut remove = self.conn.prepare(remove)?;
            let mut insert = self.conn.prepare(insert)?;
            let mut invalidate = self.conn.prepare(
                "DELETE FROM embeddings WHERE doc_id = ?1 AND doc_type = ?2 RETURNING model_id",
            )?;
            while let Some(row) = rows.next()? {
                visited += 1;
                let id: String = row.get(0)?;
                let body: String = row.get(1)?;
                let media = stored_tweet_media(row.get::<_, Option<String>>(2)?.as_deref());
                let urls = stored_urls(row.get::<_, Option<String>>(3)?.as_deref());
                let previous = tweet_searchable_text(&body, &media, &[], &[]);
                let text = tweet_searchable_text(&body, &media, &urls, &[]);
                if text == previous {
                    continue;
                }
                remove.execute([&id])?;
                insert.execute(params![id, text.as_ref()])?;
                Self::invalidate_changed_embeddings(
                    &mut invalidate,
                    [id.as_str(), kind],
                    &mut invalidated_slots,
                )?;
                inputs_changed = true;
            }
        }
        Self::invalidate_embedding_slots(&self.conn, &invalidated_slots)?;
        Self::invalidate_lexical_generation(&self.conn, visited, inputs_changed)?;
        Ok(())
    }

    /// Before Note URL enrichment, every stored URL came from the status itself.
    /// Snapshot that baseline only while introducing the provenance column.
    fn migrate_v17_note_urls(&self) -> Result<()> {
        if self
            .conn
            .prepare("SELECT urls_json FROM archive_note_sources LIMIT 0")
            .is_ok()
        {
            return Ok(());
        }
        self.conn.execute(
            "ALTER TABLE archive_note_sources ADD COLUMN urls_json TEXT NOT NULL DEFAULT '[]'",
            [],
        )?;
        self.conn.execute(
            "UPDATE archive_note_sources SET urls_json = COALESCE(
                 (SELECT urls_json FROM tweets WHERE id = archive_note_sources.tweet_id), '[]'
             )",
            [],
        )?;
        Ok(())
    }

    /// Prior archives have no retained reference bodies. Keep their current
    /// indexes and vectors valid until reimport recovers the missing content.
    fn migrate_v18_tweet_references(&self) -> Result<()> {
        if self.conn.prepare("SELECT referenced_tweets_json FROM tweets LIMIT 0").is_err() {
            self.conn.execute(
                "ALTER TABLE tweets ADD COLUMN referenced_tweets_json TEXT NOT NULL DEFAULT '[]'", [],
            )?;
        }
        Ok(())
    }

    /// Media paths are presentation metadata recovered from a subsequent import.
    /// Existing searchable text and embeddings remain valid during this upgrade.
    fn migrate_v19_dm_media_paths(&self) -> Result<()> {
        if self
            .conn
            .prepare("SELECT media_paths_json FROM direct_messages LIMIT 0")
            .is_err()
        {
            self.conn.execute(
                "ALTER TABLE direct_messages ADD COLUMN media_paths_json TEXT NOT NULL DEFAULT '{}'", [],
            )?;
        }
        Ok(())
    }

    /// Legacy lexical documents omit attachment metadata even when their body is
    /// unchanged. Rebuild their presentation metadata without invalidating vectors.
    fn migrate_v20_dm_search_metadata(&self) -> Result<()> {
        let has_messages: bool = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM direct_messages)",
            [],
            |row| row.get(0),
        )?;
        if has_messages {
            Self::invalidate_lexical_generation(&self.conn, 1, false)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn create_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            r"
            -- Metadata table
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            -- Archive info
            CREATE TABLE IF NOT EXISTS archive_info (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                account_id TEXT NOT NULL,
                username TEXT NOT NULL,
                display_name TEXT,
                archive_size_bytes INTEGER,
                generation_date TEXT,
                is_partial INTEGER DEFAULT 0,
                indexed_at TEXT NOT NULL
            );

            -- Tweets
            CREATE TABLE IF NOT EXISTS tweets (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                full_text TEXT NOT NULL,
                source TEXT,
                favorite_count INTEGER DEFAULT 0,
                retweet_count INTEGER DEFAULT 0,
                lang TEXT,
                in_reply_to_status_id TEXT,
                in_reply_to_user_id TEXT,
                in_reply_to_screen_name TEXT,
                is_retweet INTEGER DEFAULT 0,
                hashtags_json TEXT,
                mentions_json TEXT,
                urls_json TEXT,
                media_json TEXT,
                referenced_tweets_json TEXT NOT NULL DEFAULT '[]'
            );
            CREATE INDEX IF NOT EXISTS idx_tweets_created_at ON tweets(created_at);
            CREATE INDEX IF NOT EXISTS idx_tweets_in_reply_to ON tweets(in_reply_to_status_id);

            -- A replacement status row drops its old Note provenance automatically.
            CREATE TABLE IF NOT EXISTS confirmed_note_tweets (
                tweet_id TEXT PRIMARY KEY REFERENCES tweets(id) ON DELETE CASCADE
            );
            CREATE TRIGGER IF NOT EXISTS clear_changed_note_provenance
            AFTER UPDATE OF created_at, full_text, is_retweet ON tweets
            WHEN OLD.created_at IS NOT NEW.created_at OR OLD.full_text IS NOT NEW.full_text
                 OR OLD.is_retweet IS NOT NEW.is_retweet
            BEGIN
                DELETE FROM confirmed_note_tweets WHERE tweet_id = OLD.id;
            END;

            -- Long-form records may arrive in a different incremental export than their statuses.
            CREATE TABLE IF NOT EXISTS archive_note_variants (
                note_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                second INTEGER NOT NULL,
                body TEXT NOT NULL,
                url_aliases TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY(note_id, created_at, body)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS idx_archive_note_second ON archive_note_variants(second);
            CREATE TABLE IF NOT EXISTS archive_note_sources (
                tweet_id TEXT PRIMARY KEY REFERENCES tweets(id) ON DELETE CASCADE,
                preview TEXT NOT NULL,
                urls_json TEXT NOT NULL DEFAULT '[]'
            );
            CREATE TRIGGER IF NOT EXISTS clear_changed_note_source
            AFTER UPDATE OF created_at, full_text, is_retweet, urls_json ON tweets
            WHEN OLD.created_at IS NOT NEW.created_at OR OLD.full_text IS NOT NEW.full_text
                 OR OLD.is_retweet IS NOT NEW.is_retweet OR OLD.urls_json IS NOT NEW.urls_json
            BEGIN
                DELETE FROM archive_note_sources WHERE tweet_id = OLD.id;
            END;

            -- Likes
            CREATE TABLE IF NOT EXISTS likes (
                tweet_id TEXT PRIMARY KEY,
                full_text TEXT,
                expanded_url TEXT
            );

            -- DM Conversations
            CREATE TABLE IF NOT EXISTS dm_conversations (
                conversation_id TEXT PRIMARY KEY,
                participant_ids TEXT,
                message_count INTEGER DEFAULT 0,
                first_message_at TEXT,
                last_message_at TEXT
            );

            CREATE TABLE IF NOT EXISTS dm_group_metadata (
                conversation_id TEXT PRIMARY KEY REFERENCES dm_conversations(conversation_id),
                details_json TEXT NOT NULL
            );

            -- Direct Messages
            CREATE TABLE IF NOT EXISTS direct_messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                sender_id TEXT NOT NULL,
                recipient_id TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL,
                urls_json TEXT,
                media_urls_json TEXT,
                media_paths_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (conversation_id) REFERENCES dm_conversations(conversation_id)
            );
            CREATE INDEX IF NOT EXISTS idx_dm_conversation ON direct_messages(conversation_id);
            CREATE INDEX IF NOT EXISTS idx_dm_sender_conversation ON direct_messages(sender_id, conversation_id);
            CREATE INDEX IF NOT EXISTS idx_dm_created_at ON direct_messages(created_at);

            -- Followers
            CREATE TABLE IF NOT EXISTS followers (
                account_id TEXT PRIMARY KEY,
                user_link TEXT
            );

            -- Following
            CREATE TABLE IF NOT EXISTS following (
                account_id TEXT PRIMARY KEY,
                user_link TEXT
            );

            -- Blocks
            CREATE TABLE IF NOT EXISTS blocks (
                account_id TEXT PRIMARY KEY,
                user_link TEXT
            );

            -- Mutes
            CREATE TABLE IF NOT EXISTS mutes (
                account_id TEXT PRIMARY KEY,
                user_link TEXT
            );

            -- Bookmarks
            CREATE TABLE IF NOT EXISTS bookmarks (
                tweet_id TEXT PRIMARY KEY,
                full_text TEXT
            );

            -- Grok messages
            CREATE TABLE IF NOT EXISTS grok_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                message TEXT NOT NULL,
                sender TEXT NOT NULL,
                created_at TEXT NOT NULL,
                grok_mode TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_grok_created_at ON grok_messages(created_at);

            -- Full-text search virtual tables (standalone, not content-synced)
            CREATE VIRTUAL TABLE IF NOT EXISTS fts_tweets USING fts5(
                tweet_id,
                full_text
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS fts_likes USING fts5(
                tweet_id,
                full_text
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS fts_dms USING fts5(
                dm_id,
                text
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS fts_grok USING fts5(
                grok_id,
                message
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS fts_bookmarks USING fts5(
                tweet_id,
                full_text
            );

            -- Embeddings for semantic search
            CREATE TABLE IF NOT EXISTS embeddings (
                doc_id TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                embedding BLOB NOT NULL,
                content_hash BLOB,
                created_at TEXT NOT NULL,
                model_id TEXT NOT NULL DEFAULT 'default',
                chunk_index INTEGER NOT NULL DEFAULT 0,
                chunk_start INTEGER,
                chunk_end INTEGER,
                PRIMARY KEY (doc_id, doc_type, model_id, chunk_index)
            );
            CREATE INDEX IF NOT EXISTS idx_embeddings_type ON embeddings(doc_type);
            CREATE INDEX IF NOT EXISTS idx_embeddings_hash ON embeddings(content_hash);
            CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model_id);

            -- Background embedding job tracking
            CREATE TABLE IF NOT EXISTS embedding_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                db_path TEXT NOT NULL,
                model_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                total_docs INTEGER NOT NULL,
                completed_docs INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT,
                error_message TEXT,
                UNIQUE(db_path, model_id)
            );
            CREATE INDEX IF NOT EXISTS idx_embedding_jobs_status ON embedding_jobs(status);
            ",
        )?;

        Ok(())
    }

    /// Store archive info.
    ///
    /// # Errors
    ///
    /// Returns an error if the database insert fails.
    pub fn store_archive_info(&self, info: &ArchiveInfo) -> Result<()> {
        let changed = self.conn.execute(
            r"
            INSERT INTO archive_info
            (id, account_id, username, display_name, archive_size_bytes, generation_date, is_partial, indexed_at)
            VALUES (1, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                username = excluded.username,
                display_name = excluded.display_name,
                archive_size_bytes = excluded.archive_size_bytes,
                generation_date = excluded.generation_date,
                is_partial = excluded.is_partial,
                indexed_at = excluded.indexed_at
            WHERE archive_info.account_id = excluded.account_id
            ",
            params![
                info.account_id,
                info.username,
                info.display_name,
                info.archive_size_bytes,
                info.generation_date.to_rfc3339(),
                i32::from(info.is_partial),
                Utc::now().to_rfc3339(),
            ],
        )?;
        anyhow::ensure!(
            changed == 1,
            "This database belongs to a different or unidentified X account. Use separate --db and --index paths for this archive, or use 'xf index --force' to replace the indexed account."
        );
        Ok(())
    }

    /// Retrieve stored archive info.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_archive_info(&self) -> Result<Option<ArchiveInfo>> {
        let result = self.conn.query_row(
            "SELECT account_id, username, display_name, archive_size_bytes, generation_date, is_partial
             FROM archive_info WHERE id = 1",
            [],
            |row| {
                let generation_date_str: String = row.get(4)?;
                let generation_date =
                    chrono::DateTime::parse_from_rfc3339(&generation_date_str).map_or_else(
                        |_| Utc::now(),
                        |dt| dt.with_timezone(&Utc),
                    );

                Ok(ArchiveInfo {
                    account_id: row.get(0)?,
                    username: row.get(1)?,
                    display_name: row.get(2)?,
                    archive_size_bytes: row.get(3)?,
                    generation_date,
                    is_partial: row.get::<_, i32>(5)? != 0,
                })
            },
        );

        match result {
            Ok(info) => Ok(Some(info)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Store parsed account metadata in `meta`.
    ///
    /// # Errors
    ///
    /// Returns an error if serialization or database insert fails.
    pub fn store_account(&self, account: &Account) -> Result<()> {
        let json = serde_json::to_string(account)?;
        self.set_meta("account_json", &json)
    }

    /// Retrieve stored account metadata, if present.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query or JSON parsing fails.
    pub fn get_account(&self) -> Result<Option<Account>> {
        self.get_meta("account_json")?
            .map(|json| serde_json::from_str(&json).map_err(Into::into))
            .transpose()
    }

    /// Store parsed profile metadata in `meta`.
    ///
    /// # Errors
    ///
    /// Returns an error if serialization or database insert fails.
    pub fn store_profile(&self, profile: &Profile) -> Result<()> {
        let json = serde_json::to_string(profile)?;
        self.set_meta("profile_json", &json)
    }

    /// Retrieve stored profile metadata, if present.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query or JSON parsing fails.
    pub fn get_profile(&self) -> Result<Option<Profile>> {
        self.get_meta("profile_json")?
            .map(|json| serde_json::from_str(&json).map_err(Into::into))
            .transpose()
    }

    /// Restore a prior body when its status ID, timestamp, and complete marked preview agree.
    fn stored_note_bodies(
        tx: &Connection,
        archive: &TweetArchive,
    ) -> Result<HashMap<usize, (String, bool)>> {
        let mut restored = HashMap::new();
        if archive.unresolved_previews.is_empty() {
            return Ok(restored);
        }
        let mut query = tx.prepare(
            "SELECT created_at, full_text, EXISTS(
                SELECT 1 FROM confirmed_note_tweets WHERE tweet_id = tweets.id
             ) FROM tweets WHERE id = ?1 AND is_retweet = 0",
        )?;
        for &index in &archive.unresolved_previews {
            let tweet = archive
                .tweets
                .get(index)
                .context("Invalid staged tweet preview index")?;
            let stored = query
                .query_row([&tweet.id], |row| {
                    Ok((
                        row.get::<_, Option<String>>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, bool>(2)?,
                    ))
                })
                .optional()?;
            if let Some((date, body, confirmed)) = stored
                && parse_rfc3339_opt(date) == Some(tweet.created_at)
                && crate::parser::ArchiveParser::stored_body_extends_preview(
                    tweet, &body, confirmed,
                )
            {
                restored.insert(index, (body, confirmed));
            }
        }
        Ok(restored)
    }

    /// Merge metadata from overlapping copies before reconciling Note bodies.
    /// Return the same enriched status records that the incremental indexer should use.
    pub fn store_tweet_archive(&mut self, archive: &mut TweetArchive) -> Result<usize> {
        let tx = self.conn.savepoint()?;
        let mut recovered = Self::recover_archived_tweet_metadata(&tx, archive)?;
        let mut previous_urls = Vec::new();
        for (index, tweet) in &mut recovered {
            if archive.original_previews.contains_key(index) {
                previous_urls.push((*index, archive.original_urls.insert(*index, tweet.urls.clone())));
            }
            std::mem::swap(&mut archive.tweets[*index], tweet);
        }
        let result = Self::write_tweet_archive(tx, archive, None);
        if result.is_err() {
            for (index, original) in recovered {
                archive.tweets[index] = original;
            }
            for (index, urls) in previous_urls {
                if let Some(urls) = urls {
                    archive.original_urls.insert(index, urls);
                } else {
                    archive.original_urls.remove(&index);
                }
            }
        }
        result
    }

    /// Merge a parsed archive and return just the rows to replace in Tantivy.
    /// Reconcile Note evidence even when every incoming status looks identical:
    /// an orphan or a competing preview can change a previously stored status.
    pub fn store_changed_tweet_archive(&mut self, mut archive: TweetArchive) -> Result<Vec<Tweet>> {
        let tx = self.conn.savepoint()?;
        for (index, tweet) in Self::recover_archived_tweet_metadata(&tx, &archive)? {
            if archive.original_previews.contains_key(&index) {
                archive.original_urls.insert(index, tweet.urls.clone());
            }
            archive.tweets[index] = tweet;
        }
        let mut changed = Vec::with_capacity(archive.tweets.len());
        Self::write_tweet_archive(tx, &mut archive, Some(&mut changed))?;
        let mut changed = changed.into_iter();
        archive.tweets.retain(|_| changed.next().expect("one flag per status"));
        Ok(archive.tweets)
    }

    fn recover_archived_tweet_metadata(
        tx: &Connection,
        archive: &TweetArchive,
    ) -> Result<Vec<(usize, Tweet)>> {
        let mut recovered = Vec::new();
        if archive.tweets.is_empty()
            || !tx.query_row("SELECT EXISTS(SELECT 1 FROM tweets)", [], |row| {
                row.get::<_, bool>(0)
            })?
        {
            return Ok(recovered);
        }
        for (page, tweets) in archive.tweets.chunks(SQLITE_BATCH_SIZE).enumerate() {
            let placeholders = vec!["?"; tweets.len()].join(",");
            let sql = format!(
                "SELECT t.id, t.created_at, t.full_text, t.source, t.favorite_count, t.retweet_count,
                        t.lang, t.in_reply_to_status_id, t.in_reply_to_user_id, t.in_reply_to_screen_name,
                        t.is_retweet, t.hashtags_json, t.mentions_json, t.urls_json, t.media_json, t.referenced_tweets_json,
                        s.preview, s.urls_json
                 FROM tweets t LEFT JOIN archive_note_sources s ON s.tweet_id = t.id
                 WHERE t.id IN ({placeholders}) AND (
                     length(t.hashtags_json) > 2 OR length(t.mentions_json) > 2 OR
                     length(t.urls_json) > 2 OR length(t.media_json) > 2 OR length(t.referenced_tweets_json) > 2 OR
                     length(t.in_reply_to_status_id) > 0 OR length(t.in_reply_to_user_id) > 0 OR
                     length(t.in_reply_to_screen_name) > 0 OR length(t.lang) > 0)"
            );
            let positions: HashMap<_, _> = tweets
                .iter()
                .enumerate()
                .map(|(i, tweet)| (tweet.id.as_str(), page * SQLITE_BATCH_SIZE + i))
                .collect();
            let mut stmt = tx.prepare_cached(&sql)?;
            let mut rows = stmt.query(rusqlite::params_from_iter(tweets.iter().map(|t| &t.id)))?;
            while let Some(row) = rows.next()? {
                let mut other = Tweet::read(row)?;
                let index = positions[other.id.as_str()];
                let existing_preview: Option<String> = row.get(16)?;
                if let Some(urls) = row.get::<_, Option<String>>(17)? {
                    other.urls = serde_json::from_str(&urls).context("Invalid stored Note source URLs")?;
                }
                let preview = archive.original_previews.get(&index).map(String::as_str);
                let mut enriched = archive.tweets[index].clone();
                if let Some(urls) = archive.original_urls.get(&index) {
                    enriched.urls.clone_from(urls);
                }
                let merged = enriched.merge_archived_metadata(other, preview, existing_preview.as_deref());
                if merged || enriched != archive.tweets[index] {
                    recovered.push((index, enriched));
                }
            }
        }
        Ok(recovered)
    }

    fn write_tweet_archive(
        tx: rusqlite::Savepoint<'_>,
        archive: &mut TweetArchive,
        mut changed: Option<&mut Vec<bool>>,
    ) -> Result<usize> {
        let mut restored = Self::stored_note_bodies(&tx, archive)?;
        let plan = notes::reconcile(&tx, archive)?;
        let mut confirmed: HashSet<_> = archive.confirmed_notes.iter().copied().collect();
        let mut restored_urls = HashMap::new();
        for (index, (body, urls, is_note)) in plan.incoming {
            confirmed.remove(&index);
            restored.insert(index, (body, is_note));
            restored_urls.insert(index, urls);
        }
        for (&index, (_, is_note)) in &restored {
            if *is_note {
                confirmed.insert(index);
            }
        }
        let mut confirmed: Vec<_> = confirmed.into_iter().collect();
        // The incremental path owns its snapshot. Compare and publish the
        // reconciled body. Borrowed callers need the original on rollback.
        if changed.is_some() {
            for (index, (body, _)) in restored.drain() {
                archive.tweets[index].full_text = body;
            }
            for (index, urls) in restored_urls.drain() {
                archive.tweets[index].urls = urls;
            }
        }
        let count = Self::store_tweet_rows(
            &tx, &archive.tweets, &confirmed, &restored, &restored_urls, changed.as_deref_mut(),
        )?;
        let extra = if plan.retained.is_empty() {
            0
        } else {
            Self::store_tweet_rows(
                &tx, &plan.retained, &plan.retained_notes, &HashMap::new(), &HashMap::new(), changed,
            )?
        };
        {
            // An explicitly supplied complete status can have exactly the same
            // text as an older enriched row. Its old truncation is no longer
            // evidence, even when no UPDATE trigger observes a body change.
            let mut select = tx.prepare("SELECT tweet_id FROM archive_note_sources")?;
            let previous: HashSet<String> = select
                .query_map([], |row| row.get(0))?
                .collect::<rusqlite::Result<_>>()?;
            if !previous.is_empty() {
                let mut remove =
                    tx.prepare("DELETE FROM archive_note_sources WHERE tweet_id = ?")?;
                for tweet in &archive.tweets {
                    if previous.contains(&tweet.id) && !plan.sources.contains_key(&tweet.id) {
                        remove.execute([&tweet.id])?;
                    }
                }
            }
            let mut insert = tx.prepare(
                "INSERT INTO archive_note_sources (tweet_id, preview, urls_json) VALUES (?1, ?2, ?3)
                 ON CONFLICT(tweet_id) DO UPDATE SET
                     preview = excluded.preview, urls_json = excluded.urls_json
                 WHERE archive_note_sources.preview IS NOT excluded.preview
                    OR archive_note_sources.urls_json IS NOT excluded.urls_json",
            )?;
            for (id, source) in &plan.sources {
                insert.execute(params![id, source.preview, serde_json::to_string(&source.urls)?])?;
            }
        }
        tx.commit()?;
        for (index, (body, _)) in restored {
            archive.tweets[index].full_text = body;
        }
        for (index, urls) in restored_urls {
            archive.tweets[index].urls = urls;
        }
        let incoming_count = archive.tweets.len();
        confirmed.extend(plan.retained_notes.iter().map(|i| incoming_count + i));
        archive.confirmed_notes = confirmed;
        archive.tweets.extend(plan.retained);
        archive.original_previews.clear();
        archive.original_urls.clear();
        for (i, tweet) in archive.tweets.iter().enumerate() {
            if let Some(source) = plan.sources.get(&tweet.id) {
                archive.original_previews.insert(i, source.preview.clone());
                archive.original_urls.insert(i, source.urls.clone());
            }
        }
        archive.unresolved_previews.clear();
        Ok(count + extra)
    }

    /// Store tweets in a transaction.
    ///
    /// # Errors
    ///
    /// Returns an error if any tweet insert fails.
    pub fn store_tweets(&mut self, tweets: &[Tweet]) -> Result<usize> {
        let tx = self.conn.savepoint()?;
        let count = Self::store_tweet_rows(&tx, tweets, &[], &HashMap::new(), &HashMap::new(), None)?;
        tx.commit()?;
        Ok(count)
    }

    fn store_tweet_rows(
        tx: &Connection,
        tweets: &[Tweet],
        confirmed_notes: &[usize],
        restored: &HashMap<usize, (String, bool)>,
        restored_urls: &HashMap<usize, Vec<TweetUrl>>,
        mut changes: Option<&mut Vec<bool>>,
    ) -> Result<usize> {
        let mut count = 0;
        let mut invalidated_slots = HashSet::new();
        let mut inputs_changed = false;

        {
            let mut replace = Vec::new();
            let mut stmt = tx.prepare(
                r"
                INSERT INTO tweets
                (id, created_at, full_text, source, favorite_count, retweet_count, lang,
                 in_reply_to_status_id, in_reply_to_user_id, in_reply_to_screen_name,
                 is_retweet, hashtags_json, mentions_json, urls_json, media_json, referenced_tweets_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    (created_at, full_text, source, favorite_count, retweet_count, lang,
                     in_reply_to_status_id, in_reply_to_user_id, in_reply_to_screen_name,
                     is_retweet, hashtags_json, mentions_json, urls_json, media_json, referenced_tweets_json) =
                    (excluded.created_at, excluded.full_text, excluded.source, excluded.favorite_count,
                     excluded.retweet_count, excluded.lang, excluded.in_reply_to_status_id,
                     excluded.in_reply_to_user_id, excluded.in_reply_to_screen_name, excluded.is_retweet,
                     excluded.hashtags_json, excluded.mentions_json, excluded.urls_json, excluded.media_json, excluded.referenced_tweets_json)
                ",
            )?;
            let mut fts_stmt =
                tx.prepare("INSERT INTO fts_tweets (tweet_id, full_text) VALUES (?, ?)")?;
            let mut previous = tx.prepare(
                "SELECT id, created_at, full_text, source, favorite_count, retweet_count, lang,
                        in_reply_to_status_id, in_reply_to_user_id, in_reply_to_screen_name,
                        is_retweet, hashtags_json, mentions_json, urls_json, media_json, referenced_tweets_json
                 FROM tweets WHERE id = ?",
            )?;
            let mut invalidate = tx.prepare(
                "DELETE FROM embeddings WHERE doc_id = ?1 AND doc_type = 'tweet'
                 RETURNING model_id",
            )?;

            for (index, tweet) in tweets.iter().enumerate() {
                let body = restored
                    .get(&index)
                    .map_or(tweet.full_text.as_str(), |(body, _)| body.as_str());
                let old = previous.query_row([&tweet.id], Tweet::read).optional()?;
                if let Some(flags) = changes.as_deref_mut() {
                    let same = old.as_ref() == Some(tweet);
                    flags.push(!same);
                    if same {
                        if body.is_empty() && tweet.searchable_text().is_empty() {
                            Self::invalidate_changed_embeddings(
                                &mut invalidate, [&tweet.id], &mut invalidated_slots,
                            )?;
                        }
                        continue;
                    }
                }
                let urls = restored_urls.get(&index).map_or(tweet.urls.as_slice(), Vec::as_slice);
                let text = tweet_searchable_text(body, &tweet.media, urls, &tweet.referenced_tweets);
                let unchanged = old.as_ref().is_some_and(|saved| saved.searchable_text() == text);
                inputs_changed |= !unchanged;
                if !unchanged || text.is_empty() {
                    Self::invalidate_changed_embeddings(
                        &mut invalidate,
                        [&tweet.id],
                        &mut invalidated_slots,
                    )?;
                }
                stmt.execute(params![
                    tweet.id,
                    tweet.created_at.to_rfc3339(),
                    body,
                    tweet.source,
                    tweet.favorite_count,
                    tweet.retweet_count,
                    tweet.lang,
                    tweet.in_reply_to_status_id,
                    tweet.in_reply_to_user_id,
                    tweet.in_reply_to_screen_name,
                    i32::from(tweet.is_retweet),
                    serde_json::to_string(&tweet.hashtags)?,
                    serde_json::to_string(&tweet.user_mentions)?,
                    serde_json::to_string(urls)?,
                    serde_json::to_string(&tweet.media)?,
                    serde_json::to_string(&tweet.referenced_tweets)?,
                ])?;
                if !unchanged || changes.is_none() {
                    replace.push((tweet.id.as_str(), text));
                }
                count += 1;
            }
            Self::remove_fts_rows(tx, "fts_tweets", replace.iter().map(|(id, _)| *id))?;
            for (id, text) in replace {
                fts_stmt.execute(params![id, text.as_ref()])?;
            }
        }

        if !confirmed_notes.is_empty() {
            let mut insert =
                tx.prepare("INSERT OR IGNORE INTO confirmed_note_tweets (tweet_id) VALUES (?)")?;
            for &index in confirmed_notes {
                let tweet = tweets
                    .get(index)
                    .context("Invalid staged Note Tweet index")?;
                insert.execute([&tweet.id])?;
            }
        }
        Self::invalidate_embedding_slots(tx, &invalidated_slots)?;
        Self::invalidate_lexical_generation(tx, count, inputs_changed)?;
        info!("Stored {} tweets", count);
        Ok(count)
    }

    // FTS5 has no upsert. Delete exactly the changed IDs in bounded batches,
    // using the archived ID rather than assuming FTS rowids mirror SQLite.
    fn remove_fts_rows<'a>(
        tx: &Connection,
        table: &'static str,
        ids: impl Iterator<Item = &'a str>,
    ) -> Result<()> {
        let ids: Vec<_> = ids.collect();
        if !ids.is_empty() {
            let mut delete = tx.prepare_cached(&format!(
                "DELETE FROM {table} WHERE tweet_id IN (SELECT value FROM json_each(?))"
            ))?;
            for page in ids.chunks(SQLITE_BATCH_SIZE) {
                delete.execute([serde_json::to_string(page)?])?;
            }
        }
        Ok(())
    }

    fn refresh_saved_text(tx: &Connection, table: &'static str, ids: &[&str]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let fts = match table {
            "likes" => "fts_likes",
            "bookmarks" => "fts_bookmarks",
            _ => unreachable!("only likes and bookmarks share this schema"),
        };
        Self::remove_fts_rows(tx, fts, ids.iter().copied())?;
        let mut insert = tx.prepare_cached(&format!(
            "INSERT INTO {fts} (tweet_id, full_text)
             SELECT tweet_id, full_text FROM {table}
             WHERE tweet_id IN (SELECT value FROM json_each(?)) AND full_text != ''"
        ))?;
        for page in ids.chunks(SQLITE_BATCH_SIZE) {
            insert.execute([serde_json::to_string(page)?])?;
        }
        Ok(())
    }

    /// Replace likes in a transaction, including explicitly missing or empty fields.
    ///
    /// # Errors
    ///
    /// Returns an error if any like insert fails.
    pub fn store_likes(&mut self, likes: &[Like]) -> Result<usize> {
        self.store_like_records(likes, false, None, |_, _| {})
    }

    /// Merge archived likes, retaining known text and URLs omitted by a later export.
    /// Nonempty incoming fields remain authoritative. Recovered records are returned
    /// to the caller only after the write succeeds, so lexical indexing uses the
    /// same content as SQLite and embedding invalidation.
    pub fn store_like_archive(&mut self, likes: &mut [Like]) -> Result<usize> {
        self.merge_like_archive(likes, None)
    }

    /// Retain only new or revised likes after merging omitted text and URLs.
    pub fn store_changed_like_archive(&mut self, likes: &mut Vec<Like>) -> Result<usize> {
        let mut flags = Vec::with_capacity(likes.len());
        let count = self.merge_like_archive(likes, Some(&mut flags))?;
        let mut flags = flags.into_iter();
        likes.retain(|_| flags.next().expect("one flag per like"));
        Ok(count)
    }

    fn merge_like_archive(
        &mut self,
        likes: &mut [Like],
        changes: Option<&mut Vec<bool>>,
    ) -> Result<usize> {
        let mut recovered = Vec::new();
        let count = self.store_like_records(likes, true, changes, |index, like| {
            recovered.push((index, like));
        })?;
        for (index, like) in recovered {
            likes[index] = like;
        }
        Ok(count)
    }

    fn store_like_records(
        &mut self,
        likes: &[Like],
        preserve_archive_fields: bool,
        mut changes: Option<&mut Vec<bool>>,
        mut on_recovered: impl FnMut(usize, Like),
    ) -> Result<usize> {
        let tx = self.conn.savepoint()?;
        let mut count = 0;
        let mut inputs_changed = false;
        let mut invalidated_slots = HashSet::new();

        {
            let mut replace = Vec::new();

            let mut stmt = tx.prepare(
                "INSERT INTO likes (tweet_id, full_text, expanded_url) VALUES (?, ?, ?)
                 ON CONFLICT(tweet_id) DO UPDATE SET full_text = excluded.full_text,
                     expanded_url = excluded.expanded_url",
            )?;
            let mut previous_stmt = tx.prepare(
                "SELECT tweet_id, full_text, expanded_url FROM likes WHERE tweet_id = ?",
            )?;
            let mut invalidate = tx.prepare(
                "DELETE FROM embeddings WHERE doc_id = ?1 AND doc_type = 'like' RETURNING model_id",
            )?;

            for (index, incoming) in likes.iter().enumerate() {
                let previous = previous_stmt.query_row([&incoming.tweet_id], Like::read).optional()?;
                let recovered = if preserve_archive_fields
                    && let Some(saved) = previous.as_ref()
                    && saved != incoming
                {
                    let mut like = incoming.clone();
                    let mut recovered = false;
                    for (field, stored) in [
                        (&mut like.full_text, &saved.full_text),
                        (&mut like.expanded_url, &saved.expanded_url),
                    ] {
                        if field.as_deref().is_none_or(str::is_empty)
                            && stored.as_deref().is_some_and(|value| !value.is_empty())
                        {
                            field.clone_from(stored);
                            recovered = true;
                        }
                    }
                    recovered.then_some(like)
                } else {
                    None
                };
                let like = recovered.as_ref().unwrap_or(incoming);
                let text = like.full_text.as_deref().unwrap_or_default();
                let changed = previous.as_ref().and_then(|old| old.full_text.as_deref())
                    .unwrap_or_default() != text;
                inputs_changed |= changed;
                if changed || text.is_empty() {
                    Self::invalidate_changed_embeddings(
                        &mut invalidate,
                        [&like.tweet_id],
                        &mut invalidated_slots,
                    )?;
                }
                if let Some(flags) = changes.as_deref_mut() {
                    let same = previous.as_ref() == Some(like);
                    flags.push(!same);
                    if same {
                        continue;
                    }
                }
                stmt.execute(params![like.tweet_id, like.full_text, like.expanded_url])?;
                if changed || changes.is_none() {
                    replace.push(incoming.tweet_id.as_str());
                }
                if let Some(like) = recovered {
                    on_recovered(index, like);
                }
                count += 1;
            }
            Self::refresh_saved_text(&tx, "likes", &replace)?;
        }

        Self::invalidate_embedding_slots(&tx, &invalidated_slots)?;
        Self::invalidate_lexical_generation(&tx, count, inputs_changed)?;
        tx.commit()?;
        info!("Stored {} likes", count);
        Ok(count)
    }

    /// Store DM conversations and messages, retaining messages from earlier imports.
    ///
    /// # Errors
    ///
    /// Returns an error if any conversation or message insert fails.
    pub fn store_dm_conversations(&mut self, conversations: &[DmConversation]) -> Result<usize> {
        self.store_dm_records(conversations, None, None, |_, _, _| {})
    }

    /// Store messages and group lifecycle metadata from the same archive snapshot.
    pub fn store_dm_archive(&mut self, archive: &DmArchive) -> Result<usize> {
        self.store_dm_records(
            &archive.conversations,
            Some(&archive.groups),
            None,
            |_, _, _| {},
        )
    }

    /// Store the archive and return recovered bodies and metadata to the indexer.
    pub fn store_dm_archive_for_index(&mut self, archive: &mut DmArchive) -> Result<usize> {
        self.merge_dm_archive(archive, None)
    }

    /// Merge parsed conversations, retaining only new or revised messages for
    /// the lexical writer. Group events still update participant scopes even
    /// when every message is unchanged. Leave the input intact on failure.
    pub fn store_changed_dm_archive(&mut self, archive: &mut DmArchive) -> Result<usize> {
        let mut changed = Vec::new();
        let count = self.merge_dm_archive(archive, Some(&mut changed))?;
        let mut changed = changed.into_iter();
        archive.conversations.retain_mut(|room| {
            room.messages
                .retain(|_| changed.next().expect("one flag per DM"));
            !room.messages.is_empty()
        });
        Ok(count)
    }

    fn merge_dm_archive(
        &mut self,
        archive: &mut DmArchive,
        changed: Option<&mut Vec<bool>>,
    ) -> Result<usize> {
        let mut recovered = Vec::new();
        let count = self.store_dm_records(
            &archive.conversations,
            Some(&archive.groups),
            changed,
            |room, index, message| recovered.push((room, index, message)),
        )?;
        for (room, index, message) in recovered {
            archive.conversations[room].messages[index] = message;
        }
        Ok(count)
    }

    fn store_dm_records(
        &mut self,
        conversations: &[DmConversation],
        groups: Option<&std::collections::BTreeMap<String, DmGroupDetails>>,
        mut changed_rows: Option<&mut Vec<bool>>,
        mut on_recovered: impl FnMut(usize, usize, DirectMessage),
    ) -> Result<usize> {
        let tx = self.conn.savepoint()?;
        let mut message_count = 0;
        let mut metadata_changed = false;
        let mut inputs_changed = false;
        let mut invalidated_slots = HashSet::new();

        {
            let mut affected_conversations = HashSet::new();

            let mut conv_stmt = tx.prepare(
                r"
                INSERT INTO dm_conversations (conversation_id, participant_ids)
                VALUES (?, '')
                ON CONFLICT(conversation_id) DO NOTHING
                ",
            )?;

            let mut summary_stmt = tx.prepare(
                r"
                UPDATE dm_conversations
                SET participant_ids = COALESCE((
                    SELECT group_concat(participant_id, ',')
                    FROM (
                        SELECT sender_id AS participant_id
                        FROM direct_messages WHERE conversation_id = ?1
                        UNION
                        SELECT recipient_id AS participant_id
                        FROM direct_messages WHERE conversation_id = ?1 AND recipient_id != 'group'
                        ORDER BY participant_id
                    )
                ), ''),
                (message_count, first_message_at, last_message_at) = (
                    SELECT COUNT(*), MIN(created_at), MAX(created_at)
                    FROM direct_messages WHERE conversation_id = ?1
                )
                WHERE conversation_id = ?1
                ",
            )?;

            let mut msg_stmt = tx.prepare(
                r"
                INSERT INTO direct_messages
                (id, conversation_id, sender_id, recipient_id, text, created_at, urls_json, media_urls_json, media_paths_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    (conversation_id, sender_id, recipient_id, text, created_at, urls_json, media_urls_json, media_paths_json) =
                    (excluded.conversation_id, excluded.sender_id, excluded.recipient_id,
                     excluded.text, excluded.created_at, excluded.urls_json, excluded.media_urls_json, excluded.media_paths_json)
                ",
            )?;

            let mut previous_stmt = tx.prepare(
                "SELECT id, conversation_id, sender_id, recipient_id, text, created_at,
                        urls_json, media_urls_json, media_paths_json FROM direct_messages WHERE id = ?",
            )?;
            let mut changed_ids = HashSet::new();
            let mut invalidate = tx.prepare(
                "DELETE FROM embeddings WHERE doc_id = ?1 AND doc_type = 'dm' RETURNING model_id",
            )?;

            for (room, conv) in conversations.iter().enumerate() {
                // Ensure the parent exists before inserting messages without replacing it.
                let created = conv_stmt.execute(params![conv.conversation_id])? != 0;
                metadata_changed |= created;
                let before = message_count;

                for (index, incoming) in conv.messages.iter().enumerate() {
                    let previous = previous_stmt
                        .query_row([&incoming.id], DirectMessage::read)
                        .optional()?;
                    let recovered = previous.as_ref().and_then(|previous| {
                        // Room moves must refresh both summaries and cannot carry
                        // the old room's private metadata into the destination.
                        if previous.conversation_id != conv.conversation_id {
                            affected_conversations.insert(previous.conversation_id.clone());
                            return None;
                        }
                        // Raw record replacement can explicitly clear a body;
                        // only archive imports recover text from a sparse copy.
                        if previous == incoming
                            || (groups.is_none() && previous.text != incoming.text)
                        {
                            return None;
                        }
                        let mut candidate = incoming.clone();
                        candidate.conversation_id.clone_from(&conv.conversation_id);
                        candidate
                            .merge_archived_record(previous.clone())
                            .then_some(candidate)
                    });
                    let msg = recovered.as_ref().unwrap_or(incoming);
                    if let Some(rows) = changed_rows.as_deref_mut() {
                        let same = previous.as_ref() == Some(msg)
                            && msg.conversation_id == conv.conversation_id;
                        rows.push(!same);
                        if same {
                            // An empty record must never retain a stale vector.
                            if msg.text.is_empty() && msg.searchable_text().is_empty() {
                                Self::invalidate_changed_embeddings(
                                    &mut invalidate,
                                    [&msg.id],
                                    &mut invalidated_slots,
                                )?;
                            }
                            continue;
                        }
                    }
                    let text = msg.searchable_text();
                    let changed = previous
                        .as_ref()
                        .map(DirectMessage::searchable_text)
                        .unwrap_or_default()
                        != text;
                    inputs_changed |= changed;
                    if changed || text.is_empty() {
                        Self::invalidate_changed_embeddings(
                            &mut invalidate,
                            [&msg.id],
                            &mut invalidated_slots,
                        )?;
                    }
                    msg_stmt.execute(params![
                        msg.id,
                        conv.conversation_id,
                        msg.sender_id,
                        msg.recipient_id,
                        msg.text,
                        msg.created_at.to_rfc3339(),
                        serde_json::to_string(&msg.urls)?,
                        serde_json::to_string(&msg.media_urls)?,
                        serde_json::to_string(&msg.media_paths)?,
                    ])?;
                    changed_ids.insert(incoming.id.as_str());
                    if let Some(message) = recovered {
                        on_recovered(room, index, message);
                    }
                    message_count += 1;
                }
                if created || before != message_count || changed_rows.is_none() {
                    affected_conversations.insert(conv.conversation_id.clone());
                }
            }

            // Read the final row once per ID, including when a caller supplies
            // overlapping conversations in a single batch.
            let changed_ids: Vec<_> = changed_ids.into_iter().collect();
            let mut remove_fts =
                tx.prepare("DELETE FROM fts_dms WHERE dm_id IN (SELECT value FROM json_each(?))")?;
            let mut final_rows = tx.prepare(
                "SELECT id, text, urls_json FROM direct_messages
                 WHERE id IN (SELECT value FROM json_each(?))",
            )?;
            let mut replace_fts = tx.prepare("INSERT INTO fts_dms (dm_id, text) VALUES (?, ?)")?;
            for ids in changed_ids.chunks(SQLITE_BATCH_SIZE) {
                let json_ids = serde_json::to_string(ids)?;
                remove_fts.execute([&json_ids])?;
                let mut rows = final_rows.query([&json_ids])?;
                while let Some(row) = rows.next()? {
                    let id: String = row.get(0)?;
                    let text = stored_dm_searchable_text(
                        row.get(1)?,
                        row.get::<_, Option<String>>(2)?.as_deref(),
                    );
                    replace_fts.execute(params![id, text])?;
                }
            }

            // A later archive can contain only part of an existing conversation.
            // Summaries must describe the merged messages, including prior imports.
            for conversation_id in affected_conversations {
                summary_stmt.execute(params![conversation_id])?;
            }
            if let Some(groups) = groups {
                let mut read = tx.prepare(
                    "SELECT details_json FROM dm_group_metadata WHERE conversation_id = ?",
                )?;
                let mut write = tx.prepare(
                    "INSERT INTO dm_group_metadata (conversation_id, details_json) VALUES (?, ?)
                    ON CONFLICT(conversation_id) DO UPDATE SET details_json = excluded.details_json
                    WHERE dm_group_metadata.details_json IS NOT excluded.details_json",
                )?;
                for (id, incoming) in groups {
                    let existing: Option<String> = read.query_row([id], |r| r.get(0)).optional()?;
                    let mut merged = incoming.clone();
                    if let Some(existing) = existing {
                        merged.merge(serde_json::from_str(&existing)?);
                    }
                    metadata_changed |=
                        write.execute(params![id, serde_json::to_string(&merged)?])? != 0;
                }
            }
        }
        Self::invalidate_embedding_slots(&tx, &invalidated_slots)?;
        // Membership and rename events can change search scopes and context
        // without carrying messages or changing any embedding input.
        Self::invalidate_lexical_generation(
            &tx,
            usize::from(message_count != 0 || metadata_changed),
            inputs_changed,
        )?;
        tx.commit()?;
        info!(
            "Stored {} conversations with {} messages",
            conversations.len(),
            message_count
        );
        Ok(message_count)
    }

    /// Store followers.
    ///
    /// # Errors
    ///
    /// Returns an error if any follower insert fails.
    pub fn store_followers(&mut self, followers: &[Follower]) -> Result<usize> {
        let tx = self.conn.savepoint()?;
        let mut count = 0;

        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO followers (account_id, user_link) VALUES (?, ?)",
            )?;

            for f in followers {
                stmt.execute(params![f.account_id, f.user_link])?;
                count += 1;
            }
        }

        tx.commit()?;
        info!("Stored {} followers", count);
        Ok(count)
    }

    /// Store following.
    ///
    /// # Errors
    ///
    /// Returns an error if any following insert fails.
    pub fn store_following(&mut self, following: &[Following]) -> Result<usize> {
        let tx = self.conn.savepoint()?;
        let mut count = 0;

        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO following (account_id, user_link) VALUES (?, ?)",
            )?;

            for f in following {
                stmt.execute(params![f.account_id, f.user_link])?;
                count += 1;
            }
        }

        tx.commit()?;
        info!("Stored {} following", count);
        Ok(count)
    }

    /// Store blocks.
    ///
    /// # Errors
    ///
    /// Returns an error if any block insert fails.
    pub fn store_blocks(&mut self, blocks: &[Block]) -> Result<usize> {
        let tx = self.conn.savepoint()?;
        let mut count = 0;

        {
            let mut stmt =
                tx.prepare("INSERT OR REPLACE INTO blocks (account_id, user_link) VALUES (?, ?)")?;

            for b in blocks {
                stmt.execute(params![b.account_id, b.user_link])?;
                count += 1;
            }
        }

        tx.commit()?;
        info!("Stored {} blocks", count);
        Ok(count)
    }

    /// Store mutes.
    ///
    /// # Errors
    ///
    /// Returns an error if any mute insert fails.
    pub fn store_mutes(&mut self, mutes: &[Mute]) -> Result<usize> {
        let tx = self.conn.savepoint()?;
        let mut count = 0;

        {
            let mut stmt =
                tx.prepare("INSERT OR REPLACE INTO mutes (account_id, user_link) VALUES (?, ?)")?;

            for m in mutes {
                stmt.execute(params![m.account_id, m.user_link])?;
                count += 1;
            }
        }

        tx.commit()?;
        info!("Stored {} mutes", count);
        Ok(count)
    }

    /// Store Grok messages.
    ///
    /// # Errors
    ///
    /// Returns an error if any Grok message insert fails.
    pub fn store_grok_messages(&mut self, messages: &[GrokMessage]) -> Result<usize> {
        self.store_grok_records(messages, false, None, |_, _| {})
    }

    /// Merge archived Grok messages, retaining bodies and modes absent in sparse copies.
    /// Return recovered rows only after the write succeeds so SQLite, Tantivy, and
    /// embedding invalidation all observe the same effective content.
    pub fn store_grok_archive(&mut self, messages: &mut [GrokMessage]) -> Result<usize> {
        self.merge_grok_archive(messages, None)
    }

    /// Merge parsed Grok messages and retain only new or revised rows for the
    /// lexical writer. Sparse copies are compared after recovering the body and mode.
    pub fn store_changed_grok_archive(&mut self, messages: &mut Vec<GrokMessage>) -> Result<usize> {
        let mut changed = Vec::with_capacity(messages.len());
        let count = self.merge_grok_archive(messages, Some(&mut changed))?;
        let mut changed = changed.into_iter();
        messages.retain(|_| changed.next().expect("one flag per Grok message"));
        Ok(count)
    }

    fn merge_grok_archive(
        &mut self,
        messages: &mut [GrokMessage],
        changed: Option<&mut Vec<bool>>,
    ) -> Result<usize> {
        let mut recovered = Vec::new();
        let count = self.store_grok_records(messages, true, changed, |index, message| {
            recovered.push((index, message));
        })?;
        for (index, message) in recovered {
            messages[index] = message;
        }
        Ok(count)
    }

    fn store_grok_records(
        &mut self,
        messages: &[GrokMessage],
        preserve_archive_fields: bool,
        mut changed_rows: Option<&mut Vec<bool>>,
        mut on_recovered: impl FnMut(usize, GrokMessage),
    ) -> Result<usize> {
        let tx = self.conn.savepoint()?;
        let mut count = 0;
        let mut invalidated_slots = HashSet::new();

        let mut inputs_changed = false;
        {
            // The archive has no message ID. Match the identity used by Tantivy
            // and the embedding worker. Preserve the integer ID used by FTS5,
            // including on databases that predate incremental Grok indexing.
            let mut stmt = tx.prepare(
                "INSERT INTO grok_messages (chat_id, created_at, sender, message, grok_mode)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(chat_id, created_at, sender) DO UPDATE SET
                     message = excluded.message, grok_mode = excluded.grok_mode
                 RETURNING id",
            )?;
            // grok_id is indexed by FTS5. Its value can differ from the FTS
            // rowid in older databases and after doctor rebuilds the index.
            let mut remove_fts = tx.prepare("DELETE FROM fts_grok WHERE fts_grok MATCH ?")?;
            let mut fts_stmt =
                tx.prepare("INSERT INTO fts_grok (grok_id, message) VALUES (?, ?)")?;
            let mut previous_stmt = tx.prepare(
                "SELECT chat_id, message, sender, created_at, grok_mode FROM grok_messages
                 WHERE chat_id = ?1 AND created_at = ?2 AND sender = ?3",
            )?;
            let mut invalidate = tx.prepare(
                "DELETE FROM embeddings WHERE doc_id = ?1 AND doc_type = 'grok' RETURNING model_id",
            )?;

            for (index, incoming) in messages.iter().enumerate() {
                let created_at = incoming.created_at.to_rfc3339();
                let previous = previous_stmt
                    .query_row(
                        params![incoming.chat_id, created_at, incoming.sender],
                        GrokMessage::read,
                    )
                    .optional()?;
                let recovered = if preserve_archive_fields
                    && let Some(saved) = previous.as_ref()
                    && saved != incoming
                    && (incoming.message.is_empty()
                        || incoming.grok_mode.as_deref().is_none_or(str::is_empty))
                {
                    let mut message = incoming.clone();
                    message.merge_archived_record(saved.clone()).then_some(message)
                } else {
                    None
                };
                let msg = recovered.as_ref().unwrap_or(incoming);
                let changed =
                    previous.as_ref().map_or("", |old| old.message.as_str()) != msg.message;
                inputs_changed |= changed;
                if changed || msg.message.is_empty() {
                    let doc_id = msg.search_document_id();
                    Self::invalidate_changed_embeddings(
                        &mut invalidate,
                        [&doc_id],
                        &mut invalidated_slots,
                    )?;
                }
                if let Some(rows) = changed_rows.as_deref_mut() {
                    let same = previous.as_ref() == Some(msg);
                    rows.push(!same);
                    if same {
                        continue;
                    }
                }
                let grok_id: i64 = stmt.query_row(
                    params![
                        msg.chat_id,
                        created_at,
                        msg.sender,
                        msg.message,
                        msg.grok_mode,
                    ],
                    |row| row.get(0),
                )?;
                remove_fts.execute([format!("grok_id:{grok_id}")])?;
                fts_stmt.execute(params![grok_id.to_string(), &msg.message])?;
                if let Some(message) = recovered {
                    on_recovered(index, message);
                }
                count += 1;
            }
        }

        Self::invalidate_embedding_slots(&tx, &invalidated_slots)?;
        Self::invalidate_lexical_generation(&tx, count, inputs_changed)?;
        tx.commit()?;
        info!("Stored {} Grok messages", count);
        Ok(count)
    }

    /// Store bookmarks in a transaction.
    ///
    /// # Errors
    ///
    /// Returns an error if any bookmark insert fails.
    pub fn store_bookmarks(&mut self, bookmarks: &[Bookmark]) -> Result<usize> {
        self.store_bookmark_rows(bookmarks, None)
    }

    /// Store hydrated bookmarks and retain only changed rows for indexing.
    pub fn store_changed_bookmarks(&mut self, bookmarks: &mut Vec<Bookmark>) -> Result<usize> {
        let mut flags = Vec::with_capacity(bookmarks.len());
        let count = self.store_bookmark_rows(bookmarks, Some(&mut flags))?;
        let mut flags = flags.into_iter();
        bookmarks.retain(|_| flags.next().expect("one flag per bookmark"));
        Ok(count)
    }

    fn store_bookmark_rows(
        &mut self,
        bookmarks: &[Bookmark],
        mut changes: Option<&mut Vec<bool>>,
    ) -> Result<usize> {
        let tx = self.conn.savepoint()?;
        let mut count = 0;
        let mut inputs_changed = false;
        let mut invalidated_slots = HashSet::new();

        {
            let mut replace = Vec::new();

            let mut stmt = tx.prepare(
                "INSERT INTO bookmarks (tweet_id, full_text) VALUES (?, ?)
                 ON CONFLICT(tweet_id) DO UPDATE SET full_text = excluded.full_text",
            )?;
            let mut previous_stmt = tx.prepare(
                "SELECT tweet_id, full_text FROM bookmarks WHERE tweet_id = ?",
            )?;
            let mut invalidate = tx.prepare(
                "DELETE FROM embeddings WHERE doc_id = 'bm_' || ?1 AND doc_type = 'bookmark' RETURNING model_id",
            )?;

            for bookmark in bookmarks {
                let text = bookmark.full_text.as_deref().unwrap_or_default();
                let previous = previous_stmt.query_row([&bookmark.tweet_id], Bookmark::read).optional()?;
                let changed = previous.as_ref().and_then(|old| old.full_text.as_deref())
                    .unwrap_or_default() != text;
                inputs_changed |= changed;
                if changed || text.is_empty() {
                    Self::invalidate_changed_embeddings(
                        &mut invalidate,
                        [&bookmark.tweet_id],
                        &mut invalidated_slots,
                    )?;
                }
                if let Some(flags) = changes.as_deref_mut() {
                    let same = previous.as_ref() == Some(bookmark);
                    flags.push(!same);
                    if same {
                        continue;
                    }
                }
                stmt.execute(params![bookmark.tweet_id, bookmark.full_text])?;
                if changed || changes.is_none() {
                    replace.push(bookmark.tweet_id.as_str());
                }
                count += 1;
            }
            Self::refresh_saved_text(&tx, "bookmarks", &replace)?;
        }

        Self::invalidate_embedding_slots(&tx, &invalidated_slots)?;
        Self::invalidate_lexical_generation(&tx, count, inputs_changed)?;
        tx.commit()?;
        info!("Stored {} bookmarks", count);
        Ok(count)
    }

    /// Get archive statistics.
    ///
    /// # Errors
    ///
    /// Returns an error if statistics queries fail.
    pub fn get_stats(&self) -> Result<ArchiveStats> {
        let counts = self.get_all_counts()?;
        let index_built_at = self.get_index_built_at()?.unwrap_or_else(Utc::now);

        Ok(ArchiveStats {
            tweets_count: counts.tweets_count,
            likes_count: counts.likes_count,
            dms_count: counts.dms_count,
            dm_conversations_count: counts.dm_conversations_count,
            followers_count: counts.followers_count,
            following_count: counts.following_count,
            blocks_count: counts.blocks_count,
            mutes_count: counts.mutes_count,
            grok_messages_count: counts.grok_messages_count,
            bookmarks_count: counts.bookmarks_count,
            first_tweet_date: counts.first_tweet_date,
            last_tweet_date: counts.last_tweet_date,
            index_built_at,
        })
    }

    /// Get the index build timestamp from the archive metadata, if present.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails.
    pub fn get_index_built_at(&self) -> Result<Option<DateTime<Utc>>> {
        let result: std::result::Result<String, _> = self.conn.query_row(
            "SELECT indexed_at FROM archive_info WHERE id = 1",
            [],
            |row| row.get(0),
        );

        match result {
            Ok(ts) => Ok(parse_rfc3339_opt(Some(ts))),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(err) => Err(err.into()),
        }
    }

    /// Get all archive counts and tweet date bounds in a single query.
    ///
    /// # Errors
    ///
    /// Returns an error if the consolidated query fails.
    pub fn get_all_counts(&self) -> Result<AllCounts> {
        let query = r"
            SELECT
                (SELECT COUNT(*) FROM tweets) AS tweets_count,
                (SELECT COUNT(*) FROM likes) AS likes_count,
                (SELECT COUNT(*) FROM direct_messages) AS dms_count,
                (SELECT COUNT(*) FROM dm_conversations) AS dm_conversations_count,
                (SELECT COUNT(*) FROM followers) AS followers_count,
                (SELECT COUNT(*) FROM following) AS following_count,
                (SELECT COUNT(*) FROM blocks) AS blocks_count,
                (SELECT COUNT(*) FROM mutes) AS mutes_count,
                (SELECT COUNT(*) FROM grok_messages) AS grok_messages_count,
                (SELECT COUNT(*) FROM bookmarks) AS bookmarks_count,
                (SELECT MIN(created_at) FROM tweets) AS first_tweet_date,
                (SELECT MAX(created_at) FROM tweets) AS last_tweet_date
        ";

        Ok(self.conn.query_row(query, [], |row| {
            let first_tweet_date: Option<String> = row.get(10)?;
            let last_tweet_date: Option<String> = row.get(11)?;
            Ok(AllCounts {
                tweets_count: row.get(0)?,
                likes_count: row.get(1)?,
                dms_count: row.get(2)?,
                dm_conversations_count: row.get(3)?,
                followers_count: row.get(4)?,
                following_count: row.get(5)?,
                blocks_count: row.get(6)?,
                mutes_count: row.get(7)?,
                grok_messages_count: row.get(8)?,
                bookmarks_count: row.get(9)?,
                first_tweet_date: parse_rfc3339_opt(first_tweet_date),
                last_tweet_date: parse_rfc3339_opt(last_tweet_date),
            })
        })?)
    }

    /// Get the count of documents expected in the Tantivy index.
    ///
    /// Uses a single consolidated query instead of 4 separate round-trips.
    ///
    /// # Errors
    ///
    /// Returns an error if the count query fails.
    pub fn indexable_document_count(&self) -> Result<i64> {
        let query = r"
            SELECT
                (SELECT COUNT(*) FROM tweets) +
                (SELECT COUNT(*) FROM likes WHERE full_text IS NOT NULL AND full_text != '') +
                (SELECT COUNT(*) FROM direct_messages) +
                (SELECT COUNT(*) FROM grok_messages) +
                (SELECT COUNT(*) FROM bookmarks WHERE full_text IS NOT NULL AND full_text != '')
        ";

        Ok(self.conn.query_row(query, [], |row| row.get(0))?)
    }

    pub(crate) fn embedding_documents(&self) -> EmbeddingDocuments<'_> {
        EmbeddingDocuments {
            storage: self,
            source: 0,
            next_rowid: i64::MIN,
            digest: ring::digest::Context::new(&ring::digest::SHA256),
        }
    }

    /// Count the documents the embedding worker will visit, before chunking.
    /// Tweets and DMs are always visited: an empty body can still have searchable
    /// attachment descriptions or shared destinations.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn embeddable_document_count(&self) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT (SELECT COUNT(*) FROM tweets)
                  + (SELECT COUNT(*) FROM likes WHERE full_text != '')
                  + (SELECT COUNT(*) FROM direct_messages)
                  + (SELECT COUNT(*) FROM grok_messages WHERE message != '')
                  + (SELECT COUNT(*) FROM bookmarks WHERE full_text != '')",
            [],
            |row| row.get(0),
        )?)
    }

    /// Run database health checks for `xf doctor`.
    #[must_use]
    pub fn database_health_checks(&self) -> Vec<HealthCheck> {
        let mut checks = Vec::new();

        checks.push(self.check_integrity());
        checks.push(self.check_schema_version());
        checks.extend(self.check_fts_integrity());
        checks.extend(self.check_fts_orphaned());
        checks.extend(self.check_fts_missing());
        checks.push(self.check_orphaned_dm_messages());
        checks.push(self.check_grok_fts_counts());
        checks.push(self.check_table_stats());

        checks
    }

    /// Apply safe, idempotent database optimizations.
    ///
    /// # Errors
    ///
    /// Returns an error if any pragma fails.
    pub fn optimize(&self) -> Result<()> {
        self.conn.execute_batch(
            "
            PRAGMA optimize;
            PRAGMA wal_checkpoint(TRUNCATE);
            ",
        )?;
        Ok(())
    }

    /// Rebuild all FTS5 tables from source tables.
    ///
    /// This is safe and idempotent because FTS tables are derived data.
    ///
    /// # Errors
    ///
    /// Returns an error if the rebuild fails.
    pub fn rebuild_fts_tables(&mut self) -> Result<FtsRebuildStats> {
        let tx = self.conn.transaction()?;

        tx.execute("DELETE FROM fts_tweets", [])?;
        let mut tweets = 0;
        {
            let mut source = tx.prepare("SELECT id, full_text, media_json, urls_json, referenced_tweets_json FROM tweets")?;
            let mut rows = source.query([])?;
            let mut insert =
                tx.prepare("INSERT INTO fts_tweets (tweet_id, full_text) VALUES (?, ?)")?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let text = stored_tweet_searchable_text(
                    row.get(1)?,
                    row.get::<_, Option<String>>(2)?.as_deref(),
                    row.get::<_, Option<String>>(3)?.as_deref(),
                    row.get::<_, Option<String>>(4)?.as_deref(),
                );
                tweets += insert.execute(params![id, text])?;
            }
        }

        tx.execute("DELETE FROM fts_likes", [])?;
        let likes = tx.execute(
            "INSERT INTO fts_likes (tweet_id, full_text)
             SELECT tweet_id, full_text FROM likes WHERE full_text IS NOT NULL AND full_text != ''",
            [],
        )?;

        tx.execute("DELETE FROM fts_dms", [])?;
        let mut dms = 0;
        {
            let mut source = tx.prepare("SELECT id, text, urls_json FROM direct_messages")?;
            let mut rows = source.query([])?;
            let mut insert = tx.prepare("INSERT INTO fts_dms (dm_id, text) VALUES (?, ?)")?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let text = stored_dm_searchable_text(
                    row.get(1)?,
                    row.get::<_, Option<String>>(2)?.as_deref(),
                );
                dms += insert.execute(params![id, text])?;
            }
        }

        tx.execute("DELETE FROM fts_grok", [])?;
        let grok = tx.execute(
            "INSERT INTO fts_grok (grok_id, message)
             SELECT CAST(id AS TEXT), message FROM grok_messages",
            [],
        )?;

        tx.execute("DELETE FROM fts_bookmarks", [])?;
        let bookmarks = tx.execute(
            "INSERT INTO fts_bookmarks (tweet_id, full_text)
             SELECT tweet_id, full_text FROM bookmarks WHERE full_text IS NOT NULL AND full_text != ''",
            [],
        )?;

        tx.commit()?;

        Ok(FtsRebuildStats {
            tweets,
            likes,
            dms,
            grok,
            bookmarks,
        })
    }

    /// Rebuild DM conversation summaries from direct messages.
    ///
    /// This avoids dropping conversations while foreign keys are enabled.
    ///
    /// # Errors
    ///
    /// Returns an error if any SQL statement fails.
    pub fn rebuild_dm_conversations(&mut self) -> Result<usize> {
        let tx = self.conn.transaction()?;

        let rebuilt = tx.execute(
            r"
            INSERT OR REPLACE INTO dm_conversations
                (conversation_id, participant_ids, message_count, first_message_at, last_message_at)
            SELECT
                rooms.conversation_id,
                (
                    SELECT group_concat(participant_id, ',')
                    FROM (
                        SELECT sender_id AS participant_id
                        FROM direct_messages dm2
                        WHERE dm2.conversation_id = rooms.conversation_id
                        UNION
                        SELECT recipient_id AS participant_id
                        FROM direct_messages dm3
                        WHERE dm3.conversation_id = rooms.conversation_id AND dm3.recipient_id != 'group'
                        ORDER BY participant_id
                    )
                ) AS participant_ids,
                COUNT(dm.id) AS message_count,
                MIN(created_at) AS first_message_at,
                MAX(created_at) AS last_message_at
            FROM (SELECT conversation_id FROM direct_messages
                  UNION SELECT conversation_id FROM dm_group_metadata) rooms
            LEFT JOIN direct_messages dm USING (conversation_id)
            GROUP BY rooms.conversation_id
            ",
            [],
        )?;

        tx.execute(
            "
            DELETE FROM dm_conversations
            WHERE conversation_id NOT IN (SELECT DISTINCT conversation_id FROM direct_messages)
              AND conversation_id NOT IN (SELECT conversation_id FROM dm_group_metadata)
            ",
            [],
        )?;

        tx.commit()?;
        Ok(rebuilt)
    }

    /// Collect per-table row counts and optional size statistics.
    ///
    /// # Errors
    ///
    /// Returns an error if a table count query fails.
    pub fn database_table_stats(&self) -> Result<Vec<TableStat>> {
        let tables = [
            "tweets",
            "likes",
            "direct_messages",
            "dm_conversations",
            "grok_messages",
            "bookmarks",
            "followers",
            "following",
            "blocks",
            "mutes",
            "fts_tweets",
            "fts_likes",
            "fts_dms",
            "fts_grok",
            "fts_bookmarks",
        ];

        let has_dbstat = self.dbstat_available();
        let mut stats = Vec::with_capacity(tables.len());

        for table in tables {
            let rows = self.table_row_count(table)?;
            let bytes = if has_dbstat {
                self.table_size_bytes(table)
            } else {
                None
            };
            stats.push(TableStat {
                name: table.to_string(),
                rows,
                bytes,
            });
        }

        Ok(stats)
    }

    fn check_integrity(&self) -> HealthCheck {
        match self
            .conn
            .query_row("PRAGMA integrity_check", [], |row| row.get::<_, String>(0))
        {
            Ok(result) => {
                if result == "ok" {
                    HealthCheck {
                        category: CheckCategory::Database,
                        name: "PRAGMA integrity_check".to_string(),
                        status: CheckStatus::Pass,
                        message: "ok".to_string(),
                        suggestion: None,
                    }
                } else {
                    HealthCheck {
                        category: CheckCategory::Database,
                        name: "PRAGMA integrity_check".to_string(),
                        status: CheckStatus::Error,
                        message: format!("Integrity check failed: {result}"),
                        suggestion: Some(
                            "Database corruption detected. Re-index or restore from backup."
                                .to_string(),
                        ),
                    }
                }
            }
            Err(err) => HealthCheck {
                category: CheckCategory::Database,
                name: "PRAGMA integrity_check".to_string(),
                status: CheckStatus::Error,
                message: format!("Integrity check failed: {err}"),
                suggestion: Some("Re-index the archive to rebuild the database.".to_string()),
            },
        }
    }

    fn check_schema_version(&self) -> HealthCheck {
        let current = self.get_schema_version();
        if matches!(current, Ok(SCHEMA_VERSION)) {
            HealthCheck {
                category: CheckCategory::Database,
                name: "Schema version".to_string(),
                status: CheckStatus::Pass,
                message: format!("schema_version={SCHEMA_VERSION}"),
                suggestion: None,
            }
        } else {
            HealthCheck {
                category: CheckCategory::Database,
                name: "Schema version".to_string(),
                status: CheckStatus::Error,
                message: current.map_or_else(
                    |error| error.to_string(),
                    |version| format!("schema_version={version}, expected={SCHEMA_VERSION}"),
                ),
                suggestion: Some(
                    "Run 'xf index --force' to rebuild the database and embeddings.".to_string(),
                ),
            }
        }
    }

    fn check_fts_integrity(&self) -> Vec<HealthCheck> {
        let tables = [
            "fts_tweets",
            "fts_likes",
            "fts_dms",
            "fts_grok",
            "fts_bookmarks",
        ];
        let mut checks = Vec::with_capacity(tables.len());

        for table in tables {
            let sql = format!("INSERT INTO {table}({table}) VALUES('integrity-check')");
            let result = self.conn.execute(&sql, []);
            let (status, message, suggestion) = match result {
                Ok(_) => (CheckStatus::Pass, "ok".to_string(), None),
                Err(err) => (
                    CheckStatus::Error,
                    format!("Integrity check failed: {err}"),
                    Some("Run 'xf index --force' to rebuild FTS tables.".to_string()),
                ),
            };

            checks.push(HealthCheck {
                category: CheckCategory::Database,
                name: format!("FTS5 integrity ({table})"),
                status,
                message,
                suggestion,
            });
        }

        checks
    }

    fn check_fts_orphaned(&self) -> Vec<HealthCheck> {
        vec![
            self.check_count(
                "FTS orphaned rows (tweets)",
                "SELECT COUNT(*) FROM fts_tweets fts LEFT JOIN tweets t ON fts.tweet_id = t.id WHERE t.id IS NULL",
                "Run 'xf index --force' to rebuild FTS tables.",
            ),
            self.check_count(
                "FTS orphaned rows (likes)",
                "SELECT COUNT(*) FROM fts_likes fts LEFT JOIN likes l ON fts.tweet_id = l.tweet_id WHERE l.tweet_id IS NULL",
                "Run 'xf index --force' to rebuild FTS tables.",
            ),
            self.check_count(
                "FTS orphaned rows (dms)",
                "SELECT COUNT(*) FROM fts_dms fts LEFT JOIN direct_messages dm ON fts.dm_id = dm.id WHERE dm.id IS NULL",
                "Run 'xf index --force' to rebuild FTS tables.",
            ),
            self.check_count(
                "FTS orphaned rows (bookmarks)",
                "SELECT COUNT(*) FROM fts_bookmarks fts LEFT JOIN bookmarks b ON fts.tweet_id = b.tweet_id WHERE b.tweet_id IS NULL",
                "Run 'xf index --force' to rebuild FTS tables.",
            ),
        ]
    }

    fn check_fts_missing(&self) -> Vec<HealthCheck> {
        vec![
            self.check_count(
                "FTS missing rows (tweets)",
                "SELECT COUNT(*) FROM tweets t LEFT JOIN fts_tweets fts ON fts.tweet_id = t.id WHERE fts.tweet_id IS NULL",
                "Run 'xf index --force' to rebuild FTS tables.",
            ),
            self.check_count(
                "FTS missing rows (likes)",
                "SELECT COUNT(*) FROM likes l LEFT JOIN fts_likes fts ON fts.tweet_id = l.tweet_id WHERE l.full_text IS NOT NULL AND l.full_text != '' AND fts.tweet_id IS NULL",
                "Run 'xf index --force' to rebuild FTS tables.",
            ),
            self.check_count(
                "FTS missing rows (dms)",
                "SELECT COUNT(*) FROM direct_messages dm LEFT JOIN fts_dms fts ON fts.dm_id = dm.id WHERE fts.dm_id IS NULL",
                "Run 'xf index --force' to rebuild FTS tables.",
            ),
            self.check_count(
                "FTS missing rows (bookmarks)",
                "SELECT COUNT(*) FROM bookmarks b LEFT JOIN fts_bookmarks fts ON fts.tweet_id = b.tweet_id WHERE b.full_text IS NOT NULL AND b.full_text != '' AND fts.tweet_id IS NULL",
                "Run 'xf index --force' to rebuild FTS tables.",
            ),
        ]
    }

    fn check_orphaned_dm_messages(&self) -> HealthCheck {
        self.check_count(
            "Orphaned DM messages",
            "SELECT COUNT(*) FROM direct_messages dm LEFT JOIN dm_conversations conv ON dm.conversation_id = conv.conversation_id WHERE conv.conversation_id IS NULL",
            "Run 'xf index --force' to rebuild DM conversations.",
        )
    }

    fn check_grok_fts_counts(&self) -> HealthCheck {
        let grok_count = self.table_row_count("grok_messages");
        let fts_count = self.table_row_count("fts_grok");

        match (grok_count, fts_count) {
            (Ok(grok_rows), Ok(fts_rows)) => {
                if grok_rows == fts_rows {
                    HealthCheck {
                        category: CheckCategory::Database,
                        name: "FTS row count (grok)".to_string(),
                        status: CheckStatus::Pass,
                        message: format!("grok_messages={grok_rows}, fts_grok={fts_rows}"),
                        suggestion: None,
                    }
                } else {
                    HealthCheck {
                        category: CheckCategory::Database,
                        name: "FTS row count (grok)".to_string(),
                        status: CheckStatus::Warning,
                        message: format!("grok_messages={grok_rows}, fts_grok={fts_rows}"),
                        suggestion: Some("Run 'xf index --force' to rebuild Grok FTS.".to_string()),
                    }
                }
            }
            (Err(err), _) | (_, Err(err)) => HealthCheck {
                category: CheckCategory::Database,
                name: "FTS row count (grok)".to_string(),
                status: CheckStatus::Error,
                message: format!("Failed to read row counts: {err}"),
                suggestion: Some("Run 'xf index --force' to rebuild Grok FTS.".to_string()),
            },
        }
    }

    fn check_table_stats(&self) -> HealthCheck {
        match self.database_table_stats() {
            Ok(stats) => {
                let message = format_table_stats(&stats);
                HealthCheck {
                    category: CheckCategory::Database,
                    name: "Table stats".to_string(),
                    status: CheckStatus::Pass,
                    message,
                    suggestion: None,
                }
            }
            Err(err) => HealthCheck {
                category: CheckCategory::Database,
                name: "Table stats".to_string(),
                status: CheckStatus::Error,
                message: format!("Failed to collect table stats: {err}"),
                suggestion: None,
            },
        }
    }

    fn check_count(&self, name: &str, sql: &str, suggestion: &str) -> HealthCheck {
        match self.conn.query_row(sql, [], |row| row.get::<_, i64>(0)) {
            Ok(count) => {
                if count == 0 {
                    HealthCheck {
                        category: CheckCategory::Database,
                        name: name.to_string(),
                        status: CheckStatus::Pass,
                        message: "0 rows".to_string(),
                        suggestion: None,
                    }
                } else {
                    HealthCheck {
                        category: CheckCategory::Database,
                        name: name.to_string(),
                        status: CheckStatus::Warning,
                        message: format!("{count} rows"),
                        suggestion: Some(suggestion.to_string()),
                    }
                }
            }
            Err(err) => HealthCheck {
                category: CheckCategory::Database,
                name: name.to_string(),
                status: CheckStatus::Error,
                message: format!("Query failed: {err}"),
                suggestion: Some(suggestion.to_string()),
            },
        }
    }

    fn table_row_count(&self, table: &str) -> Result<i64> {
        let sql = format!("SELECT COUNT(*) FROM {table}");
        self.conn
            .query_row(&sql, [], |row| row.get(0))
            .with_context(|| format!("Failed to count rows for table {table}"))
    }

    fn dbstat_available(&self) -> bool {
        let result: std::result::Result<i64, _> = self.conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='dbstat'",
            [],
            |row| row.get(0),
        );
        result.unwrap_or(0) > 0
    }

    fn table_size_bytes(&self, table: &str) -> Option<i64> {
        let sql = "SELECT SUM(pgsize) FROM dbstat WHERE name = ?1";
        self.conn
            .query_row(sql, [table], |row| row.get::<_, Option<i64>>(0))
            .ok()
            .flatten()
    }

    /// Search tweets using FTS5.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn search_tweets(&self, query: &str, limit: usize) -> Result<Vec<Tweet>> {
        let limit = limit_to_i64(limit);
        let mut stmt = self.conn.prepare(
            r"
            SELECT t.id, t.created_at, t.full_text, t.source, t.favorite_count, t.retweet_count,
                   t.lang, t.in_reply_to_status_id, t.in_reply_to_user_id, t.in_reply_to_screen_name,
                   t.is_retweet, t.hashtags_json, t.mentions_json, t.urls_json, t.media_json, t.referenced_tweets_json
            FROM tweets t
            JOIN fts_tweets fts ON t.id = fts.tweet_id
            WHERE fts.full_text MATCH ?
            ORDER BY rank
            LIMIT ?
            ",
        )?;

        let tweets = stmt
            .query_map(params![query, limit], Tweet::read)?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        Ok(tweets)
    }

    /// Search likes using FTS5.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn search_likes(&self, query: &str, limit: usize) -> Result<Vec<Like>> {
        let limit = limit_to_i64(limit);
        let mut stmt = self.conn.prepare(
            r"
            SELECT l.tweet_id, l.full_text, l.expanded_url
            FROM likes l
            JOIN fts_likes fts ON l.tweet_id = fts.tweet_id
            WHERE fts.full_text MATCH ?
            ORDER BY rank
            LIMIT ?
            ",
        )?;

        let likes = stmt
            .query_map(params![query, limit], |row| {
                Ok(Like {
                    tweet_id: row.get(0)?,
                    full_text: row.get(1)?,
                    expanded_url: row.get(2)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        Ok(likes)
    }

    /// Search DMs using FTS5.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn search_dms(&self, query: &str, limit: usize) -> Result<Vec<DirectMessage>> {
        self.search_ranked_dms(query, None, None, None, limit)
    }

    fn search_ranked_dms(
        &self,
        query: &str,
        conversation_id: Option<&str>,
        sender_id: Option<&str>,
        participant_rooms: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DirectMessage>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT dm.id, dm.conversation_id, dm.sender_id, dm.recipient_id, dm.text,
                    dm.created_at, dm.urls_json, dm.media_urls_json, dm.media_paths_json
             FROM fts_dms fts JOIN direct_messages dm ON dm.id = fts.dm_id
             WHERE fts.text MATCH ?1 AND (?2 IS NULL OR dm.conversation_id = ?2)
               AND (?3 IS NULL OR dm.sender_id = ?3)
               AND (?5 IS NULL OR dm.conversation_id IN (SELECT value FROM json_each(?5)))
             ORDER BY rank LIMIT ?4",
        )?;
        let rows = stmt.query_map(
            params![query, conversation_id, sender_id, limit_to_i64(limit), participant_rooms],
            DirectMessage::read,
        )?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Resolve the rooms in which an exact account was observed, then optionally
    /// restrict the room and author. A participant can be a direct recipient or
    /// a group member who never authored an archived message.
    pub fn dm_search_scope<'a>(
        &self,
        conversation_id: Option<&'a str>,
        sender_id: Option<&'a str>,
        participant_id: Option<&str>,
    ) -> Result<Option<MessageSearchScope<'a>>> {
        let mut participant_rooms = None;
        let ids = if let Some(participant) = participant_id {
            let rooms: Vec<_> = self
                .list_dm_conversation_summaries(Some(participant), None)?
                .into_iter()
                .filter(|room| conversation_id.is_none_or(|id| room.conversation_id == id))
                .map(|room| room.conversation_id)
                .collect();
            // One bound JSON array avoids SQLite's parameter limit for accounts
            // appearing in many rooms. Use the same array for the FTS search.
            let json = serde_json::to_string(&rooms)?;
            let mut stmt = self.conn.prepare_cached(
                "SELECT id FROM direct_messages
                 WHERE conversation_id IN (SELECT value FROM json_each(?1))
                   AND (?2 IS NULL OR sender_id = ?2)",
            )?;
            let ids = stmt.query_map(params![&json, sender_id], |r| r.get(0))?
                .collect::<rusqlite::Result<HashSet<String>>>()?;
            participant_rooms = Some(json);
            ids
        } else if let Some(sender) = sender_id {
            self.sender_message_ids(sender, conversation_id)?
        } else if let Some(room) = conversation_id {
            self.conversation_message_ids(room)?
        } else {
            return Ok(None);
        };
        Ok(Some(MessageSearchScope {
            doc_type: crate::search::DocType::DirectMessage,
            conversation_id,
            sender_id,
            participant_rooms,
            message_ids: std::sync::Arc::new(ids),
        }))
    }

    /// Resolve an exact Grok chat and/or archived sender role before retrieval.
    /// Only identity columns are read; message bodies can be arbitrarily large.
    pub fn grok_search_scope<'a>(
        &self,
        chat_id: Option<&'a str>,
        sender: Option<&'a str>,
    ) -> Result<Option<MessageSearchScope<'a>>> {
        if chat_id.is_none() && sender.is_none() {
            return Ok(None);
        }
        let mut stmt = self.conn.prepare_cached(
            "SELECT chat_id, '', sender, created_at, NULL FROM grok_messages
             WHERE (?1 IS NULL OR chat_id = ?1) AND (?2 IS NULL OR sender = ?2)",
        )?;
        let ids = stmt.query_map(params![chat_id, sender], GrokMessage::read)?
            .map(|message| message.map(|message| message.search_document_id()))
            .collect::<rusqlite::Result<HashSet<_>>>()?;
        Ok(Some(MessageSearchScope {
            doc_type: crate::search::DocType::GrokMessage,
            conversation_id: chat_id,
            sender_id: sender,
            participant_rooms: None,
            message_ids: std::sync::Arc::new(ids),
        }))
    }

    /// Read only the IDs needed to restrict vector retrieval to a conversation.
    ///
    /// # Errors
    ///
    /// Returns an error if the message IDs cannot be read.
    pub fn conversation_message_ids(&self, conversation_id: &str) -> Result<HashSet<String>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT id FROM direct_messages WHERE conversation_id = ?")?;
        let rows = stmt.query_map([conversation_id], |row| row.get(0))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Read message IDs authored by one sender, optionally within one conversation.
    ///
    /// # Errors
    ///
    /// Returns an error if the message IDs cannot be read.
    pub fn sender_message_ids(
        &self,
        sender_id: &str,
        conversation_id: Option<&str>,
    ) -> Result<HashSet<String>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id FROM direct_messages
             WHERE sender_id = ?1 AND (?2 IS NULL OR conversation_id = ?2)",
        )?;
        let rows = stmt.query_map(params![sender_id, conversation_id], |row| row.get(0))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Get all messages for a conversation, ordered by timestamp.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_conversation_messages(&self, conversation_id: &str) -> Result<Vec<DirectMessage>> {
        let mut messages = Vec::new();
        self.visit_conversation_messages(conversation_id, None, |message| {
            messages.push(message);
            Ok(())
        })?;
        Ok(messages)
    }

    /// Search Grok messages using FTS5.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn search_grok(&self, query: &str, limit: usize) -> Result<Vec<GrokMessage>> {
        self.search_ranked_grok(query, None, None, limit)
    }

    fn search_ranked_grok(
        &self,
        query: &str,
        chat_id: Option<&str>,
        sender: Option<&str>,
        limit: usize,
    ) -> Result<Vec<GrokMessage>> {
        let mut stmt = self.conn.prepare_cached(
            r"
            SELECT g.chat_id, g.message, g.sender, g.created_at, g.grok_mode
            FROM grok_messages g
            JOIN fts_grok fts ON g.id = CAST(fts.grok_id AS INTEGER)
            WHERE fts.message MATCH ?1
              AND (?2 IS NULL OR g.chat_id = ?2) AND (?3 IS NULL OR g.sender = ?3)
            ORDER BY rank, g.id
            LIMIT ?4
            ",
        )?;

        let messages = stmt
            .query_map(params![query, chat_id, sender, limit_to_i64(limit)], GrokMessage::read)?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        Ok(messages)
    }

    /// Search bookmarks using FTS5.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn search_bookmarks(&self, query: &str, limit: usize) -> Result<Vec<Bookmark>> {
        let limit = limit_to_i64(limit);
        let mut stmt = self.conn.prepare(
            r"
            SELECT b.tweet_id, b.full_text
            FROM bookmarks b
            JOIN fts_bookmarks fts ON b.tweet_id = fts.tweet_id
            WHERE fts.full_text MATCH ?
            ORDER BY rank
            LIMIT ?
            ",
        )?;

        let bookmarks = stmt
            .query_map(params![query, limit], |row| {
                Ok(Bookmark {
                    tweet_id: row.get(0)?,
                    full_text: row.get(1)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        Ok(bookmarks)
    }

    /// Search across all FTS5 tables and return unified `SearchResult` items.
    ///
    /// Used when the Tantivy index is missing, stale, or empty. Text terms,
    /// phrases, Boolean operators, prefixes, and `text:`/`type:` clauses use
    /// Tantivy's query grammar. Unsupported syntax returns an actionable error.
    ///
    /// # Errors
    ///
    /// Returns an error if the database queries fail.
    pub fn search_fts(
        &self,
        query: &str,
        doc_types: Option<&[crate::search::DocType]>,
        limit: usize,
    ) -> Result<Vec<crate::model::SearchResult>> {
        self.search_fts_scoped(query, doc_types, None, None, None, limit)
    }

    /// Run a fallback query against the messages in one archived conversation.
    ///
    /// # Errors
    ///
    /// Returns an error if the query is unsupported or the database cannot be read.
    pub fn search_conversation_fts(
        &self,
        query: &str,
        conversation_id: &str,
        limit: usize,
    ) -> Result<Vec<crate::model::SearchResult>> {
        self.search_filtered_dms_fts(query, Some(conversation_id), None, limit)
    }

    /// Search archived DMs with optional exact conversation and sender restrictions.
    ///
    /// # Errors
    ///
    /// Returns an error if the query is unsupported or the database cannot be read.
    pub fn search_filtered_dms_fts(
        &self,
        query: &str,
        conversation_id: Option<&str>,
        sender_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::model::SearchResult>> {
        self.search_fts_scoped(
            query,
            Some(&[crate::search::DocType::DirectMessage]),
            conversation_id,
            sender_id,
            None,
            limit,
        )
    }

    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn search_fts_scoped(
        &self,
        query: &str,
        doc_types: Option<&[crate::search::DocType]>,
        conversation_id: Option<&str>,
        sender_id: Option<&str>,
        participant_rooms: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::model::SearchResult>> {
        use crate::model::{SearchResult, SearchResultType};
        use crate::search::DocType;

        if limit == 0 {
            return Ok(Vec::new());
        }

        let allows = |dt: DocType| doc_types.is_none_or(|types| types.contains(&dt));
        let trimmed = query.trim();
        let ast = if trimmed.is_empty() {
            UserInputAst::Leaf(Box::new(UserInputLeaf::All))
        } else {
            tantivy::query_grammar::parse_query(trimmed)
                .map_err(|_| anyhow::anyhow!("Invalid search query: {trimmed}"))?
        };
        anyhow::ensure!(
            fts_has_positive_clause(&ast),
            "Invalid search query: only excluding terms given"
        );
        let prepare = |kind| {
            prepare_fts_query(&ast, kind, false)
                .context("SQLite fallback cannot execute this query; run 'xf doctor --fix' to restore the Tantivy index")
        };
        // Validate every branch before querying any collection.
        let tweet_query = prepare(DocType::Tweet)?;
        let like_query = prepare(DocType::Like)?;
        let dm_query = prepare(DocType::DirectMessage)?;
        let grok_query = prepare(DocType::GrokMessage)?;
        let bookmark_query = prepare(DocType::Bookmark)?;

        let mut results = Vec::new();

        if allows(DocType::Tweet) {
            let tweets = match tweet_query {
                FtsQuery::All => self.get_all_tweets(Some(limit))?,
                FtsQuery::Empty => Vec::new(),
                FtsQuery::Text { expression, excluded: true } => self.collect_query(
                    "SELECT id, created_at, full_text, source, favorite_count, retweet_count,
                            lang, in_reply_to_status_id, in_reply_to_user_id, in_reply_to_screen_name,
                            is_retweet, hashtags_json, mentions_json, urls_json, media_json, referenced_tweets_json
                     FROM tweets
                     WHERE id NOT IN (
                         SELECT tweet_id FROM fts_tweets WHERE full_text MATCH ?1 AND tweet_id IS NOT NULL
                     ) ORDER BY created_at DESC, id LIMIT ?2",
                    params![expression, limit_to_i64(limit)],
                )?,
                FtsQuery::Text { expression, .. } => self.search_tweets(&expression, limit)?,
            };
            for (rank, tweet) in tweets.into_iter().enumerate() {
                let text = tweet.searchable_text().into_owned();
                let in_reply_to = tweet
                    .in_reply_to_screen_name
                    .as_deref()
                    .or(tweet.in_reply_to_status_id.as_deref())
                    .or(tweet.in_reply_to_user_id.as_deref());
                #[allow(clippy::cast_precision_loss)]
                let score = 1.0 / (1.0 + rank as f32);
                let mut metadata = serde_json::json!({
                    "favorite_count": tweet.favorite_count,
                    "retweet_count": tweet.retweet_count,
                    "in_reply_to": in_reply_to,
                    "in_reply_to_status_id": tweet.in_reply_to_status_id,
                    "in_reply_to_user_id": tweet.in_reply_to_user_id,
                    "hashtags": tweet.hashtags,
                    "source": tweet.source,
                    "media": tweet.media,
                    "urls": tweet.urls,
                });
                if !tweet.referenced_tweets.is_empty() {
                    metadata["referenced_tweets"] = serde_json::to_value(&tweet.referenced_tweets)?;
                }
                results.push(SearchResult {
                    result_type: SearchResultType::Tweet,
                    id: tweet.id,
                    text,
                    created_at: tweet.created_at,
                    score,
                    highlights: Vec::new(),
                    metadata,
                    rerank_score: None,
                });
            }
        }

        if allows(DocType::Like) {
            let likes = match like_query {
                FtsQuery::All => self.collect_records::<Like>("SELECT tweet_id, full_text, expanded_url FROM likes WHERE full_text <> '' LIMIT ?", Some(limit))?,
                FtsQuery::Empty => Vec::new(),
                FtsQuery::Text { expression, excluded: true } => self.collect_query(
                    "SELECT tweet_id, full_text, expanded_url FROM likes
                     WHERE full_text <> '' AND tweet_id NOT IN (
                         SELECT tweet_id FROM fts_likes WHERE full_text MATCH ?1 AND tweet_id IS NOT NULL
                     ) ORDER BY tweet_id LIMIT ?2",
                    params![expression, limit_to_i64(limit)],
                )?,
                FtsQuery::Text { expression, .. } => self.search_likes(&expression, limit)?,
            };
            for (rank, like) in likes.into_iter().enumerate() {
                if let Some(text) = like.full_text {
                    if !text.is_empty() {
                        results.push(SearchResult {
                            result_type: SearchResultType::Like,
                            id: like.tweet_id,
                            text,
                            created_at: epoch_utc(),
                            score: 1.0 / (1.0 + rank as f32),
                            highlights: Vec::new(),
                            metadata: serde_json::json!({
                                "expanded_url": like.expanded_url,
                            }),
                            rerank_score: None,
                        });
                    }
                }
            }
        }

        if allows(DocType::DirectMessage) {
            let dms = match dm_query {
                FtsQuery::All if conversation_id.is_none() && sender_id.is_none() && participant_rooms.is_none() => {
                    self.get_all_dms(Some(limit))?
                }
                FtsQuery::All => {
                    let predicate = match (conversation_id, sender_id) {
                        (Some(_), Some(_)) => "conversation_id = ?1 AND sender_id = ?2",
                        (Some(_), None) => "conversation_id = ?1",
                        (None, Some(_)) => "sender_id = ?2",
                        (None, None) => "1",
                    };
                    let mut stmt = self.conn.prepare_cached(&format!(
                        "SELECT id, conversation_id, sender_id, recipient_id, text,
                                created_at, urls_json, media_urls_json, media_paths_json FROM direct_messages
                         WHERE {predicate} AND (?4 IS NULL OR conversation_id IN (SELECT value FROM json_each(?4)))
                         ORDER BY created_at DESC, id ASC LIMIT ?3"
                    ))?;
                    let rows = stmt.query_map(
                        params![conversation_id, sender_id, limit_to_i64(limit), participant_rooms],
                        DirectMessage::read,
                    )?;
                    rows.collect::<rusqlite::Result<Vec<_>>>()?
                }
                FtsQuery::Empty => Vec::new(),
                FtsQuery::Text { expression, excluded: true } => self.collect_query(
                    "SELECT id, conversation_id, sender_id, recipient_id, text, created_at, urls_json, media_urls_json, media_paths_json
                     FROM direct_messages WHERE (?2 IS NULL OR conversation_id = ?2)
                       AND (?3 IS NULL OR sender_id = ?3)
                       AND (?5 IS NULL OR conversation_id IN (SELECT value FROM json_each(?5)))
                       AND id NOT IN (
                           SELECT dm_id FROM fts_dms WHERE text MATCH ?1 AND dm_id IS NOT NULL
                       ) ORDER BY created_at DESC, id LIMIT ?4",
                    params![expression, conversation_id, sender_id, limit_to_i64(limit), participant_rooms],
                )?,
                FtsQuery::Text { expression, .. } => {
                    self.search_ranked_dms(&expression, conversation_id, sender_id, participant_rooms, limit)?
                }
            };
            for (rank, dm) in dms.into_iter().enumerate() {
                let text = dm.searchable_text().into_owned();
                results.push(SearchResult {
                    result_type: SearchResultType::DirectMessage,
                    id: dm.id,
                    text,
                    created_at: dm.created_at,
                    score: 1.0 / (1.0 + rank as f32),
                    highlights: Vec::new(),
                    metadata: serde_json::json!({
                        "conversation_id": dm.conversation_id,
                        "sender_id": dm.sender_id,
                        "recipient_id": dm.recipient_id,
                        "urls": dm.urls,
                        "media_urls": dm.media_urls,
                        "media_paths": dm.media_paths,
                    }),
                    rerank_score: None,
                });
            }
        }

        if allows(DocType::GrokMessage) {
            let grok_msgs = match grok_query {
                FtsQuery::All => self.collect_query(
                    "SELECT chat_id, message, sender, created_at, grok_mode FROM grok_messages
                     WHERE (?1 IS NULL OR chat_id = ?1) AND (?2 IS NULL OR sender = ?2)
                     ORDER BY created_at DESC, id LIMIT ?3",
                    params![conversation_id, sender_id, limit_to_i64(limit)],
                )?,
                FtsQuery::Empty => Vec::new(),
                FtsQuery::Text { expression, excluded: true } => self.collect_query(
                    "SELECT chat_id, message, sender, created_at, grok_mode FROM grok_messages
                     WHERE (?2 IS NULL OR chat_id = ?2) AND (?3 IS NULL OR sender = ?3)
                       AND id NOT IN (
                         SELECT CAST(grok_id AS INTEGER) FROM fts_grok WHERE message MATCH ?1 AND grok_id IS NOT NULL
                     ) ORDER BY created_at DESC, id LIMIT ?4",
                    params![expression, conversation_id, sender_id, limit_to_i64(limit)],
                )?,
                FtsQuery::Text { expression, .. } => {
                    self.search_ranked_grok(&expression, conversation_id, sender_id, limit)?
                }
            };
            for (rank, msg) in grok_msgs.into_iter().enumerate() {
                let doc_id = msg.search_document_id();
                results.push(SearchResult {
                    result_type: SearchResultType::GrokMessage,
                    id: doc_id,
                    text: msg.message,
                    created_at: msg.created_at,
                    score: 1.0 / (1.0 + rank as f32),
                    highlights: Vec::new(),
                    metadata: serde_json::json!({
                        "chat_id": msg.chat_id,
                        "sender": msg.sender,
                        "grok_mode": msg.grok_mode,
                    }),
                    rerank_score: None,
                });
            }
        }

        if allows(DocType::Bookmark) {
            let bookmarks = match bookmark_query {
                FtsQuery::All => self.collect_records::<Bookmark>(
                    "SELECT tweet_id, full_text FROM bookmarks WHERE full_text <> '' LIMIT ?",
                    Some(limit),
                )?,
                FtsQuery::Empty => Vec::new(),
                FtsQuery::Text { expression, excluded: true } => self.collect_query(
                    "SELECT tweet_id, full_text FROM bookmarks
                     WHERE full_text <> '' AND tweet_id NOT IN (
                         SELECT tweet_id FROM fts_bookmarks WHERE full_text MATCH ?1 AND tweet_id IS NOT NULL
                     ) ORDER BY tweet_id LIMIT ?2",
                    params![expression, limit_to_i64(limit)],
                )?,
                FtsQuery::Text { expression, .. } => self.search_bookmarks(&expression, limit)?,
            };
            for (rank, bm) in bookmarks.into_iter().enumerate() {
                if let Some(text) = bm.full_text {
                    if !text.is_empty() {
                        results.push(SearchResult {
                            result_type: SearchResultType::Bookmark,
                            id: format!("bm_{}", bm.tweet_id),
                            text,
                            created_at: epoch_utc(),
                            score: 1.0 / (1.0 + rank as f32),
                            highlights: Vec::new(),
                            metadata: serde_json::json!({
                                "tweet_id": bm.tweet_id,
                            }),
                            rerank_score: None,
                        });
                    }
                }
            }
        }

        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.created_at.cmp(&a.created_at))
                .then_with(|| a.id.cmp(&b.id))
        });
        results.truncate(limit);
        Ok(results)
    }

    /// Hydrate ranked document IDs from the archive when the Tantivy index is unavailable.
    /// Results follow the requested order, including repeated IDs and missing rows.
    pub fn get_search_results_by_ids(
        &self,
        lookups: &[crate::search::DocLookup<'_>],
    ) -> Result<Vec<Option<crate::model::SearchResult>>> {
        use crate::model::{SearchResult, SearchResultType};
        use crate::search::DocType;

        let mut ordered = vec![None; lookups.len()];
        // The order also gives untyped lookups a stable preference when an ID is shared.
        for (kind, result_type, query) in [
            (DocType::Tweet, SearchResultType::Tweet, "SELECT id, full_text, created_at,
                json_object('favorite_count', favorite_count, 'retweet_count', retweet_count,
                    'in_reply_to', coalesce(in_reply_to_screen_name, in_reply_to_status_id, in_reply_to_user_id),
                    'in_reply_to_status_id', in_reply_to_status_id, 'in_reply_to_user_id', in_reply_to_user_id,
                    'hashtags', json(coalesce(hashtags_json, '[]')), 'source', source), media_json, urls_json, referenced_tweets_json
                FROM tweets WHERE id IN (SELECT value FROM json_each(?))"),
            (DocType::Like, SearchResultType::Like, "SELECT tweet_id, full_text, NULL,
                json_object('expanded_url', expanded_url) FROM likes
                WHERE tweet_id IN (SELECT value FROM json_each(?)) AND full_text <> ''"),
            (DocType::DirectMessage, SearchResultType::DirectMessage, "SELECT id, text, created_at,
                json_object('conversation_id', conversation_id, 'sender_id', sender_id, 'recipient_id', recipient_id),
                urls_json, media_urls_json, media_paths_json
                FROM direct_messages WHERE id IN (SELECT value FROM json_each(?))"),
            (DocType::Bookmark, SearchResultType::Bookmark, "SELECT 'bm_' || tweet_id, full_text, NULL,
                json_object('tweet_id', tweet_id) FROM bookmarks
                WHERE tweet_id IN (SELECT value FROM json_each(?)) AND full_text <> ''"),
            (DocType::GrokMessage, SearchResultType::GrokMessage, "SELECT chat_id, message, created_at,
                json_object('chat_id', chat_id, 'sender', sender, 'grok_mode', grok_mode)
                FROM grok_messages WHERE chat_id IN (SELECT value FROM json_each(?))"),
        ] {
            let mut positions: HashMap<&str, Vec<usize>> = HashMap::new();
            for (i, lookup) in lookups.iter().enumerate() {
                if ordered[i].is_none() && lookup.doc_type.is_none_or(|dt| dt == kind.as_str()) {
                    positions.entry(lookup.id).or_default().push(i);
                }
            }
            if positions.is_empty() {
                continue;
            }
            let keys: Vec<&str> = match kind {
                DocType::Bookmark => positions.keys().filter_map(|id| id.strip_prefix("bm_")).collect(),
                // Sender delimiters are escaped; the last three separators
                // uniquely delimit the chat ID even when it has underscores.
                DocType::GrokMessage => positions.keys().filter_map(|id| {
                    GrokMessage::chat_id_from_document_id(id)
                }).collect(),
                _ => positions.keys().copied().collect(),
            };
            let mut stmt = self.conn.prepare_cached(query)?;
            let mut rows = stmt.query([serde_json::to_string(&keys)?])?;
            while let Some(row) = rows.next()? {
                let mut id: String = row.get(0)?;
                let created_at = parse_rfc3339_or_epoch(row.get(2)?);
                let mut metadata: serde_json::Value = serde_json::from_str(&row.get::<_, String>(3)?)?;
                if kind == DocType::GrokMessage {
                    let sender = metadata["sender"].as_str().context("Missing Grok sender")?;
                    id = GrokMessage::document_id(&id, created_at, sender);
                }
                if let Some(indices) = positions.remove(id.as_str()) {
                    let text = if kind == DocType::Tweet {
                        let body: String = row.get(1)?;
                        let media = stored_tweet_media(row.get::<_, Option<String>>(4)?.as_deref());
                        let urls = stored_urls(row.get::<_, Option<String>>(5)?.as_deref());
                        let references = stored_tweet_references(row.get::<_, Option<String>>(6)?.as_deref());
                        let text = tweet_searchable_text(&body, &media, &urls, &references).into_owned();
                        metadata["media"] = serde_json::to_value(media)?;
                        metadata["urls"] = serde_json::to_value(urls)?;
                        if !references.is_empty() {
                            metadata["referenced_tweets"] = serde_json::to_value(references)?;
                        }
                        text
                    } else if kind == DocType::DirectMessage {
                        let body: String = row.get(1)?;
                        let urls = stored_urls(row.get::<_, Option<String>>(4)?.as_deref());
                        let text = dm_searchable_text(&body, &urls).into_owned();
                        metadata["urls"] = serde_json::to_value(urls)?;
                        let media_urls: Vec<String> = row.get::<_, Option<String>>(5)?
                            .and_then(|json| serde_json::from_str(&json).ok())
                            .unwrap_or_default();
                        let media_paths: std::collections::BTreeMap<String, String> =
                            row.get::<_, Option<String>>(6)?
                                .and_then(|json| serde_json::from_str(&json).ok())
                                .unwrap_or_default();
                        metadata["media_urls"] = serde_json::to_value(media_urls)?;
                        metadata["media_paths"] = serde_json::to_value(media_paths)?;
                        text
                    } else {
                        row.get(1)?
                    };
                    let result = SearchResult {
                        result_type, id, text, created_at, score: 0.0,
                        highlights: Vec::new(), metadata, rerank_score: None,
                    };
                    for i in indices {
                        ordered[i] = Some(result.clone());
                    }
                }
            }
        }
        Ok(ordered)
    }

    /// Get a tweet by ID.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_tweet(&self, id: &str) -> Result<Option<Tweet>> {
        let result = self.conn.query_row(
            r"
            SELECT id, created_at, full_text, source, favorite_count, retweet_count,
                   lang, in_reply_to_status_id, in_reply_to_user_id, in_reply_to_screen_name,
                   is_retweet, hashtags_json, mentions_json, urls_json, media_json, referenced_tweets_json
            FROM tweets WHERE id = ?
            ",
            params![id],
            Tweet::read,
        );

        match result {
            Ok(tweet) => Ok(Some(tweet)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Get replies to a tweet by parent ID, ordered by creation time.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_tweet_replies(&self, parent_id: &str) -> Result<Vec<Tweet>> {
        self.query_tweet_replies(parent_id, false)
    }

    /// Read the selected tweet and its immediate archived replies in one snapshot.
    /// Replies can be present even when the parent belongs to another account.
    pub fn get_tweet_with_replies(&self, parent_id: &str) -> Result<Vec<Tweet>> {
        self.query_tweet_replies(parent_id, true)
    }

    fn query_tweet_replies(&self, parent_id: &str, include_parent: bool) -> Result<Vec<Tweet>> {
        let mut stmt = self.conn.prepare(
            r"
            SELECT id, created_at, full_text, source, favorite_count, retweet_count,
                   lang, in_reply_to_status_id, in_reply_to_user_id, in_reply_to_screen_name,
                   is_retweet, hashtags_json, mentions_json, urls_json, media_json, referenced_tweets_json
            FROM tweets
            WHERE in_reply_to_status_id = ?1 OR id = ?2
            ORDER BY id = ?2 DESC, created_at ASC, id ASC
            ",
        )?;

        let tweets = stmt
            .query_map(
                params![parent_id, include_parent.then_some(parent_id)],
                Tweet::read,
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        Ok(tweets)
    }

    /// Get a tweet thread rooted at the earliest ancestor, including all replies.
    /// The requested ID may be an unarchived parent linking stored replies,
    /// such as the `thread_id` returned by a tweet context search.
    ///
    /// Uses recursive CTEs to fetch the entire thread in a single query,
    /// eliminating N+1 query patterns.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_tweet_thread(&self, id: &str) -> Result<Vec<Tweet>> {
        if id.trim().is_empty() {
            return Ok(Vec::new());
        }
        // Follow known reply IDs in both directions, including an absent parent
        // as an entry point or a link between its archived replies. Hydrate only
        // stored tweets; a missing ID without children still returns no records.
        // UNION visits each ID once, terminating self-replies and cycles.
        let mut stmt = self.conn.prepare(
            r"
            WITH RECURSIVE thread_ids(id) AS (
                    SELECT ?1
                    UNION
                    SELECT tweet.in_reply_to_status_id
                    FROM thread_ids ti JOIN tweets tweet ON tweet.id = ti.id
                    WHERE tweet.in_reply_to_status_id IS NOT NULL
                      AND tweet.in_reply_to_status_id <> ''
                    UNION
                    SELECT child.id
                    FROM thread_ids ti JOIN tweets child ON child.in_reply_to_status_id = ti.id
                )
            SELECT t.id, t.created_at, t.full_text, t.source,
                   t.favorite_count, t.retweet_count, t.lang,
                   t.in_reply_to_status_id, t.in_reply_to_user_id,
                   t.in_reply_to_screen_name, t.is_retweet,
                   t.hashtags_json, t.mentions_json, t.urls_json, t.media_json, t.referenced_tweets_json
            FROM tweets t
            WHERE t.id IN (SELECT id FROM thread_ids)
            ORDER BY t.created_at ASC, t.id ASC
            ",
        )?;

        let tweets = stmt
            .query_map(params![id], Tweet::read)?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(tweets)
    }

    /// Get all tweets, optionally limited.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_all_tweets(&self, limit: Option<usize>) -> Result<Vec<Tweet>> {
        self.collect_records(Tweet::LIST_QUERY, limit)
    }

    /// Get all likes, optionally limited.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_all_likes(&self, limit: Option<usize>) -> Result<Vec<Like>> {
        self.collect_records(Like::LIST_QUERY, limit)
    }

    /// Get all DM conversations with messages, optionally limited.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_all_dms(&self, limit: Option<usize>) -> Result<Vec<DirectMessage>> {
        self.collect_records(DirectMessage::LIST_QUERY, limit)
    }

    /// Get DM conversation summaries, optionally limited.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_dm_conversation_summaries(
        &self,
        limit: Option<usize>,
    ) -> Result<Vec<DmConversationSummary>> {
        self.collect_records(DmConversationSummary::LIST_QUERY, limit)
    }

    /// List conversations in archive order, matching the exact participant ID before the limit.
    ///
    /// # Errors
    ///
    /// Returns an error if the listing query or a conversation record cannot be read.
    pub fn list_dm_conversation_summaries(
        &self,
        participant_id: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<DmConversationSummary>> {
        let Some(participant_id) = participant_id else {
            return self.get_dm_conversation_summaries(limit);
        };
        let mut stmt = self
            .conn
            .prepare_cached(DmConversationSummary::LIST_QUERY)?;
        let mut rows = stmt.query([-1])?;
        let mut matches = Vec::new();
        while matches.len() < limit.unwrap_or(usize::MAX) {
            let Some(row) = rows.next()? else { break };
            let summary = DmConversationSummary::read(row)?;
            if summary
                .participant_ids
                .iter()
                .any(|id| id == participant_id)
            {
                matches.push(summary);
            }
        }
        Ok(matches)
    }

    /// Get all followers, optionally limited.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_all_followers(&self, limit: Option<usize>) -> Result<Vec<Follower>> {
        self.collect_records(Follower::LIST_QUERY, limit)
    }

    /// Get all following, optionally limited.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_all_following(&self, limit: Option<usize>) -> Result<Vec<Following>> {
        self.collect_records(Following::LIST_QUERY, limit)
    }

    /// Get all blocks, optionally limited.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_all_blocks(&self, limit: Option<usize>) -> Result<Vec<Block>> {
        self.collect_records(Block::LIST_QUERY, limit)
    }

    /// Get all mutes, optionally limited.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_all_mutes(&self, limit: Option<usize>) -> Result<Vec<Mute>> {
        self.collect_records(Mute::LIST_QUERY, limit)
    }

    /// Get all Grok messages, optionally limited.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_all_grok_messages(&self, limit: Option<usize>) -> Result<Vec<GrokMessage>> {
        self.collect_records(GrokMessage::LIST_QUERY, limit)
    }

    /// Get all bookmarks, optionally limited.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_all_bookmarks(&self, limit: Option<usize>) -> Result<Vec<Bookmark>> {
        self.collect_records(Bookmark::LIST_QUERY, limit)
    }

    /// Find retained bookmarks whose preferred local search input has changed.
    /// A partial archive can revise URLs, attachment descriptions, or referenced
    /// posts without changing the outer body or including any bookmark IDs.
    pub fn changed_bookmark_texts(&self) -> Result<Vec<Bookmark>> {
        let mut stmt = self.conn.prepare(
            "SELECT b.tweet_id, b.full_text AS previous,
                    t.full_text AS tweet_body, t.media_json AS tweet_media,
                    t.urls_json AS tweet_urls, t.referenced_tweets_json AS tweet_references,
                    l.tweet_id AS like_id, l.full_text AS like_body
             FROM bookmarks b
             LEFT JOIN tweets t ON t.id = b.tweet_id
             LEFT JOIN likes l ON l.tweet_id = b.tweet_id
             WHERE t.id IS NOT NULL OR l.tweet_id IS NOT NULL",
        )?;
        let mut rows = stmt.query([])?;
        let mut changed = Vec::new();
        while let Some(row) = rows.next()? {
            let (_, current) = stored_bookmark_source(row)?;
            if row.get::<_, Option<String>>("previous")? != current {
                changed.push(Bookmark {
                    tweet_id: row.get(0)?,
                    full_text: current,
                });
            }
        }
        Ok(changed)
    }

    /// Resolve bookmarks from the selected account's stored tweets and likes.
    /// Available local sources replace prefilled lookup text with their current
    /// search input. With no source, keep an explicit incoming value or recover
    /// the retained bookmark. Reuse one indexed lookup per ID.
    pub fn hydrate_bookmarks(&self, bookmarks: &mut [Bookmark]) -> Result<()> {
        if bookmarks.is_empty() {
            return Ok(());
        }
        // Indexing already holds the archive transaction, including uncommitted
        // tweets and likes. Standalone callers still need a consistent snapshot.
        let snapshot = self
            .conn
            .is_autocommit()
            .then(|| self.conn.unchecked_transaction())
            .transpose()?;
        {
            let mut lookup = self.conn.prepare_cached(
                "SELECT t.full_text AS tweet_body, t.media_json AS tweet_media,
                        t.urls_json AS tweet_urls, t.referenced_tweets_json AS tweet_references,
                        l.tweet_id AS like_id, l.full_text AS like_body,
                        b.full_text AS retained_text
                 FROM (SELECT ?1 AS id) input
                 LEFT JOIN tweets t ON t.id = input.id
                 LEFT JOIN likes l ON l.tweet_id = input.id
                 LEFT JOIN bookmarks b ON b.tweet_id = input.id",
            )?;
            for bookmark in bookmarks {
                let recover_retained = bookmark.full_text.is_none();
                let (has_source, text) = lookup.query_row([&bookmark.tweet_id], |row| {
                    let (has_source, text) = stored_bookmark_source(row)?;
                    if !has_source && recover_retained {
                        Ok((
                            false,
                            row.get::<_, Option<String>>("retained_text")?
                                .filter(|text| !text.is_empty()),
                        ))
                    } else {
                        Ok((has_source, text))
                    }
                })?;
                if has_source || recover_retained {
                    bookmark.full_text = text;
                }
            }
        }
        if let Some(snapshot) = snapshot {
            snapshot.commit()?;
        }
        Ok(())
    }

    /// Load bookmark search inputs from stored tweets and likes. Tweet bodies,
    /// authored descriptions, shared URLs, and referenced posts use the same
    /// projection as direct bookmark hydration.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn load_tweet_text_lookup(&self) -> Result<HashMap<String, String>> {
        let mut lookup = HashMap::new();
        let mut stmt = self.conn.prepare(
            "SELECT t.id, t.full_text AS tweet_body, t.media_json AS tweet_media,
                    t.urls_json AS tweet_urls, t.referenced_tweets_json AS tweet_references,
                    l.tweet_id AS like_id, l.full_text AS like_body
             FROM tweets t LEFT JOIN likes l ON l.tweet_id = t.id
             UNION ALL
             SELECT l.tweet_id, NULL, NULL, NULL, NULL, l.tweet_id, l.full_text
             FROM likes l LEFT JOIN tweets t ON t.id = l.tweet_id WHERE t.id IS NULL",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let (_, text) = stored_bookmark_source(row)?;
            if let Some(text) = text {
                let id = row.get(0)?;
                lookup.insert(id, text);
            }
        }
        Ok(lookup)
    }

    // ============================================================
    // Embeddings (Semantic Search)
    // ============================================================

    /// Store an embedding for a document.
    ///
    /// The embedding is stored as a BLOB with F16 quantization.
    ///
    /// # Errors
    ///
    /// Returns an error if the database insert fails.
    pub fn store_embedding(
        &self,
        doc_id: &str,
        doc_type: &str,
        embedding: &[f32],
        content_hash: Option<&[u8; 32]>,
    ) -> Result<()> {
        self.store_embedding_with_model(doc_id, doc_type, embedding, content_hash, "default")
    }

    /// Store an embedding for a document with a specific model ID.
    ///
    /// The `model_id` distinguishes embeddings from different models
    /// (e.g., "fast", "quality", "default").
    ///
    /// # Errors
    ///
    /// Returns an error if the database insert fails.
    pub fn store_embedding_with_model(
        &self,
        doc_id: &str,
        doc_type: &str,
        embedding: &[f32],
        content_hash: Option<&[u8; 32]>,
        model_id: &str,
    ) -> Result<()> {
        use half::f16;

        // Convert f32 to f16 for storage (50% smaller)
        let f16_bytes: Vec<u8> = embedding
            .iter()
            .flat_map(|&f| f16::from_f32(f).to_le_bytes())
            .collect();

        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            r"
            INSERT OR REPLACE INTO embeddings
            (doc_id, doc_type, embedding, content_hash, created_at, model_id)
            VALUES (?, ?, ?, ?, ?, ?)
            ",
            params![
                doc_id,
                doc_type,
                f16_bytes,
                content_hash.map(<[u8; 32]>::as_slice),
                Utc::now().to_rfc3339(),
                model_id,
            ],
        )?;
        self.invalidate_embedding_generation(model_id)?;
        tx.commit()?;
        Ok(())
    }

    /// Store multiple embeddings in a batch.
    ///
    /// More efficient than calling `store_embedding` repeatedly.
    ///
    /// # Errors
    ///
    /// Returns an error if any database insert fails.
    pub fn store_embeddings_batch(&self, embeddings: &[EmbeddingRecord]) -> Result<usize> {
        self.store_embeddings_batch_with_model(embeddings, "default")
    }

    /// Check the complete chunk manifest, including offsets, hashes and dimensions.
    /// Legacy truncated vectors have no offsets and cannot pass this check.
    pub(crate) fn document_chunks_match(
        &self,
        doc_id: &str,
        doc_type: &str,
        model_id: &str,
        chunks: &[(std::ops::Range<usize>, [u8; 32])],
        dimension: usize,
    ) -> Result<bool> {
        let mut stmt = self.conn.prepare(
            "SELECT chunk_index,chunk_start,chunk_end,content_hash,length(embedding)
             FROM embeddings WHERE doc_id=? AND doc_type=? AND model_id=?
             ORDER BY chunk_index",
        )?;
        let mut rows = stmt.query(params![doc_id, doc_type, model_id])?;
        for (index, (range, hash)) in chunks.iter().enumerate() {
            let Some(row) = rows.next()? else {
                return Ok(false);
            };
            if row.get::<_, i64>(0)? != i64::try_from(index)?
                || row.get::<_, Option<i64>>(1)? != Some(i64::try_from(range.start)?)
                || row.get::<_, Option<i64>>(2)? != Some(i64::try_from(range.end)?)
                || row.get::<_, Option<Vec<u8>>>(3)?.as_deref() != Some(hash.as_slice())
                || row.get::<_, i64>(4)? != i64::try_from(dimension * 2)?
            {
                return Ok(false);
            }
        }
        Ok(rows.next()?.is_none())
    }

    /// Replace a typed document's complete chunk set atomically, removing stale tails on edits.
    /// Inference must finish successfully before this method is called.
    pub(crate) fn store_document_chunks(
        &self,
        doc_id: &str,
        doc_type: &str,
        model_id: &str,
        chunks: &[(std::ops::Range<usize>, [u8; 32])],
        embeddings: &[Vec<f32>],
    ) -> Result<()> {
        anyhow::ensure!(chunks.len() == embeddings.len(), "missing chunk embeddings");
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "DELETE FROM embeddings WHERE doc_id=? AND doc_type=? AND model_id=?",
            params![doc_id, doc_type, model_id],
        )?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO embeddings
                 (doc_id,doc_type,model_id,chunk_index,chunk_start,chunk_end,content_hash,embedding,created_at)
                 VALUES (?,?,?,?,?,?,?,?,?)",
            )?;
            let now = Utc::now().to_rfc3339();
            for (index, ((range, hash), embedding)) in chunks.iter().zip(embeddings).enumerate() {
                let bytes: Vec<u8> = embedding
                    .iter()
                    .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                    .collect();
                stmt.execute(params![
                    doc_id,
                    doc_type,
                    model_id,
                    i64::try_from(index)?,
                    i64::try_from(range.start)?,
                    i64::try_from(range.end)?,
                    hash.as_slice(),
                    bytes,
                    &now
                ])?;
            }
        }
        self.invalidate_embedding_generation(model_id)?;
        tx.commit()?;
        Ok(())
    }

    /// Store multiple embeddings in a batch with a specific model ID.
    ///
    /// # Errors
    ///
    /// Returns an error if any database insert fails.
    pub fn store_embeddings_batch_with_model(
        &self,
        embeddings: &[EmbeddingRecord],
        model_id: &str,
    ) -> Result<usize> {
        use half::f16;

        if embeddings.is_empty() {
            return Ok(0);
        }
        let tx = self.conn.unchecked_transaction()?;
        let mut count = 0;

        {
            let mut stmt = tx.prepare(
                r"
                INSERT OR REPLACE INTO embeddings
                (doc_id, doc_type, embedding, content_hash, created_at, model_id)
                VALUES (?, ?, ?, ?, ?, ?)
                ",
            )?;

            let now = Utc::now().to_rfc3339();

            for (doc_id, doc_type, embedding, content_hash) in embeddings {
                let f16_bytes: Vec<u8> = embedding
                    .iter()
                    .flat_map(|&f| f16::from_f32(f).to_le_bytes())
                    .collect();

                stmt.execute(params![
                    doc_id,
                    doc_type,
                    f16_bytes,
                    content_hash.as_ref().map(<[u8; 32]>::as_slice),
                    &now,
                    model_id,
                ])?;
                count += 1;
            }
        }

        self.invalidate_embedding_generation(model_id)?;
        tx.commit()?;
        Ok(count)
    }

    /// Get an embedding by document ID and type.
    ///
    /// Returns the embedding as f32 values (converted from stored F16).
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    ///
    /// # Panics
    ///
    /// Panics if stored embedding bytes are not aligned to 2-byte F16 chunks.
    pub fn get_embedding(&self, doc_id: &str, doc_type: &str) -> Result<Option<Vec<f32>>> {
        use half::f16;

        let result: rusqlite::Result<Vec<u8>> = self.conn.query_row(
            "SELECT embedding FROM embeddings WHERE doc_id = ? AND doc_type = ?",
            params![doc_id, doc_type],
            |row| row.get(0),
        );

        match result {
            Ok(bytes) => {
                // Convert F16 bytes back to f32
                let floats: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|chunk| {
                        let arr: [u8; 2] = chunk.try_into().unwrap();
                        f16::from_le_bytes(arr).to_f32()
                    })
                    .collect();
                Ok(Some(floats))
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Get the content hash for a document's embedding.
    ///
    /// Returns None if the document is missing or has no stored hash.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_embedding_hash(&self, doc_id: &str, doc_type: &str) -> Result<Option<[u8; 32]>> {
        let result: rusqlite::Result<Option<Vec<u8>>> = self.conn.query_row(
            "SELECT content_hash FROM embeddings WHERE doc_id = ? AND doc_type = ?",
            params![doc_id, doc_type],
            |row| row.get(0),
        );

        match result {
            Ok(Some(bytes)) => {
                let arr: [u8; 32] = bytes
                    .as_slice()
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("Invalid content_hash length"))?;
                Ok(Some(arr))
            }
            Ok(None) | Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Get an embedding by content hash.
    ///
    /// Returns None if no embedding with the given hash exists.
    ///
    /// Content hashes are global; embeddings can be reused across types when the
    /// canonicalized text is identical.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    ///
    /// # Panics
    ///
    /// Panics if stored embedding bytes are not aligned to 2-byte F16 chunks.
    pub fn get_embedding_by_hash(&self, content_hash: &[u8; 32]) -> Result<Option<Vec<f32>>> {
        use half::f16;

        let result: rusqlite::Result<Vec<u8>> = self.conn.query_row(
            "SELECT embedding FROM embeddings WHERE content_hash = ? LIMIT 1",
            params![content_hash.as_slice()],
            |row| row.get(0),
        );

        match result {
            Ok(bytes) => {
                let floats: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|chunk| {
                        let arr: [u8; 2] = chunk.try_into().unwrap();
                        f16::from_le_bytes(arr).to_f32()
                    })
                    .collect();
                Ok(Some(floats))
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Load existing content hashes keyed by document ID and type.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails or stored hashes are invalid.
    pub fn load_embedding_hashes_by_doc(
        &self,
    ) -> Result<HashMap<String, HashMap<String, [u8; 32]>>> {
        let mut stmt = self.conn.prepare(
            "SELECT doc_id, doc_type, content_hash FROM embeddings WHERE content_hash IS NOT NULL",
        )?;

        let rows = stmt.query_map([], |row| {
            let doc_id: String = row.get(0)?;
            let doc_type: String = row.get(1)?;
            let bytes: Vec<u8> = row.get(2)?;
            let hash: [u8; 32] = match bytes.as_slice().try_into() {
                Ok(hash) => hash,
                Err(_) => {
                    return Err(rusqlite::Error::FromSqlConversionFailure(
                        bytes.len(),
                        rusqlite::types::Type::Blob,
                        Box::new(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "Invalid content_hash length",
                        )),
                    ));
                }
            };
            Ok((doc_id, doc_type, hash))
        })?;

        let mut map: HashMap<String, HashMap<String, [u8; 32]>> = HashMap::new();
        for row in rows {
            let (doc_id, doc_type, hash) = row?;
            map.entry(doc_id).or_default().insert(doc_type, hash);
        }

        Ok(map)
    }

    /// Load content hashes keyed by (doc_id, doc_type) for a specific model.
    ///
    /// Only returns hashes for embeddings stored with the given `model_id`.
    /// Used by two-tier embedding generation to avoid cross-model hash collisions.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails or stored hashes are invalid.
    pub fn load_embedding_hashes_by_doc_for_model(
        &self,
        model_id: &str,
    ) -> Result<HashMap<String, HashMap<String, [u8; 32]>>> {
        self.embedding_hashes_by_doc_query(
            model_id,
            "SELECT doc_id, doc_type, content_hash FROM embeddings
             WHERE content_hash IS NOT NULL AND model_id = ?",
        )
    }

    /// Read one matching whole-document vector, even when thousands of records
    /// share the same input. Published data and completed pages of this private
    /// rebuild are eligible only within the selected slot.
    pub(crate) fn reusable_whole_document_vector(
        &self,
        model_id: &str,
        hash: &[u8; 32],
    ) -> Result<Option<Vec<f32>>> {
        let mut query = self.conn.prepare_cached(
            "SELECT embedding FROM embeddings INDEXED BY idx_embeddings_hash
             WHERE content_hash=?1 AND model_id=?2 AND chunk_index=0
               AND chunk_start IS NULL AND chunk_end IS NULL LIMIT 1",
        )?;
        let bytes: Option<Vec<u8>> = query
            .query_row(params![hash.as_slice(), model_id], |r| r.get(0))
            .optional()?;
        bytes
            .map(|bytes| {
                anyhow::ensure!(
                    !bytes.is_empty() && bytes.len() % 2 == 0,
                    "Invalid stored f16 embedding"
                );
                Ok(bytes
                    .chunks_exact(2)
                    .map(|pair| half::f16::from_le_bytes([pair[0], pair[1]]).to_f32())
                    .collect())
            })
            .transpose()
    }

    fn embedding_hashes_by_doc_query(
        &self,
        model_id: &str,
        query: &str,
    ) -> Result<HashMap<String, HashMap<String, [u8; 32]>>> {
        let mut stmt = self.conn.prepare(query)?;
        let rows = stmt.query_map(params![model_id], |row| {
            let doc_id: String = row.get(0)?;
            let doc_type: String = row.get(1)?;
            let bytes: Vec<u8> = row.get(2)?;
            let hash: [u8; 32] = match bytes.as_slice().try_into() {
                Ok(hash) => hash,
                Err(_) => {
                    return Err(rusqlite::Error::FromSqlConversionFailure(
                        bytes.len(),
                        rusqlite::types::Type::Blob,
                        Box::new(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "Invalid content_hash length",
                        )),
                    ));
                }
            };
            Ok((doc_id, doc_type, hash))
        })?;

        let mut map: HashMap<String, HashMap<String, [u8; 32]>> = HashMap::new();
        for row in rows {
            let (doc_id, doc_type, hash) = row?;
            map.entry(doc_id).or_default().insert(doc_type, hash);
        }

        Ok(map)
    }

    /// Load content hashes for a specific set of document IDs and types.
    ///
    /// Returns a map keyed by `doc_id` -> `doc_type` -> `content_hash` for the
    /// provided lookups that exist in the embeddings table.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails or stored hashes are invalid.
    pub fn load_embedding_hashes_for_docs(
        &self,
        lookups: &[(String, String)],
    ) -> Result<HashMap<String, HashMap<String, [u8; 32]>>> {
        if lookups.is_empty() {
            return Ok(HashMap::new());
        }

        let mut map: HashMap<String, HashMap<String, [u8; 32]>> = HashMap::new();
        let chunk_size = SQLITE_BATCH_SIZE / 2;

        for chunk in lookups.chunks(chunk_size.max(1)) {
            let mut sql = String::from(
                "SELECT doc_id, doc_type, content_hash FROM embeddings WHERE content_hash IS NOT NULL AND (",
            );
            for i in 0..chunk.len() {
                if i > 0 {
                    sql.push_str(" OR ");
                }
                sql.push_str("(doc_id = ? AND doc_type = ?)");
            }
            sql.push(')');

            let mut stmt = self.conn.prepare(&sql)?;
            let params = rusqlite::params_from_iter(
                chunk
                    .iter()
                    .flat_map(|(doc_id, doc_type)| [doc_id.as_str(), doc_type.as_str()]),
            );
            let rows = stmt.query_map(params, |row| {
                let doc_id: String = row.get(0)?;
                let doc_type: String = row.get(1)?;
                let bytes: Vec<u8> = row.get(2)?;
                let hash: [u8; 32] = match bytes.as_slice().try_into() {
                    Ok(hash) => hash,
                    Err(_) => {
                        return Err(rusqlite::Error::FromSqlConversionFailure(
                            bytes.len(),
                            rusqlite::types::Type::Blob,
                            Box::new(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "Invalid content_hash length",
                            )),
                        ));
                    }
                };
                Ok((doc_id, doc_type, hash))
            })?;

            for row in rows {
                let (doc_id, doc_type, hash) = row?;
                map.entry(doc_id).or_default().insert(doc_type, hash);
            }
        }

        Ok(map)
    }

    /// Load embeddings by content hash in batches.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails or stored embeddings are invalid.
    ///
    /// # Panics
    ///
    /// Panics if stored embedding bytes are not aligned to 2-byte F16 chunks.
    pub fn load_embeddings_by_hashes(
        &self,
        hashes: &[[u8; 32]],
    ) -> Result<HashMap<[u8; 32], Vec<f32>>> {
        use half::f16;

        if hashes.is_empty() {
            return Ok(HashMap::new());
        }

        let mut results: HashMap<[u8; 32], Vec<f32>> = HashMap::new();

        for chunk in hashes.chunks(SQLITE_BATCH_SIZE) {
            let mut sql = String::from(
                "SELECT content_hash, embedding FROM embeddings WHERE content_hash IN (",
            );
            for i in 0..chunk.len() {
                if i > 0 {
                    sql.push(',');
                }
                sql.push('?');
            }
            sql.push(')');

            let mut stmt = self.conn.prepare(&sql)?;
            let params = rusqlite::params_from_iter(chunk.iter().map(<[u8; 32]>::as_slice));
            let rows = stmt.query_map(params, |row| {
                let hash_bytes: Vec<u8> = row.get(0)?;
                let hash: [u8; 32] = match hash_bytes.as_slice().try_into() {
                    Ok(hash) => hash,
                    Err(_) => {
                        return Err(rusqlite::Error::FromSqlConversionFailure(
                            hash_bytes.len(),
                            rusqlite::types::Type::Blob,
                            Box::new(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "Invalid content_hash length",
                            )),
                        ));
                    }
                };
                let bytes: Vec<u8> = row.get(1)?;
                let floats: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|chunk| {
                        let arr: [u8; 2] = chunk.try_into().unwrap();
                        f16::from_le_bytes(arr).to_f32()
                    })
                    .collect();
                Ok((hash, floats))
            })?;

            for row in rows {
                let (hash, embedding) = row?;
                results.entry(hash).or_insert(embedding);
            }
        }

        Ok(results)
    }

    /// Load embeddings by content hashes, filtered to a specific model.
    ///
    /// Only returns embeddings that were stored with the given `model_id`.
    /// Used by two-tier embedding generation to reuse embeddings within
    /// the same model without cross-model contamination.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    ///
    /// # Panics
    ///
    /// Panics if the stored embedding bytes are not a multiple of 2 (corrupted data).
    pub fn load_embeddings_by_hashes_for_model(
        &self,
        hashes: &[[u8; 32]],
        model_id: &str,
    ) -> Result<HashMap<[u8; 32], Vec<f32>>> {
        use half::f16;

        if hashes.is_empty() {
            return Ok(HashMap::new());
        }

        let mut results: HashMap<[u8; 32], Vec<f32>> = HashMap::new();

        for chunk in hashes.chunks(SQLITE_BATCH_SIZE) {
            let mut sql = String::from(
                "SELECT content_hash, embedding FROM embeddings \
                 WHERE model_id = ? AND content_hash IN (",
            );
            for i in 0..chunk.len() {
                if i > 0 {
                    sql.push(',');
                }
                sql.push('?');
            }
            sql.push(')');

            let mut stmt = self.conn.prepare(&sql)?;
            let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> =
                Vec::with_capacity(1 + chunk.len());
            param_values.push(Box::new(model_id.to_string()));
            for h in chunk {
                param_values.push(Box::new(h.to_vec()));
            }
            let rows = stmt.query_map(
                rusqlite::params_from_iter(param_values.iter().map(AsRef::as_ref)),
                |row| {
                    let hash_bytes: Vec<u8> = row.get(0)?;
                    let hash: [u8; 32] = match hash_bytes.as_slice().try_into() {
                        Ok(hash) => hash,
                        Err(_) => {
                            return Err(rusqlite::Error::FromSqlConversionFailure(
                                hash_bytes.len(),
                                rusqlite::types::Type::Blob,
                                Box::new(std::io::Error::new(
                                    std::io::ErrorKind::InvalidData,
                                    "Invalid content_hash length",
                                )),
                            ));
                        }
                    };
                    let bytes: Vec<u8> = row.get(1)?;
                    let floats: Vec<f32> = bytes
                        .chunks_exact(2)
                        .map(|chunk| {
                            let arr: [u8; 2] = chunk.try_into().unwrap();
                            f16::from_le_bytes(arr).to_f32()
                        })
                        .collect();
                    Ok((hash, floats))
                },
            )?;

            for row in rows {
                let (hash, embedding) = row?;
                results.entry(hash).or_insert(embedding);
            }
        }

        Ok(results)
    }

    /// Load all embeddings for vector search.
    ///
    /// Returns tuples of (`doc_id`, `doc_type`, embedding).
    /// Embeddings are converted to f32 for fast dot product computation.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    ///
    /// # Panics
    ///
    /// Panics if stored embedding bytes are not aligned to 2-byte F16 chunks.
    pub fn load_all_embeddings(&self) -> Result<Vec<(String, String, Vec<f32>)>> {
        self.load_all_embeddings_filtered(None)
    }

    /// Load all embeddings, optionally filtered by model ID.
    ///
    /// When `model_id` is `Some`, only embeddings with that model are returned.
    /// When `None`, all embeddings are returned (backward-compatible).
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    ///
    /// # Panics
    ///
    /// Panics if the stored embedding bytes are not a multiple of 2 (corrupted data).
    pub fn load_all_embeddings_filtered(
        &self,
        model_id: Option<&str>,
    ) -> Result<Vec<(String, String, Vec<f32>)>> {
        use half::f16;

        let query = if model_id.is_some() {
            "SELECT doc_id, doc_type, embedding FROM embeddings WHERE model_id = ?"
        } else {
            "SELECT doc_id, doc_type, embedding FROM embeddings"
        };

        let mut stmt = self.conn.prepare(query)?;

        let rows = if let Some(mid) = model_id {
            stmt.query_map(params![mid], |row| {
                let doc_id: String = row.get(0)?;
                let doc_type: String = row.get(1)?;
                let bytes: Vec<u8> = row.get(2)?;
                let floats: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|chunk| {
                        let arr: [u8; 2] = chunk.try_into().unwrap();
                        f16::from_le_bytes(arr).to_f32()
                    })
                    .collect();
                Ok((doc_id, doc_type, floats))
            })?
            .filter_map(std::result::Result::ok)
            .collect()
        } else {
            stmt.query_map([], |row| {
                let doc_id: String = row.get(0)?;
                let doc_type: String = row.get(1)?;
                let bytes: Vec<u8> = row.get(2)?;
                let floats: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|chunk| {
                        let arr: [u8; 2] = chunk.try_into().unwrap();
                        f16::from_le_bytes(arr).to_f32()
                    })
                    .collect();
                Ok((doc_id, doc_type, floats))
            })?
            .filter_map(std::result::Result::ok)
            .collect()
        };

        Ok(rows)
    }

    /// Load all embeddings in raw F16 byte format for vector index writing.
    ///
    /// Returns tuples of (`doc_id`, `doc_type`, raw F16 bytes).
    /// This preserves exact values without float conversion drift.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn load_all_embeddings_raw(&self) -> Result<Vec<(String, String, Vec<u8>)>> {
        self.load_all_embeddings_raw_filtered(None)
    }

    /// Load all embeddings in raw F16 format, optionally filtered by model ID.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn load_all_embeddings_raw_filtered(
        &self,
        model_id: Option<&str>,
    ) -> Result<Vec<(String, String, Vec<u8>)>> {
        let query = if model_id.is_some() {
            "SELECT doc_id, doc_type, embedding FROM embeddings WHERE model_id = ?"
        } else {
            "SELECT doc_id, doc_type, embedding FROM embeddings"
        };

        let mut stmt = self.conn.prepare(query)?;

        let rows = if let Some(mid) = model_id {
            stmt.query_map(params![mid], |row| {
                let doc_id: String = row.get(0)?;
                let doc_type: String = row.get(1)?;
                let bytes: Vec<u8> = row.get(2)?;
                Ok((doc_id, doc_type, bytes))
            })?
            .filter_map(std::result::Result::ok)
            .collect()
        } else {
            stmt.query_map([], |row| {
                let doc_id: String = row.get(0)?;
                let doc_type: String = row.get(1)?;
                let bytes: Vec<u8> = row.get(2)?;
                Ok((doc_id, doc_type, bytes))
            })?
            .filter_map(std::result::Result::ok)
            .collect()
        };

        Ok(rows)
    }

    /// Load embeddings filtered by document type.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    ///
    /// # Panics
    ///
    /// Panics if stored embedding bytes are not aligned to 2-byte F16 chunks.
    pub fn load_embeddings_by_type(&self, doc_type: &str) -> Result<Vec<(String, Vec<f32>)>> {
        use half::f16;

        let mut stmt = self
            .conn
            .prepare("SELECT doc_id, embedding FROM embeddings WHERE doc_type = ?")?;

        let rows = stmt.query_map(params![doc_type], |row| {
            let doc_id: String = row.get(0)?;
            let bytes: Vec<u8> = row.get(1)?;

            let floats: Vec<f32> = bytes
                .chunks_exact(2)
                .map(|chunk| {
                    let arr: [u8; 2] = chunk.try_into().unwrap();
                    f16::from_le_bytes(arr).to_f32()
                })
                .collect();

            Ok((doc_id, floats))
        })?;

        let embeddings: Vec<_> = rows.filter_map(std::result::Result::ok).collect();
        Ok(embeddings)
    }

    /// Check if an embedding exists by content hash.
    ///
    /// Useful for skipping re-embedding of unchanged content.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn embedding_exists_by_hash(&self, content_hash: &[u8; 32]) -> Result<bool> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM embeddings WHERE content_hash = ?",
            params![content_hash.as_slice()],
            |row| row.get(0),
        )?;
        Ok(count > 0)
    }

    /// Get the total count of embeddings.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn embedding_count(&self) -> Result<i64> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM embeddings", [], |row| row.get(0))?;
        Ok(count)
    }

    /// Get the count of stored vector rows for a single embedding slot.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn embedding_count_for_model(&self, model_id: &str) -> Result<i64> {
        let count = self.conn.query_row(
            "SELECT COUNT(*) FROM embeddings WHERE model_id = ?",
            params![model_id],
            |row| row.get(0),
        )?;
        Ok(count)
    }

    /// Delete all embeddings.
    ///
    /// # Errors
    ///
    /// Returns an error if the database delete fails.
    pub fn clear_embeddings(&self) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        let slots = {
            let mut stmt = tx.prepare("SELECT DISTINCT model_id FROM embeddings")?;
            stmt.query_map([], |row| row.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?
        };
        tx.execute("DELETE FROM embeddings", [])?;
        for slot in slots {
            self.invalidate_embedding_generation(&slot)?;
        }
        tx.commit()?;
        Ok(())
    }

    // =========================================================================
    // Embedding Job Management
    // =========================================================================

    /// Replace the current job for a slot and return a fresh submission ID.
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn upsert_embedding_job(
        &self,
        db_path: &str,
        model_id: &str,
        total_docs: i64,
    ) -> Result<i64> {
        // AUTOINCREMENT prevents a worker holding an old ID from updating or
        // publishing over a later submission for the same database and slot.
        Ok(self.conn.query_row(
            "INSERT OR REPLACE INTO embedding_jobs
                (db_path, model_id, status, total_docs, completed_docs, created_at)
             VALUES (?, ?, 'pending', ?, 0, ?) RETURNING id",
            params![db_path, model_id, total_docs, Utc::now().to_rfc3339()],
            |row| row.get(0),
        )?)
    }

    /// Enqueue all passes atomically. The returned IDs follow the requested slot
    /// order. A new submission supersedes earlier work for this database.
    pub(crate) fn submit_embedding_jobs(
        &self,
        db_path: &str,
        model_ids: &[&str],
        total_docs: i64,
    ) -> Result<EmbeddingSubmission> {
        anyhow::ensure!(!model_ids.is_empty(), "No embedding slots requested");
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO meta (key, value) VALUES ('embedding_job_archive', lower(hex(randomblob(16))))
             ON CONFLICT(key) DO NOTHING",
            [],
        )?;
        let archive_id = self
            .get_meta("embedding_job_archive")?
            .context("Missing archive identity")?;
        self.cancel_archive_embedding_jobs(None)?;
        let mut ids = Vec::with_capacity(model_ids.len());
        for (index, &model_id) in model_ids.iter().enumerate() {
            anyhow::ensure!(
                matches!(model_id, "default" | "fast" | "quality")
                    && !model_ids[..index].contains(&model_id),
                "Invalid or duplicate embedding slot {model_id:?}"
            );
            ids.push(self.upsert_embedding_job(db_path, model_id, total_docs)?);
        }
        tx.commit()?;
        Ok(EmbeddingSubmission {
            archive_id,
            job_ids: ids,
        })
    }

    /// Read the identity at a pathname without initializing or modifying it.
    /// Workers recheck this under the source writer lock before installing files.
    pub(crate) fn embedding_db_id_at(path: &Path) -> Result<Option<String>> {
        if !path.try_exists()? {
            return Ok(None);
        }
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        let has_meta: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE name = 'meta' AND type = 'table')",
            [],
            |row| row.get(0),
        )?;
        if !has_meta {
            return Ok(None);
        }
        Ok(conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'embedding_job_archive'",
                [],
                |row| row.get(0),
            )
            .optional()?)
    }

    /// Claim an exact queued pass, refreshing the document count at execution.
    pub(crate) fn claim_embedding_job(
        &self,
        job_id: i64,
        total_docs: i64,
        archive_id: &str,
    ) -> Result<bool> {
        let changed = self.conn.execute(
            "UPDATE embedding_jobs SET status = 'in_progress', started_at = ?, total_docs = ?
             WHERE id = ? AND status = 'pending'
                AND ? = (SELECT value FROM meta WHERE key = 'embedding_job_archive')",
            params![Utc::now().to_rfc3339(), total_docs, job_id, archive_id],
        )?;
        Ok(changed == 1)
    }

    /// Check whether a worker still owns a live submission between batches.
    pub(crate) fn embedding_job_is_running(&self, job_id: i64) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM embedding_jobs WHERE id = ? AND status = 'in_progress')",
            params![job_id],
            |row| row.get(0),
        )?)
    }

    /// Mark a job as in-progress.
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn start_embedding_job(&self, job_id: i64) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "UPDATE embedding_jobs SET status = 'in_progress', started_at = ? WHERE id = ? AND status = 'pending'",
            params![now, job_id],
        )?;
        Ok(())
    }

    /// Update job progress (increment completed count).
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn update_job_progress(&self, job_id: i64, completed_docs: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE embedding_jobs SET completed_docs = ? WHERE id = ? AND status = 'in_progress'",
            params![completed_docs, job_id],
        )?;
        Ok(())
    }

    /// Mark a job as completed successfully.
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn complete_embedding_job(&self, job_id: i64) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            r"
            UPDATE embedding_jobs
            SET status = 'completed', completed_at = ?, completed_docs = total_docs
            WHERE id = ? AND status = 'in_progress'
            ",
            params![now, job_id],
        )?;
        Ok(())
    }

    /// Mark a job as failed with an error message.
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn fail_embedding_job(&self, job_id: i64, error_message: &str) -> Result<()> {
        self.record_job_failure(job_id, error_message, None)
    }

    /// Record a worker failure after reopening an archive, only if this is
    /// still the database that registered the failed task.
    pub(crate) fn fail_submitted_embedding_job(
        &self,
        job_id: i64,
        error_message: &str,
        archive_id: &str,
    ) -> Result<()> {
        self.record_job_failure(job_id, error_message, Some(archive_id))
    }

    fn record_job_failure(
        &self,
        job_id: i64,
        error_message: &str,
        archive_id: Option<&str>,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "UPDATE embedding_jobs SET status = 'failed', completed_at = ?, error_message = ?
             WHERE id = ? AND status IN ('pending', 'in_progress')
                AND (?4 IS NULL OR ?4 = (SELECT value FROM meta WHERE key = 'embedding_job_archive'))",
            params![now, error_message, job_id, archive_id],
        )?;
        Ok(())
    }

    /// Get all pending or in-progress jobs (for resumption on daemon restart).
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_pending_jobs(&self) -> Result<Vec<EmbeddingJob>> {
        let mut stmt = self.conn.prepare(
            r"
            SELECT id, db_path, model_id, status, total_docs, completed_docs,
                   created_at, started_at, completed_at, error_message
            FROM embedding_jobs
            WHERE status IN ('pending', 'in_progress')
            ORDER BY created_at ASC
            ",
        )?;

        let jobs = stmt.query_map([], |row| {
            Ok(EmbeddingJob {
                id: row.get(0)?,
                db_path: row.get(1)?,
                model_id: row.get(2)?,
                status: EmbeddingJobStatus::from_str(&row.get::<_, String>(3)?),
                total_docs: row.get(4)?,
                completed_docs: row.get(5)?,
                created_at: parse_rfc3339_or_epoch(row.get(6)?),
                started_at: parse_rfc3339_opt(row.get(7)?),
                completed_at: parse_rfc3339_opt(row.get(8)?),
                error_message: row.get(9)?,
            })
        })?;

        let result: Vec<_> = jobs.filter_map(std::result::Result::ok).collect();
        Ok(result)
    }

    /// Get job status for a specific database path.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_job_status(&self, db_path: &str) -> Result<Vec<EmbeddingJob>> {
        let mut stmt = self.conn.prepare(
            r"
            SELECT id, db_path, model_id, status, total_docs, completed_docs,
                   created_at, started_at, completed_at, error_message
            FROM embedding_jobs
            WHERE db_path = ?
            ORDER BY model_id ASC
            ",
        )?;

        let jobs = stmt.query_map(params![db_path], |row| {
            Ok(EmbeddingJob {
                id: row.get(0)?,
                db_path: row.get(1)?,
                model_id: row.get(2)?,
                status: EmbeddingJobStatus::from_str(&row.get::<_, String>(3)?),
                total_docs: row.get(4)?,
                completed_docs: row.get(5)?,
                created_at: parse_rfc3339_or_epoch(row.get(6)?),
                started_at: parse_rfc3339_opt(row.get(7)?),
                completed_at: parse_rfc3339_opt(row.get(8)?),
                error_message: row.get(9)?,
            })
        })?;

        let result: Vec<_> = jobs.filter_map(std::result::Result::ok).collect();
        Ok(result)
    }

    /// Get a specific job by ID.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_embedding_job(&self, job_id: i64) -> Result<Option<EmbeddingJob>> {
        let result = self.conn.query_row(
            r"
            SELECT id, db_path, model_id, status, total_docs, completed_docs,
                   created_at, started_at, completed_at, error_message
            FROM embedding_jobs
            WHERE id = ?
            ",
            params![job_id],
            |row| {
                Ok(EmbeddingJob {
                    id: row.get(0)?,
                    db_path: row.get(1)?,
                    model_id: row.get(2)?,
                    status: EmbeddingJobStatus::from_str(&row.get::<_, String>(3)?),
                    total_docs: row.get(4)?,
                    completed_docs: row.get(5)?,
                    created_at: parse_rfc3339_or_epoch(row.get(6)?),
                    started_at: parse_rfc3339_opt(row.get(7)?),
                    completed_at: parse_rfc3339_opt(row.get(8)?),
                    error_message: row.get(9)?,
                })
            },
        );

        match result {
            Ok(job) => Ok(Some(job)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Cancel jobs for a given database path and optional model.
    ///
    /// Returns the number of jobs cancelled.
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn cancel_embedding_jobs(&self, db_path: &str, model_id: Option<&str>) -> Result<usize> {
        self.cancel_matching_embedding_jobs(Some(db_path), model_id)
    }

    /// Cancel active jobs in this archive, including submissions made through
    /// different filesystem paths to the same database.
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn cancel_archive_embedding_jobs(&self, model_id: Option<&str>) -> Result<usize> {
        self.cancel_matching_embedding_jobs(None, model_id)
    }

    fn cancel_matching_embedding_jobs(
        &self,
        db_path: Option<&str>,
        model_id: Option<&str>,
    ) -> Result<usize> {
        Ok(self.conn.execute(
            "UPDATE embedding_jobs
             SET status = 'failed', completed_at = ?1, error_message = 'Cancelled'
             WHERE status IN ('pending', 'in_progress')
                AND (?2 IS NULL OR db_path = ?2) AND (?3 IS NULL OR model_id = ?3)",
            params![Utc::now().to_rfc3339(), db_path, model_id],
        )?)
    }

    /// Read an archive's recorded jobs without migrating it or creating a missing database.
    ///
    /// # Errors
    ///
    /// Returns an error if the archive is unreadable or its schema is unsupported.
    pub fn embedding_job_history(path: &Path) -> Result<Vec<EmbeddingJob>> {
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("Failed to read job history from {}", path.display()))?;
        let storage = Self { conn };
        let version = storage.get_schema_version()?;
        anyhow::ensure!(
            version <= SCHEMA_VERSION,
            "Database schema {version} is newer than supported schema {SCHEMA_VERSION}"
        );
        if version < SCHEMA_VERSION {
            let has_jobs: bool = storage.conn.query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'embedding_jobs')",
                [],
                |row| row.get(0),
            )?;
            if !has_jobs {
                return Ok(Vec::new());
            }
        }
        storage.get_all_jobs()
    }

    /// Get all jobs (for status display).
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_all_jobs(&self) -> Result<Vec<EmbeddingJob>> {
        let mut stmt = self.conn.prepare(
            r"
            SELECT id, db_path, model_id, status, total_docs, completed_docs,
                   created_at, started_at, completed_at, error_message
            FROM embedding_jobs
            ORDER BY created_at DESC
            LIMIT 100
            ",
        )?;

        let jobs = stmt.query_map([], |row| {
            Ok(EmbeddingJob {
                id: row.get(0)?,
                db_path: row.get(1)?,
                model_id: row.get(2)?,
                status: EmbeddingJobStatus::from_str(&row.get::<_, String>(3)?),
                total_docs: row.get(4)?,
                completed_docs: row.get(5)?,
                created_at: parse_rfc3339_or_epoch(row.get(6)?),
                started_at: parse_rfc3339_opt(row.get(7)?),
                completed_at: parse_rfc3339_opt(row.get(8)?),
                error_message: row.get(9)?,
            })
        })?;

        Ok(jobs.collect::<rusqlite::Result<Vec<_>>>()?)
    }
}

fn format_table_stats(stats: &[TableStat]) -> String {
    if stats.is_empty() {
        return "no tables found".to_string();
    }

    stats
        .iter()
        .map(|stat| {
            let size = stat
                .bytes
                .map_or_else(|| "size unavailable".to_string(), format_bytes_i64);
            format!("{}: {} rows ({size})", stat.name, format_number(stat.rows))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn limit_to_i64(limit: usize) -> i64 {
    i64::try_from(limit).unwrap_or(i64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::TweetUrl;
    use chrono::Duration;
    use rusqlite::params;
    use std::time::Instant;

    fn create_test_tweet(id: &str, text: &str) -> Tweet {
        Tweet {
            id: id.to_string(),
            created_at: Utc::now(),
            full_text: text.to_string(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: None,
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec![],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
            referenced_tweets: vec![],
        }
    }

    fn tweet_with_description(id: &str, body: &str, description: &str) -> Tweet {
        let mut tweet = create_test_tweet(id, body);
        tweet.media.push(TweetMedia {
            id: "attachment".into(),
            media_type: "photo".into(),
            url: "https://example.test/original.jpg".into(),
            local_path: None,
            alt_text: Some(description.into()),
            video_variants: Vec::new(),
        });
        tweet
    }

    fn shared_url(destination: &str) -> TweetUrl {
        TweetUrl {
            url: "https://t.co/shared".into(),
            expanded_url: Some(destination.into()),
            display_url: Some("displayonlymarker".into()),
        }
    }

    #[test]
    fn shared_urls_reach_fts_hydration_and_embedding_sources() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut tweet = tweet_with_description("post", "原文 https://t.co/shared", "星 altmarker");
        tweet.urls.push(shared_url("https://research.test/tweetdestination"));
        let mut dm = create_test_dm("message", "Read https://t.co/shared 🦀");
        dm.urls.push(shared_url("https://research.test/dmdestination"));
        let mut link_only = create_test_dm("link-only", "");
        link_only.urls.push(shared_url("https://research.test/onlydestination"));
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        storage.store_dm_archive(&dm_archive_for_test(vec![dm.clone(), link_only.clone()]))?;

        let expected = [
            ("post", "tweet", "tweetdestination", tweet.searchable_text().into_owned()),
            ("message", "dm", "dmdestination", dm.searchable_text().into_owned()),
            ("link-only", "dm", "onlydestination", link_only.searchable_text().into_owned()),
        ];
        let mut cursor = storage.embedding_documents();
        let mut documents = Vec::new();
        while let Some(batch) = cursor.next_batch()? {
            documents.extend(batch);
        }
        assert_eq!(storage.embeddable_document_count()?, 3);
        for (id, kind, query, text) in &expected {
            let hits = storage.search_fts(query, None, 10)?;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].id, *id);
            assert_eq!(hits[0].text, *text);
            assert!(hits[0].metadata["urls"][0]["expanded_url"]
                .as_str().unwrap().contains(*query));
            let hydrated = storage.get_search_results_by_ids(&[crate::search::DocLookup {
                id,
                doc_type: Some(kind),
            }])?;
            let hydrated = hydrated[0].as_ref().unwrap();
            assert_eq!(hydrated.text, *text);
            assert_eq!(hydrated.metadata, hits[0].metadata);
            assert!(documents.iter().any(|(key, input, ty)| key.as_str() == *id && input == text && ty == kind));
        }
        assert!(storage.search_fts("displayonlymarker", None, 10)?.is_empty());
        assert_eq!(storage.get_tweet("post")?.unwrap().full_text, tweet.full_text);
        let stored_dms = storage.get_all_dms(None)?;
        assert_eq!(stored_dms.iter().find(|message| message.id == dm.id).unwrap().text, dm.text);
        assert!(stored_dms.iter().find(|message| message.id == "link-only").unwrap().text.is_empty());

        storage.conn.execute_batch("DELETE FROM fts_tweets; DELETE FROM fts_dms;")?;
        let rebuilt = storage.rebuild_fts_tables()?;
        assert_eq!(rebuilt.tweets, 1);
        assert_eq!(rebuilt.dms, 2);
        for (_, _, query, _) in expected {
            assert_eq!(storage.search_fts(query, None, 10)?.len(), 1);
        }
        Ok(())
    }

    #[test]
    fn shared_url_edits_invalidate_typed_vectors_and_roll_back_atomically() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut tweet = create_test_tweet("shared", "Tweet https://t.co/shared");
        tweet.urls = vec![shared_url("https://a.test/originaldestination"), shared_url("https://z.test/other")];
        tweet.urls[1].url = "https://t.co/other".into();
        let mut dm = create_test_dm("shared", "Message https://t.co/shared");
        dm.urls = tweet.urls.clone();
        storage.store_tweets(&[tweet.clone(), create_test_tweet("unrelated", "other post")])?;
        storage.store_dm_archive(&dm_archive_for_test(vec![dm.clone()]))?;
        storage.store_likes(&[create_test_like("shared", Some("independent like"))])?;
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            for kind in ["tweet", "dm"] {
                storage.store_document_chunks("shared", kind, slot,
                    &[(0..8, [1; 32]), (7..15, [2; 32])], &[vec![1.0, 0.0], vec![0.0, 1.0]])?;
            }
            storage.store_embedding_with_model("shared", "like", &[1.0, 0.0], None, slot)?;
            storage.store_embedding_with_model("unrelated", "tweet", &[1.0, 0.0], None, slot)?;
        }
        let generations: Vec<_> = slots.iter().map(|slot| storage.get_embedding_generation(slot)).collect::<Result<_>>()?;
        let source = storage.ensure_lexical_generation()?;
        for urls in [&mut tweet.urls, &mut dm.urls] {
            urls.reverse();
            let mut alias = urls[1].clone();
            alias.url = "https://t.co/alias".into();
            alias.display_url = Some("changed label".into());
            urls.push(alias);
        }
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        storage.store_dm_archive(&dm_archive_for_test(vec![dm.clone()]))?;
        let mut sparse_tweet = tweet.clone();
        sparse_tweet.urls.clear();
        let mut tweets = TweetArchive { tweets: vec![sparse_tweet], ..Default::default() };
        storage.store_tweet_archive(&mut tweets)?;
        assert_eq!(tweets.tweets[0].searchable_text(), tweet.searchable_text());
        let mut sparse_dm = dm.clone();
        sparse_dm.urls.clear();
        let mut messages = dm_archive_for_test(vec![sparse_dm]);
        storage.store_dm_archive_for_index(&mut messages)?;
        assert_eq!(messages.conversations[0].messages[0].searchable_text(), dm.searchable_text());
        assert_eq!(Storage::embedding_source_id(&storage.ensure_lexical_generation()?), Storage::embedding_source_id(&source));
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_eq!(storage.embedding_count_for_model(slot)?, 6);
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
        }

        // An import can update both collections before a later failure.
        let lexical_generation = storage.lexical_generation()?;
        let result: Result<()> = storage.with_archive_transaction(|storage| {
            let mut changed = tweet.clone();
            changed.urls = vec![shared_url("https://fail.test/uncommitteddestination")];
            storage.store_tweets(&[changed])?;
            let mut changed = dm.clone();
            for url in &mut changed.urls {
                url.expanded_url = Some("https://fail.test/uncommitteddestination".into());
            }
            storage.store_dm_archive(&dm_archive_for_test(vec![changed]))?;
            anyhow::bail!("rollback shared link import")
        });
        assert!(result.is_err());
        assert_eq!(storage.lexical_generation()?, lexical_generation);
        assert_eq!(storage.search_fts("originaldestination", None, 10)?.len(), 2);
        assert!(storage.search_fts("uncommitteddestination", None, 10)?.is_empty());
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_eq!(storage.embedding_count_for_model(slot)?, 6);
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
        }

        tweet.urls = vec![shared_url("https://new.test/replacementdestination")];
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_eq!(storage.embedding_count_for_model(slot)?, 4);
            assert_ne!(&storage.get_embedding_generation(slot)?, generation);
            assert_eq!(storage.conn.query_row(
                "SELECT COUNT(*) FROM embeddings WHERE doc_id='shared' AND doc_type='dm' AND model_id=?",
                [slot], |row| row.get::<_, i64>(0))?, 2);
        }
        for url in &mut dm.urls {
            url.expanded_url = Some("https://new.test/replacementdestination".into());
        }
        storage.store_dm_archive(&dm_archive_for_test(vec![dm]))?;
        for slot in slots {
            let remaining = storage.load_all_embeddings_filtered(Some(slot))?;
            assert_eq!(remaining.len(), 2);
            assert!(remaining.iter().any(|(id, kind, _)| id == "shared" && kind == "like"));
            assert!(remaining.iter().any(|(id, kind, _)| id == "unrelated" && kind == "tweet"));
        }
        assert!(storage.search_fts("originaldestination", None, 10)?.is_empty());
        assert_eq!(storage.search_fts("replacementdestination", None, 10)?.len(), 2);
        assert_eq!(storage.get_tweet("shared")?.unwrap().full_text, tweet.full_text);
        Ok(())
    }

    #[test]
    fn shared_urls_upgrade_v14_fts_and_retire_only_affected_vectors() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("archive.db");
        let mut storage = Storage::open(&path)?;
        let mut tweet = create_test_tweet("shared", "Tweet https://t.co/shared");
        tweet.urls.push(shared_url("https://migrate.test/tweetdestination"));
        let mut dm = create_test_dm("shared", "");
        dm.urls.push(shared_url("https://migrate.test/dmdestination"));
        storage.store_tweets(&[tweet.clone(), create_test_tweet("plain", "unchanged post")])?;
        storage.store_dm_archive(&dm_archive_for_test(vec![dm.clone()]))?;
        storage.store_likes(&[create_test_like("shared", Some("unchanged like"))])?;
        storage.conn.execute_batch(
            "DELETE FROM fts_tweets;
             INSERT INTO fts_tweets(tweet_id, full_text) SELECT id, full_text FROM tweets;
             DELETE FROM fts_dms;
             INSERT INTO fts_dms(dm_id, text) SELECT id, text FROM direct_messages;",
        )?;
        let engine = crate::search::SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        tweet.urls.clear();
        dm.urls.clear();
        engine.index_tweets(&mut writer, &[tweet])?;
        engine.index_stored_dms(&mut writer, &[dm])?;
        engine.commit_for_storage(&mut writer, &storage)?;
        assert!(engine.is_current_for_storage(&storage)?);
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            for kind in ["tweet", "dm"] {
                storage.store_document_chunks("shared", kind, slot,
                    &[(0..5, [1; 32]), (4..9, [2; 32])], &[vec![1.0, 0.0], vec![0.0, 1.0]])?;
            }
            storage.store_embedding_with_model("shared", "like", &[1.0, 0.0], None, slot)?;
            storage.store_embedding_with_model("plain", "tweet", &[1.0, 0.0], None, slot)?;
        }
        let generations: Vec<_> = slots.iter().map(|slot| storage.get_embedding_generation(slot)).collect::<Result<_>>()?;
        let lexical_generation = storage.lexical_generation()?;
        storage.set_schema_version(14)?;
        assert!(storage.search_fts("tweetdestination OR dmdestination", None, 10)?.is_empty());
        drop(storage);

        let storage = Storage::open(&path)?;
        assert_eq!(storage.get_schema_version()?, SCHEMA_VERSION);
        assert_ne!(storage.lexical_generation()?, lexical_generation);
        assert!(!engine.is_current_for_storage(&storage)?);
        assert_eq!(storage.search_fts("tweetdestination", None, 10)?[0].text,
            "Tweet https://t.co/shared\nhttps://migrate.test/tweetdestination");
        assert_eq!(storage.search_fts("dmdestination", None, 10)?[0].text,
            "https://migrate.test/dmdestination");
        assert_eq!(storage.get_tweet("shared")?.unwrap().full_text, "Tweet https://t.co/shared");
        assert!(storage.get_all_dms(None)?[0].text.is_empty());
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_ne!(&storage.get_embedding_generation(slot)?, generation);
            let remaining = storage.load_all_embeddings_filtered(Some(slot))?;
            assert_eq!(remaining.len(), 2);
            assert!(remaining.iter().any(|(id, kind, _)| id == "shared" && kind == "like"));
            assert!(remaining.iter().any(|(id, kind, _)| id == "plain" && kind == "tweet"));
        }
        let migrated_generation = storage.lexical_generation()?;
        let migrated_vectors: Vec<_> = slots.iter().map(|slot| storage.get_embedding_generation(slot)).collect::<Result<_>>()?;
        drop(storage);
        let storage = Storage::open(&path)?;
        assert_eq!(storage.lexical_generation()?, migrated_generation);
        for (slot, generation) in slots.iter().zip(&migrated_vectors) {
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
        }
        Ok(())
    }

    #[test]
    fn shared_url_metadata_upgrade_preserves_vectors_and_embedding_source() -> Result<()> {
        for has_urls in [true, false] {
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("archive.db");
            let mut storage = Storage::open(&path)?;
            let body = "Already shared https://library.example/existingdestination";
            let mut tweet = create_test_tweet("shared", body);
            let mut dm = create_test_dm("shared", body);
            if has_urls {
                tweet.urls.push(shared_url("https://library.example/existingdestination"));
                dm.urls = tweet.urls.clone();
            }
            storage.store_tweets(std::slice::from_ref(&tweet))?;
            storage.store_dm_archive(&dm_archive_for_test(vec![dm.clone()]))?;
            let engine = crate::search::SearchEngine::open_memory()?;
            let mut writer = engine.writer(15_000_000)?;
            tweet.urls.clear();
            dm.urls.clear();
            engine.index_tweets(&mut writer, &[tweet])?;
            engine.index_stored_dms(&mut writer, &[dm])?;
            engine.commit_for_storage(&mut writer, &storage)?;
            let slots = ["default", "fast", "quality"];
            for slot in slots {
                for kind in ["tweet", "dm"] {
                    storage.store_embedding_with_model("shared", kind, &[1.0, 0.0], None, slot)?;
                }
            }
            let generations: Vec<_> = slots.iter()
                .map(|slot| storage.get_embedding_generation(slot))
                .collect::<Result<_>>()?;
            let lexical_generation = storage.ensure_lexical_generation()?;
            storage.set_schema_version(14)?;
            drop(storage);

            let storage = Storage::open(&path)?;
            let migrated = storage.ensure_lexical_generation()?;
            assert_ne!(migrated, lexical_generation);
            assert_eq!(Storage::embedding_source_id(&migrated),
                Storage::embedding_source_id(&lexical_generation));
            assert!(!engine.is_current_for_storage(&storage)?);
            let hits = storage.search_fts("existingdestination", None, 10)?;
            assert_eq!(hits.len(), 2);
            for result in hits {
                assert_eq!(result.text, body);
                assert_eq!(result.metadata["urls"].as_array().unwrap().len(), usize::from(has_urls));
            }
            for (slot, generation) in slots.iter().zip(&generations) {
                assert_eq!(storage.embedding_count_for_model(slot)?, 2);
                assert_eq!(&storage.get_embedding_generation(slot)?, generation);
            }
            drop(storage);
            let storage = Storage::open(&path)?;
            assert_eq!(storage.ensure_lexical_generation()?, migrated);
            for (slot, generation) in slots.iter().zip(&generations) {
                assert_eq!(&storage.get_embedding_generation(slot)?, generation);
            }
        }
        Ok(())
    }

    #[test]
    fn shared_url_upgrade_rolls_back_on_failure() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut tweet = create_test_tweet("shared", "Tweet https://t.co/shared");
        tweet.urls.push(shared_url("https://migrate.test/tweetdestination"));
        let mut dm = create_test_dm("shared", "Message https://t.co/shared");
        dm.urls.push(shared_url("https://migrate.test/dmdestination"));
        storage.store_tweets(&[tweet])?;
        storage.store_dm_archive(&dm_archive_for_test(vec![dm]))?;
        for kind in ["tweet", "dm"] {
            storage.store_embedding("shared", kind, &[1.0, 0.0], None)?;
        }
        storage.conn.execute_batch(
            "DELETE FROM fts_tweets;
             INSERT INTO fts_tweets(tweet_id, full_text) SELECT id, full_text FROM tweets;
             DELETE FROM fts_dms;
             INSERT INTO fts_dms(dm_id, text) SELECT id, text FROM direct_messages;
             CREATE TRIGGER reject_shared_url_migration BEFORE DELETE ON embeddings
             WHEN OLD.doc_type='dm' BEGIN SELECT RAISE(ABORT,'test migration rollback'); END;",
        )?;
        let generation = storage.get_embedding_generation("default")?;
        let lexical_generation = storage.lexical_generation()?;
        storage.set_schema_version(14)?;
        assert!(storage.migrate().is_err());
        assert!(storage.conn.is_autocommit());
        assert_eq!(storage.get_schema_version()?, 14);
        assert_eq!(storage.lexical_generation()?, lexical_generation);
        assert_eq!(storage.get_embedding_generation("default")?, generation);
        assert_eq!(storage.embedding_count_for_model("default")?, 2);
        assert!(storage.search_fts("tweetdestination OR dmdestination", None, 10)?.is_empty());
        Ok(())
    }

    #[test]
    fn tweet_descriptions_reach_fts_hydration_and_embedding_sources() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_tweets(&[
            tweet_with_description("photo", "原文 🦀", "雲 auroramarker\n夜空"),
            tweet_with_description("only-photo", "", "nebulamarker 🪐"),
        ])?;
        for (id, body, query, expected) in [
            (
                "photo",
                "原文 🦀",
                "auroramarker",
                "原文 🦀\n雲 auroramarker\n夜空",
            ),
            ("only-photo", "", "nebulamarker", "nebulamarker 🪐"),
        ] {
            let hits = storage.search_fts(query, None, 10)?;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].id, id);
            assert_eq!(hits[0].text, expected);
            let lookups = [crate::search::DocLookup {
                id,
                doc_type: Some("tweet"),
            }];
            let hydrated = storage.get_search_results_by_ids(&lookups)?;
            let hydrated = hydrated[0].as_ref().unwrap();
            assert_eq!(hydrated.text, expected);
            assert_eq!(hydrated.metadata, hits[0].metadata);
            assert!(
                hits[0].metadata["media"][0]["alt_text"]
                    .as_str()
                    .unwrap()
                    .contains(query)
            );
            let archived = storage.get_tweet(id)?.unwrap();
            assert_eq!(archived.full_text, body);
            assert_eq!(serde_json::to_value(archived)?["full_text"], body);
        }
        assert_eq!(
            storage.embedding_documents().next_batch()?.unwrap(),
            vec![
                (
                    "photo".into(),
                    "原文 🦀\n雲 auroramarker\n夜空".into(),
                    "tweet"
                ),
                ("only-photo".into(), "nebulamarker 🪐".into(), "tweet"),
            ]
        );
        storage.conn.execute("DELETE FROM fts_tweets", [])?;
        assert_eq!(storage.rebuild_fts_tables()?.tweets, 2);
        assert_eq!(
            storage.search_tweets("auroramarker", 10)?[0].full_text,
            "原文 🦀"
        );
        assert_eq!(
            storage.search_fts("nebulamarker", None, 10)?[0].id,
            "only-photo"
        );
        Ok(())
    }

    #[test]
    fn tweet_descriptions_invalidate_all_chunks_but_preserve_unrelated_vectors() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut tweet = tweet_with_description("shared", "unchanged body", "originalmarker");
        storage.store_tweets(&[tweet.clone(), create_test_tweet("other", "other body")])?;
        storage.store_likes(&[create_test_like("shared", Some("liked body"))])?;
        let slots = ["default", "fast", "quality"];
        let seed = |storage: &Storage| -> Result<()> {
            for slot in slots {
                storage.store_document_chunks(
                    "shared",
                    "tweet",
                    slot,
                    &[(0..9, [1; 32]), (8..24, [2; 32])],
                    &[vec![1.0, 0.0], vec![0.0, 1.0]],
                )?;
                storage.store_embedding_with_model("other", "tweet", &[1.0, 0.0], None, slot)?;
                storage.store_embedding_with_model("shared", "like", &[1.0, 0.0], None, slot)?;
            }
            Ok(())
        };
        seed(&storage)?;
        let generations: Vec<_> = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<_>>()?;
        tweet.media[0].url = "https://example.test/replaced.jpg".into();
        tweet.media[0].local_path = Some("data/tweets_media/replaced.jpg".into());
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_eq!(storage.embedding_count_for_model(slot)?, 4);
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
        }
        let lexical_generation = storage.lexical_generation()?;
        let result: Result<()> = storage.with_archive_transaction(|storage| {
            let mut uncommitted = tweet.clone();
            uncommitted.media[0].alt_text = Some("uncommittedmarker".into());
            storage.store_tweets(&[uncommitted])?;
            anyhow::bail!("rollback description edit")
        });
        assert!(result.is_err());
        assert_eq!(storage.lexical_generation()?, lexical_generation);
        assert_eq!(storage.search_fts("originalmarker", None, 10)?.len(), 1);
        assert!(
            storage
                .search_fts("uncommittedmarker", None, 10)?
                .is_empty()
        );
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_eq!(storage.embedding_count_for_model(slot)?, 4);
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
        }
        for description in [Some("replacementmarker"), None] {
            seed(&storage)?;
            let generations: Vec<_> = slots
                .iter()
                .map(|slot| storage.get_embedding_generation(slot))
                .collect::<Result<_>>()?;
            tweet.media[0].alt_text = description.map(str::to_owned);
            storage.store_tweets(std::slice::from_ref(&tweet))?;
            for (slot, generation) in slots.iter().zip(&generations) {
                assert_ne!(&storage.get_embedding_generation(slot)?, generation);
                let remaining = storage.load_all_embeddings_filtered(Some(slot))?;
                assert_eq!(remaining.len(), 2);
                assert!(
                    remaining
                        .iter()
                        .any(|(id, kind, _)| id == "other" && kind == "tweet")
                );
                assert!(
                    remaining
                        .iter()
                        .any(|(id, kind, _)| id == "shared" && kind == "like")
                );
            }
        }
        assert!(
            storage
                .search_fts("replacementmarker", None, 10)?
                .is_empty()
        );
        assert_eq!(
            storage.get_tweet("shared")?.unwrap().full_text,
            "unchanged body"
        );
        Ok(())
    }

    fn check_tweet_description_upgrade(previous_version: i32) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("archive.db");
        let mut storage = Storage::open(&path)?;
        storage.store_tweets(&[
            tweet_with_description("shared", "original body", "migratedmarker 🦀"),
            create_test_tweet("plain", "ordinary body"),
        ])?;
        storage.store_likes(&[create_test_like("shared", Some("liked body"))])?;
        storage.conn.execute_batch(
            "DELETE FROM fts_tweets;
             INSERT INTO fts_tweets(tweet_id, full_text) SELECT id, full_text FROM tweets;",
        )?;
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            storage.store_document_chunks(
                "shared",
                "tweet",
                slot,
                &[(0..8, [1; 32]), (7..13, [2; 32])],
                &[vec![1.0, 0.0], vec![0.0, 1.0]],
            )?;
            storage.store_embedding_with_model("plain", "tweet", &[1.0, 0.0], None, slot)?;
            storage.store_embedding_with_model("shared", "like", &[1.0, 0.0], None, slot)?;
        }
        let lexical_generation = storage.lexical_generation()?;
        let generations: Vec<_> = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<_>>()?;
        storage.set_schema_version(previous_version)?;
        assert!(storage.search_fts("migratedmarker", None, 10)?.is_empty());
        drop(storage);

        let storage = Storage::open(&path)?;
        assert_eq!(storage.get_schema_version()?, SCHEMA_VERSION);
        assert_ne!(storage.lexical_generation()?, lexical_generation);
        assert_eq!(
            storage.search_fts("migratedmarker", None, 10)?[0].text,
            "original body\nmigratedmarker 🦀"
        );
        assert_eq!(
            storage.get_tweet("shared")?.unwrap().full_text,
            "original body"
        );
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_ne!(&storage.get_embedding_generation(slot)?, generation);
            let remaining = storage.load_all_embeddings_filtered(Some(slot))?;
            assert_eq!(remaining.len(), 2);
            assert!(
                remaining
                    .iter()
                    .any(|(id, kind, _)| id == "plain" && kind == "tweet")
            );
            assert!(
                remaining
                    .iter()
                    .any(|(id, kind, _)| id == "shared" && kind == "like")
            );
        }
        let lexical_generation = storage.lexical_generation()?;
        let generations: Vec<_> = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<_>>()?;
        drop(storage);
        let storage = Storage::open(&path)?;
        assert_eq!(storage.lexical_generation()?, lexical_generation);
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
        }
        assert_eq!(storage.search_fts("migratedmarker", None, 10)?.len(), 1);
        Ok(())
    }

    #[test]
    fn tweet_descriptions_upgrade_v11_fts_and_retire_only_affected_vectors() -> Result<()> {
        check_tweet_description_upgrade(11)
    }

    #[test]
    fn tweet_descriptions_upgrade_v12_fts_and_retire_only_affected_vectors() -> Result<()> {
        check_tweet_description_upgrade(12)
    }

    #[test]
    fn tweet_descriptions_keep_legacy_media_arrays_usable() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_tweets(&[
            create_test_tweet("missing", "missingmarker"),
            create_test_tweet("malformed", "malformedmarker"),
        ])?;
        storage.conn.execute_batch(
            "UPDATE tweets SET media_json=NULL WHERE id='missing';
             UPDATE tweets SET media_json='malformed' WHERE id='malformed';",
        )?;
        storage.set_schema_version(12)?;
        storage.migrate()?;
        assert_eq!(storage.get_schema_version()?, SCHEMA_VERSION);
        assert_eq!(storage.rebuild_fts_tables()?.tweets, 2);
        let docs = storage.embedding_documents().next_batch()?.unwrap();
        for (id, text) in [
            ("missing", "missingmarker"),
            ("malformed", "malformedmarker"),
        ] {
            let hits = storage.search_fts(text, Some(&[crate::search::DocType::Tweet]), 10)?;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].text, text);
            assert_eq!(hits[0].metadata["media"], serde_json::json!([]));
            let lookups = [crate::search::DocLookup {
                id,
                doc_type: Some("tweet"),
            }];
            let hydrated = storage.get_search_results_by_ids(&lookups)?;
            let hydrated = hydrated[0].as_ref().unwrap();
            assert_eq!(hydrated.text, text);
            assert_eq!(hydrated.metadata["media"], serde_json::json!([]));
            assert!(
                docs.iter()
                    .any(|(key, body, kind)| key == id && body == text && *kind == "tweet")
            );
        }
        storage.conn.execute(
            "UPDATE tweets SET media_json=X'00' WHERE id='malformed'",
            [],
        )?;
        assert!(storage.embedding_documents().next_batch().is_err());
        assert!(storage.search_fts("malformedmarker", None, 10).is_err());
        assert!(
            storage
                .get_search_results_by_ids(&[crate::search::DocLookup {
                    id: "malformed",
                    doc_type: Some("tweet"),
                }])
                .is_err()
        );
        storage.set_schema_version(12)?;
        assert!(storage.migrate().is_err());
        assert_eq!(storage.get_schema_version()?, 12);
        Ok(())
    }

    fn create_test_like(tweet_id: &str, text: Option<&str>) -> Like {
        Like {
            tweet_id: tweet_id.to_string(),
            full_text: text.map(str::to_string),
            expanded_url: Some("https://x.com/status/123".to_string()),
        }
    }

    fn create_test_dm(id: &str, text: &str) -> DirectMessage {
        DirectMessage {
            id: id.to_string(),
            conversation_id: "test_conv".to_string(),
            sender_id: "user1".to_string(),
            recipient_id: "user2".to_string(),
            text: text.to_string(),
            created_at: Utc::now(),
            urls: vec![],
            media_urls: vec![],
            media_paths: Default::default(),
        }
    }

    fn create_test_grok_message(chat_id: &str, message: &str) -> GrokMessage {
        GrokMessage {
            chat_id: chat_id.to_string(),
            message: message.to_string(),
            sender: "user".to_string(),
            created_at: Utc::now(),
            grok_mode: Some("fun".to_string()),
        }
    }

    fn dm_archive_for_test(messages: Vec<DirectMessage>) -> DmArchive {
        DmArchive {
            conversations: messages
                .into_iter()
                .map(|message| DmConversation {
                    conversation_id: message.conversation_id.clone(),
                    messages: vec![message],
                })
                .collect(),
            groups: Default::default(),
        }
    }

    #[test]
    fn test_create_database() {
        let storage = Storage::open_memory().unwrap();
        let stats = storage.get_stats().unwrap();
        assert_eq!(stats.tweets_count, 0);
    }

    #[test]
    fn archive_transaction_rolls_back_earlier_collections_and_vectors() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_tweets(&[create_test_tweet("kept", "originalmarker")])?;
        storage.store_embedding("kept", "tweet", &[1.0, 0.0], None)?;
        storage.set_meta("import_probe", "original")?;
        let generation = storage.lexical_generation()?;
        let vector_generation = storage.get_embedding_generation("default")?;
        storage.connection().execute_batch(
            "CREATE TRIGGER reject_like BEFORE INSERT ON likes
             BEGIN SELECT RAISE(ABORT, 'injected late collection failure'); END;",
        )?;

        let result = storage.with_archive_transaction(|storage| {
            storage.set_meta("import_probe", "changed")?;
            storage.store_tweets(&[
                create_test_tweet("kept", "replacementmarker"),
                create_test_tweet("new", "additionmarker"),
            ])?;
            storage.store_followers(&[Follower {
                account_id: "new-follower".into(),
                user_link: None,
            }])?;
            storage.store_likes(&[create_test_like("like", Some("rejectedmarker"))])?;
            Ok(())
        });
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("injected late collection failure")
        );
        assert_eq!(
            storage.get_meta("import_probe")?.as_deref(),
            Some("original")
        );
        assert_eq!(
            storage.get_tweet("kept")?.unwrap().full_text,
            "originalmarker"
        );
        assert!(storage.get_tweet("new")?.is_none());
        assert_eq!(storage.get_stats()?.followers_count, 0);
        assert_eq!(storage.search_tweets("originalmarker", 10)?.len(), 1);
        assert!(storage.search_tweets("replacementmarker", 10)?.is_empty());
        assert_eq!(storage.lexical_generation()?, generation);
        assert_eq!(
            storage.get_embedding_generation("default")?,
            vector_generation
        );
        assert_eq!(
            storage.get_embedding("kept", "tweet")?,
            Some(vec![1.0, 0.0])
        );

        // A failed import releases its writer lock and leaves the connection usable.
        storage.with_archive_transaction(|storage| {
            storage.store_tweets(&[create_test_tweet("new", "committedmarker")])?;
            Ok(())
        })?;
        assert_eq!(storage.search_tweets("committedmarker", 10)?.len(), 1);
        assert_ne!(storage.lexical_generation()?, generation);
        Ok(())
    }

    #[test]
    fn archive_transaction_rolls_back_on_unwind() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let generation = storage.ensure_lexical_generation()?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: Result<()> = storage.with_archive_transaction(|storage| {
                storage.store_tweets(&[create_test_tweet("uncommitted", "panicmarker")])?;
                panic!("injected import panic");
            });
        }));
        assert!(result.is_err());
        assert_eq!(storage.get_stats()?.tweets_count, 0);
        assert_eq!(
            storage.lexical_generation()?.as_deref(),
            Some(generation.as_str())
        );
        assert!(storage.connection().is_autocommit());
        Ok(())
    }

    #[test]
    fn embedding_pages_visit_each_typed_document_once() -> Result<()> {
        let storage = Storage::open_memory()?;
        storage.conn.execute_batch(
            "WITH RECURSIVE ids(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM ids WHERE n<1000)
             INSERT INTO likes(rowid,tweet_id,full_text)
             SELECT n,CAST(n AS TEXT),'liked' FROM ids;
             INSERT INTO likes(rowid,tweet_id,full_text) VALUES (9223372036854775807,'last','end');
             INSERT INTO likes(tweet_id,full_text) VALUES ('missing',NULL),('empty','');
             INSERT INTO bookmarks(tweet_id,full_text) VALUES ('1','saved'),('ignored',NULL);
             INSERT INTO grok_messages(chat_id,message,sender,created_at)
             VALUES ('c_1','answer','user_2','1970-01-01T00:00:01.000000123Z');",
        )?;
        let mut documents = storage.embedding_documents();
        let mut seen = HashSet::new();
        let mut sizes = Vec::new();
        while let Some(batch) = documents.next_batch()? {
            sizes.push(batch.len());
            for (id, text, kind) in batch {
                assert!(seen.insert((id, text, kind)));
            }
        }
        assert_eq!(sizes, [1000, 1, 1, 1]);
        assert_eq!(
            i64::try_from(seen.len())?,
            storage.embeddable_document_count()?
        );
        assert!(seen.contains(&("last".into(), "end".into(), "like")));
        assert!(seen.contains(&("bm_1".into(), "saved".into(), "bookmark")));
        assert!(seen.contains(&("c_1_1_123_user%5F2".into(), "answer".into(), "grok")));
        assert!(documents.next_batch()?.is_none());
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn complete_embedding_certificates_require_full_scans_and_unchanged_inputs() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut tweet = create_test_tweet("shared", "Original outer body");
        tweet.referenced_tweets.push(TweetReference {
            kind: crate::model::TweetReferenceKind::Quote,
            id: "quoted".into(),
            full_text: Some("orbital telescope".into()),
            created_at: None,
            author: None,
            urls: Vec::new(),
            media: Vec::new(),
        });
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        storage.store_likes(&[create_test_like("shared", Some("A separate liked status"))])?;
        let slot = "fast";
        let model = "certificate-test-model";
        let dimensions = 2;

        // Visiting the tweet page leaves the like page unread. The unfinished
        // pass cannot create a certificate or publish any of its private rows.
        let stage = storage.stage_embedding_slot(slot, false)?;
        let mut documents = storage.embedding_documents();
        let first = documents.next_batch()?.unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].2, "tweet");
        stage.storage().store_embedding_with_model("shared", "tweet", &[1.0, 0.0], None, slot)?;
        assert!(stage.finish_scan(documents, dimensions).is_err());
        assert_eq!(storage.embedding_count_for_model(slot)?, 0);
        assert!(storage.reusable_embedding_slot(slot, model, dimensions, None)?.is_none());

        // Legacy publication without a completed scan remains usable as vector
        // data, but does not attest that every source document was processed.
        let stage = storage.stage_embedding_slot(slot, false)?;
        stage.storage().store_embedding_with_model("shared", "tweet", &[1.0, 0.0], None, slot)?;
        storage.publish_embedding_slot(stage, slot, model)?;
        assert!(storage.reusable_embedding_slot(slot, model, dimensions, None)?.is_none());

        let stage = storage.stage_embedding_slot(slot, true)?;
        let mut documents = storage.embedding_documents();
        while let Some(batch) = documents.next_batch()? {
            for (id, _, kind) in batch {
                stage.storage().store_embedding_with_model(&id, kind, &[1.0, 0.0], None, slot)?;
                stage.record_documents(&[(&id, kind, false)])?;
            }
        }
        let stage = stage.finish_scan(documents, dimensions)?;
        storage.publish_embedding_slot(stage, slot, model)?;
        let complete = storage.reusable_embedding_slot(slot, model, dimensions, None)?.unwrap();
        assert_eq!(complete.vectors, 2, "tweet and like retain their typed identities");
        let generation = storage.get_embedding_generation(slot)?;
        assert!(storage.reusable_embedding_slot(slot, "different-model", dimensions, None)?.is_none());
        assert!(storage.reusable_embedding_slot(slot, model, dimensions + 1, None)?.is_none());

        let source = storage.lexical_generation()?;
        tweet.favorite_count += 1;
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        assert_ne!(storage.lexical_generation()?, source);
        let refreshed = storage.reusable_embedding_slot(slot, model, dimensions, None)?.unwrap();
        assert_eq!(refreshed.inputs, complete.inputs);
        assert_eq!(refreshed.source, complete.source);
        assert_eq!(storage.get_embedding_generation(slot)?, generation);

        // Completing a reused job installs its cache once. Cancellation prevents
        // both completion and installation even when the pass is still current.
        let submission = storage.submit_embedding_jobs("archive", &[slot], 2)?;
        let id = submission.job_ids[0];
        assert!(storage.claim_embedding_job(id, 2, &submission.archive_id)?);
        let proof = storage.reusable_embedding_slot(slot, model, dimensions, Some(id))?.unwrap();
        let mut installed = false;
        storage.complete_reused_embedding_job(slot, id, &proof, || {
            installed = true;
            Ok(())
        })?;
        assert!(installed);
        let job = storage.get_embedding_job(id)?.unwrap();
        assert_eq!(job.status, EmbeddingJobStatus::Completed);
        assert_eq!((job.completed_docs, job.total_docs), (2, 2));
        storage.complete_reused_embedding_job(slot, id, &proof, || {
            panic!("completed job installed its cache twice")
        })?;
        let cancelled = storage.submit_embedding_jobs("archive", &[slot], 2)?;
        let id = cancelled.job_ids[0];
        assert!(storage.claim_embedding_job(id, 2, &cancelled.archive_id)?);
        assert_eq!(storage.cancel_archive_embedding_jobs(Some(slot))?, 1);
        assert!(storage.reusable_embedding_slot(slot, model, dimensions, Some(id))?.is_none());
        storage.complete_reused_embedding_job(slot, id, &proof, || {
            panic!("cancelled job installed its cache")
        })?;
        assert_eq!(storage.get_embedding_job(id)?.unwrap().status, EmbeddingJobStatus::Failed);
        assert_eq!(storage.get_embedding_generation(slot)?, generation);

        // Legacy/raw writers can preserve every generation token and byte count.
        // The full reference body still participates in the input fingerprint.
        let source = storage.lexical_generation()?;
        let reference_bytes: i64 = storage.conn.query_row(
            "SELECT length(referenced_tweets_json) FROM tweets WHERE id = 'shared'",
            [], |row| row.get(0),
        )?;
        storage.conn.execute(
            "UPDATE tweets SET referenced_tweets_json = replace(referenced_tweets_json, 'orbital', 'optical')
             WHERE id = 'shared'", [],
        )?;
        let edited_bytes: i64 = storage.conn.query_row(
            "SELECT length(referenced_tweets_json) FROM tweets WHERE id = 'shared'",
            [], |row| row.get(0),
        )?;
        assert_eq!(edited_bytes, reference_bytes);
        assert_eq!(storage.lexical_generation()?, source);
        assert_eq!(storage.get_embedding_generation(slot)?, generation);
        assert_eq!(storage.embedding_count_for_model(slot)?, 2);
        assert!(storage.get_tweet("shared")?.unwrap().searchable_text().contains("optical"));
        assert!(storage.reusable_embedding_slot(slot, model, dimensions, None)?.is_none());
        Ok(())
    }

    #[test]
    fn lexical_generation_ignores_empty_batches_and_embedding_work() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let generation = storage.ensure_lexical_generation()?;
        storage.store_tweets(&[])?;
        storage.store_likes(&[])?;
        storage.store_dm_conversations(&[])?;
        storage.store_grok_messages(&[])?;
        storage.store_bookmarks(&[])?;
        storage.store_embedding("vector-only", "tweet", &[1.0, 0.0], None)?;
        storage.set_embedding_model("default", "hash-fnv1a-384")?;
        assert_eq!(
            storage.lexical_generation()?.as_deref(),
            Some(generation.as_str())
        );
        storage.store_bookmarks(&[Bookmark {
            tweet_id: "bookmarked".into(),
            full_text: Some("new searchable source".into()),
        }])?;
        assert_ne!(
            storage.lexical_generation()?.as_deref(),
            Some(generation.as_str())
        );
        Ok(())
    }

    #[test]
    fn sqlite_document_lookups_preserve_typed_identity_and_payload() -> Result<()> {
        use crate::search::DocLookup;

        let mut storage = Storage::open_memory()?;
        let mut tweet = create_test_tweet("shared", "tweet needle");
        tweet.hashtags.push("tag".into());
        tweet.in_reply_to_status_id = Some("parent".into());
        storage.store_tweets(&[tweet])?;
        storage.store_likes(&[
            create_test_like("shared", Some("like needle")),
            create_test_like("no-text", None),
        ])?;
        storage.store_bookmarks(&[Bookmark {
            tweet_id: "shared".into(),
            full_text: Some("bookmark needle".into()),
        }])?;
        storage.store_dm_conversations(&[DmConversation {
            conversation_id: "test_conv".into(),
            messages: vec![create_test_dm("dm1", "dm needle")],
        }])?;
        let mut grok = create_test_grok_message("chat_id", "grok needle");
        grok.sender = "user_name".into();
        storage.store_grok_messages(&[grok])?;

        let expected = storage.search_fts("needle", None, 10)?;
        assert_eq!(expected.len(), 5);
        for hit in expected {
            let kind = hit.result_type.to_string();
            let lookup = DocLookup::with_type(&hit.id, &kind);
            let actual = storage.get_search_results_by_ids(&[
                DocLookup::with_type("absent", &kind),
                lookup,
                lookup,
                DocLookup::with_type("no-text", "like"),
                DocLookup::new("shared"),
            ])?;
            assert!(actual[0].is_none());
            for hydrated in actual[1..3].iter().map(|r| r.as_ref().unwrap()) {
                assert_eq!(hydrated.id, hit.id);
                assert_eq!(hydrated.result_type, hit.result_type);
                assert_eq!(hydrated.text, hit.text);
                assert_eq!(hydrated.created_at, hit.created_at);
                assert_eq!(hydrated.metadata, hit.metadata);
            }
            assert!(actual[3].is_none());
            assert_eq!(actual[4].as_ref().unwrap().text, "tweet needle");
        }
        Ok(())
    }

    #[test]
    fn test_store_and_retrieve_tweets() {
        let mut storage = Storage::open_memory().unwrap();

        let tweets = vec![
            create_test_tweet("1", "First tweet about Rust"),
            create_test_tweet("2", "Second tweet about programming"),
        ];

        let count = storage.store_tweets(&tweets).unwrap();
        assert_eq!(count, 2);

        // Verify count
        let stats = storage.get_stats().unwrap();
        assert_eq!(stats.tweets_count, 2);

        // Retrieve by ID
        let tweet = storage.get_tweet("1").unwrap();
        assert!(tweet.is_some());
        let tweet = tweet.unwrap();
        assert_eq!(tweet.id, "1");
        assert_eq!(tweet.full_text, "First tweet about Rust");
    }

    #[test]
    fn test_get_tweet_not_found() {
        let storage = Storage::open_memory().unwrap();
        let tweet = storage.get_tweet("nonexistent").unwrap();
        assert!(tweet.is_none());
    }

    #[test]
    fn thread_lookup_reaches_deep_replies_and_terminates_on_cycles() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut tweets = Vec::new();
        for n in 0..150 {
            let mut tweet = create_test_tweet(&n.to_string(), "reply");
            tweet.in_reply_to_status_id = (n > 0).then(|| (n - 1).to_string());
            tweets.push(tweet);
        }
        let mut sibling = create_test_tweet("sibling", "other branch");
        sibling.in_reply_to_status_id = Some("0".into());
        tweets.push(sibling);
        let mut cycle_a = create_test_tweet("a", "cycle");
        cycle_a.in_reply_to_status_id = Some("b".into());
        let mut cycle_b = create_test_tweet("b", "cycle");
        cycle_b.in_reply_to_status_id = Some("a".into());
        tweets.extend([cycle_a, cycle_b]);
        storage.store_tweets(&tweets)?;
        let thread = storage.get_tweet_thread("149")?;
        assert_eq!(thread.len(), 151);
        assert!(thread.iter().any(|t| t.id == "sibling"));
        assert_eq!(storage.get_tweet_thread("a")?.len(), 2);
        assert!(storage.get_tweet_thread("missing")?.is_empty());
        Ok(())
    }

    #[test]
    fn thread_lookup_connects_archived_replies_through_an_absent_parent() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let first_date = DateTime::parse_from_rfc3339("2024-01-01T00:00:00Z")?.with_timezone(&Utc);
        let next_date = DateTime::parse_from_rfc3339("2024-01-02T00:00:00Z")?.with_timezone(&Utc);
        let external_parent = "9007199254740993";
        let left = "9007199254740994";
        let right = "9007199254740995";
        let followup = "9007199254740996";
        let tweets: Vec<_> = [
            (followup, Some(right), next_date),
            (right, Some(external_parent), first_date),
            (left, Some(external_parent), first_date),
            ("nearby-parent-reply", Some("9007199254740992"), first_date),
            ("root-null", None, first_date),
            ("root-empty", Some(""), first_date),
            ("self-reply", Some("self-reply"), first_date),
        ]
        .into_iter()
        .map(|(id, parent, created_at)| {
            let mut tweet = create_test_tweet(id, id);
            tweet.in_reply_to_status_id = parent.map(str::to_owned);
            tweet.created_at = created_at;
            tweet
        })
        .collect();
        storage.store_tweets(&tweets)?;

        // Every entry point reaches the same complete archived context. Ties
        // sort by the exact string ID, independent of insertion order.
        for anchor in [external_parent, left, right, followup] {
            let thread = storage.get_tweet_thread(anchor)?;
            let ids: Vec<_> = thread.iter().map(|tweet| tweet.id.as_str()).collect();
            assert_eq!(ids, [left, right, followup]);
        }
        for anchor in [
            "nearby-parent-reply",
            "root-null",
            "root-empty",
            "self-reply",
        ] {
            let thread = storage.get_tweet_thread(anchor)?;
            assert_eq!(thread.len(), 1);
            assert_eq!(thread[0].id, anchor);
        }
        // Missing roots can identify a thread without fabricating a tweet.
        // Blank IDs must not connect unrelated roots whose parent field is empty.
        for anchor in ["unknown", "", " ", "\t\n"] {
            assert!(storage.get_tweet_thread(anchor)?.is_empty());
        }
        Ok(())
    }

    #[test]
    fn test_get_tweet_thread() {
        let mut storage = Storage::open_memory().unwrap();

        let root_date = DateTime::parse_from_rfc3339("2024-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let reply_first_date = DateTime::parse_from_rfc3339("2024-01-01T00:01:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let reply_followup_date = DateTime::parse_from_rfc3339("2024-01-01T00:02:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let branch_date = DateTime::parse_from_rfc3339("2024-01-01T00:03:00Z")
            .unwrap()
            .with_timezone(&Utc);

        let root = Tweet {
            id: "1".to_string(),
            created_at: root_date,
            full_text: "Root tweet".to_string(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: None,
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec![],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
            referenced_tweets: vec![],
        };
        let reply = Tweet {
            id: "2".to_string(),
            created_at: reply_first_date,
            full_text: "Reply tweet".to_string(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: None,
            in_reply_to_status_id: Some("1".to_string()),
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec![],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
            referenced_tweets: vec![],
        };
        let reply2 = Tweet {
            id: "3".to_string(),
            created_at: reply_followup_date,
            full_text: "Reply to reply".to_string(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: None,
            in_reply_to_status_id: Some("2".to_string()),
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec![],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
            referenced_tweets: vec![],
        };
        let branch = Tweet {
            id: "4".to_string(),
            created_at: branch_date,
            full_text: "Branch reply".to_string(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: None,
            in_reply_to_status_id: Some("1".to_string()),
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec![],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
            referenced_tweets: vec![],
        };

        storage
            .store_tweets(&[root, reply, reply2, branch])
            .unwrap();

        let thread = storage.get_tweet_thread("3").unwrap();
        assert_eq!(thread.len(), 4);
        assert_eq!(thread[0].id, "1");
        assert_eq!(thread[1].id, "2");
        assert_eq!(thread[2].id, "3");
        assert_eq!(thread[3].id, "4");
    }

    #[test]
    fn test_store_and_search_tweets_fts() {
        let mut storage = Storage::open_memory().unwrap();

        let tweets = vec![
            create_test_tweet("1", "Rust programming is awesome"),
            create_test_tweet("2", "Python programming is also good"),
            create_test_tweet("3", "Hello world example"),
        ];

        storage.store_tweets(&tweets).unwrap();

        // Search for "programming"
        let results = storage.search_tweets("programming", 10).unwrap();
        assert_eq!(results.len(), 2);

        // Search for "rust"
        let results = storage.search_tweets("rust", 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "1");
    }

    #[test]
    fn test_store_likes() {
        let mut storage = Storage::open_memory().unwrap();

        let likes = vec![
            create_test_like("like1", Some("Great content")),
            create_test_like("like2", Some("Another liked tweet")),
            create_test_like("like3", None),
        ];

        let count = storage.store_likes(&likes).unwrap();
        assert_eq!(count, 3);

        let stats = storage.get_stats().unwrap();
        assert_eq!(stats.likes_count, 3);
    }

    #[test]
    fn test_search_likes_fts() {
        let mut storage = Storage::open_memory().unwrap();

        let likes = vec![
            create_test_like("like1", Some("Rust programming content")),
            create_test_like("like2", Some("Python content")),
        ];

        storage.store_likes(&likes).unwrap();

        let results = storage.search_likes("rust", 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].tweet_id, "like1");
    }

    #[test]
    fn test_store_likes_removes_stale_fts_entries() {
        let mut storage = Storage::open_memory().unwrap();

        let likes = vec![create_test_like("like1", Some("Rust content"))];
        storage.store_likes(&likes).unwrap();

        let results = storage.search_likes("rust", 10).unwrap();
        assert_eq!(results.len(), 1);

        let likes_updated = vec![create_test_like("like1", None)];
        storage.store_likes(&likes_updated).unwrap();

        let results = storage.search_likes("rust", 10).unwrap();
        assert_eq!(results.len(), 0);
    }

    #[test]
    fn incremental_statuses_keep_unchanged_rows_and_reindex_recovered_changes() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut tweet = create_test_tweet("shared", "originalneedle");
        tweet.in_reply_to_status_id = Some("parent".into());
        let second = create_test_tweet("second", "secondneedle");
        let batch = |first: Tweet| TweetArchive {
            tweets: vec![first, second.clone()],
            ..TweetArchive::default()
        };
        assert_eq!(storage.store_changed_tweet_archive(batch(tweet.clone()))?.len(), 2);
        let like = create_test_like("shared", Some("savedneedle"));
        let bookmark = Bookmark {
            tweet_id: "shared".into(),
            full_text: Some("originalneedle".into()),
        };
        storage.store_changed_like_archive(&mut vec![like.clone()])?;
        storage.store_changed_bookmarks(&mut vec![bookmark.clone()])?;
        storage.store_embedding("shared", "tweet", &[1.0, 0.0], None)?;
        storage.store_embedding("shared", "like", &[0.0, 1.0], None)?;
        let generation = storage.ensure_lexical_generation()?;
        let before = storage.connection().total_changes();
        // A sparse export can normalize to exactly the same archived records.
        let mut partial = tweet.clone();
        partial.in_reply_to_status_id = None;
        let mut likes = vec![Like {
            tweet_id: "shared".into(), full_text: None, expanded_url: None,
        }];
        let mut bookmarks = vec![bookmark];
        assert!(storage.store_changed_tweet_archive(batch(partial.clone()))?.is_empty());
        assert_eq!(storage.store_changed_like_archive(&mut likes)?, 0);
        assert_eq!(storage.store_changed_bookmarks(&mut bookmarks)?, 0);
        assert!(likes.is_empty() && bookmarks.is_empty());
        assert_eq!(before, storage.connection().total_changes());
        assert_eq!(storage.lexical_generation()?.as_ref(), Some(&generation));

        // Engagement changes the lexical payload but leaves vector inputs alone.
        partial.favorite_count += 1;
        let changed = storage.store_changed_tweet_archive(batch(partial))?;
        assert_eq!(changed.len(), 1);
        assert_eq!(changed[0].in_reply_to_status_id, tweet.in_reply_to_status_id);
        assert_ne!(storage.ensure_lexical_generation()?, generation);
        assert_eq!(storage.embedding_count()?, 2);

        tweet.full_text = "replacementneedle".into();
        let changed = storage.store_changed_tweet_archive(batch(tweet.clone()))?;
        assert_eq!(changed, [tweet]);
        let mut bookmarks = storage.changed_bookmark_texts()?;
        assert_eq!(storage.store_changed_bookmarks(&mut bookmarks)?, 1);
        assert_eq!(storage.search_bookmarks("replacementneedle", 10)?.len(), 1);
        assert!(storage.search_bookmarks("originalneedle", 10)?.is_empty());
        assert!(storage.search_tweets("originalneedle", 10)?.is_empty());
        assert_eq!(storage.search_tweets("secondneedle", 10)?.len(), 1);
        assert_eq!(storage.get_embedding("shared", "tweet")?, None);
        assert!(storage.get_embedding("shared", "like")?.is_some());
        Ok(())
    }

    #[test]
    fn like_archive_retains_sparse_fields_and_vector_generations() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let original = create_test_like("saved", Some("retainedneedle"));
        storage.store_likes(std::slice::from_ref(&original))?;
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            storage.store_embedding_with_model("saved", "like", &[1.0, 0.0], None, slot)?;
        }
        let generations = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<Vec<_>>>()?;
        let source_generation =
            Storage::embedding_source_id(&storage.ensure_lexical_generation()?).to_owned();

        // Missing and empty archive fields both mean that this export lacks
        // the value; neither is affirmative evidence to discard older text.
        for sparse in [None, Some("")] {
            let mut incoming = [Like {
                tweet_id: original.tweet_id.clone(),
                full_text: sparse.map(str::to_owned),
                expanded_url: sparse.map(str::to_owned),
            }];
            assert_eq!(storage.store_like_archive(&mut incoming)?, 1);
            assert_eq!(incoming[0].full_text, original.full_text);
            assert_eq!(incoming[0].expanded_url, original.expanded_url);
            assert_eq!(
                Storage::embedding_source_id(&storage.ensure_lexical_generation()?),
                source_generation.as_str()
            );
            let found = storage.search_likes("retainedneedle", 10)?;
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].expanded_url, original.expanded_url);
            for (slot, generation) in slots.iter().zip(&generations) {
                assert_eq!(storage.embedding_count_for_model(slot)?, 1);
                assert_eq!(&storage.get_embedding_generation(slot)?, generation);
            }
        }

        let mut unavailable = [Like {
            tweet_id: "never-observed".into(),
            full_text: None,
            expanded_url: None,
        }];
        storage.store_like_archive(&mut unavailable)?;
        assert!(unavailable[0].full_text.is_none());
        assert!(unavailable[0].expanded_url.is_none());
        assert_eq!(storage.store_like_archive(&mut [])?, 0);
        assert_eq!(storage.get_all_likes(None)?.len(), 2);
        Ok(())
    }

    #[test]
    fn like_archive_replaces_nonempty_fields_and_only_invalidates_changed_text() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_likes(&[create_test_like("shared", Some("originalneedle"))])?;
        storage.store_tweets(&[create_test_tweet("shared", "independent tweet")])?;
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            for kind in ["like", "tweet"] {
                storage.store_embedding_with_model("shared", kind, &[1.0, 0.0], None, slot)?;
            }
        }
        let generations = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<Vec<_>>>()?;
        let mut incoming = [Like {
            tweet_id: "shared".into(),
            full_text: None,
            expanded_url: Some("https://x.com/example/status/shared".into()),
        }];
        storage.store_like_archive(&mut incoming)?;
        assert_eq!(incoming[0].full_text.as_deref(), Some("originalneedle"));
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_eq!(storage.embedding_count_for_model(slot)?, 2);
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
        }

        incoming[0].full_text = Some("replacementneedle".into());
        incoming[0].expanded_url = None;
        storage.store_like_archive(&mut incoming)?;
        assert_eq!(
            incoming[0].expanded_url.as_deref(),
            Some("https://x.com/example/status/shared")
        );
        assert!(storage.search_likes("originalneedle", 10)?.is_empty());
        assert_eq!(storage.search_likes("replacementneedle", 10)?.len(), 1);
        for (slot, generation) in slots.iter().zip(&generations) {
            let vectors = storage.load_all_embeddings_filtered(Some(slot))?;
            assert_eq!(vectors.len(), 1);
            assert_eq!(vectors[0].0, "shared");
            assert_eq!(vectors[0].1, "tweet");
            assert_ne!(&storage.get_embedding_generation(slot)?, generation);
        }
        Ok(())
    }

    #[test]
    fn failed_like_archive_write_preserves_inputs_records_and_vectors() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_likes(&[create_test_like("saved", Some("retainedneedle"))])?;
        storage.store_embedding("saved", "like", &[1.0, 0.0], None)?;
        let vector_generation = storage.get_embedding_generation("default")?;
        let lexical_generation = storage.lexical_generation()?;
        storage.connection().execute_batch(
            "CREATE TRIGGER reject_like BEFORE INSERT ON likes
             WHEN NEW.tweet_id = 'rejected'
             BEGIN SELECT RAISE(ABORT, 'test like write failure'); END;",
        )?;
        let mut incoming = [
            Like {
                tweet_id: "saved".into(),
                full_text: Some("replacementneedle".into()),
                expanded_url: None,
            },
            create_test_like("rejected", Some("blockedneedle")),
        ];
        assert!(storage.store_like_archive(&mut incoming).is_err());
        assert!(incoming[0].expanded_url.is_none());
        assert_eq!(storage.get_all_likes(None)?.len(), 1);
        assert_eq!(storage.search_likes("retainedneedle", 10)?.len(), 1);
        assert!(storage.search_likes("replacementneedle", 10)?.is_empty());
        assert_eq!(storage.embedding_count_for_model("default")?, 1);
        assert_eq!(
            storage.get_embedding_generation("default")?,
            vector_generation
        );
        assert_eq!(storage.lexical_generation()?, lexical_generation);
        Ok(())
    }

    #[test]
    fn nullable_legacy_arrays_survive_tweet_lookups_and_dm_search() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let parent = create_test_tweet("old", "legacyword");
        let mut child = create_test_tweet("reply", "replyword");
        child.in_reply_to_status_id = Some(parent.id.clone());
        storage.store_tweets(&[parent, child])?;
        storage.store_dm_conversations(&[DmConversation {
            conversation_id: "test_conv".into(),
            messages: vec![create_test_dm("message", "legacyword")],
        }])?;
        storage.conn.execute_batch(
            "UPDATE tweets SET hashtags_json = NULL, mentions_json = NULL,
                 urls_json = NULL, media_json = NULL, created_at = 'invalid' WHERE id = 'old';
             UPDATE tweets SET hashtags_json = '[\"valid\"]', media_json = 'malformed' WHERE id = 'reply';
             UPDATE direct_messages SET urls_json = NULL, media_urls_json = NULL;",
        )?;
        let assert_old = |tweet: &Tweet| {
            assert_eq!(tweet.id, "old");
            assert_eq!(tweet.created_at, epoch_utc());
            assert!(tweet.hashtags.is_empty() && tweet.user_mentions.is_empty());
            assert!(tweet.urls.is_empty() && tweet.media.is_empty());
        };
        assert_old(&storage.get_tweet("old")?.unwrap());
        assert_old(&storage.search_tweets("legacyword", 5)?[0]);
        assert_old(&storage.get_tweet_with_replies("old")?[0]);
        let thread = storage.get_tweet_thread("reply")?;
        assert_old(thread.iter().find(|tweet| tweet.id == "old").unwrap());
        let replies = storage.get_tweet_replies("old")?;
        assert_eq!(replies[0].hashtags, ["valid"]);
        assert!(replies[0].media.is_empty());
        let messages = storage.search_dms("legacyword", 5)?;
        assert_eq!(messages[0].id, "message");
        assert!(messages[0].urls.is_empty() && messages[0].media_urls.is_empty());

        // A SQL BLOB is still a type error, distinct from missing or malformed JSON text.
        storage
            .conn
            .execute("UPDATE tweets SET urls_json = X'00' WHERE id = 'old'", [])?;
        assert!(storage.get_tweet("old").is_err());
        Ok(())
    }

    #[test]
    fn test_store_dm_conversations() {
        let mut storage = Storage::open_memory().unwrap();

        let conversations = vec![
            DmConversation {
                conversation_id: "conv1".to_string(),
                messages: vec![
                    create_test_dm("dm1", "Hello!"),
                    create_test_dm("dm2", "Hi there!"),
                ],
            },
            DmConversation {
                conversation_id: "conv2".to_string(),
                messages: vec![create_test_dm("dm3", "Another conversation")],
            },
        ];

        let count = storage.store_dm_conversations(&conversations).unwrap();
        assert_eq!(count, 3); // Total messages

        let stats = storage.get_stats().unwrap();
        assert_eq!(stats.dm_conversations_count, 2);
        assert_eq!(stats.dms_count, 3);
    }

    #[test]
    fn dm_reimports_preserve_metadata_for_the_same_revision() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut rich = create_test_dm("overlap", "original");
        rich.urls.push(TweetUrl {
            url: "short".into(),
            expanded_url: Some("destination".into()),
            display_url: None,
        });
        rich.media_urls.push("photo".into());
        let conversation = |message: DirectMessage| DmConversation {
            conversation_id: message.conversation_id.clone(),
            messages: vec![message],
        };
        storage.store_dm_conversations(&[conversation(rich.clone())])?;
        storage.store_embedding("overlap", "dm", &[0.5], None)?;
        let mut sparse = rich.clone();
        sparse.recipient_id = "group".into();
        sparse.urls[0].expanded_url = None;
        sparse.urls[0].display_url = Some("label".into());
        sparse.media_urls = vec!["clip".into()];
        for _ in 0..2 {
            let mut incoming = DmArchive {
                conversations: vec![conversation(sparse.clone())],
                groups: Default::default(),
            };
            storage.store_dm_archive_for_index(&mut incoming)?;
            let indexed = &incoming.conversations[0].messages[0];
            assert_eq!(indexed.recipient_id, "user2");
            let hits = storage.search_dms("original", 10)?;
            assert_eq!(hits.len(), 1);
            let persisted = &storage.get_all_dms(None)?[0];
            assert_eq!(persisted.recipient_id, indexed.recipient_id);
            assert_eq!(persisted.media_urls, ["clip", "photo"]);
            assert_eq!(persisted.urls.len(), 1);
            assert_eq!(persisted.urls[0].display_url.as_deref(), Some("label"));
            assert_eq!(
                persisted.urls[0].expanded_url.as_deref(),
                Some("destination")
            );
            assert_eq!(
                storage.get_dm_conversation_summaries(None)?[0].participant_ids,
                ["user1", "user2"]
            );
            assert_eq!(storage.get_embedding("overlap", "dm")?, Some(vec![0.5]));
        }

        // An ID moved to a different room cannot carry the previous recipient or attachments.
        sparse.conversation_id = "other-room".into();
        sparse.urls.clear();
        sparse.media_urls.clear();
        storage.store_dm_conversations(&[conversation(sparse.clone())])?;
        let moved = &storage.get_all_dms(None)?[0];
        assert_eq!(moved.recipient_id, "group");
        assert!(moved.urls.is_empty() && moved.media_urls.is_empty());

        // A later edit, including an empty body, still replaces both FTS and vectors.
        let mut with_media = sparse.clone();
        with_media.media_urls.push("attachment".into());
        sparse.text.clear();
        storage.store_dm_conversations(&[conversation(with_media), conversation(sparse)])?;
        assert!(storage.get_all_dms(None)?[0].media_urls.is_empty());
        assert!(storage.search_dms("original", 10)?.is_empty());
        assert!(storage.get_embedding("overlap", "dm")?.is_none());
        Ok(())
    }

    #[test]
    fn sparse_conversation_archives_preserve_bodies_vectors_and_index_rows() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut dm = create_test_dm("saved-dm", "dmrecoverneedle 🐦");
        dm.urls.push(TweetUrl {
            url: "short".into(),
            expanded_url: Some("destination".into()),
            display_url: None,
        });
        dm.media_urls.push("photo".into());
        let mut grok = create_test_grok_message("chat_with_underscores", "grokrecoverneedle 🐦");
        grok.created_at = epoch_utc() + Duration::nanoseconds(123_456_789);
        let grok_id = grok.search_document_id();
        storage.store_dm_archive(&dm_archive_for_test(vec![dm.clone()]))?;
        storage.store_grok_messages(std::slice::from_ref(&grok))?;
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            storage.store_embedding_with_model(&dm.id, "dm", &[1.0, 0.0], None, slot)?;
            storage.store_embedding_with_model(&grok_id, "grok", &[0.0, 1.0], None, slot)?;
        }
        let generations = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<Vec<_>>>()?;
        let source_generation =
            Storage::embedding_source_id(&storage.ensure_lexical_generation()?).to_owned();
        let row_ids = |storage: &Storage| -> Result<(i64, i64)> {
            Ok(storage.connection().query_row(
                "SELECT (SELECT rowid FROM direct_messages WHERE id = 'saved-dm'),
                        (SELECT rowid FROM grok_messages WHERE chat_id = 'chat_with_underscores')",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?)
        };
        let original_row_ids = row_ids(&storage)?;
        let directory = tempfile::tempdir()?;
        let engine = crate::search::SearchEngine::open(directory.path())?;
        let mut writer = engine.writer(15_000_000)?;

        for mode in [None, Some("")] {
            let mut sparse_dm = dm.clone();
            sparse_dm.text.clear();
            sparse_dm.recipient_id = "group".into();
            sparse_dm.urls[0].expanded_url = None;
            sparse_dm.urls[0].display_url = Some("label".into());
            sparse_dm.media_urls.clear();
            let mut incoming_dm = dm_archive_for_test(vec![sparse_dm]);
            // The immutable archive API must recover the persisted body too.
            storage.store_dm_archive(&incoming_dm)?;
            assert_eq!(storage.store_dm_archive_for_index(&mut incoming_dm)?, 1);
            let recovered_dm = &incoming_dm.conversations[0].messages[0];
            assert_eq!(recovered_dm.text, dm.text);
            assert_eq!(recovered_dm.recipient_id, dm.recipient_id);
            assert_eq!(recovered_dm.media_urls, dm.media_urls);
            assert_eq!(recovered_dm.urls[0].expanded_url, dm.urls[0].expanded_url);
            assert_eq!(recovered_dm.urls[0].display_url.as_deref(), Some("label"));
            assert_eq!(
                serde_json::to_value(&storage.get_all_dms(None)?[0])?,
                serde_json::to_value(recovered_dm)?
            );

            let mut incoming_grok = [grok.clone()];
            incoming_grok[0].message.clear();
            incoming_grok[0].grok_mode = mode.map(str::to_owned);
            assert_eq!(storage.store_grok_archive(&mut incoming_grok)?, 1);
            assert_eq!(incoming_grok[0].message, grok.message);
            assert_eq!(incoming_grok[0].grok_mode, grok.grok_mode);
            assert_eq!(storage.search_dms("dmrecoverneedle", 10)?.len(), 1);
            assert_eq!(storage.search_grok("grokrecoverneedle", 10)?.len(), 1);
            assert_eq!(row_ids(&storage)?, original_row_ids);
            assert_eq!(
                Storage::embedding_source_id(&storage.ensure_lexical_generation()?),
                source_generation
            );

            // Incremental Tantivy writes consume the returned recovered rows.
            engine.index_dms(&mut writer, &incoming_dm.conversations)?;
            engine.index_grok_messages(&mut writer, &incoming_grok)?;
            engine.commit_for_storage(&mut writer, &storage)?;
            let dm_hits = engine.search("dmrecoverneedle", None, 10)?;
            assert_eq!(dm_hits.len(), 1);
            assert_eq!(dm_hits[0].text, dm.searchable_text().into_owned());
            assert_eq!(dm_hits[0].metadata["recipient_id"], dm.recipient_id);
            let grok_hits = engine.search("grokrecoverneedle", None, 10)?;
            assert_eq!(grok_hits.len(), 1);
            assert_eq!(grok_hits[0].id, grok_id);
            assert_eq!(grok_hits[0].text, grok.message);
            assert_eq!(
                grok_hits[0].metadata["grok_mode"],
                serde_json::to_value(&grok.grok_mode)?
            );
            for (slot, generation) in slots.iter().zip(&generations) {
                assert_eq!(storage.embedding_count_for_model(slot)?, 2);
                assert_eq!(&storage.get_embedding_generation(slot)?, generation);
            }
        }
        assert_eq!(storage.store_grok_archive(&mut [])?, 0);
        assert_eq!(
            storage.store_dm_archive_for_index(&mut dm_archive_for_test(vec![]))?,
            0
        );
        Ok(())
    }

    #[test]
    fn sparse_conversation_archives_replace_real_edits_and_honor_raw_clears() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut dm = create_test_dm("shared", "originaldmneedle");
        dm.media_urls.push("original attachment".into());
        let grok = create_test_grok_message("chat", "originalgrokneedle");
        let grok_id = grok.search_document_id();
        storage.store_dm_archive(&dm_archive_for_test(vec![dm.clone()]))?;
        storage.store_grok_messages(std::slice::from_ref(&grok))?;
        storage.store_likes(&[create_test_like(&dm.id, Some("independent like"))])?;
        storage.store_tweets(&[create_test_tweet(&grok_id, "independent tweet")])?;
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            for (id, kind) in [
                (&dm.id, "dm"),
                (&dm.id, "like"),
                (&grok_id, "grok"),
                (&grok_id, "tweet"),
            ] {
                storage.store_embedding_with_model(id, kind, &[1.0, 0.0], None, slot)?;
            }
        }
        let generations = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<Vec<_>>>()?;
        let original_source = storage.ensure_lexical_generation()?;
        let mut replacement_dm = dm.clone();
        replacement_dm.text = "replacementdmneedle".into();
        replacement_dm.recipient_id = "group".into();
        replacement_dm.media_urls.clear();
        let mut incoming_dm = dm_archive_for_test(vec![replacement_dm]);
        let mut incoming_grok = [grok.clone()];
        incoming_grok[0].message = "replacementgrokneedle".into();
        incoming_grok[0].grok_mode = None;
        storage.store_dm_archive_for_index(&mut incoming_dm)?;
        storage.store_grok_archive(&mut incoming_grok)?;
        assert_eq!(
            incoming_dm.conversations[0].messages[0].recipient_id,
            "group"
        );
        assert!(
            incoming_dm.conversations[0].messages[0]
                .media_urls
                .is_empty()
        );
        assert!(incoming_grok[0].grok_mode.is_none());
        assert!(storage.search_dms("originaldmneedle", 10)?.is_empty());
        assert!(storage.search_grok("originalgrokneedle", 10)?.is_empty());
        assert_eq!(storage.search_dms("replacementdmneedle", 10)?.len(), 1);
        assert_eq!(storage.search_grok("replacementgrokneedle", 10)?.len(), 1);
        assert_ne!(
            Storage::embedding_source_id(&storage.ensure_lexical_generation()?),
            Storage::embedding_source_id(&original_source)
        );
        for (slot, generation) in slots.iter().zip(generations) {
            let remaining = storage.load_all_embeddings_filtered(Some(slot))?;
            assert_eq!(remaining.len(), 2);
            assert!(
                remaining
                    .iter()
                    .any(|(id, kind, _)| id == &dm.id && kind == "like")
            );
            assert!(
                remaining
                    .iter()
                    .any(|(id, kind, _)| id == &grok_id && kind == "tweet")
            );
            assert_ne!(storage.get_embedding_generation(slot)?, generation);
            storage.store_embedding_with_model(&dm.id, "dm", &[1.0, 0.0], None, slot)?;
            storage.store_embedding_with_model(&grok_id, "grok", &[1.0, 0.0], None, slot)?;
        }

        incoming_dm.conversations[0].messages[0].text.clear();
        incoming_grok[0].message.clear();
        storage.store_dm_conversations(&incoming_dm.conversations)?;
        storage.store_grok_messages(&incoming_grok)?;
        assert!(storage.get_all_dms(None)?[0].text.is_empty());
        assert!(storage.get_all_grok_messages(None)?[0].message.is_empty());
        assert!(storage.search_dms("replacementdmneedle", 10)?.is_empty());
        assert!(storage.search_grok("replacementgrokneedle", 10)?.is_empty());
        for slot in slots {
            assert_eq!(storage.embedding_count_for_model(slot)?, 2);
        }

        // A forced archive rebuild has no old record from which to recover.
        storage.store_dm_archive(&dm_archive_for_test(vec![dm]))?;
        storage.store_grok_messages(&[grok])?;
        storage.with_archive_transaction(|storage| {
            storage.clear_archive_for_rebuild()?;
            storage.store_dm_archive_for_index(&mut incoming_dm)?;
            storage.store_grok_archive(&mut incoming_grok)?;
            Ok(())
        })?;
        assert!(storage.get_all_dms(None)?[0].text.is_empty());
        assert!(storage.get_all_dms(None)?[0].media_urls.is_empty());
        assert!(storage.get_all_grok_messages(None)?[0].message.is_empty());
        assert!(storage.get_all_grok_messages(None)?[0].grok_mode.is_none());
        assert_eq!(storage.embedding_count()?, 0);
        Ok(())
    }

    #[test]
    fn sparse_conversation_archives_do_not_cross_identities() -> Result<()> {
        let mut original = create_test_dm("same-id", "privatebodyneedle");
        original.media_urls.push("private attachment".into());
        for conflict in 0..5 {
            let mut storage = Storage::open_memory()?;
            storage.store_dm_archive(&dm_archive_for_test(vec![original.clone()]))?;
            storage.store_embedding(&original.id, "dm", &[1.0, 0.0], None)?;
            let mut incoming = original.clone();
            incoming.text.clear();
            incoming.media_urls.clear();
            match conflict {
                0 => incoming.id = "another-id".into(),
                1 => incoming.conversation_id = "another-room".into(),
                2 => incoming.sender_id = "another-sender".into(),
                3 => incoming.recipient_id = "another-recipient".into(),
                _ => incoming.created_at += Duration::nanoseconds(1),
            }
            let expected = serde_json::to_value(&incoming)?;
            let mut archive = dm_archive_for_test(vec![incoming]);
            storage.store_dm_archive_for_index(&mut archive)?;
            let returned = &archive.conversations[0].messages[0];
            assert_eq!(serde_json::to_value(returned)?, expected);
            let persisted = storage.get_all_dms(None)?;
            let stored = persisted
                .iter()
                .find(|message| message.id == returned.id)
                .unwrap();
            assert_eq!(serde_json::to_value(stored)?, expected);
            assert_eq!(
                storage.search_dms("privatebodyneedle", 10)?.len(),
                usize::from(conflict == 0)
            );
            assert_eq!(storage.embedding_count()?, i64::from(conflict == 0));
            if conflict == 1 {
                let summaries = storage.get_dm_conversation_summaries(None)?;
                let old = summaries
                    .iter()
                    .find(|room| room.conversation_id == original.conversation_id)
                    .unwrap();
                assert_eq!(old.message_count, 0);
                assert!(old.participant_ids.is_empty());
                assert!(old.first_message_at.is_none() && old.last_message_at.is_none());
                let moved = summaries
                    .iter()
                    .find(|room| room.conversation_id == "another-room")
                    .unwrap();
                assert_eq!(moved.message_count, 1);
                assert_eq!(
                    moved.participant_ids,
                    [original.sender_id.as_str(), original.recipient_id.as_str()]
                );
            }
        }

        let mut storage = Storage::open_memory()?;
        let mut original = create_test_grok_message("chat_with_underscores", "privategrokneedle");
        original.created_at = epoch_utc() + Duration::nanoseconds(123_456_789);
        let original_id = original.search_document_id();
        storage.store_grok_messages(std::slice::from_ref(&original))?;
        storage.store_embedding(&original_id, "grok", &[1.0, 0.0], None)?;
        let mut incoming: Vec<_> = (0..3)
            .map(|conflict| {
                let mut message = original.clone();
                message.message.clear();
                message.grok_mode = None;
                match conflict {
                    0 => message.chat_id = "another_chat".into(),
                    1 => message.sender = "grok".into(),
                    _ => message.created_at += Duration::nanoseconds(1),
                }
                message
            })
            .collect();
        let expected = serde_json::to_value(&incoming)?;
        storage.store_grok_archive(&mut incoming)?;
        assert_eq!(serde_json::to_value(&incoming)?, expected);
        let persisted = storage.get_all_grok_messages(None)?;
        assert_eq!(persisted.len(), 4);
        for message in &incoming {
            let stored = persisted
                .iter()
                .find(|stored| stored.search_document_id() == message.search_document_id())
                .unwrap();
            assert!(stored.message.is_empty() && stored.grok_mode.is_none());
        }
        assert_eq!(storage.search_grok("privategrokneedle", 10)?.len(), 1);
        assert_eq!(
            storage.get_embedding(&original_id, "grok")?,
            Some(vec![1.0, 0.0])
        );
        Ok(())
    }

    #[test]
    fn sparse_conversation_archive_recovery_rolls_back_without_mutating_inputs() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut dm = create_test_dm("saved-dm", "retaineddmneedle");
        dm.media_urls.push("retained attachment".into());
        let edited_dm = create_test_dm("edited-dm", "beforeeditdmneedle");
        let grok = create_test_grok_message("saved-chat", "retainedgrokneedle");
        let edited_grok = create_test_grok_message("edited-chat", "beforeeditgrokneedle");
        storage.store_dm_archive(&dm_archive_for_test(vec![dm.clone(), edited_dm.clone()]))?;
        storage.store_grok_messages(&[grok.clone(), edited_grok.clone()])?;
        let grok_id = grok.search_document_id();
        let edited_grok_id = edited_grok.search_document_id();
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            for (id, kind) in [
                (&dm.id, "dm"),
                (&edited_dm.id, "dm"),
                (&grok_id, "grok"),
                (&edited_grok_id, "grok"),
            ] {
                storage.store_embedding_with_model(id, kind, &[1.0, 0.0], None, slot)?;
            }
        }
        let generations = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<Vec<_>>>()?;
        let vectors = slots
            .iter()
            .map(|slot| storage.load_all_embeddings_raw_filtered(Some(slot)))
            .collect::<Result<Vec<_>>>()?;
        let lexical = storage.lexical_generation()?;
        storage.connection().execute_batch(
            "CREATE TRIGGER reject_dm BEFORE INSERT ON direct_messages
             WHEN NEW.id = 'rejected'
             BEGIN SELECT RAISE(ABORT, 'test DM archive failure'); END;
             CREATE TRIGGER reject_grok BEFORE INSERT ON grok_messages
             WHEN NEW.chat_id = 'rejected'
             BEGIN SELECT RAISE(ABORT, 'test Grok archive failure'); END;",
        )?;
        let mut sparse_dm = dm.clone();
        sparse_dm.text.clear();
        sparse_dm.recipient_id = "group".into();
        sparse_dm.media_urls.clear();
        let mut replacement_dm = edited_dm.clone();
        replacement_dm.text = "changeddmneedle".into();
        let mut incoming_dm = dm_archive_for_test(vec![
            sparse_dm,
            replacement_dm,
            create_test_dm("rejected", "rejecteddmneedle"),
        ]);
        let expected_dm = serde_json::to_value(&incoming_dm)?;
        assert!(
            storage
                .store_dm_archive_for_index(&mut incoming_dm)
                .is_err()
        );
        assert_eq!(serde_json::to_value(&incoming_dm)?, expected_dm);
        assert_eq!(storage.get_all_dms(None)?.len(), 2);
        assert_eq!(
            serde_json::to_value(storage.search_dms("retaineddmneedle", 10)?)?,
            serde_json::to_value([dm])?
        );
        assert_eq!(storage.search_dms("beforeeditdmneedle", 10)?.len(), 1);
        assert!(storage.search_dms("changeddmneedle", 10)?.is_empty());
        assert!(storage.search_dms("rejecteddmneedle", 10)?.is_empty());

        let mut sparse_grok = grok.clone();
        sparse_grok.message.clear();
        sparse_grok.grok_mode = None;
        let mut replacement_grok = edited_grok;
        replacement_grok.message = "changedgrokneedle".into();
        let mut incoming_grok = [
            sparse_grok,
            replacement_grok,
            create_test_grok_message("rejected", "rejectedgrokneedle"),
        ];
        let expected_grok = serde_json::to_value(&incoming_grok)?;
        assert!(storage.store_grok_archive(&mut incoming_grok).is_err());
        assert_eq!(serde_json::to_value(&incoming_grok)?, expected_grok);
        assert_eq!(storage.get_all_grok_messages(None)?.len(), 2);
        assert_eq!(
            serde_json::to_value(storage.search_grok("retainedgrokneedle", 10)?)?,
            serde_json::to_value([grok])?
        );
        assert_eq!(storage.search_grok("beforeeditgrokneedle", 10)?.len(), 1);
        assert!(storage.search_grok("changedgrokneedle", 10)?.is_empty());
        assert!(storage.search_grok("rejectedgrokneedle", 10)?.is_empty());
        assert_eq!(storage.lexical_generation()?, lexical);
        for ((slot, generation), original_vectors) in slots.iter().zip(generations).zip(vectors) {
            assert_eq!(
                storage.load_all_embeddings_raw_filtered(Some(slot))?,
                original_vectors
            );
            assert_eq!(storage.get_embedding_generation(slot)?, generation);
        }
        Ok(())
    }

    #[test]
    fn dm_event_only_import_revises_search_scope_without_invalidating_vectors() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("archive.db");
        let mut writer = Storage::open(&path)?;
        writer.store_dm_conversations(&[DmConversation {
            conversation_id: "test_conv".into(),
            messages: vec![create_test_dm("retained", "searchmarker")],
        }])?;
        let mut generations = Vec::new();
        for slot in ["default", "fast", "quality"] {
            writer.store_embedding_with_model("retained", "dm", &[1.0, 0.0], None, slot)?;
            generations.push((slot, writer.get_embedding_generation(slot)?));
        }

        let reader = Storage::open(&path)?;
        let before = reader.ensure_lexical_generation()?;
        let previous_scope = reader
            .dm_search_scope(None, None, Some("event-member"))?
            .unwrap();
        assert!(previous_scope.message_ids.is_empty());
        assert!(
            previous_scope
                .search_fts(&reader, "searchmarker", 10)?
                .is_empty()
        );

        let archive = DmArchive {
            conversations: vec![DmConversation {
                conversation_id: "test_conv".into(),
                messages: vec![],
            }],
            groups: [(
                "test_conv".into(),
                DmGroupDetails {
                    latest_name: Some((epoch_utc(), "Named group".into())),
                    participant_ids: ["event-member".into()].into_iter().collect(),
                },
            )]
            .into_iter()
            .collect(),
        };
        assert_eq!(writer.store_dm_archive(&archive)?, 0);

        // CLI and REPL guards compare this full revision after collecting
        // their scope, so another connection's event-only import is visible.
        let after = reader.ensure_lexical_generation()?;
        assert_ne!(before, after);
        assert_eq!(
            Storage::embedding_source_id(&before),
            Storage::embedding_source_id(&after)
        );
        let current_scope = reader
            .dm_search_scope(None, None, Some("event-member"))?
            .unwrap();
        assert!(current_scope.message_ids.contains("retained"));
        let hits = current_scope.search_fts(&reader, "searchmarker", 10)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "retained");
        assert_eq!(
            reader.get_dm_conversation_summaries(None)?[0]
                .name
                .as_deref(),
            Some("Named group")
        );
        assert!(previous_scope.message_ids.is_empty());
        for (slot, generation) in generations {
            assert_eq!(reader.get_embedding_generation(slot)?, generation);
            assert_eq!(
                reader.load_all_embeddings_filtered(Some(slot))?,
                [("retained".into(), "dm".into(), vec![1.0, 0.0])]
            );
        }
        Ok(())
    }

    #[test]
    fn dm_event_only_reimports_only_revise_changed_metadata() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let initial = storage.ensure_lexical_generation()?;
        let mut archive = DmArchive {
            conversations: vec![DmConversation {
                conversation_id: "empty-room".into(),
                messages: vec![],
            }],
            groups: Default::default(),
        };
        assert_eq!(storage.store_dm_archive(&archive)?, 0);
        let created = storage.ensure_lexical_generation()?;
        assert_ne!(initial, created);
        assert_eq!(
            Storage::embedding_source_id(&initial),
            Storage::embedding_source_id(&created)
        );
        storage.store_dm_archive(&archive)?;
        assert_eq!(storage.ensure_lexical_generation()?, created);

        archive.groups.insert(
            "empty-room".into(),
            DmGroupDetails {
                latest_name: Some((epoch_utc() + Duration::days(2), "Current name".into())),
                participant_ids: ["alice".into(), "bob".into()].into_iter().collect(),
            },
        );
        storage.store_dm_archive(&archive)?;
        let named = storage.ensure_lexical_generation()?;
        assert_ne!(created, named);
        storage.store_dm_archive(&archive)?;
        assert_eq!(storage.ensure_lexical_generation()?, named);

        // Older/subset events merge to exactly the already stored metadata.
        let details = archive.groups.get_mut("empty-room").unwrap();
        details.latest_name = Some((epoch_utc(), "Old name".into()));
        details.participant_ids.remove("bob");
        storage.store_dm_archive(&archive)?;
        assert_eq!(storage.ensure_lexical_generation()?, named);
        let summary = &storage.get_dm_conversation_summaries(None)?[0];
        assert_eq!(summary.name.as_deref(), Some("Current name"));
        assert_eq!(summary.participant_ids, ["alice", "bob"]);

        archive.groups.get_mut("empty-room").unwrap().latest_name =
            Some((epoch_utc() + Duration::days(3), "Renamed group".into()));
        storage.store_dm_archive(&archive)?;
        let renamed = storage.ensure_lexical_generation()?;
        assert_ne!(named, renamed);
        assert_eq!(
            Storage::embedding_source_id(&initial),
            Storage::embedding_source_id(&renamed)
        );
        assert_eq!(
            storage.get_dm_conversation_summaries(None)?[0]
                .name
                .as_deref(),
            Some("Renamed group")
        );
        storage.store_dm_archive(&archive)?;
        assert_eq!(storage.ensure_lexical_generation()?, renamed);
        Ok(())
    }

    #[test]
    fn dm_event_only_import_rolls_back_metadata_and_revision() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_dm_conversations(&[DmConversation {
            conversation_id: "test_conv".into(),
            messages: vec![create_test_dm("retained", "searchmarker")],
        }])?;
        storage.store_embedding("retained", "dm", &[1.0, 0.0], None)?;
        let before = storage.ensure_lexical_generation()?;
        let vector_generation = storage.get_embedding_generation("default")?;
        let archive = DmArchive {
            conversations: vec![
                DmConversation {
                    conversation_id: "test_conv".into(),
                    messages: vec![],
                },
                DmConversation {
                    conversation_id: "uncommitted-room".into(),
                    messages: vec![],
                },
            ],
            groups: [(
                "test_conv".into(),
                DmGroupDetails {
                    latest_name: Some((epoch_utc(), "Uncommitted name".into())),
                    participant_ids: ["event-member".into()].into_iter().collect(),
                },
            )]
            .into_iter()
            .collect(),
        };
        let result: Result<()> = storage.with_archive_transaction(|storage| {
            storage.store_dm_archive(&archive)?;
            assert_ne!(storage.ensure_lexical_generation()?, before);
            assert!(
                storage
                    .dm_search_scope(None, None, Some("event-member"))?
                    .unwrap()
                    .message_ids
                    .contains("retained")
            );
            anyhow::bail!("injected later collection failure")
        });
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("injected later collection failure")
        );
        assert_eq!(storage.ensure_lexical_generation()?, before);
        let summaries = storage.get_dm_conversation_summaries(None)?;
        assert_eq!(summaries.len(), 1);
        assert!(summaries[0].name.is_none());
        assert_eq!(summaries[0].participant_ids, ["user1", "user2"]);

        // Failing to publish the revision must also roll back metadata that
        // was written earlier inside store_dm_records' own savepoint.
        storage.connection().execute_batch(
            "CREATE TEMP TRIGGER reject_dm_revision BEFORE INSERT ON meta
             WHEN NEW.key = 'lexical_generation'
             BEGIN SELECT RAISE(ABORT, 'injected DM revision failure'); END;",
        )?;
        let error = storage.store_dm_archive(&archive).unwrap_err();
        assert!(error.to_string().contains("injected DM revision failure"));
        assert_eq!(
            storage.lexical_generation()?.as_deref(),
            Some(before.as_str())
        );
        let summaries = storage.get_dm_conversation_summaries(None)?;
        assert_eq!(summaries.len(), 1);
        assert!(summaries[0].name.is_none());
        assert!(
            storage
                .dm_search_scope(None, None, Some("event-member"))?
                .unwrap()
                .message_ids
                .is_empty()
        );
        assert_eq!(storage.search_dms("searchmarker", 10)?.len(), 1);
        assert_eq!(
            storage.get_embedding("retained", "dm")?,
            Some(vec![1.0, 0.0])
        );
        assert_eq!(
            storage.get_embedding_generation("default")?,
            vector_generation
        );
        Ok(())
    }

    #[test]
    fn test_store_dm_partial_reimport_preserves_merged_summary() {
        let mut storage = Storage::open_memory().unwrap();
        let first_time = epoch_utc();
        let message = |id: &str, sender: &str, day: i64, text: &str| DirectMessage {
            conversation_id: "group_conv".to_string(),
            sender_id: sender.to_string(),
            recipient_id: "group".to_string(),
            created_at: first_time + Duration::days(day),
            ..create_test_dm(id, text)
        };

        storage
            .store_dm_conversations(&[DmConversation {
                conversation_id: "group_conv".to_string(),
                messages: vec![
                    message("earliest", "alice", 0, "Retained earliest message"),
                    message("overlap", "bob", 1, "Obsolete wording"),
                    message("latest", "carol", 4, "Retained latest message"),
                ],
            }])
            .unwrap();

        let partial = [DmConversation {
            conversation_id: "group_conv".to_string(),
            messages: vec![
                message("overlap", "bob", 1, "Replacement wording"),
                message("added", "dave", 2, "New participant"),
            ],
        }];

        // Repeating an overlapping import must not inflate counts or FTS hits.
        for _ in 0..2 {
            assert_eq!(storage.store_dm_conversations(&partial).unwrap(), 2);
            let summaries = storage.get_dm_conversation_summaries(None).unwrap();
            assert_eq!(summaries.len(), 1);
            let summary = &summaries[0];
            assert_eq!(summary.conversation_id, "group_conv");
            assert_eq!(summary.message_count, 4);
            assert_eq!(summary.participant_ids.join(","), "alice,bob,carol,dave");
            assert_eq!(summary.first_message_at, Some(first_time));
            assert_eq!(
                summary.last_message_at,
                Some(first_time + Duration::days(4))
            );

            assert_eq!(
                storage
                    .get_conversation_messages("group_conv")
                    .unwrap()
                    .len(),
                4
            );
            assert_eq!(storage.search_dms("retained", 10).unwrap().len(), 2);
            assert!(storage.search_dms("obsolete", 10).unwrap().is_empty());
            let updated = storage.search_dms("replacement", 10).unwrap();
            assert_eq!(updated.len(), 1);
            assert_eq!(updated[0].id, "overlap");
        }
    }

    #[test]
    fn test_store_dm_reimport_recomputes_summary_after_message_update() {
        let mut storage = Storage::open_memory().unwrap();
        let first_time = epoch_utc();
        let middle_time = first_time + Duration::milliseconds(123);
        let last_time = middle_time + Duration::nanoseconds(1);
        let original = DirectMessage {
            created_at: first_time,
            ..create_test_dm("updated", "Original message")
        };
        let retained = DirectMessage {
            sender_id: "user3".to_string(),
            created_at: middle_time,
            ..create_test_dm("retained", "Retained message")
        };
        storage
            .store_dm_conversations(&[DmConversation {
                conversation_id: "test_conv".to_string(),
                messages: vec![original, retained],
            }])
            .unwrap();

        // Whole seconds and fractional timestamps have different RFC3339 lengths.
        let original_summary = storage.get_dm_conversation_summaries(None).unwrap();
        assert_eq!(original_summary[0].first_message_at, Some(first_time));
        assert_eq!(original_summary[0].last_message_at, Some(middle_time));

        let corrected = DirectMessage {
            sender_id: "user4".to_string(),
            created_at: last_time,
            ..create_test_dm("updated", "Corrected message")
        };
        storage
            .store_dm_conversations(&[DmConversation {
                conversation_id: "test_conv".to_string(),
                messages: vec![corrected],
            }])
            .unwrap();

        let summaries = storage.get_dm_conversation_summaries(None).unwrap();
        let summary = &summaries[0];
        assert_eq!(summary.message_count, 2);
        assert_eq!(summary.participant_ids.join(","), "user2,user3,user4");
        assert_eq!(summary.first_message_at, Some(middle_time));
        assert_eq!(summary.last_message_at, Some(last_time));
    }

    #[test]
    fn test_store_dm_reimport_refreshes_previous_conversation() {
        let mut storage = Storage::open_memory().unwrap();
        let moved = create_test_dm("moved", "Moved message");
        let moved_at = moved.created_at;
        let retained_at = moved_at + Duration::seconds(1);
        let retained = DirectMessage {
            sender_id: "user3".to_string(),
            created_at: retained_at,
            ..create_test_dm("retained", "Retained message")
        };
        storage
            .store_dm_conversations(&[DmConversation {
                conversation_id: "test_conv".to_string(),
                messages: vec![moved.clone(), retained],
            }])
            .unwrap();
        storage
            .store_dm_conversations(&[DmConversation {
                conversation_id: "destination".to_string(),
                messages: vec![DirectMessage {
                    conversation_id: "destination".to_string(),
                    ..moved
                }],
            }])
            .unwrap();

        let summaries = storage.get_dm_conversation_summaries(None).unwrap();
        assert_eq!(summaries.len(), 2);
        let previous = summaries
            .iter()
            .find(|summary| summary.conversation_id == "test_conv")
            .unwrap();
        assert_eq!(previous.message_count, 1);
        assert_eq!(previous.participant_ids.join(","), "user2,user3");
        assert_eq!(previous.first_message_at, Some(retained_at));
        assert_eq!(previous.last_message_at, Some(retained_at));

        let destination = summaries
            .iter()
            .find(|summary| summary.conversation_id == "destination")
            .unwrap();
        assert_eq!(destination.message_count, 1);
        assert_eq!(destination.participant_ids.join(","), "user1,user2");
        assert_eq!(destination.first_message_at, Some(moved_at));
        assert_eq!(destination.last_message_at, Some(moved_at));
        assert_eq!(storage.get_all_dms(None).unwrap().len(), 2);
        let hits = storage.search_dms("moved", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].conversation_id, "destination");
    }

    #[test]
    fn test_store_dm_empty_reimport_preserves_existing_summary() {
        let mut storage = Storage::open_memory().unwrap();
        assert_eq!(storage.store_dm_conversations(&[]).unwrap(), 0);
        assert!(
            storage
                .get_dm_conversation_summaries(None)
                .unwrap()
                .is_empty()
        );

        let message = create_test_dm("retained", "Retained message");
        let created_at = message.created_at;
        storage
            .store_dm_conversations(&[DmConversation {
                conversation_id: "test_conv".to_string(),
                messages: vec![message],
            }])
            .unwrap();

        let empty_conversations = [
            DmConversation {
                conversation_id: "test_conv".to_string(),
                messages: vec![],
            },
            DmConversation {
                conversation_id: "empty_conv".to_string(),
                messages: vec![],
            },
        ];
        assert_eq!(
            storage
                .store_dm_conversations(&empty_conversations)
                .unwrap(),
            0
        );

        let summaries = storage.get_dm_conversation_summaries(None).unwrap();
        assert_eq!(summaries.len(), 2);
        let existing = summaries
            .iter()
            .find(|summary| summary.conversation_id == "test_conv")
            .unwrap();
        assert_eq!(existing.message_count, 1);
        assert_eq!(existing.participant_ids.join(","), "user1,user2");
        assert_eq!(existing.first_message_at, Some(created_at));
        assert_eq!(existing.last_message_at, Some(created_at));

        let empty = summaries
            .iter()
            .find(|summary| summary.conversation_id == "empty_conv")
            .unwrap();
        assert_eq!(empty.message_count, 0);
        assert!(empty.participant_ids.is_empty());
        assert!(empty.first_message_at.is_none());
        assert!(empty.last_message_at.is_none());
    }

    #[test]
    fn test_search_dms_fts() {
        let mut storage = Storage::open_memory().unwrap();

        let conversations = vec![DmConversation {
            conversation_id: "conv1".to_string(),
            messages: vec![
                create_test_dm("dm1", "Let's discuss Rust"),
                create_test_dm("dm2", "What about Python?"),
            ],
        }];

        storage.store_dm_conversations(&conversations).unwrap();

        let results = storage.search_dms("rust", 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "dm1");
    }

    #[test]
    fn test_get_conversation_messages() {
        let mut storage = Storage::open_memory().unwrap();

        let base_time = DateTime::parse_from_rfc3339("2024-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let later_time = base_time + Duration::minutes(5);

        let conversation = DmConversation {
            conversation_id: "conv1".to_string(),
            messages: vec![
                DirectMessage {
                    id: "dm2".to_string(),
                    conversation_id: "conv1".to_string(),
                    sender_id: "user2".to_string(),
                    recipient_id: "user1".to_string(),
                    text: "Second message".to_string(),
                    created_at: later_time,
                    urls: vec![],
                    media_urls: vec![],
                    media_paths: Default::default(),
                },
                DirectMessage {
                    id: "dm1".to_string(),
                    conversation_id: "conv1".to_string(),
                    sender_id: "user1".to_string(),
                    recipient_id: "user2".to_string(),
                    text: "First message".to_string(),
                    created_at: base_time,
                    urls: vec![],
                    media_urls: vec![],
                    media_paths: Default::default(),
                },
            ],
        };

        storage.store_dm_conversations(&[conversation]).unwrap();

        let messages = storage.get_conversation_messages("conv1").unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].id, "dm1");
        assert_eq!(messages[1].id, "dm2");
    }

    #[test]
    fn conversation_context_reports_an_unreadable_message() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_dm_conversations(&[DmConversation {
            conversation_id: "test_conv".into(),
            messages: vec![
                create_test_dm("ok", "readable"),
                create_test_dm("bad", "archived"),
            ],
        }])?;
        storage.conn.execute(
            "UPDATE direct_messages SET text = X'FF' WHERE id = 'bad'",
            [],
        )?;
        assert!(storage.get_conversation_messages("test_conv").is_err());
        Ok(())
    }

    #[test]
    fn test_get_conversation_messages_empty() {
        // Empty/missing conversation_id should return empty vec, not error
        let storage = Storage::open_memory().unwrap();
        let messages = storage.get_conversation_messages("nonexistent").unwrap();
        assert!(messages.is_empty());
    }

    #[test]
    fn test_get_conversation_messages_single() {
        let mut storage = Storage::open_memory().unwrap();

        let conversation = DmConversation {
            conversation_id: "single_conv".to_string(),
            messages: vec![DirectMessage {
                id: "dm_only".to_string(),
                conversation_id: "single_conv".to_string(),
                sender_id: "alice".to_string(),
                recipient_id: "bob".to_string(),
                text: "Single message".to_string(),
                created_at: DateTime::parse_from_rfc3339("2024-06-15T12:00:00Z")
                    .unwrap()
                    .with_timezone(&Utc),
                urls: vec![],
                media_urls: vec![],
                media_paths: Default::default(),
            }],
        };

        storage.store_dm_conversations(&[conversation]).unwrap();

        let messages = storage.get_conversation_messages("single_conv").unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].id, "dm_only");
        assert_eq!(messages[0].sender_id, "alice");
        assert_eq!(messages[0].text, "Single message");
    }

    #[test]
    fn test_get_conversation_messages_field_preservation() {
        // Verify URLs and media_urls round-trip correctly
        let mut storage = Storage::open_memory().unwrap();

        let conversation = DmConversation {
            conversation_id: "rich_conv".to_string(),
            messages: vec![DirectMessage {
                id: "dm_rich".to_string(),
                conversation_id: "rich_conv".to_string(),
                sender_id: "user1".to_string(),
                recipient_id: "user2".to_string(),
                text: "Check out this link!".to_string(),
                created_at: DateTime::parse_from_rfc3339("2024-07-01T09:30:00Z")
                    .unwrap()
                    .with_timezone(&Utc),
                urls: vec![TweetUrl {
                    url: "https://t.co/abc".to_string(),
                    expanded_url: Some("https://example.com/article".to_string()),
                    display_url: Some("example.com/article".to_string()),
                }],
                media_urls: vec![
                    "https://pbs.twimg.com/media/abc.jpg".to_string(),
                    "https://pbs.twimg.com/media/def.png".to_string(),
                ],
                media_paths: [("https://pbs.twimg.com/media/abc.jpg".into(), "data/direct_messages_media/dm_rich-abc.jpg".into())].into(),
            }],
        };

        storage.store_dm_conversations(&[conversation]).unwrap();

        let messages = storage.get_conversation_messages("rich_conv").unwrap();
        assert_eq!(messages.len(), 1);

        let msg = &messages[0];
        assert_eq!(msg.urls.len(), 1);
        assert_eq!(msg.urls[0].url, "https://t.co/abc");
        assert_eq!(
            msg.urls[0].expanded_url,
            Some("https://example.com/article".to_string())
        );

        assert_eq!(msg.media_urls.len(), 2);
        assert_eq!(msg.media_urls[0], "https://pbs.twimg.com/media/abc.jpg");
        assert_eq!(msg.media_urls[1], "https://pbs.twimg.com/media/def.png");
        assert_eq!(
            msg.media_paths[&msg.media_urls[0]],
            "data/direct_messages_media/dm_rich-abc.jpg"
        );
        assert!(!msg.media_paths.contains_key(&msg.media_urls[1]));
    }

    #[test]
    fn test_get_conversation_messages_id_tiebreaker() {
        // When timestamps are identical, id should be used as tiebreaker
        let mut storage = Storage::open_memory().unwrap();

        let same_time = DateTime::parse_from_rfc3339("2024-01-01T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);

        let conversation = DmConversation {
            conversation_id: "tie_conv".to_string(),
            messages: vec![
                DirectMessage {
                    id: "dm_z".to_string(),
                    conversation_id: "tie_conv".to_string(),
                    sender_id: "user1".to_string(),
                    recipient_id: "user2".to_string(),
                    text: "Message Z".to_string(),
                    created_at: same_time,
                    urls: vec![],
                    media_urls: vec![],
                    media_paths: Default::default(),
                },
                DirectMessage {
                    id: "dm_a".to_string(),
                    conversation_id: "tie_conv".to_string(),
                    sender_id: "user2".to_string(),
                    recipient_id: "user1".to_string(),
                    text: "Message A".to_string(),
                    created_at: same_time,
                    urls: vec![],
                    media_urls: vec![],
                    media_paths: Default::default(),
                },
            ],
        };

        storage.store_dm_conversations(&[conversation]).unwrap();

        let messages = storage.get_conversation_messages("tie_conv").unwrap();
        assert_eq!(messages.len(), 2);
        // dm_a should come before dm_z (alphabetical order)
        assert_eq!(messages[0].id, "dm_a");
        assert_eq!(messages[1].id, "dm_z");
    }

    #[test]
    fn test_store_followers() {
        let mut storage = Storage::open_memory().unwrap();

        let followers = vec![
            Follower {
                account_id: "123".to_string(),
                user_link: Some("https://x.com/user123".to_string()),
            },
            Follower {
                account_id: "456".to_string(),
                user_link: None,
            },
        ];

        let count = storage.store_followers(&followers).unwrap();
        assert_eq!(count, 2);

        let stats = storage.get_stats().unwrap();
        assert_eq!(stats.followers_count, 2);
    }

    #[test]
    fn test_store_following() {
        let mut storage = Storage::open_memory().unwrap();

        let following = vec![Following {
            account_id: "789".to_string(),
            user_link: Some("https://x.com/user789".to_string()),
        }];

        let count = storage.store_following(&following).unwrap();
        assert_eq!(count, 1);

        let stats = storage.get_stats().unwrap();
        assert_eq!(stats.following_count, 1);
    }

    #[test]
    fn test_store_blocks() {
        let mut storage = Storage::open_memory().unwrap();

        let blocks = vec![Block {
            account_id: "blocked1".to_string(),
            user_link: None,
        }];
        let count = storage.store_blocks(&blocks).unwrap();
        assert_eq!(count, 1);

        let stats = storage.get_stats().unwrap();
        assert_eq!(stats.blocks_count, 1);
    }

    #[test]
    fn test_store_mutes() {
        let mut storage = Storage::open_memory().unwrap();

        let mutes = vec![
            Mute {
                account_id: "muted1".to_string(),
                user_link: None,
            },
            Mute {
                account_id: "muted2".to_string(),
                user_link: Some("https://x.com/muted2".to_string()),
            },
        ];

        let count = storage.store_mutes(&mutes).unwrap();
        assert_eq!(count, 2);

        let stats = storage.get_stats().unwrap();
        assert_eq!(stats.mutes_count, 2);
    }

    #[test]
    fn test_store_grok_messages() {
        let mut storage = Storage::open_memory().unwrap();

        let messages = vec![
            create_test_grok_message("chat1", "What is AI?"),
            create_test_grok_message("chat1", "AI is artificial intelligence"),
            create_test_grok_message("chat2", "Different topic"),
        ];

        let count = storage.store_grok_messages(&messages).unwrap();
        assert_eq!(count, 3);

        let stats = storage.get_stats().unwrap();
        assert_eq!(stats.grok_messages_count, 3);
    }

    #[test]
    fn test_search_grok_fts() {
        let mut storage = Storage::open_memory().unwrap();

        let messages = vec![
            create_test_grok_message("chat1", "Machine learning algorithms"),
            create_test_grok_message("chat2", "Web development basics"),
        ];

        storage.store_grok_messages(&messages).unwrap();

        let results = storage.search_grok("machine", 10).unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].message.contains("Machine learning"));
    }

    #[test]
    fn test_store_archive_info() {
        let storage = Storage::open_memory().unwrap();

        let info = ArchiveInfo {
            account_id: "12345".to_string(),
            username: "testuser".to_string(),
            display_name: Some("Test User".to_string()),
            archive_size_bytes: 1_024_000,
            generation_date: Utc::now(),
            is_partial: false,
        };

        storage.store_archive_info(&info).unwrap();
        // No error means success
    }

    #[test]
    fn test_get_stats_with_data() {
        let mut storage = Storage::open_memory().unwrap();

        // Store various data types
        storage
            .store_tweets(&[create_test_tweet("1", "Tweet")])
            .unwrap();
        storage
            .store_likes(&[create_test_like("l1", Some("Like"))])
            .unwrap();
        storage
            .store_followers(&[Follower {
                account_id: "f1".to_string(),
                user_link: None,
            }])
            .unwrap();
        storage
            .store_following(&[Following {
                account_id: "fo1".to_string(),
                user_link: None,
            }])
            .unwrap();
        storage
            .store_blocks(&[Block {
                account_id: "b1".to_string(),
                user_link: None,
            }])
            .unwrap();
        storage
            .store_mutes(&[Mute {
                account_id: "m1".to_string(),
                user_link: None,
            }])
            .unwrap();
        storage
            .store_grok_messages(&[create_test_grok_message("c1", "Grok")])
            .unwrap();

        let stats = storage.get_stats().unwrap();
        assert_eq!(stats.tweets_count, 1);
        assert_eq!(stats.likes_count, 1);
        assert_eq!(stats.followers_count, 1);
        assert_eq!(stats.following_count, 1);
        assert_eq!(stats.blocks_count, 1);
        assert_eq!(stats.mutes_count, 1);
        assert_eq!(stats.grok_messages_count, 1);
    }

    #[test]
    fn embedding_job_count_includes_bookmarks_and_skips_textless_messages() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_bookmarks(&[
            Bookmark {
                tweet_id: "one".into(),
                full_text: Some("saved".into()),
            },
            Bookmark {
                tweet_id: "two".into(),
                full_text: None,
            },
        ])?;
        assert_eq!(storage.embeddable_document_count()?, 1);
        storage.store_grok_messages(&[
            create_test_grok_message("empty", ""),
            create_test_grok_message("chat", "reply"),
        ])?;
        assert_eq!(storage.embeddable_document_count()?, 2);
        assert_eq!(storage.indexable_document_count()?, 3);
        Ok(())
    }

    #[test]
    fn test_get_all_counts_empty_db() {
        let storage = Storage::open_memory().unwrap();

        let counts = storage.get_all_counts().unwrap();
        assert_eq!(counts.tweets_count, 0);
        assert_eq!(counts.likes_count, 0);
        assert_eq!(counts.dms_count, 0);
        assert_eq!(counts.dm_conversations_count, 0);
        assert_eq!(counts.followers_count, 0);
        assert_eq!(counts.following_count, 0);
        assert_eq!(counts.blocks_count, 0);
        assert_eq!(counts.mutes_count, 0);
        assert_eq!(counts.grok_messages_count, 0);
        assert_eq!(counts.first_tweet_date, None);
        assert_eq!(counts.last_tweet_date, None);
    }

    #[test]
    fn test_get_all_counts_only_dms() {
        let mut storage = Storage::open_memory().unwrap();

        storage
            .store_dm_conversations(&[DmConversation {
                conversation_id: "conv1".to_string(),
                messages: vec![create_test_dm("dm1", "Hello")],
            }])
            .unwrap();

        let counts = storage.get_all_counts().unwrap();
        assert_eq!(counts.tweets_count, 0);
        assert_eq!(counts.likes_count, 0);
        assert_eq!(counts.dms_count, 1);
        assert_eq!(counts.dm_conversations_count, 1);
        assert_eq!(counts.followers_count, 0);
        assert_eq!(counts.following_count, 0);
        assert_eq!(counts.blocks_count, 0);
        assert_eq!(counts.mutes_count, 0);
        assert_eq!(counts.grok_messages_count, 0);
        assert_eq!(counts.first_tweet_date, None);
        assert_eq!(counts.last_tweet_date, None);
    }

    #[test]
    fn test_get_all_counts_only_tweets() {
        let mut storage = Storage::open_memory().unwrap();

        storage
            .store_tweets(&[
                create_test_tweet("1", "Only tweet one"),
                create_test_tweet("2", "Only tweet two"),
            ])
            .unwrap();

        let counts = storage.get_all_counts().unwrap();
        assert_eq!(counts.tweets_count, 2);
        assert_eq!(counts.likes_count, 0);
        assert_eq!(counts.dms_count, 0);
        assert_eq!(counts.dm_conversations_count, 0);
        assert_eq!(counts.followers_count, 0);
        assert_eq!(counts.following_count, 0);
        assert_eq!(counts.blocks_count, 0);
        assert_eq!(counts.mutes_count, 0);
        assert_eq!(counts.grok_messages_count, 0);
        assert!(counts.first_tweet_date.is_some());
        assert!(counts.last_tweet_date.is_some());
    }

    #[test]
    fn test_get_all_counts_unicode_text() {
        let mut storage = Storage::open_memory().unwrap();

        storage
            .store_tweets(&[create_test_tweet("1", "Unicode test 🦀🚀")])
            .unwrap();

        let counts = storage.get_all_counts().unwrap();
        assert_eq!(counts.tweets_count, 1);
        assert_eq!(counts.likes_count, 0);
        assert_eq!(counts.dms_count, 0);
        assert_eq!(counts.dm_conversations_count, 0);
        assert_eq!(counts.followers_count, 0);
        assert_eq!(counts.following_count, 0);
        assert_eq!(counts.blocks_count, 0);
        assert_eq!(counts.mutes_count, 0);
        assert_eq!(counts.grok_messages_count, 0);
        assert!(counts.first_tweet_date.is_some());
        assert!(counts.last_tweet_date.is_some());
    }

    #[test]
    fn test_get_all_counts() {
        let mut storage = Storage::open_memory().unwrap();

        let early_date = DateTime::parse_from_rfc3339("2020-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let late_date = DateTime::parse_from_rfc3339("2024-12-31T23:59:59Z")
            .unwrap()
            .with_timezone(&Utc);

        let tweets = vec![
            Tweet {
                id: "1".to_string(),
                created_at: early_date,
                full_text: "Early tweet".to_string(),
                source: None,
                favorite_count: 0,
                retweet_count: 0,
                lang: None,
                in_reply_to_status_id: None,
                in_reply_to_user_id: None,
                in_reply_to_screen_name: None,
                is_retweet: false,
                hashtags: vec![],
                user_mentions: vec![],
                urls: vec![],
                media: vec![],
                referenced_tweets: vec![],
            },
            Tweet {
                id: "2".to_string(),
                created_at: late_date,
                full_text: "Late tweet".to_string(),
                source: None,
                favorite_count: 0,
                retweet_count: 0,
                lang: None,
                in_reply_to_status_id: None,
                in_reply_to_user_id: None,
                in_reply_to_screen_name: None,
                is_retweet: false,
                hashtags: vec![],
                user_mentions: vec![],
                urls: vec![],
                media: vec![],
                referenced_tweets: vec![],
            },
        ];
        storage.store_tweets(&tweets).unwrap();
        storage
            .store_likes(&[create_test_like("l1", Some("Like"))])
            .unwrap();
        storage
            .store_dm_conversations(&[DmConversation {
                conversation_id: "conv1".to_string(),
                messages: vec![
                    create_test_dm("dm1", "Hello"),
                    create_test_dm("dm2", "World"),
                ],
            }])
            .unwrap();
        storage
            .store_followers(&[Follower {
                account_id: "f1".to_string(),
                user_link: None,
            }])
            .unwrap();
        storage
            .store_following(&[Following {
                account_id: "fo1".to_string(),
                user_link: None,
            }])
            .unwrap();
        storage
            .store_blocks(&[Block {
                account_id: "b1".to_string(),
                user_link: None,
            }])
            .unwrap();
        storage
            .store_mutes(&[Mute {
                account_id: "m1".to_string(),
                user_link: None,
            }])
            .unwrap();
        storage
            .store_grok_messages(&[create_test_grok_message("c1", "Grok")])
            .unwrap();

        let counts = storage.get_all_counts().unwrap();
        assert_eq!(counts.tweets_count, 2);
        assert_eq!(counts.likes_count, 1);
        assert_eq!(counts.dms_count, 2);
        assert_eq!(counts.dm_conversations_count, 1);
        assert_eq!(counts.followers_count, 1);
        assert_eq!(counts.following_count, 1);
        assert_eq!(counts.blocks_count, 1);
        assert_eq!(counts.mutes_count, 1);
        assert_eq!(counts.grok_messages_count, 1);
        assert_eq!(counts.first_tweet_date, Some(early_date));
        assert_eq!(counts.last_tweet_date, Some(late_date));
    }

    #[test]
    #[ignore = "Large-count regression test; run manually for perf validation"]
    fn test_get_all_counts_large_counts() {
        let storage = Storage::open_memory().unwrap();

        let tx = storage.conn.unchecked_transaction().unwrap();
        let created_at = "2024-01-01T00:00:00Z";
        for i in 0..120_000u32 {
            let id = format!("tweet_{i}");
            tx.execute(
                "INSERT INTO tweets (id, created_at, full_text) VALUES (?1, ?2, ?3)",
                params![id, created_at, "bulk tweet"],
            )
            .unwrap();
        }
        tx.commit().unwrap();

        let counts = storage.get_all_counts().unwrap();
        assert_eq!(counts.tweets_count, 120_000);
        assert_eq!(counts.likes_count, 0);
        assert_eq!(counts.dms_count, 0);
        assert!(counts.first_tweet_date.is_some());
        assert!(counts.last_tweet_date.is_some());
    }

    #[test]
    #[ignore = "Perf comparison is environment-dependent; run manually"]
    fn test_get_all_counts_perf_vs_individual_queries() {
        let storage = Storage::open_memory().unwrap();

        let tx = storage.conn.unchecked_transaction().unwrap();
        let created_at = "2024-01-01T00:00:00Z";
        for i in 0..50_000u32 {
            let id = format!("tweet_{i}");
            tx.execute(
                "INSERT INTO tweets (id, created_at, full_text) VALUES (?1, ?2, ?3)",
                params![id, created_at, "bulk tweet"],
            )
            .unwrap();
        }
        tx.commit().unwrap();

        let iterations = 25;
        let mut all_counts_total = Duration::zero();
        for _ in 0..iterations {
            let start = Instant::now();
            let _ = storage.get_all_counts().unwrap();
            all_counts_total += Duration::from_std(start.elapsed()).unwrap();
        }

        let mut individual_total = Duration::zero();
        for _ in 0..iterations {
            let start = Instant::now();
            let _tweets: i64 = storage
                .conn
                .query_row("SELECT COUNT(*) FROM tweets", [], |row| row.get(0))
                .unwrap();
            let _likes: i64 = storage
                .conn
                .query_row("SELECT COUNT(*) FROM likes", [], |row| row.get(0))
                .unwrap();
            let _dms: i64 = storage
                .conn
                .query_row("SELECT COUNT(*) FROM direct_messages", [], |row| row.get(0))
                .unwrap();
            let _dm_conversations: i64 = storage
                .conn
                .query_row("SELECT COUNT(*) FROM dm_conversations", [], |row| {
                    row.get(0)
                })
                .unwrap();
            let _followers: i64 = storage
                .conn
                .query_row("SELECT COUNT(*) FROM followers", [], |row| row.get(0))
                .unwrap();
            let _following: i64 = storage
                .conn
                .query_row("SELECT COUNT(*) FROM following", [], |row| row.get(0))
                .unwrap();
            let _blocks: i64 = storage
                .conn
                .query_row("SELECT COUNT(*) FROM blocks", [], |row| row.get(0))
                .unwrap();
            let _mutes: i64 = storage
                .conn
                .query_row("SELECT COUNT(*) FROM mutes", [], |row| row.get(0))
                .unwrap();
            let _grok: i64 = storage
                .conn
                .query_row("SELECT COUNT(*) FROM grok_messages", [], |row| row.get(0))
                .unwrap();
            let _first: Option<String> = storage
                .conn
                .query_row("SELECT MIN(created_at) FROM tweets", [], |row| row.get(0))
                .unwrap();
            let _last: Option<String> = storage
                .conn
                .query_row("SELECT MAX(created_at) FROM tweets", [], |row| row.get(0))
                .unwrap();
            individual_total += Duration::from_std(start.elapsed()).unwrap();
        }

        let all_avg_us = all_counts_total.num_microseconds().unwrap_or(0) / i64::from(iterations);
        let ind_avg_us = individual_total.num_microseconds().unwrap_or(0) / i64::from(iterations);

        eprintln!(
            "get_all_counts avg {all_avg_us}us vs individual {ind_avg_us}us (iters={iterations})"
        );
        assert!(
            all_counts_total <= individual_total,
            "Expected get_all_counts to be faster (avg {all_avg_us}us vs {ind_avg_us}us)",
        );
    }

    #[test]
    fn test_tweet_upsert() {
        let mut storage = Storage::open_memory().unwrap();

        // Store initial tweet
        storage
            .store_tweets(&[create_test_tweet("1", "Original text")])
            .unwrap();

        // Store updated tweet with same ID
        let updated = Tweet {
            id: "1".to_string(),
            created_at: Utc::now(),
            full_text: "Updated text".to_string(),
            source: Some("test".to_string()),
            favorite_count: 100, // Changed
            retweet_count: 50,   // Changed
            lang: Some("en".to_string()),
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec![],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
            referenced_tweets: vec![],
        };
        storage.store_tweets(&[updated]).unwrap();

        // Should still have 1 tweet (upsert, not insert)
        let stats = storage.get_stats().unwrap();
        assert_eq!(stats.tweets_count, 1);

        // Verify updated content
        let tweet = storage.get_tweet("1").unwrap().unwrap();
        assert_eq!(tweet.full_text, "Updated text");
        assert_eq!(tweet.favorite_count, 100);
    }

    #[test]
    fn test_search_limit() {
        let mut storage = Storage::open_memory().unwrap();

        // Store many tweets
        let tweets: Vec<Tweet> = (0..20)
            .map(|i| create_test_tweet(&format!("{i}"), "common search term"))
            .collect();
        storage.store_tweets(&tweets).unwrap();

        // Search with limit
        let results = storage.search_tweets("common", 5).unwrap();
        assert_eq!(results.len(), 5);
    }

    #[test]
    fn test_stats_date_range() {
        let mut storage = Storage::open_memory().unwrap();

        let early_date = DateTime::parse_from_rfc3339("2020-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let late_date = DateTime::parse_from_rfc3339("2024-12-31T23:59:59Z")
            .unwrap()
            .with_timezone(&Utc);

        let tweets = vec![
            Tweet {
                id: "1".to_string(),
                created_at: early_date,
                full_text: "Early tweet".to_string(),
                source: None,
                favorite_count: 0,
                retweet_count: 0,
                lang: None,
                in_reply_to_status_id: None,
                in_reply_to_user_id: None,
                in_reply_to_screen_name: None,
                is_retweet: false,
                hashtags: vec![],
                user_mentions: vec![],
                urls: vec![],
                media: vec![],
                referenced_tweets: vec![],
            },
            Tweet {
                id: "2".to_string(),
                created_at: late_date,
                full_text: "Late tweet".to_string(),
                source: None,
                favorite_count: 0,
                retweet_count: 0,
                lang: None,
                in_reply_to_status_id: None,
                in_reply_to_user_id: None,
                in_reply_to_screen_name: None,
                is_retweet: false,
                hashtags: vec![],
                user_mentions: vec![],
                urls: vec![],
                media: vec![],
                referenced_tweets: vec![],
            },
        ];

        storage.store_tweets(&tweets).unwrap();

        let stats = storage.get_stats().unwrap();
        assert!(stats.first_tweet_date.is_some());
        assert!(stats.last_tweet_date.is_some());

        let first = stats.first_tweet_date.unwrap();
        let last = stats.last_tweet_date.unwrap();
        assert!(first < last);
    }

    #[test]
    fn opening_existing_archive_does_not_create_missing_databases() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("archive.db");
        assert!(Storage::open_existing(&path).is_err());
        assert!(!path.exists());
        Storage::open(&path)?.set_meta("check", "persisted")?;
        assert_eq!(
            Storage::open_existing(&path)?.get_meta("check")?.as_deref(),
            Some("persisted")
        );
        Ok(())
    }

    #[test]
    fn sparse_tweet_archives_preserve_language_without_entities() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut original = create_test_tweet("language", "A status without entities or replies");
        original.lang = Some("en".into());
        storage.store_tweets(std::slice::from_ref(&original))?;
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            storage.store_embedding_with_model(&original.id, "tweet", &[1.0, 0.0], None, slot)?;
        }
        let generations = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<Vec<_>>>()?;

        for missing in [None, Some("")] {
            let mut incoming = original.clone();
            incoming.lang = missing.map(str::to_owned);
            let mut archive = TweetArchive {
                tweets: vec![incoming],
                ..Default::default()
            };
            storage.store_tweet_archive(&mut archive)?;
            assert_eq!(archive.tweets[0].lang.as_deref(), Some("en"));
            assert_eq!(storage.get_tweet(&original.id)?.unwrap().lang, original.lang);
        }

        let mut archive = TweetArchive {
            tweets: vec![original.clone()],
            ..Default::default()
        };
        archive.tweets[0].lang = Some("fr".into());
        storage.store_tweet_archive(&mut archive)?;
        assert_eq!(archive.tweets[0].lang.as_deref(), Some("fr"));
        assert_eq!(
            storage.get_tweet(&original.id)?.unwrap().lang.as_deref(),
            Some("fr")
        );
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_eq!(storage.embedding_count_for_model(slot)?, 1);
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
        }

        // Raw replacement remains authoritative, including an explicit clear.
        original.lang = None;
        storage.store_tweets(std::slice::from_ref(&original))?;
        assert!(storage.get_tweet(&original.id)?.unwrap().lang.is_none());
        Ok(())
    }

    #[test]
    fn archived_language_recovery_requires_the_same_revision_and_committed_import() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut original = create_test_tweet("language", "The archived revision");
        original.lang = Some("en".into());
        storage.store_tweets(std::slice::from_ref(&original))?;
        let mut archive = TweetArchive {
            tweets: vec![original.clone()],
            ..Default::default()
        };
        archive.tweets[0].lang = None;
        storage.conn.execute_batch(
            "CREATE TEMP TRIGGER reject_language BEFORE UPDATE ON tweets
             BEGIN SELECT RAISE(ABORT, 'retry'); END;",
        )?;
        assert!(storage.store_tweet_archive(&mut archive).is_err());
        assert!(archive.tweets[0].lang.is_none());
        assert_eq!(storage.get_tweet(&original.id)?.unwrap().lang, original.lang);
        storage.conn.execute_batch("DROP TRIGGER reject_language")?;
        storage.store_tweet_archive(&mut archive)?;
        assert_eq!(archive.tweets[0].lang.as_deref(), Some("en"));

        for changed_date in [false, true] {
            storage.store_tweets(std::slice::from_ref(&original))?;
            let mut incoming = original.clone();
            incoming.lang = None;
            if changed_date {
                incoming.created_at += Duration::seconds(1);
            } else {
                incoming.full_text = "An edited revision".into();
            }
            let mut archive = TweetArchive {
                tweets: vec![incoming],
                ..Default::default()
            };
            storage.store_tweet_archive(&mut archive)?;
            assert!(archive.tweets[0].lang.is_none());
            assert!(storage.get_tweet(&original.id)?.unwrap().lang.is_none());
        }
        Ok(())
    }

    #[test]
    fn sparse_tweet_archives_preserve_reply_ancestry_and_vector_generations() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut reply = create_test_tweet("reply", "replyancestrymarker");
        reply.in_reply_to_status_id = Some("parent".into());
        reply.in_reply_to_user_id = Some("9007199254740993".into());
        reply.in_reply_to_screen_name = Some("archived_target".into());
        let mut parent = create_test_tweet("parent", "Parent tweet");
        parent.created_at = reply.created_at - Duration::seconds(1);
        let mut original = TweetArchive {
            tweets: vec![parent, reply.clone()],
            ..Default::default()
        };
        storage.store_tweet_archive(&mut original)?;
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            storage.store_embedding_with_model(&reply.id, "tweet", &[1.0, 0.0], None, slot)?;
        }
        let generations = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<Vec<_>>>()?;

        // These records have no entities: reply metadata alone must make the
        // prior copy eligible for recovery during a later partial import.
        for missing in [None, Some("")] {
            let mut incoming = reply.clone();
            incoming.in_reply_to_status_id = missing.map(str::to_owned);
            incoming.in_reply_to_user_id = missing.map(str::to_owned);
            incoming.in_reply_to_screen_name = missing.map(str::to_owned);
            let mut archive = TweetArchive {
                tweets: vec![incoming],
                ..Default::default()
            };
            storage.store_tweet_archive(&mut archive)?;
            for tweet in [&archive.tweets[0], &storage.get_tweet("reply")?.unwrap()] {
                assert_eq!(tweet.in_reply_to_status_id, reply.in_reply_to_status_id);
                assert_eq!(tweet.in_reply_to_user_id, reply.in_reply_to_user_id);
                assert_eq!(tweet.in_reply_to_screen_name, reply.in_reply_to_screen_name);
            }
            let thread = storage.get_tweet_thread("reply")?;
            assert_eq!(
                thread
                    .iter()
                    .map(|tweet| tweet.id.as_str())
                    .collect::<Vec<_>>(),
                ["parent", "reply"]
            );
            let replies = storage.get_tweet_replies("parent")?;
            assert_eq!(replies.len(), 1);
            assert_eq!(replies[0].id, "reply");
            let results = storage.search_fts("replyancestrymarker", None, 10)?;
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].metadata["in_reply_to_status_id"], "parent");
            for (slot, generation) in slots.iter().zip(&generations) {
                assert_eq!(storage.embedding_count_for_model(slot)?, 1);
                assert_eq!(&storage.get_embedding_generation(slot)?, generation);
            }
        }

        // Raw record replacement remains available to explicit callers.
        reply.in_reply_to_status_id = None;
        reply.in_reply_to_user_id = None;
        reply.in_reply_to_screen_name = None;
        storage.store_tweets(&[reply])?;
        assert!(
            storage
                .get_tweet("reply")?
                .unwrap()
                .in_reply_to_status_id
                .is_none()
        );
        assert!(storage.get_tweet_replies("parent")?.is_empty());
        Ok(())
    }

    #[test]
    fn sparse_status_reimports_keep_entities_and_reconcile_note_links() -> Result<()> {
        use crate::model::{NoteTweet, TweetMedia, TweetUrl};

        let mut storage = Storage::open_memory()?;
        let original = create_test_tweet("overlapping-status", "Read https://t.co/X…");
        let mut rich = original.clone();
        rich.in_reply_to_status_id = Some("parent".into());
        rich.in_reply_to_user_id = Some("target-user".into());
        rich.in_reply_to_screen_name = Some("archived_target".into());
        rich.urls = vec![TweetUrl {
            url: "https://t.co/X".into(),
            expanded_url: Some("https://example.org/post".into()),
            display_url: None,
        }];
        rich.media = vec![TweetMedia {
            id: "pic".into(),
            media_type: "photo".into(),
            url: "https://cdn/pic.jpg".into(),
            local_path: Some("data/tweets_media/overlapping-status-pic.jpg".into()),
            alt_text: Some("An archived photo".into()),
            video_variants: vec![],
        }];
        let wrap = |tweet| TweetArchive {
            tweets: vec![tweet],
            ..Default::default()
        };
        storage.store_tweet_archive(&mut wrap(rich))?;
        let mut sparse = wrap(original.clone());
        sparse.tweets[0].urls.clear();
        sparse.tweets[0].media.clear();
        let body = "Read https://example.org/post and its long archived continuation";
        let note = NoteTweet {
            id: "note".into(),
            created_at: original.created_at,
            text: body.into(),
            url_aliases: Vec::new(),
        };
        sparse.notes.insert(note.id.clone(), vec![note]);
        storage.conn.execute_batch(
            "CREATE TEMP TRIGGER reject_sparse BEFORE UPDATE ON tweets BEGIN SELECT RAISE(ABORT, 'retry'); END;"
        )?;
        assert!(storage.store_tweet_archive(&mut sparse).is_err());
        assert!(sparse.tweets[0].urls.is_empty());
        assert!(sparse.tweets[0].media.is_empty());
        assert!(sparse.tweets[0].in_reply_to_status_id.is_none());
        assert!(sparse.tweets[0].in_reply_to_user_id.is_none());
        assert!(sparse.tweets[0].in_reply_to_screen_name.is_none());
        storage.conn.execute_batch("DROP TRIGGER reject_sparse")?;
        storage.store_tweet_archive(&mut sparse)?;
        for tweet in [
            &sparse.tweets[0],
            &storage.get_tweet(&original.id)?.unwrap(),
        ] {
            assert_eq!(tweet.full_text, body);
            assert_eq!(tweet.urls.len(), 1);
            assert_eq!(tweet.in_reply_to_status_id.as_deref(), Some("parent"));
            assert_eq!(tweet.in_reply_to_user_id.as_deref(), Some("target-user"));
            assert_eq!(
                tweet.in_reply_to_screen_name.as_deref(),
                Some("archived_target")
            );
            assert_eq!(
                tweet.media[0].local_path.as_deref(),
                Some("data/tweets_media/overlapping-status-pic.jpg")
            );
        }
        let mut preview = wrap(original.clone());
        preview.tweets[0].urls.clear();
        storage.store_tweet_archive(&mut preview)?;
        assert_eq!(preview.tweets[0].full_text, body);
        assert_eq!(
            preview.tweets[0].media[0].alt_text.as_deref(),
            Some("An archived photo")
        );

        let mut edited = wrap(original);
        edited.tweets[0].full_text = "Revised text without a link or attachment".into();
        edited.tweets[0].urls.clear();
        edited.tweets[0].media.clear();
        storage.store_tweet_archive(&mut edited)?;
        let saved = storage.get_tweet(&edited.tweets[0].id)?.unwrap();
        assert!(saved.media.is_empty() && saved.urls.is_empty());
        assert!(saved.in_reply_to_status_id.is_none());
        assert!(saved.in_reply_to_user_id.is_none());
        assert!(saved.in_reply_to_screen_name.is_none());
        Ok(())
    }

    #[test]
    fn failed_note_only_import_rolls_back_orphan_evidence_and_retries() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let data = dir.path().join("data");
        std::fs::create_dir(&data)?;
        let parser = crate::parser::ArchiveParser::new(dir.path());
        let file = data.join("tweets.js");
        std::fs::write(
            &file,
            r#"window.YTD.tweets.part0 = [{"tweet":{"id_str":"status","created_at":"Fri Jan 09 15:12:21 +0000 2026","full_text":"A preview…"}}];"#,
        )?;
        let mut storage = Storage::open_memory()?;
        storage.store_tweet_archive(&mut parser.parse_tweet_archive()?)?;
        std::fs::remove_file(file)?;
        std::fs::write(
            data.join("note-tweet.js"),
            r#"window.YTD.note_tweet.part0 = [{"noteTweet":{"noteTweetId":"note","createdAt":"2026-01-09T15:12:21.123Z","core":{"text":"A preview with a tail"}}}];"#,
        )?;
        let mut later = parser.parse_tweet_archive()?;
        assert!(later.tweets.is_empty());
        storage.conn.execute_batch(
            "CREATE TEMP TRIGGER reject_note BEFORE UPDATE ON tweets
             BEGIN SELECT RAISE(ABORT, 'reject replacement'); END;",
        )?;
        assert!(storage.store_tweet_archive(&mut later).is_err());
        assert!(later.tweets.is_empty());
        assert_eq!(
            storage
                .conn
                .query_row("SELECT COUNT(*) FROM archive_note_variants", [], |row| row
                    .get::<_, i64>(
                    0
                ))?,
            0
        );
        assert_eq!(
            storage.get_tweet("status")?.unwrap().full_text,
            "A preview…"
        );
        storage.conn.execute("DROP TRIGGER reject_note", [])?;
        assert_eq!(storage.store_tweet_archive(&mut later)?, 1);
        assert_eq!(later.tweets[0].id, "status");
        assert_eq!(later.tweets[0].full_text, "A preview with a tail");
        assert_eq!(
            storage.store_tweet_archive(&mut parser.parse_tweet_archive()?)?,
            0
        );
        Ok(())
    }

    #[test]
    fn v9_note_text_survives_upgrade_and_replacing_a_status_clears_its_provenance() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("archive.db");
        let mut storage = Storage::open(&path)?;
        let mut tweet = create_test_tweet("1", "Original unmarked long body");
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        storage.conn.execute_batch(
            "DROP TRIGGER clear_changed_note_provenance; DROP TABLE confirmed_note_tweets;",
        )?;
        storage.set_schema_version(9)?;
        drop(storage);

        let mut storage = Storage::open(&path)?;
        assert_eq!(storage.get_schema_version()?, SCHEMA_VERSION);
        tweet.full_text = "Original…".into();
        let preview = || TweetArchive {
            tweets: vec![tweet.clone()],
            unresolved_previews: vec![0],
            confirmed_notes: vec![],
            ..TweetArchive::default()
        };
        let mut partial = preview();
        storage.store_tweet_archive(&mut partial)?;
        assert_eq!(partial.tweets[0].full_text, "Original unmarked long body");
        let mut confirmed = preview();
        confirmed.tweets[0].full_text = "Original confirmed Note…".into();
        confirmed.unresolved_previews.clear();
        confirmed.confirmed_notes.push(0);
        storage.store_tweet_archive(&mut confirmed)?;

        confirmed.tweets[0].favorite_count += 1;
        storage.store_tweets(&confirmed.tweets)?;
        let mut retry = preview();
        storage.conn.execute_batch(
            "CREATE TEMP TRIGGER reject_update BEFORE UPDATE ON tweets
             BEGIN SELECT RAISE(ABORT, 'forced update failure'); END;",
        )?;
        assert!(storage.store_tweet_archive(&mut retry).is_err());
        assert_eq!(retry.tweets[0].full_text, "Original…");
        storage.conn.execute("DROP TRIGGER reject_update", [])?;
        storage.store_tweet_archive(&mut retry)?;
        assert_eq!(retry.tweets[0].full_text, "Original confirmed Note…");

        let mut replacement = tweet.clone();
        replacement.full_text = "Original unrelated preview…".into();
        storage.store_tweets(&[replacement])?;
        let mut next = preview();
        storage.store_tweet_archive(&mut next)?;
        assert_eq!(next.tweets[0].full_text, "Original…");
        Ok(())
    }

    #[test]
    fn test_schema_version() {
        let storage = Storage::open_memory().unwrap();
        let version = storage.get_schema_version().unwrap();
        assert_eq!(version, SCHEMA_VERSION);
    }

    #[test]
    fn v3_upgrade_is_atomic_and_preserves_vectors_on_retry() -> Result<()> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO meta VALUES ('schema_version','3');
             CREATE TABLE embeddings (
                doc_id TEXT NOT NULL, doc_type TEXT NOT NULL, embedding BLOB NOT NULL,
                content_hash BLOB, created_at TEXT NOT NULL, PRIMARY KEY(doc_id,doc_type));
             INSERT INTO embeddings VALUES ('original','tweet',X'003C',NULL,'old');
             CREATE TRIGGER stop_upgrade BEFORE INSERT ON meta
                BEGIN SELECT RAISE(ABORT, 'version write failed'); END;",
        )?;
        let storage = Storage { conn };
        let err = storage.migrate().unwrap_err();
        assert!(err.to_string().contains("version write failed"), "{err}");
        assert_eq!(storage.get_schema_version()?, 3);
        assert!(
            storage
                .conn
                .prepare("SELECT model_id FROM embeddings")
                .is_err()
        );
        storage.conn.execute_batch("DROP TRIGGER stop_upgrade")?;
        storage.migrate()?;
        assert_eq!(storage.get_schema_version()?, SCHEMA_VERSION);
        assert_eq!(storage.get_embedding("original", "tweet")?, Some(vec![1.0]));
        Ok(())
    }

    #[test]
    fn refuse_invalid_or_future_schema_without_reinitializing_embeddings() -> Result<()> {
        let storage = Storage::open_memory()?;
        storage.store_embedding("original", "tweet", &[1.0], None)?;
        for version in ["invalid", "-1", "999"] {
            storage.set_meta("schema_version", version)?;
            assert!(storage.migrate().is_err());
            assert_eq!(storage.get_embedding("original", "tweet")?, Some(vec![1.0]));
            assert_eq!(
                storage.get_meta("schema_version")?.as_deref(),
                Some(version)
            );
        }
        storage
            .conn
            .execute("DELETE FROM meta WHERE key = 'schema_version'", [])?;
        assert!(storage.migrate().is_err());
        assert_eq!(storage.get_embedding("original", "tweet")?, Some(vec![1.0]));
        Ok(())
    }

    #[test]
    fn migrate_v6_preserves_vectors_and_chunk_replacement_rolls_back_on_failure() -> Result<()> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO meta VALUES ('schema_version','6');
             CREATE TABLE embeddings (
                doc_id TEXT NOT NULL, doc_type TEXT NOT NULL, embedding BLOB NOT NULL,
                content_hash BLOB, created_at TEXT NOT NULL,
                model_id TEXT NOT NULL DEFAULT 'default',
                PRIMARY KEY(doc_id,doc_type,model_id));
             INSERT INTO embeddings VALUES ('post','tweet',X'003C0000',NULL,'old','default');",
        )?;
        let storage = Storage { conn };
        storage.migrate()?;
        assert_eq!(
            storage.get_embedding("post", "tweet")?,
            Some(vec![1.0, 0.0])
        );
        let chunks = vec![(0..800, [1; 32]), (640..900, [2; 32])];
        assert!(!storage.document_chunks_match("post", "tweet", "default", &chunks, 2)?);
        storage.conn.execute_batch(
            "CREATE TRIGGER reject_second_chunk BEFORE INSERT ON embeddings
             WHEN NEW.chunk_index = 1 BEGIN SELECT RAISE(ABORT,'test storage failure'); END;",
        )?;
        assert!(
            storage
                .store_document_chunks(
                    "post",
                    "tweet",
                    "default",
                    &chunks,
                    &[vec![0.0, 1.0], vec![0.5, 0.5]]
                )
                .is_err()
        );
        assert_eq!(storage.embedding_count()?, 1);
        assert_eq!(
            storage.get_embedding("post", "tweet")?,
            Some(vec![1.0, 0.0])
        );
        Ok(())
    }

    #[test]
    fn test_migrate_embeddings_schema_v3() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            r"
            PRAGMA foreign_keys = ON;
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            INSERT INTO meta (key, value) VALUES ('schema_version', '2');
            CREATE TABLE embeddings (
                doc_id TEXT PRIMARY KEY,
                doc_type TEXT NOT NULL,
                embedding BLOB NOT NULL,
                content_hash BLOB,
                created_at TEXT NOT NULL
            );
            ",
        )
        .unwrap();

        let storage = Storage { conn };
        storage.migrate().unwrap();

        let version = storage.get_schema_version().unwrap();
        assert_eq!(version, SCHEMA_VERSION);

        let schema_sql: String = storage
            .conn
            .query_row(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='embeddings'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(schema_sql.contains("PRIMARY KEY (doc_id, doc_type, model_id, chunk_index)"));
    }

    #[test]
    fn test_embedding_lookup_is_type_aware() {
        let storage = Storage::open_memory().unwrap();

        let emb_tweet = vec![0.1_f32, 0.2];
        let emb_like = vec![0.3_f32, 0.4];
        let hash_tweet = [1_u8; 32];
        let hash_like = [2_u8; 32];

        storage
            .store_embedding("123", "tweet", &emb_tweet, Some(&hash_tweet))
            .unwrap();
        storage
            .store_embedding("123", "like", &emb_like, Some(&hash_like))
            .unwrap();

        let got_tweet = storage.get_embedding("123", "tweet").unwrap();
        let got_like = storage.get_embedding("123", "like").unwrap();
        let got_missing = storage.get_embedding("123", "dm").unwrap();

        let assert_vec_approx = |left: &[f32], right: &[f32]| {
            assert_eq!(left.len(), right.len());
            for (a, b) in left.iter().zip(right.iter()) {
                assert!((a - b).abs() < 1e-3, "expected {b} ~= {a}");
            }
        };

        let got_tweet = got_tweet.expect("tweet embedding missing");
        let got_like = got_like.expect("like embedding missing");

        assert_vec_approx(&got_tweet, &emb_tweet);
        assert_vec_approx(&got_like, &emb_like);
        assert_eq!(got_missing, None);

        let hash_tweet_got = storage.get_embedding_hash("123", "tweet").unwrap();
        let hash_like_got = storage.get_embedding_hash("123", "like").unwrap();
        let hash_missing = storage.get_embedding_hash("123", "dm").unwrap();

        assert_eq!(hash_tweet_got, Some(hash_tweet));
        assert_eq!(hash_like_got, Some(hash_like));
        assert_eq!(hash_missing, None);
    }

    #[test]
    fn test_load_embedding_hashes_by_doc_matches_get() {
        let storage = Storage::open_memory().unwrap();

        let emb_tweet = vec![0.9_f32, 0.8];
        let emb_like = vec![0.7_f32, 0.6];
        let hash_tweet = [5_u8; 32];
        let hash_like = [6_u8; 32];

        storage
            .store_embedding("999", "tweet", &emb_tweet, Some(&hash_tweet))
            .unwrap();
        storage
            .store_embedding("999", "like", &emb_like, Some(&hash_like))
            .unwrap();

        let hashes_by_doc = storage.load_embedding_hashes_by_doc().unwrap();
        let tweet_hash = hashes_by_doc
            .get("999")
            .and_then(|by_type| by_type.get("tweet"))
            .copied();
        let like_hash = hashes_by_doc
            .get("999")
            .and_then(|by_type| by_type.get("like"))
            .copied();

        assert_eq!(
            tweet_hash,
            storage.get_embedding_hash("999", "tweet").unwrap()
        );
        assert_eq!(
            like_hash,
            storage.get_embedding_hash("999", "like").unwrap()
        );
        assert_eq!(
            hashes_by_doc
                .get("999")
                .and_then(|by_type| by_type.get("dm")),
            None
        );
    }

    #[test]
    fn test_load_embedding_hashes_for_docs_subset() {
        let storage = Storage::open_memory().unwrap();

        let emb_tweet = vec![0.1_f32, 0.2];
        let emb_like = vec![0.3_f32, 0.4];
        let hash_tweet = [11_u8; 32];
        let hash_like = [12_u8; 32];

        storage
            .store_embedding("alpha", "tweet", &emb_tweet, Some(&hash_tweet))
            .unwrap();
        storage
            .store_embedding("beta", "like", &emb_like, Some(&hash_like))
            .unwrap();

        let lookups = vec![
            ("alpha".to_string(), "tweet".to_string()),
            ("beta".to_string(), "like".to_string()),
            ("missing".to_string(), "dm".to_string()),
        ];
        let hashes = storage.load_embedding_hashes_for_docs(&lookups).unwrap();

        assert_eq!(
            hashes.get("alpha").and_then(|by_type| by_type.get("tweet")),
            Some(&hash_tweet)
        );
        assert_eq!(
            hashes.get("beta").and_then(|by_type| by_type.get("like")),
            Some(&hash_like)
        );
        assert_eq!(hashes.get("missing"), None);
    }

    #[test]
    fn test_load_embedding_hashes_for_docs_chunking() {
        let storage = Storage::open_memory().unwrap();

        let emb = vec![0.5_f32, 0.6];
        let hash = [33_u8; 32];
        storage
            .store_embedding("doc-0", "tweet", &emb, Some(&hash))
            .unwrap();

        let chunk_size = SQLITE_BATCH_SIZE / 2;
        let mut lookups: Vec<(String, String)> = Vec::with_capacity(chunk_size + 2);
        for i in 0..=chunk_size {
            lookups.push((format!("doc-{i}"), "tweet".to_string()));
        }

        let hashes = storage.load_embedding_hashes_for_docs(&lookups).unwrap();
        assert_eq!(
            hashes.get("doc-0").and_then(|by_type| by_type.get("tweet")),
            Some(&hash)
        );
        assert_eq!(
            hashes
                .get(&format!("doc-{chunk_size}"))
                .and_then(|by_type| by_type.get("tweet")),
            None
        );
    }

    #[test]
    fn test_load_embeddings_by_hashes() {
        let storage = Storage::open_memory().unwrap();

        let emb_tweet = vec![0.12_f32, 0.34];
        let emb_like = vec![0.56_f32, 0.78];
        let hash_tweet = [7_u8; 32];
        let hash_like = [8_u8; 32];

        storage
            .store_embedding("321", "tweet", &emb_tweet, Some(&hash_tweet))
            .unwrap();
        storage
            .store_embedding("321", "like", &emb_like, Some(&hash_like))
            .unwrap();

        let hashes = vec![hash_tweet, hash_like, [9_u8; 32]];
        let embeddings = storage.load_embeddings_by_hashes(&hashes).unwrap();
        assert_eq!(embeddings.len(), 2);

        let assert_vec_approx = |left: &[f32], right: &[f32]| {
            assert_eq!(left.len(), right.len());
            for (a, b) in left.iter().zip(right.iter()) {
                assert!((a - b).abs() < 1e-3, "expected {b} ~= {a}");
            }
        };

        assert_vec_approx(embeddings.get(&hash_tweet).unwrap(), &emb_tweet);
        assert_vec_approx(embeddings.get(&hash_like).unwrap(), &emb_like);
    }

    #[test]
    fn test_load_embeddings_by_type_avoids_collisions() {
        let storage = Storage::open_memory().unwrap();

        let emb_tweet = vec![0.11_f32, 0.22];
        let emb_like = vec![0.33_f32, 0.44];
        let hash_tweet = [3_u8; 32];
        let hash_like = [4_u8; 32];

        storage
            .store_embedding("42", "tweet", &emb_tweet, Some(&hash_tweet))
            .unwrap();
        storage
            .store_embedding("42", "like", &emb_like, Some(&hash_like))
            .unwrap();

        let all = storage.load_all_embeddings().unwrap();
        assert_eq!(all.len(), 2);

        let tweets = storage.load_embeddings_by_type("tweet").unwrap();
        assert_eq!(tweets.len(), 1);
        assert_eq!(tweets[0].0, "42");

        let likes = storage.load_embeddings_by_type("like").unwrap();
        assert_eq!(likes.len(), 1);
        assert_eq!(likes[0].0, "42");

        let assert_vec_approx = |left: &[f32], right: &[f32]| {
            assert_eq!(left.len(), right.len());
            for (a, b) in left.iter().zip(right.iter()) {
                assert!((a - b).abs() < 1e-3, "expected {b} ~= {a}");
            }
        };

        assert_vec_approx(&tweets[0].1, &emb_tweet);
        assert_vec_approx(&likes[0].1, &emb_like);
    }

    #[test]
    fn test_database_health_checks_pass() {
        let storage = Storage::open_memory().unwrap();
        let checks = storage.database_health_checks();

        let integrity = checks
            .iter()
            .find(|c| c.name == "PRAGMA integrity_check")
            .expect("integrity check missing");
        assert_eq!(integrity.status, CheckStatus::Pass);

        let schema = checks
            .iter()
            .find(|c| c.name == "Schema version")
            .expect("schema check missing");
        assert_eq!(schema.status, CheckStatus::Pass);
    }

    #[test]
    fn test_database_health_orphaned_fts() {
        let storage = Storage::open_memory().unwrap();

        storage
            .connection()
            .execute(
                "INSERT INTO fts_tweets (tweet_id, full_text) VALUES ('orphan', 'text')",
                [],
            )
            .unwrap();

        let checks = storage.database_health_checks();
        let orphaned = checks
            .iter()
            .find(|c| c.name == "FTS orphaned rows (tweets)")
            .expect("orphan check missing");
        assert_eq!(orphaned.status, CheckStatus::Warning);
    }

    #[test]
    fn test_store_embedding_with_model_id() {
        let storage = Storage::open_memory().unwrap();
        let embedding = vec![0.1_f32, 0.2, 0.3, 0.4];

        // Store with default model_id
        storage
            .store_embedding("doc1", "tweet", &embedding, None)
            .unwrap();

        // Store same doc with different model_id
        storage
            .store_embedding_with_model("doc1", "tweet", &embedding, None, "fast")
            .unwrap();
        storage
            .store_embedding_with_model("doc1", "tweet", &embedding, None, "quality")
            .unwrap();

        // All three should coexist (different PKs)
        let all = storage.load_all_embeddings().unwrap();
        let doc1_count = all.iter().filter(|(id, _, _)| id == "doc1").count();
        assert_eq!(
            doc1_count, 3,
            "should have 3 embeddings for doc1 (default, fast, quality)"
        );
    }

    #[test]
    fn abandoned_embedding_stage_preserves_vectors_chunks_and_identity() -> Result<()> {
        let storage = Storage::open_memory()?;
        let chunks = [(0..5, [1; 32]), (3..10, [2; 32])];
        storage.store_document_chunks(
            "post",
            "tweet",
            "default",
            &chunks,
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
        )?;
        storage.set_embedding_model("default", "old-model")?;
        let before = storage.load_all_embeddings_raw_filtered(Some("default"))?;
        let generation = storage.get_embedding_generation("default")?;
        {
            let stage = storage.stage_embedding_slot("default", true)?;
            assert!(
                stage
                    .storage()
                    .document_chunks_match("post", "tweet", "default", &chunks, 2)?
            );
            stage.storage().store_document_chunks(
                "post",
                "tweet",
                "default",
                &[(0..4, [3; 32])],
                &[vec![-1.0, 0.0]],
            )?;
            stage
                .storage()
                .set_embedding_model("default", "new-model")?;
            assert_eq!(
                storage.load_all_embeddings_raw_filtered(Some("default"))?,
                before
            );
            // A later inference failure/cancellation drops this stage.
        }
        assert_eq!(
            storage.load_all_embeddings_raw_filtered(Some("default"))?,
            before
        );
        assert!(storage.document_chunks_match("post", "tweet", "default", &chunks, 2)?);
        assert_eq!(
            storage.get_embedding_model("default")?.as_deref(),
            Some("old-model")
        );
        assert_eq!(storage.get_embedding_generation("default")?, generation);
        Ok(())
    }

    #[test]
    fn embedding_pipeline_revision_requires_publication_for_each_slot() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_tweets(&[create_test_tweet("post", "original body")])?;
        let slots = ["default", "fast", "quality"];
        for model_id in slots {
            assert_eq!(storage.get_embedding_pipeline_revision(model_id)?, None);
            storage.set_embedding_model(model_id, "current-model")?;
            assert_eq!(storage.get_embedding_pipeline_revision(model_id)?, None);
            let stage = storage.stage_embedding_slot(model_id, false)?;
            stage.storage().store_embedding_with_model(
                "post",
                "tweet",
                &[1.0, 0.0],
                None,
                model_id,
            )?;
            assert_eq!(storage.get_embedding_pipeline_revision(model_id)?, None);
            storage.publish_embedding_slot(stage, model_id, "current-model")?;
            assert_eq!(
                storage
                    .get_embedding_pipeline_revision(model_id)?
                    .as_deref(),
                Some(EMBEDDING_PIPELINE_REVISION)
            );
            storage.set_embedding_model(model_id, "current-model")?;
            assert_eq!(
                storage
                    .get_embedding_pipeline_revision(model_id)?
                    .as_deref(),
                Some(EMBEDDING_PIPELINE_REVISION)
            );
        }

        // Content invalidation removes obsolete vectors without changing the
        // pipeline that produced all surviving vectors in those slots.
        storage.store_tweets(&[create_test_tweet("post", "changed body")])?;
        for model_id in slots {
            assert_eq!(storage.embedding_count_for_model(model_id)?, 0);
            assert_eq!(
                storage
                    .get_embedding_pipeline_revision(model_id)?
                    .as_deref(),
                Some(EMBEDDING_PIPELINE_REVISION)
            );
        }

        for model_id in slots {
            let other_revisions: Vec<_> = slots
                .iter()
                .map(|slot| Ok((*slot, storage.get_embedding_pipeline_revision(slot)?)))
                .collect::<Result<_>>()?;
            storage.set_embedding_model(model_id, "replacement-model")?;
            assert_eq!(storage.get_embedding_pipeline_revision(model_id)?, None);
            for (other, revision) in other_revisions {
                if other != model_id {
                    assert_eq!(storage.get_embedding_pipeline_revision(other)?, revision);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn embedding_publication_replaces_only_the_selected_slot() -> Result<()> {
        let storage = Storage::open_memory()?;
        storage.store_embedding("obsolete", "like", &[1.0, 0.0], None)?;
        storage.set_embedding_model("default", "old-model")?;
        storage.store_embedding_with_model("keep", "tweet", &[0.0, 1.0], None, "quality")?;
        storage.set_embedding_model("quality", "quality-model")?;
        let generation = storage.get_embedding_generation("default")?;
        let quality_generation = storage.get_embedding_generation("quality")?;
        let quality_vectors = storage.load_all_embeddings_raw_filtered(Some("quality"))?;
        let stage = storage.stage_embedding_slot("default", false)?;
        let chunks = [(0..7, [4; 32]), (5..12, [5; 32])];
        stage.storage().store_document_chunks(
            "replacement",
            "tweet",
            "default",
            &chunks,
            &[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
        )?;
        storage.publish_embedding_slot(stage, "default", "new-model")?;
        assert!(storage.document_chunks_match("replacement", "tweet", "default", &chunks, 3)?);
        assert_eq!(storage.embedding_count_for_model("default")?, 2);
        assert_eq!(
            storage.get_embedding_model("default")?.as_deref(),
            Some("new-model")
        );
        assert_ne!(storage.get_embedding_generation("default")?, generation);
        assert_eq!(
            storage.load_all_embeddings_raw_filtered(Some("quality"))?,
            quality_vectors
        );
        assert_eq!(
            storage.get_embedding_generation("quality")?,
            quality_generation
        );
        assert_eq!(
            storage.get_embedding_model("quality")?.as_deref(),
            Some("quality-model")
        );
        Ok(())
    }

    #[test]
    fn embedding_publication_rolls_back_after_storage_failure() -> Result<()> {
        let storage = Storage::open_memory()?;
        storage.store_embedding("old", "tweet", &[1.0, 0.0], None)?;
        storage.set_embedding_model("default", "old-model")?;
        storage.set_meta("embedding_pipeline.default", "previous-pipeline")?;
        let before = storage.load_all_embeddings_raw_filtered(Some("default"))?;
        let generation = storage.get_embedding_generation("default")?;
        storage.conn.execute_batch(
            "CREATE TRIGGER reject_new_embedding BEFORE INSERT ON embeddings
             WHEN NEW.doc_id = 'replacement' BEGIN SELECT RAISE(ABORT, 'test failure'); END;",
        )?;
        let stage = storage.stage_embedding_slot("default", false)?;
        stage
            .storage()
            .store_embedding("replacement", "tweet", &[0.0, 1.0], None)?;
        assert!(
            storage
                .publish_embedding_slot(stage, "default", "new-model")
                .is_err()
        );
        assert_eq!(
            storage.load_all_embeddings_raw_filtered(Some("default"))?,
            before
        );
        assert_eq!(storage.get_embedding_generation("default")?, generation);
        assert_eq!(
            storage.get_embedding_model("default")?.as_deref(),
            Some("old-model")
        );
        assert_eq!(
            storage
                .get_embedding_pipeline_revision("default")?
                .as_deref(),
            Some("previous-pipeline")
        );
        Ok(())
    }

    #[test]
    fn embedding_publication_survives_metadata_only_archive_reimports() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("archive.db");
        let storage = Storage::open(&path)?;
        let mut writer = Storage::open(&path)?;
        let mut tweet = create_test_tweet("shared", "tweet content");
        let mut like = create_test_like("shared", Some("liked content"));
        let bookmark = Bookmark {
            tweet_id: "shared".into(),
            full_text: Some("bookmark content".into()),
        };
        let mut room = DmConversation {
            conversation_id: "test_conv".into(),
            messages: vec![create_test_dm("shared", "message content")],
        };
        let mut grok = create_test_grok_message("shared", "grok content");
        let import = |writer: &mut Storage, tweet: &Tweet, like: &Like,
                      room: &DmConversation, grok: &GrokMessage| -> Result<()> {
            writer.with_archive_transaction(|writer| {
                writer.store_tweets(std::slice::from_ref(tweet))?;
                writer.store_likes(std::slice::from_ref(like))?;
                writer.store_bookmarks(std::slice::from_ref(&bookmark))?;
                writer.store_dm_conversations(std::slice::from_ref(room))?;
                writer.store_grok_messages(std::slice::from_ref(grok))?;
                Ok(())
            })
        };
        import(&mut writer, &tweet, &like, &room, &grok)?;
        let before = storage.ensure_lexical_generation()?;
        let stage = storage.stage_embedding_slot("fast", false)?;
        stage.storage().store_embedding_with_model(
            "shared", "tweet", &[0.25, 0.75], None, "fast",
        )?;

        tweet.favorite_count += 1;
        like.expanded_url = Some("https://x.com/i/status/shared".into());
        room.messages[0].media_urls.push("attachment".into());
        grok.grok_mode = Some("updated".into());
        import(&mut writer, &tweet, &like, &room, &grok)?;
        import(&mut writer, &tweet, &like, &room, &grok)?;
        let after = storage.ensure_lexical_generation()?;
        assert_ne!(before, after);
        assert_eq!(Storage::embedding_source_id(&before), Storage::embedding_source_id(&after));
        storage.publish_embedding_slot(stage, "fast", "model")?;
        assert_eq!(storage.sample_embedding("fast")?, Some(vec![0.25, 0.75]));

        // An older xf writer always publishes a new opaque lexical identity.
        let stage = storage.stage_embedding_slot("fast", true)?;
        writer.set_meta("lexical_generation", "legacy-writer-token")?;
        assert!(storage.publish_embedding_slot(stage, "fast", "model").is_err());
        Ok(())
    }

    #[test]
    fn embedding_publication_rejects_concurrent_archive_changes() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("archive.db");
        let storage = Storage::open(&path)?;
        storage.store_embedding("old", "tweet", &[1.0, 0.0], None)?;
        storage.set_embedding_model("default", "old-model")?;
        let before = storage.load_all_embeddings_raw_filtered(Some("default"))?;
        let generation = storage.get_embedding_generation("default")?;
        let stage = storage.stage_embedding_slot("default", false)?;
        stage
            .storage()
            .store_embedding("replacement", "tweet", &[0.0, 1.0], None)?;
        let mut writer = Storage::open(&path)?;
        writer.store_likes(&[Like {
            tweet_id: "concurrent".to_string(),
            full_text: Some("added during inference".to_string()),
            expanded_url: None,
        }])?;
        let error = storage
            .publish_embedding_slot(stage, "default", "new-model")
            .unwrap_err();
        assert!(error.to_string().contains("Archive changed"), "{error}");
        assert_eq!(
            storage.load_all_embeddings_raw_filtered(Some("default"))?,
            before
        );
        assert_eq!(storage.get_embedding_generation("default")?, generation);
        assert_eq!(storage.get_all_likes(None)?.len(), 1);
        Ok(())
    }

    #[test]
    fn concurrent_embedding_stages_publish_independent_slots() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("archive.db");
        let mut first = Storage::open(&path)?;
        first.store_likes(&[Like {
            tweet_id: "doc".into(),
            full_text: Some("searchable".into()),
            expanded_url: None,
        }])?;
        let second = Storage::open(&path)?;
        let fast = first.stage_embedding_slot("fast", false)?;
        let quality = second.stage_embedding_slot("quality", false)?;
        let obsolete = second.stage_embedding_slot("fast", false)?;
        for (stage, slot) in [(&fast, "fast"), (&quality, "quality")] {
            stage
                .storage()
                .store_embedding_with_model("doc", "like", &[1.0, 0.0], None, slot)?;
        }
        let job = second.upsert_embedding_job("archive.db", "quality", 1)?;
        second.start_embedding_job(job)?;
        second.update_job_progress(job, 1)?;
        first.publish_embedding_slot(fast, "fast", "fast-model")?;
        second.publish_embedding_slot(quality, "quality", "quality-model")?;
        let stale = second.publish_embedding_slot(obsolete, "fast", "obsolete-model");
        assert!(stale.unwrap_err().is::<EmbeddingSourceChanged>());
        for (slot, model) in [("fast", "fast-model"), ("quality", "quality-model")] {
            assert_eq!(first.embedding_count_for_model(slot)?, 1);
            assert_eq!(first.get_embedding_model(slot)?.as_deref(), Some(model));
        }
        Ok(())
    }

    #[test]
    fn embedding_publication_rejects_invalid_vectors_without_touching_source() -> Result<()> {
        let storage = Storage::open_memory()?;
        storage.store_embedding("old", "tweet", &[1.0, 0.0], None)?;
        storage.set_embedding_model("default", "old-model")?;
        let before = storage.load_all_embeddings_raw_filtered(Some("default"))?;
        let generation = storage.get_embedding_generation("default")?;
        for invalid in [
            vec![1.0],
            vec![f32::NAN, 0.0],
            vec![f32::MAX, 0.0],
            Vec::new(),
        ] {
            let stage = storage.stage_embedding_slot("default", false)?;
            stage
                .storage()
                .store_embedding("valid", "tweet", &[1.0, 0.0], None)?;
            stage
                .storage()
                .store_embedding("invalid", "like", &invalid, None)?;
            assert!(
                storage
                    .publish_embedding_slot(stage, "default", "new-model")
                    .is_err()
            );
            assert_eq!(
                storage.load_all_embeddings_raw_filtered(Some("default"))?,
                before
            );
            assert_eq!(storage.get_embedding_generation("default")?, generation);
            assert_eq!(
                storage.get_embedding_model("default")?.as_deref(),
                Some("old-model")
            );
        }
        Ok(())
    }

    #[test]
    fn legacy_embedding_generation_is_persistent_and_database_specific() -> Result<()> {
        let first = Storage::open_memory()?;
        let second = Storage::open_memory()?;
        let token = first.ensure_embedding_generation("default")?;
        assert_eq!(token, first.ensure_embedding_generation("default")?);
        assert_eq!(
            Some(token.clone()),
            first.get_embedding_generation("default")?
        );
        assert_ne!(token, second.ensure_embedding_generation("default")?);
        assert_eq!(first.embedding_count()?, 0);
        assert_eq!(first.get_embedding_generation("quality")?, None);
        Ok(())
    }

    #[test]
    fn every_embedding_write_invalidates_only_its_slot_generation() -> Result<()> {
        let storage = Storage::open_memory()?;
        assert_eq!(storage.get_embedding_generation("default")?, None);
        storage.store_embedding_with_model("quality", "tweet", &[0.0, 1.0], None, "quality")?;
        let quality_generation = storage.get_embedding_generation("quality")?;
        let mut generations = HashSet::new();
        storage.store_embedding("doc", "tweet", &[1.0, 0.0], None)?;
        assert!(generations.insert(storage.get_embedding_generation("default")?.unwrap()));
        storage.store_embeddings_batch(&[(
            "like".to_string(),
            "like".to_string(),
            vec![1.0, 0.0],
            None,
        )])?;
        assert!(generations.insert(storage.get_embedding_generation("default")?.unwrap()));
        storage.store_document_chunks(
            "doc",
            "tweet",
            "default",
            &[(0..3, [1; 32])],
            &[vec![0.0, 1.0]],
        )?;
        assert!(generations.insert(storage.get_embedding_generation("default")?.unwrap()));
        storage.set_embedding_model("default", "first-model")?;
        assert!(generations.insert(storage.get_embedding_generation("default")?.unwrap()));
        let before_unchanged = storage.get_embedding_generation("default")?;
        storage.set_embedding_model("default", "first-model")?;
        assert_eq!(
            storage.get_embedding_generation("default")?,
            before_unchanged
        );
        storage.set_embedding_model("default", "second-model")?;
        assert!(generations.insert(storage.get_embedding_generation("default")?.unwrap()));
        assert_eq!(
            storage.get_embedding_generation("quality")?,
            quality_generation
        );
        storage.clear_embeddings()?;
        assert!(generations.insert(storage.get_embedding_generation("default")?.unwrap()));
        assert_ne!(
            storage.get_embedding_generation("quality")?,
            quality_generation
        );
        let rebuilt = Storage::open_memory()?;
        rebuilt.store_embedding("doc", "tweet", &[1.0, 0.0], None)?;
        assert!(generations.insert(rebuilt.get_embedding_generation("default")?.unwrap()));
        assert!(
            generations.iter().all(
                |token| token.len() == 32 && token.bytes().all(|byte| byte.is_ascii_hexdigit())
            )
        );
        Ok(())
    }

    #[test]
    fn source_edits_invalidate_chunks_in_all_slots_without_touching_other_types() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut post = create_test_tweet("shared", "original post");
        storage.store_tweets(&[post.clone(), create_test_tweet("retained", "retained post")])?;
        storage.store_likes(&[create_test_like("shared", Some("liked content"))])?;
        let slots = ["default", "fast", "quality"];
        let mut generations = HashMap::new();
        for slot in slots {
            storage.store_document_chunks(
                "shared",
                "tweet",
                slot,
                &[(0..8, [1; 32]), (8..13, [2; 32])],
                &[vec![1.0, 0.0], vec![0.0, 1.0]],
            )?;
            storage.store_embedding_with_model("retained", "tweet", &[0.0, 1.0], None, slot)?;
            storage.store_embedding_with_model("shared", "like", &[1.0, 0.0], None, slot)?;
            generations.insert(slot, storage.get_embedding_generation(slot)?);
        }
        storage.store_embedding_with_model("retained", "tweet", &[1.0, 0.0], None, "unaffected")?;
        let unaffected_generation = storage.get_embedding_generation("unaffected")?;

        // Engagement and other metadata do not change the embedding input.
        post.favorite_count = 100;
        storage.store_tweets(std::slice::from_ref(&post))?;
        storage.store_tweets(std::slice::from_ref(&post))?;
        for slot in slots {
            assert_eq!(storage.embedding_count_for_model(slot)?, 4);
            assert_eq!(storage.get_embedding_generation(slot)?, generations[slot]);
        }

        post.full_text = "changed post".into();
        storage.store_tweets(&[post])?;
        for slot in slots {
            let remaining = storage.load_all_embeddings_filtered(Some(slot))?;
            assert_eq!(remaining.len(), 2);
            assert!(remaining.iter().any(|(id, kind, vector)| {
                id == "shared" && kind == "like" && vector == &[1.0, 0.0]
            }));
            assert!(remaining.iter().any(|(id, kind, vector)| {
                id == "retained" && kind == "tweet" && vector == &[0.0, 1.0]
            }));
            assert_ne!(storage.get_embedding_generation(slot)?, generations[slot]);
        }
        assert_eq!(storage.embedding_count_for_model("unaffected")?, 1);
        assert_eq!(
            storage.get_embedding_generation("unaffected")?,
            unaffected_generation
        );
        Ok(())
    }

    #[test]
    fn non_post_content_changes_and_removals_invalidate_only_their_vectors() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let timestamp = epoch_utc() + Duration::nanoseconds(123_456_789);
        let grok_id = "chat_with_underscores_0_123456789_user%5Fname";
        let documents = [
            ("shared", "like"),
            ("shared", "dm"),
            ("bm_shared", "bookmark"),
            (grok_id, "grok"),
        ];
        let persist = |storage: &mut Storage, kind: &str, text: Option<&str>| -> Result<()> {
            match kind {
                "like" => {
                    storage.store_likes(&[create_test_like("shared", text)])?;
                }
                "dm" => {
                    storage.store_dm_conversations(&[DmConversation {
                        conversation_id: "test_conv".into(),
                        messages: vec![create_test_dm("shared", text.unwrap_or_default())],
                    }])?;
                }
                "bookmark" => {
                    storage.store_bookmarks(&[Bookmark {
                        tweet_id: "shared".into(),
                        full_text: text.map(str::to_owned),
                    }])?;
                }
                "grok" => {
                    storage.store_grok_messages(&[GrokMessage {
                        chat_id: "chat_with_underscores".into(),
                        sender: "user_name".into(),
                        created_at: timestamp,
                        ..create_test_grok_message("unused", text.unwrap_or_default())
                    }])?;
                }
                _ => unreachable!(),
            }
            Ok(())
        };
        let slots = ["default", "fast", "quality"];
        for (_, kind) in documents {
            persist(&mut storage, kind, Some("original content"))?;
        }

        // Exercise edits, NULL removal, restoring text, and explicit empty text.
        let mut previous = Some("original content");
        for replacement in [
            Some("edited content"),
            None,
            Some("restored content"),
            Some(""),
        ] {
            for (id, kind) in documents {
                for slot in slots {
                    storage.store_document_chunks(
                        id,
                        kind,
                        slot,
                        &[(0..8, [1; 32]), (6..16, [2; 32])],
                        &[vec![1.0, 0.0], vec![0.0, 1.0]],
                    )?;
                }
            }
            if previous.is_some_and(|text| !text.is_empty()) {
                let unchanged: Vec<_> = slots
                    .iter()
                    .map(|slot| storage.get_embedding_generation(slot))
                    .collect::<Result<_>>()?;
                for (_, kind) in documents {
                    persist(&mut storage, kind, previous)?;
                }
                for (slot, generation) in slots.into_iter().zip(unchanged) {
                    assert_eq!(storage.embedding_count_for_model(slot)?, 8);
                    assert_eq!(storage.get_embedding_generation(slot)?, generation);
                }
            }
            for (position, (id, kind)) in documents.iter().enumerate() {
                let before: Vec<_> = slots
                    .iter()
                    .map(|slot| storage.get_embedding_generation(slot))
                    .collect::<Result<_>>()?;
                let input_before = storage.ensure_lexical_generation()?;
                persist(&mut storage, kind, replacement)?;
                let input_after = storage.ensure_lexical_generation()?;
                assert_ne!(
                    Storage::embedding_source_id(&input_before),
                    Storage::embedding_source_id(&input_after),
                    "{kind} source body changed"
                );
                for (slot, generation) in slots.into_iter().zip(before) {
                    let remaining = storage.load_all_embeddings_filtered(Some(slot))?;
                    assert_eq!(remaining.len(), 2 * (documents.len() - position - 1));
                    assert!(remaining.iter().all(|(remaining_id, remaining_kind, _)| {
                        remaining_id != id || remaining_kind != kind
                    }));
                    assert_ne!(storage.get_embedding_generation(slot)?, generation);
                    // Reimporting the same content cannot perturb the cache identity.
                    let after = storage.get_embedding_generation(slot)?;
                    persist(&mut storage, kind, replacement)?;
                    assert_eq!(storage.get_embedding_generation(slot)?, after);
                }
                if replacement.is_none_or(str::is_empty) {
                    // Older imports could leave vectors for source records
                    // that were already empty. Reimport repairs those too.
                    for slot in slots {
                        storage.store_embedding_with_model(id, kind, &[1.0, 0.0], None, slot)?;
                    }
                    persist(&mut storage, kind, replacement)?;
                    for slot in slots {
                        assert_eq!(
                            storage.embedding_count_for_model(slot)?,
                            i64::try_from(2 * (documents.len() - position - 1))?
                        );
                    }
                }
            }
            previous = replacement;
        }
        Ok(())
    }

    #[test]
    fn failed_source_updates_roll_back_vectors_and_cache_generations() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_tweets(&[create_test_tweet("kept", "original content")])?;
        storage.store_embedding("kept", "tweet", &[1.0, 0.0], None)?;
        let generation = storage.get_embedding_generation("default")?;
        storage.connection().execute_batch(
            "CREATE TRIGGER reject_source_update BEFORE INSERT ON tweets
             WHEN NEW.id = 'rejected'
             BEGIN SELECT RAISE(ABORT, 'test source write failure'); END;",
        )?;

        let error = storage.store_tweets(&[
            create_test_tweet("kept", "changed content"),
            create_test_tweet("rejected", "later failure"),
        ]);
        assert!(error.is_err());
        assert_eq!(
            storage.get_tweet("kept")?.unwrap().full_text,
            "original content"
        );
        assert_eq!(storage.search_tweets("original", 10)?.len(), 1);
        assert!(storage.search_tweets("changed", 10)?.is_empty());
        assert_eq!(storage.embedding_count_for_model("default")?, 1);
        assert_eq!(storage.get_embedding_generation("default")?, generation);

        // Cache-token failures must also roll back the already written source
        // and FTS changes, not leave a cache that falsely looks current.
        storage.connection().execute_batch(
            "CREATE TRIGGER reject_generation_update BEFORE INSERT ON meta
             WHEN NEW.key = 'embedding_generation.default'
             BEGIN SELECT RAISE(ABORT, 'test generation write failure'); END;",
        )?;
        assert!(
            storage
                .store_tweets(&[create_test_tweet("kept", "changed content")])
                .is_err()
        );
        assert_eq!(
            storage.get_tweet("kept")?.unwrap().full_text,
            "original content"
        );
        assert_eq!(storage.search_tweets("original", 10)?.len(), 1);
        assert!(storage.search_tweets("changed", 10)?.is_empty());
        assert_eq!(storage.embedding_count_for_model("default")?, 1);
        assert_eq!(storage.get_embedding_generation("default")?, generation);
        Ok(())
    }

    #[test]
    // One fixture exercises rollback, migration, reopen, and later source edits.
    #[allow(clippy::too_many_lines)]
    fn v15_grok_document_ids_preserve_unique_chunks_and_retire_collisions_atomically() -> Result<()>
    {
        use crate::search::DocLookup;

        let directory = tempfile::tempdir()?;
        let path = directory.path().join("archive.db");
        let mut storage = Storage::open(&path)?;
        let mut messages = [
            GrokMessage {
                chat_id: "a_1_0_user".into(),
                created_at: DateTime::from_timestamp(2, 0).unwrap(),
                sender: "assistant".into(),
                ..create_test_grok_message("unused", "needle retained response")
            },
            GrokMessage {
                chat_id: "a".into(),
                created_at: DateTime::from_timestamp(1, 0).unwrap(),
                sender: "user_2_0_assistant".into(),
                ..create_test_grok_message("unused", "needle changed response")
            },
            GrokMessage {
                chat_id: "chat_雪_%".into(),
                created_at: DateTime::from_timestamp(3, 123).unwrap(),
                sender: "user_name".into(),
                ..create_test_grok_message("unused", "needle underscore response")
            },
            GrokMessage {
                chat_id: "chat_雪_%".into(),
                created_at: DateTime::from_timestamp(3, 123).unwrap(),
                sender: "user%5Fname".into(),
                ..create_test_grok_message("unused", "needle literal escape response")
            },
            GrokMessage {
                created_at: epoch_utc(),
                ..create_test_grok_message("stable", "needle ordinary response")
            },
        ];
        storage.store_grok_messages(&messages)?;
        let ids: Vec<_> = messages
            .iter()
            .map(GrokMessage::search_document_id)
            .collect();
        let legacy_ids: Vec<_> = messages
            .iter()
            .map(|message| {
                format!(
                    "{}_{}_{}_{}",
                    message.chat_id,
                    message.created_at.timestamp(),
                    message.created_at.timestamp_subsec_nanos(),
                    message.sender
                )
            })
            .collect();
        assert_eq!(legacy_ids[0], legacy_ids[1]);
        assert_eq!(
            ids[2], legacy_ids[3],
            "exercise overlapping old and new keys"
        );
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            for (id, value) in [(&legacy_ids[0], 1), (&legacy_ids[2], 2)] {
                storage.store_document_chunks(
                    id,
                    "grok",
                    slot,
                    &[(0..8, [value; 32]), (5..20, [value + 1; 32])],
                    &[vec![1.0, 0.0], vec![0.0, 1.0]],
                )?;
            }
            storage.store_document_chunks(
                &legacy_ids[3],
                "grok",
                slot,
                &[(2..24, [9; 32])],
                &[vec![0.5, -0.5]],
            )?;
            storage.store_embedding_with_model(&ids[4], "grok", &[0.25, 0.75], None, slot)?;
            storage.store_embedding_with_model(
                &legacy_ids[0],
                "tweet",
                &[0.75, 0.25],
                None,
                slot,
            )?;
            storage.store_embedding_with_model(
                "missing_0_0_user",
                "grok",
                &[1.0, 0.0],
                None,
                slot,
            )?;
        }
        storage.store_embedding_with_model(&ids[4], "grok", &[0.25, 0.75], None, "stable")?;
        storage.store_embedding_with_model(
            &legacy_ids[0],
            "tweet",
            &[0.75, 0.25],
            None,
            "stable",
        )?;
        let payload = |db: &Storage, id: &str, kind: &str| -> Result<Vec<String>> {
            Ok(db
                .conn
                .prepare(
                    "SELECT json_array(model_id, chunk_index, chunk_start, chunk_end,
                     hex(embedding), hex(content_hash), created_at)
                 FROM embeddings WHERE doc_id = ? AND doc_type = ?
                 ORDER BY model_id, chunk_index",
                )?
                .query_map(params![id, kind], |row| row.get(0))?
                .collect::<rusqlite::Result<_>>()?)
        };
        let old_payloads: Vec<_> = [&legacy_ids[0], &legacy_ids[2], &legacy_ids[3], &ids[4]]
            .into_iter()
            .map(|id| payload(&storage, id, "grok"))
            .collect::<Result<_>>()?;
        let typed_payload = payload(&storage, &legacy_ids[0], "tweet")?;
        let sources = serde_json::to_value(storage.get_all_grok_messages(None)?)?;
        let lexical = storage.ensure_lexical_generation()?;
        let generations: Vec<_> = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<_>>()?;
        let stable_generation = storage.get_embedding_generation("stable")?;
        storage.set_schema_version(15)?;
        storage.conn.execute_batch(
            "CREATE TEMP TRIGGER stop_grok_upgrade BEFORE INSERT ON meta
             WHEN NEW.key = 'schema_version' BEGIN SELECT RAISE(ABORT, 'test failure'); END;",
        )?;
        assert!(storage.migrate().is_err());
        assert_eq!(storage.get_schema_version()?, 15);
        assert_eq!(storage.ensure_lexical_generation()?, lexical);
        for (id, expected) in [&legacy_ids[0], &legacy_ids[2], &legacy_ids[3], &ids[4]]
            .into_iter()
            .zip(&old_payloads)
        {
            assert_eq!(&payload(&storage, id, "grok")?, expected);
        }
        for (slot, generation) in slots.into_iter().zip(&generations) {
            assert_eq!(storage.embedding_count_for_model(slot)?, 8);
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
        }
        assert_eq!(
            storage.conn.query_row(
                "SELECT COUNT(*) FROM sqlite_schema
             WHERE name IN ('grok_document_ids_v16', 'grok_embeddings_v16')",
                [],
                |row| row.get::<_, i64>(0),
            )?,
            0
        );

        storage
            .conn
            .execute_batch("DROP TRIGGER stop_grok_upgrade;")?;
        storage.migrate()?;
        assert_eq!(storage.get_schema_version()?, SCHEMA_VERSION);
        assert_eq!(
            serde_json::to_value(storage.get_all_grok_messages(None)?)?,
            sources
        );
        assert_eq!(storage.search_grok("needle", 10)?.len(), messages.len());
        assert!(payload(&storage, &ids[0], "grok")?.is_empty());
        assert!(payload(&storage, &ids[1], "grok")?.is_empty());
        assert!(payload(&storage, "missing_0_0_user", "grok")?.is_empty());
        assert_eq!(payload(&storage, &ids[2], "grok")?, old_payloads[1]);
        assert_eq!(payload(&storage, &ids[3], "grok")?, old_payloads[2]);
        assert_eq!(payload(&storage, &ids[4], "grok")?, old_payloads[3]);
        assert_eq!(payload(&storage, &legacy_ids[0], "tweet")?, typed_payload);
        for (slot, generation) in slots.into_iter().zip(&generations) {
            assert_eq!(storage.embedding_count_for_model(slot)?, 5);
            assert_ne!(&storage.get_embedding_generation(slot)?, generation);
        }
        assert_eq!(
            storage.get_embedding_generation("stable")?,
            stable_generation
        );
        assert_ne!(
            Storage::embedding_source_id(&storage.ensure_lexical_generation()?),
            Storage::embedding_source_id(&lexical),
        );
        let migrated_generation = storage.ensure_lexical_generation()?;
        let migrated_slots: Vec<_> = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<_>>()?;
        drop(storage);
        let mut storage = Storage::open(&path)?;
        assert_eq!(storage.ensure_lexical_generation()?, migrated_generation);
        for (slot, generation) in slots.into_iter().zip(migrated_slots) {
            assert_eq!(storage.get_embedding_generation(slot)?, generation);
        }

        // Every reader must agree with vector keys and preserve requested order.
        let mut documents = storage.embedding_documents();
        let inputs = documents.next_batch()?.unwrap();
        assert_eq!(inputs.len(), messages.len());
        assert!(documents.next_batch()?.is_none());
        for message in &messages {
            assert!(
                inputs
                    .iter()
                    .any(|(id, text, kind)| id == &message.search_document_id()
                        && text == &message.message
                        && *kind == "grok")
            );
        }
        let ranked = storage.search_fts_ranked("needle", None, None)?;
        let expected_ids: HashSet<_> = ids.iter().cloned().collect();
        assert_eq!(
            ranked
                .iter()
                .map(|row| row.id.clone())
                .collect::<HashSet<_>>(),
            expected_ids
        );
        let lookups: Vec<_> = [1, 0, 3, 2, 1]
            .into_iter()
            .map(|index| DocLookup::with_type(&ids[index], "grok"))
            .collect();
        let hydrated = storage.get_search_results_by_ids(&lookups)?;
        for (row, index) in hydrated.iter().zip([1, 0, 3, 2, 1]) {
            let row = row.as_ref().unwrap();
            assert_eq!(row.text, messages[index].message);
            assert_eq!(row.metadata["chat_id"], messages[index].chat_id);
            assert_eq!(row.metadata["sender"], messages[index].sender);
        }
        for message in &messages {
            let scope = storage
                .grok_search_scope(Some(&message.chat_id), Some(&message.sender))?
                .unwrap();
            let results = scope.search_fts(&storage, "needle", 10)?;
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].id, message.search_document_id());
        }

        // Regenerated colliding messages now have independent invalidation keys.
        for slot in slots {
            for id in &ids[..2] {
                storage.store_embedding_with_model(id, "grok", &[1.0, 0.0], None, slot)?;
            }
        }
        let retained = payload(&storage, &ids[0], "grok")?;
        messages[1].message = "needle revised response".into();
        storage.store_grok_messages(std::slice::from_ref(&messages[1]))?;
        assert!(payload(&storage, &ids[1], "grok")?.is_empty());
        assert_eq!(payload(&storage, &ids[0], "grok")?, retained);
        assert_eq!(payload(&storage, &legacy_ids[0], "tweet")?, typed_payload);
        assert_eq!(storage.search_grok("retained", 10)?.len(), 1);
        assert_eq!(storage.search_grok("revised", 10)?.len(), 1);
        Ok(())
    }

    #[test]
    fn v15_ordinary_grok_ids_preserve_existing_index_generations() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let message = GrokMessage {
            created_at: epoch_utc(),
            ..create_test_grok_message("chat_with_underscores", "ordinary content")
        };
        storage.store_grok_messages(std::slice::from_ref(&message))?;
        let id = message.search_document_id();
        assert_eq!(id, "chat_with_underscores_0_0_user");
        storage.store_embedding(&id, "grok", &[1.0, 0.0], None)?;
        let vectors = storage.get_embedding_generation("default")?;
        let lexical = storage.ensure_lexical_generation()?;
        storage.set_schema_version(15)?;
        storage.migrate()?;
        assert_eq!(storage.get_embedding_generation("default")?, vectors);
        assert_eq!(storage.ensure_lexical_generation()?, lexical);
        assert_eq!(
            storage.load_all_embeddings_filtered(Some("default"))?.len(),
            1
        );
        Ok(())
    }

    #[test]
    fn v10_grok_duplicates_reconcile_search_and_vectors_atomically() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut message = GrokMessage {
            created_at: epoch_utc(),
            ..create_test_grok_message("legacy_chat", "obsolete wording")
        };
        let same = GrokMessage {
            created_at: epoch_utc(),
            ..create_test_grok_message("other", "unchanged")
        };
        storage.store_grok_messages(&[message.clone(), same])?;
        storage.set_schema_version(10)?;
        storage.conn.execute_batch(
            "DROP INDEX idx_grok_identity;
             DROP INDEX idx_dm_sender_conversation;
             CREATE INDEX idx_grok_identity ON grok_messages(chat_id, created_at, sender);
             INSERT INTO grok_messages (chat_id, created_at, sender, message, grok_mode)
             SELECT chat_id, created_at, sender,
                    CASE chat_id WHEN 'legacy_chat' THEN 'corrected wording' ELSE message END,
                    'winner' FROM grok_messages;
             INSERT INTO fts_grok (rowid, grok_id, message)
             SELECT id + 100, CAST(id AS TEXT), message FROM grok_messages WHERE grok_mode = 'winner';",
        )?;
        let doc_id = "legacy_chat_0_0_user";
        let mut generations = Vec::new();
        for slot in ["default", "fast", "quality"] {
            storage.store_embedding_with_model(doc_id, "grok", &[1.0], None, slot)?;
            generations.push((slot, storage.get_embedding_generation(slot)?));
        }
        storage.store_embedding_with_model("other_0_0_user", "grok", &[0.5], None, "stable")?;
        storage.store_embedding_with_model(doc_id, "tweet", &[0.25], None, "stable")?;
        let stable = storage.get_embedding_generation("stable")?;
        let before = storage.lexical_generation()?;
        let current_id = |db: &Storage| -> rusqlite::Result<i64> {
            db.conn.query_row(
                "SELECT MAX(id) FROM grok_messages WHERE chat_id = 'legacy_chat'",
                [],
                |row| row.get(0),
            )
        };
        let winner = current_id(&storage)?;

        storage.conn.execute_batch(
            "CREATE TEMP TRIGGER stop_upgrade BEFORE INSERT ON meta
             WHEN NEW.key = 'schema_version' BEGIN SELECT RAISE(ABORT, 'test failure'); END;",
        )?;
        assert!(storage.migrate().is_err());
        assert_eq!(storage.get_schema_version()?, 10);
        assert_eq!(storage.get_all_grok_messages(None)?.len(), 4);
        assert_eq!(storage.search_grok("obsolete", 10)?.len(), 1);
        assert_eq!(storage.lexical_generation()?, before);
        for (slot, generation) in &generations {
            assert_eq!(storage.embedding_count_for_model(slot)?, 1);
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
        }

        storage.conn.execute_batch("DROP TRIGGER stop_upgrade;")?;
        storage.migrate()?;
        storage.conn.prepare(
            "SELECT id FROM direct_messages INDEXED BY idx_dm_sender_conversation
             WHERE sender_id = ? AND conversation_id = ?",
        )?;
        assert_eq!(storage.get_all_grok_messages(None)?.len(), 2);
        assert_eq!(current_id(&storage)?, winner);
        assert!(storage.search_grok("obsolete", 10)?.is_empty());
        assert_eq!(
            storage.search_grok("corrected", 10)?[0]
                .grok_mode
                .as_deref(),
            Some("winner")
        );
        assert_eq!(storage.search_grok("unchanged", 10)?.len(), 1);
        assert_ne!(storage.lexical_generation()?, before);
        for (slot, generation) in generations {
            assert_eq!(storage.embedding_count_for_model(slot)?, 0);
            assert_ne!(storage.get_embedding_generation(slot)?, generation);
        }
        assert_eq!(storage.embedding_count_for_model("stable")?, 2);
        assert_eq!(storage.get_embedding_generation("stable")?, stable);

        message.message = "newest revision".into();
        storage.store_grok_messages(std::slice::from_ref(&message))?;
        storage.store_grok_messages(&[message])?;
        assert!(storage.search_grok("corrected", 10)?.is_empty());
        assert_eq!(storage.search_grok("newest", 10)?.len(), 1);
        assert_eq!(storage.get_all_grok_messages(None)?.len(), 2);
        assert_eq!(current_id(&storage)?, winner);
        Ok(())
    }

    #[test]
    fn test_primary_embedding_model_infers_only_unambiguous_slots() -> Result<()> {
        let cases: &[(&[&str], &str)] = &[
            (&[], "default"),
            (&[""], "default"),
            (&["default"], "default"),
            (&["", "default"], "default"),
            (&["fast"], "fast"),
            (&["", "fast"], "fast"),
            (&["quality"], "quality"),
            (&["", "quality"], "quality"),
            (&["fast", "quality"], "quality"),
            (&["", "fast", "quality"], "quality"),
        ];
        for &(slots, expected) in cases {
            let storage = Storage::open_memory()?;
            for slot in slots {
                storage.store_embedding_with_model("doc", "tweet", &[0.5; 4], None, slot)?;
            }
            assert_eq!(storage.primary_embedding_model_id()?, expected, "{slots:?}");
            assert_eq!(storage.get_meta("primary_embedding_model_id")?, None);
        }
        Ok(())
    }

    #[test]
    fn test_primary_embedding_model_rejects_ambiguous_and_unknown_slots() -> Result<()> {
        let ambiguous: &[&[&str]] = &[
            &["default", "fast"],
            &["default", "quality"],
            &["default", "fast", "quality"],
        ];
        for slots in ambiguous {
            let storage = Storage::open_memory()?;
            for slot in *slots {
                storage.store_embedding_with_model("doc", "tweet", &[0.5; 4], None, slot)?;
            }
            let error = storage
                .primary_embedding_model_id()
                .unwrap_err()
                .to_string();
            assert!(error.contains("Ambiguous"), "{error}");
            assert!(error.contains("reindex"), "{error}");
            assert!(error.contains("--two-tier"), "{error}");
        }

        for unknown in ["custom", " fast", "FAST"] {
            let storage = Storage::open_memory()?;
            storage.store_embedding_with_model("doc", "tweet", &[0.5; 4], None, unknown)?;
            let error = storage
                .primary_embedding_model_id()
                .unwrap_err()
                .to_string();
            assert!(error.contains("Unknown"), "{error}");
            assert!(error.contains(unknown), "{error}");
            assert!(error.contains("reindex"), "{error}");
        }
        Ok(())
    }

    #[test]
    fn test_primary_embedding_model_pointer_wins_without_changing_model_metadata() -> Result<()> {
        let storage = Storage::open_memory()?;
        for slot in ["default", "quality", "custom", ""] {
            storage.store_embedding_with_model("doc", "tweet", &[0.5; 4], None, slot)?;
        }
        let model_names = [
            ("default", "original-default-model"),
            ("fast", "original-fast-model"),
            ("quality", "original-quality-model"),
        ];
        for (slot, model_name) in model_names {
            storage.set_embedding_model(slot, model_name)?;
        }

        for slot in ["default", "quality", "fast"] {
            storage.set_primary_embedding_model_id(slot)?;
            assert_eq!(storage.primary_embedding_model_id()?, slot);
            assert_eq!(
                storage.get_meta("primary_embedding_model_id")?.as_deref(),
                Some(slot)
            );
        }
        assert_eq!(storage.embedding_count_for_model("fast")?, 0);
        for (slot, model_name) in model_names {
            assert_eq!(
                storage.get_embedding_model(slot)?.as_deref(),
                Some(model_name)
            );
        }
        Ok(())
    }

    #[test]
    fn test_primary_embedding_model_rejects_invalid_pointer_metadata() -> Result<()> {
        let storage = Storage::open_memory()?;
        storage.store_embedding("doc", "tweet", &[0.5; 4], None)?;
        storage.set_primary_embedding_model_id("quality")?;
        for invalid in ["", "custom", " default", "QUALITY"] {
            assert!(storage.set_primary_embedding_model_id(invalid).is_err());
            assert_eq!(storage.primary_embedding_model_id()?, "quality");

            storage.set_meta("primary_embedding_model_id", invalid)?;
            let error = storage
                .primary_embedding_model_id()
                .unwrap_err()
                .to_string();
            assert!(error.contains("primary_embedding_model_id"), "{error}");
            assert!(error.contains("reindex"), "{error}");
            storage.set_primary_embedding_model_id("quality")?;
        }
        Ok(())
    }

    #[test]
    fn test_primary_embedding_model_propagates_database_errors() -> Result<()> {
        let storage = Storage::open_memory()?;
        storage.conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            params!["primary_embedding_model_id", vec![0_u8]],
        )?;
        assert!(storage.primary_embedding_model_id().is_err());

        storage
            .conn
            .execute_batch("ALTER TABLE meta RENAME TO unavailable_meta")?;
        assert!(storage.primary_embedding_model_id().is_err());
        assert!(storage.set_primary_embedding_model_id("fast").is_err());

        let missing_embeddings = Storage::open_memory()?;
        missing_embeddings
            .conn
            .execute_batch("ALTER TABLE embeddings RENAME TO unavailable_embeddings")?;
        assert!(missing_embeddings.primary_embedding_model_id().is_err());
        assert!(
            missing_embeddings
                .embedding_count_for_model("fast")
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_embedding_count_for_model_isolates_slots() -> Result<()> {
        let storage = Storage::open_memory()?;
        assert_eq!(storage.embedding_count_for_model("default")?, 0);
        for slot in ["default", "fast", "quality", ""] {
            storage.store_embedding_with_model("doc", "tweet", &[0.5; 4], None, slot)?;
        }
        storage.store_embedding_with_model("doc", "like", &[0.5; 4], None, "fast")?;

        assert_eq!(storage.embedding_count()?, 5);
        assert_eq!(storage.embedding_count_for_model("default")?, 1);
        assert_eq!(storage.embedding_count_for_model("fast")?, 2);
        assert_eq!(storage.embedding_count_for_model("quality")?, 1);
        assert_eq!(storage.embedding_count_for_model("")?, 1);
        assert_eq!(storage.embedding_count_for_model("missing")?, 0);
        Ok(())
    }

    #[test]
    fn test_load_filtered_by_model() {
        let storage = Storage::open_memory().unwrap();
        let emb_fast = vec![1.0_f32, 0.0, 0.0, 0.0];
        let emb_quality = vec![0.0_f32, 1.0, 0.0, 0.0];

        storage
            .store_embedding_with_model("doc1", "tweet", &emb_fast, None, "fast")
            .unwrap();
        storage
            .store_embedding_with_model("doc1", "tweet", &emb_quality, None, "quality")
            .unwrap();
        storage
            .store_embedding_with_model("doc2", "like", &emb_fast, None, "fast")
            .unwrap();

        // Filter by "fast" model
        let fast_only = storage.load_all_embeddings_filtered(Some("fast")).unwrap();
        assert_eq!(fast_only.len(), 2);

        // Filter by "quality" model
        let quality_only = storage
            .load_all_embeddings_filtered(Some("quality"))
            .unwrap();
        assert_eq!(quality_only.len(), 1);
        assert_eq!(quality_only[0].0, "doc1");

        // No filter returns all
        let all = storage.load_all_embeddings_filtered(None).unwrap();
        assert_eq!(all.len(), 3);

        // Raw filtered
        let fast_raw = storage
            .load_all_embeddings_raw_filtered(Some("fast"))
            .unwrap();
        assert_eq!(fast_raw.len(), 2);
    }

    #[test]
    fn test_schema_migration_v5() {
        // Open in-memory creates schema at current version (now v6 after
        // the bookmarks_count migration) with embedding_jobs table.
        // Verify the tables exist and work. The hard-coded version here
        // tracks SCHEMA_VERSION at the top of this file; bump both
        // together when adding a new migration.
        let storage = Storage::open_memory().unwrap();
        let version = storage.get_schema_version().unwrap();
        assert_eq!(version, SCHEMA_VERSION);

        // Store with model_id should work
        storage
            .store_embedding_with_model("d1", "tweet", &[0.5; 4], None, "fast")
            .unwrap();
        storage
            .store_embedding_with_model("d1", "tweet", &[0.5; 4], None, "quality")
            .unwrap();

        let fast = storage.load_all_embeddings_filtered(Some("fast")).unwrap();
        assert_eq!(fast.len(), 1);
        let quality = storage
            .load_all_embeddings_filtered(Some("quality"))
            .unwrap();
        assert_eq!(quality.len(), 1);
    }

    #[test]
    #[allow(clippy::type_complexity)]
    fn test_store_embeddings_batch_with_model() {
        let storage = Storage::open_memory().unwrap();
        let batch: Vec<(String, String, Vec<f32>, Option<[u8; 32]>)> = vec![
            ("d1".into(), "tweet".into(), vec![0.1; 4], None),
            ("d2".into(), "like".into(), vec![0.2; 4], None),
        ];

        let count = storage
            .store_embeddings_batch_with_model(&batch, "fast")
            .unwrap();
        assert_eq!(count, 2);

        let fast = storage.load_all_embeddings_filtered(Some("fast")).unwrap();
        assert_eq!(fast.len(), 2);

        // Default model should have zero
        let default_embs = storage
            .load_all_embeddings_filtered(Some("default"))
            .unwrap();
        assert_eq!(default_embs.len(), 0);
    }

    #[test]
    fn test_load_hashes_and_embeddings_by_model() {
        let storage = Storage::open_memory().unwrap();
        let hash_a = [0xAA_u8; 32];
        let hash_b = [0xBB_u8; 32];
        let emb_fast = vec![1.0_f32, 0.0, 0.0, 0.0];
        let emb_quality = vec![0.0_f32, 1.0, 0.0, 0.0];

        // Store same doc with different models and different content hashes
        storage
            .store_embedding_with_model("doc1", "tweet", &emb_fast, Some(&hash_a), "fast")
            .unwrap();
        storage
            .store_embedding_with_model("doc1", "tweet", &emb_quality, Some(&hash_b), "quality")
            .unwrap();

        // load_embedding_hashes_by_doc_for_model: should isolate by model
        let fast_hashes = storage
            .load_embedding_hashes_by_doc_for_model("fast")
            .unwrap();
        assert_eq!(fast_hashes.len(), 1);
        assert_eq!(fast_hashes["doc1"]["tweet"], hash_a);

        let quality_hashes = storage
            .load_embedding_hashes_by_doc_for_model("quality")
            .unwrap();
        assert_eq!(quality_hashes.len(), 1);
        assert_eq!(quality_hashes["doc1"]["tweet"], hash_b);

        // Nonexistent model returns empty
        let none_hashes = storage
            .load_embedding_hashes_by_doc_for_model("nonexistent")
            .unwrap();
        assert!(none_hashes.is_empty());

        // load_embeddings_by_hashes_for_model: should return only matching model
        let fast_embs = storage
            .load_embeddings_by_hashes_for_model(&[hash_a], "fast")
            .unwrap();
        assert_eq!(fast_embs.len(), 1);
        // First component should be ~1.0 (fast embedding)
        assert!(fast_embs[&hash_a][0] > 0.5);

        let quality_embs = storage
            .load_embeddings_by_hashes_for_model(&[hash_b], "quality")
            .unwrap();
        assert_eq!(quality_embs.len(), 1);
        // Second component should be ~1.0 (quality embedding)
        assert!(quality_embs[&hash_b][1] > 0.5);

        // Cross-model lookup should return empty (hash_a belongs to fast, not quality)
        let cross = storage
            .load_embeddings_by_hashes_for_model(&[hash_a], "quality")
            .unwrap();
        assert!(cross.is_empty());
    }

    #[test]
    fn test_embedding_job_lifecycle() {
        let storage = Storage::open_memory().unwrap();

        // Create a job
        let job_id = storage
            .upsert_embedding_job("/path/to/db", "fast", 1000)
            .unwrap();
        assert!(job_id > 0);

        // Check job was created with pending status
        let job = storage.get_embedding_job(job_id).unwrap().unwrap();
        assert_eq!(job.status, EmbeddingJobStatus::Pending);
        assert_eq!(job.total_docs, 1000);
        assert_eq!(job.completed_docs, 0);

        // Start the job
        storage.start_embedding_job(job_id).unwrap();
        let job = storage.get_embedding_job(job_id).unwrap().unwrap();
        assert_eq!(job.status, EmbeddingJobStatus::InProgress);
        assert!(job.started_at.is_some());

        // Update progress
        storage.update_job_progress(job_id, 500).unwrap();
        let job = storage.get_embedding_job(job_id).unwrap().unwrap();
        assert_eq!(job.completed_docs, 500);

        // Complete the job
        storage.complete_embedding_job(job_id).unwrap();
        let job = storage.get_embedding_job(job_id).unwrap().unwrap();
        assert_eq!(job.status, EmbeddingJobStatus::Completed);
        assert!(job.completed_at.is_some());
        assert_eq!(job.completed_docs, job.total_docs);
    }

    #[test]
    fn test_embedding_job_upsert_resets() {
        let storage = Storage::open_memory().unwrap();

        // Create a job
        let job_id1 = storage
            .upsert_embedding_job("/path/to/db", "fast", 1000)
            .unwrap();
        storage.start_embedding_job(job_id1).unwrap();
        storage.update_job_progress(job_id1, 500).unwrap();

        // Upsert same db_path + model_id resets the job
        let job_id2 = storage
            .upsert_embedding_job("/path/to/db", "fast", 2000)
            .unwrap();
        assert_ne!(job_id1, job_id2);
        assert!(storage.get_embedding_job(job_id1).unwrap().is_none());

        let job = storage.get_embedding_job(job_id2).unwrap().unwrap();
        assert_eq!(job.status, EmbeddingJobStatus::Pending);
        assert_eq!(job.total_docs, 2000);
        assert_eq!(job.completed_docs, 0);
        assert!(job.started_at.is_none());
    }

    #[test]
    fn test_embedding_job_fail() {
        let storage = Storage::open_memory().unwrap();

        let job_id = storage
            .upsert_embedding_job("/path/to/db", "quality", 500)
            .unwrap();
        storage.start_embedding_job(job_id).unwrap();
        storage.fail_embedding_job(job_id, "Disk full").unwrap();

        let job = storage.get_embedding_job(job_id).unwrap().unwrap();
        assert_eq!(job.status, EmbeddingJobStatus::Failed);
        assert_eq!(job.error_message, Some("Disk full".to_string()));
    }

    #[test]
    fn cancelled_and_replaced_submissions_cannot_publish_or_change_new_jobs() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("jobs.db");
        let storage = Storage::open(&path)?;
        let control = Storage::open(&path)?;
        let db = "archive";
        let jobs = control.submit_embedding_jobs(db, &["fast", "quality"], 2)?;
        let (fast, quality) = (jobs.job_ids[0], jobs.job_ids[1]);
        assert!(storage.claim_embedding_job(fast, 2, &jobs.archive_id)?);
        assert!(!storage.claim_embedding_job(fast, 2, &jobs.archive_id)?);
        let stage = storage.stage_embedding_slot("fast", false)?;
        stage
            .storage()
            .store_embedding_with_model("obsolete", "tweet", &[1.0], None, "fast")?;
        assert_eq!(control.cancel_embedding_jobs(db, Some("fast"))?, 1);
        assert!(!storage.embedding_job_is_running(fast)?);
        assert!(
            !storage.publish_embedding_job_slot(stage, "fast", "test", fast, || {
                panic!("cancelled pass tried to install its index")
            })?
        );
        storage.start_embedding_job(fast)?;
        storage.update_job_progress(fast, 1)?;
        storage.complete_embedding_job(fast)?;
        storage.fail_embedding_job(fast, "late failure")?;
        let stopped = storage.get_embedding_job(fast)?.unwrap();
        assert_eq!(stopped.error_message.as_deref(), Some("Cancelled"));
        assert_eq!(stopped.completed_docs, 0);
        assert_eq!(storage.embedding_count_for_model("fast")?, 0);
        assert_eq!(storage.get_embedding_pipeline_revision("fast")?, None);

        assert!(storage.claim_embedding_job(quality, 2, &jobs.archive_id)?);
        let stage = storage.stage_embedding_slot("quality", false)?;
        let new = control.submit_embedding_jobs(db, &["quality"], 3)?;
        let replacement = new.job_ids[0];
        assert_ne!(quality, replacement);
        assert!(storage.claim_embedding_job(replacement, 3, &new.archive_id)?);
        storage.fail_embedding_job(quality, "old submission")?;
        assert!(
            !storage.publish_embedding_job_slot(stage, "quality", "test", quality, || {
                panic!("replaced pass tried to install its index")
            })?
        );
        assert!(storage.embedding_job_is_running(replacement)?);
        assert_eq!(storage.get_embedding_pipeline_revision("quality")?, None);
        Ok(())
    }

    #[test]
    fn job_publication_commits_vectors_generation_pointer_and_status_together() -> Result<()> {
        let storage = Storage::open_memory()?;
        storage.set_primary_embedding_model_id("default")?;
        storage.set_embedding_model("fast", "old-model")?;
        storage.set_meta("embedding_pipeline.fast", "previous-pipeline")?;
        let submission = storage.submit_embedding_jobs("db", &["fast"], 1)?;
        let id = submission.job_ids[0];
        assert!(storage.claim_embedding_job(id, 1, &submission.archive_id)?);
        for fail in [true, false] {
            let stage = storage.stage_embedding_slot("fast", false)?;
            stage.storage().store_embedding_with_model(
                "tweet-id",
                "tweet",
                &[1.0],
                None,
                "fast",
            )?;
            let generation = stage.storage().ensure_embedding_generation("fast")?;
            let published = storage.publish_embedding_job_slot(stage, "fast", "test", id, || {
                assert_eq!(
                    storage.get_embedding_pipeline_revision("fast")?.as_deref(),
                    Some(EMBEDDING_PIPELINE_REVISION)
                );
                storage.set_primary_embedding_model_id("fast")?;
                anyhow::ensure!(!fail, "simulated cache installation failure");
                Ok(())
            });
            if fail {
                assert!(published.is_err());
                assert!(storage.embedding_job_is_running(id)?);
                assert_eq!(storage.primary_embedding_model_id()?, "default");
                assert_eq!(storage.embedding_count_for_model("fast")?, 0);
                assert_eq!(
                    storage.get_embedding_pipeline_revision("fast")?.as_deref(),
                    Some("previous-pipeline")
                );
            } else {
                assert!(published?);
                assert_eq!(storage.get_embedding_generation("fast")?, Some(generation));
                assert_eq!(storage.embedding_count_for_model("fast")?, 1);
                assert_eq!(storage.primary_embedding_model_id()?, "fast");
                assert_eq!(
                    storage.get_embedding_pipeline_revision("fast")?.as_deref(),
                    Some(EMBEDDING_PIPELINE_REVISION)
                );
                assert_eq!(
                    storage.get_embedding_job(id)?.unwrap().status,
                    EmbeddingJobStatus::Completed
                );
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn path_aliases_share_job_ownership_and_scoped_cancellation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("archive.db");
        let alias = dir.path().join("alias.db");
        let storage = Storage::open(&path)?;
        std::os::unix::fs::symlink(&path, &alias)?;
        let alias_storage = Storage::open(&alias)?;
        let first = storage.submit_embedding_jobs(path.to_str().unwrap(), &["fast"], 1)?;
        let original = first.job_ids[0];
        assert!(storage.claim_embedding_job(original, 1, &first.archive_id)?);
        let stage = storage.stage_embedding_slot("fast", false)?;
        let next = alias_storage.submit_embedding_jobs(
            alias.to_str().unwrap(),
            &["fast", "quality"],
            1,
        )?;
        assert!(
            !storage.publish_embedding_job_slot(stage, "fast", "old", original, || {
                panic!("superseded alias tried to publish")
            })?
        );
        assert_eq!(next.archive_id, first.archive_id);
        assert!(alias_storage.claim_embedding_job(next.job_ids[0], 1, &next.archive_id)?);
        assert_eq!(storage.cancel_archive_embedding_jobs(Some("quality"))?, 1);
        assert!(storage.embedding_job_is_running(next.job_ids[0])?);
        assert!(!alias_storage.claim_embedding_job(next.job_ids[1], 1, &next.archive_id)?);
        Ok(())
    }

    #[test]
    fn rebuilt_archive_rejects_queued_claims_and_cleanup_with_reused_ids() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("jobs.db");
        let previous = dir.path().join("previous.db");
        let db = path.to_str().unwrap();
        assert!(Storage::embedding_db_id_at(&path)?.is_none());
        assert!(!path.exists());

        let old = Storage::open(&path)?.submit_embedding_jobs(db, &["default"], 1)?;
        std::fs::rename(&path, &previous)?;
        let rebuilt = Storage::open(&path)?;
        assert!(Storage::embedding_db_id_at(&path)?.is_none());
        let new = rebuilt.submit_embedding_jobs(db, &["default"], 2)?;
        assert_eq!(old.job_ids, new.job_ids);
        assert_ne!(old.archive_id, new.archive_id);
        assert_eq!(
            Storage::embedding_db_id_at(&previous)?.as_deref(),
            Some(old.archive_id.as_str())
        );
        assert_eq!(
            Storage::embedding_db_id_at(&path)?.as_deref(),
            Some(new.archive_id.as_str())
        );

        let id = new.job_ids[0];
        assert!(!rebuilt.claim_embedding_job(id, 1, &old.archive_id)?);
        rebuilt.fail_submitted_embedding_job(id, "stale queued failure", &old.archive_id)?;
        assert!(rebuilt.claim_embedding_job(id, 2, &new.archive_id)?);
        rebuilt.fail_submitted_embedding_job(id, "stale cleanup", &old.archive_id)?;
        assert!(rebuilt.embedding_job_is_running(id)?);
        rebuilt.fail_submitted_embedding_job(id, "current failure", &new.archive_id)?;
        assert_eq!(
            rebuilt
                .get_embedding_job(id)?
                .unwrap()
                .error_message
                .as_deref(),
            Some("current failure")
        );
        Ok(())
    }

    #[test]
    fn failed_multi_pass_submission_preserves_previous_jobs() -> Result<()> {
        let storage = Storage::open_memory()?;
        let first = storage.submit_embedding_jobs("db", &["default"], 1)?;
        let old = first.job_ids[0];
        assert!(storage.claim_embedding_job(old, 1, &first.archive_id)?);
        assert!(
            storage
                .submit_embedding_jobs("db", &["fast", "fast"], 2)
                .is_err()
        );
        assert!(storage.embedding_job_is_running(old)?);
        assert_eq!(storage.get_job_status("db")?.len(), 1);
        Ok(())
    }

    #[test]
    fn test_get_pending_jobs() {
        let storage = Storage::open_memory().unwrap();

        // Create multiple jobs
        storage.upsert_embedding_job("/db1", "fast", 100).unwrap();
        let job2_id = storage
            .upsert_embedding_job("/db1", "quality", 200)
            .unwrap();
        storage.start_embedding_job(job2_id).unwrap();
        let job3_id = storage.upsert_embedding_job("/db2", "fast", 300).unwrap();
        storage.start_embedding_job(job3_id).unwrap();
        storage.complete_embedding_job(job3_id).unwrap();

        // Get pending jobs (pending + in_progress)
        let pending = storage.get_pending_jobs().unwrap();
        assert_eq!(pending.len(), 2); // job1 (pending) and job2 (in_progress)
    }

    #[test]
    fn test_cancel_embedding_jobs() {
        let storage = Storage::open_memory().unwrap();

        storage.upsert_embedding_job("/db1", "fast", 100).unwrap();
        storage
            .upsert_embedding_job("/db1", "quality", 200)
            .unwrap();
        storage.upsert_embedding_job("/db2", "fast", 300).unwrap();

        // Cancel all jobs for /db1
        let cancelled = storage.cancel_embedding_jobs("/db1", None).unwrap();
        assert_eq!(cancelled, 2);

        // Cancel specific model for /db2
        let cancelled = storage.cancel_embedding_jobs("/db2", Some("fast")).unwrap();
        assert_eq!(cancelled, 1);

        // All should be failed now
        let pending = storage.get_pending_jobs().unwrap();
        assert_eq!(pending.len(), 0);
    }

    #[test]
    fn test_get_job_status_for_db() {
        let storage = Storage::open_memory().unwrap();

        storage.upsert_embedding_job("/db1", "fast", 100).unwrap();
        storage
            .upsert_embedding_job("/db1", "quality", 200)
            .unwrap();
        storage.upsert_embedding_job("/db2", "fast", 300).unwrap();

        let jobs = storage.get_job_status("/db1").unwrap();
        assert_eq!(jobs.len(), 2);
        assert!(jobs.iter().all(|j| j.db_path == "/db1"));
    }

    #[test]
    fn fts_errors_are_propagated_instead_of_becoming_empty_results() -> Result<()> {
        let (storage, _) = fts_query_corpus()?;
        for query in ["\"unterminated", "rust OR", "unknown_column:rust"] {
            assert!(storage.search_tweets(query, 10).is_err(), "{query}");
            assert!(storage.search_likes(query, 10).is_err(), "{query}");
            assert!(storage.search_dms(query, 10).is_err(), "{query}");
            assert!(storage.search_grok(query, 10).is_err(), "{query}");
            assert!(storage.search_bookmarks(query, 10).is_err(), "{query}");
        }

        // A malformed stored row must not be silently dropped, either by the
        // low-level query or by the CLI's unified fallback.
        storage.conn.execute(
            "UPDATE tweets SET favorite_count = 'invalid integer' WHERE id = '1'",
            [],
        )?;
        assert!(storage.search_tweets("rust", 100).is_err());
        assert!(storage.search_fts("rust", None, 100).is_err());
        Ok(())
    }

    #[test]
    fn fts_match_all_propagates_row_errors_for_every_document_type() -> Result<()> {
        use crate::search::DocType;

        let (storage, _) = fts_query_corpus()?;
        for (update, kind) in [
            (
                "UPDATE tweets SET favorite_count = 'invalid integer' WHERE id = '1'",
                DocType::Tweet,
            ),
            (
                "UPDATE likes SET expanded_url = X'00' WHERE tweet_id = '1'",
                DocType::Like,
            ),
            (
                "UPDATE direct_messages SET sender_id = X'00' WHERE id = '1'",
                DocType::DirectMessage,
            ),
            (
                "UPDATE grok_messages SET sender = X'00' WHERE chat_id = '1'",
                DocType::GrokMessage,
            ),
            (
                "UPDATE bookmarks SET full_text = X'72757374' WHERE tweet_id = '1'",
                DocType::Bookmark,
            ),
        ] {
            storage.conn.execute(update, [])?;
            for query in ["", "*"] {
                assert!(
                    storage.search_fts(query, Some(&[kind]), 100).is_err(),
                    "{kind:?}, {query}"
                );
            }
            let query = format!("type:{}", kind.as_str());
            assert!(storage.search_fts(&query, None, 100).is_err(), "{query}");
        }
        Ok(())
    }

    fn fts_query_corpus() -> Result<(Storage, crate::SearchEngine)> {
        let mut storage = Storage::open_memory()?;
        let engine = crate::SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        let tweets: Vec<_> = [
            ("1", "rust async rustacean"),
            ("2", "python async runtime"),
            ("3", "rust python"),
            ("4", "state-of-the-art café #open_source"),
            ("5", "Rust's guide to \"quoted\" text"),
            ("identifierneedle", "unrelated rabbits"),
        ]
        .into_iter()
        .map(|(id, text)| create_test_tweet(id, text))
        .collect();
        let likes: Vec<_> = tweets
            .iter()
            .map(|tweet| create_test_like(&tweet.id, Some(&tweet.full_text)))
            .collect();
        let conversations = [DmConversation {
            conversation_id: "conv1".into(),
            messages: tweets
                .iter()
                .map(|tweet| create_test_dm(&tweet.id, &tweet.full_text))
                .collect(),
        }];
        let grok: Vec<_> = tweets
            .iter()
            .map(|tweet| create_test_grok_message(&tweet.id, &tweet.full_text))
            .collect();
        let bookmarks: Vec<_> = tweets
            .iter()
            .map(|tweet| Bookmark {
                tweet_id: tweet.id.clone(),
                full_text: Some(tweet.full_text.clone()),
            })
            .collect();
        storage.store_tweets(&tweets)?;
        storage.store_likes(&likes)?;
        storage.store_dm_conversations(&conversations)?;
        storage.store_grok_messages(&grok)?;
        storage.store_bookmarks(&bookmarks)?;
        engine.index_tweets(&mut writer, &tweets)?;
        engine.index_likes(&mut writer, &likes)?;
        engine.index_dms(&mut writer, &conversations)?;
        engine.index_grok_messages(&mut writer, &grok)?;
        engine.index_bookmarks(&mut writer, &bookmarks)?;
        writer.commit()?;
        engine.reload()?;
        Ok((storage, engine))
    }

    #[test]
    fn fts_fallback_preserves_text_boolean_phrase_prefix_and_type_queries() -> Result<()> {
        use std::collections::BTreeSet;

        let (storage, engine) = fts_query_corpus()?;
        let keys = |results: Vec<crate::SearchResult>| -> BTreeSet<_> {
            results
                .into_iter()
                .map(|result| (result.result_type.to_string(), result.id))
                .collect()
        };
        for (query, count) in [
            ("rust python", 20),
            ("rust AND python", 5),
            ("rust NOT python", 10),
            ("rust -python", 10),
            ("rust AND NOT python", 0),
            ("rust OR (-python)", 15),
            ("rust NOT (-python)", 15),
            ("rust NOT (python NOT async)", 10),
            ("(rust OR python) AND async", 10),
            ("rust AND (python OR async)", 10),
            ("+rust python", 15),
            ("\"rust async\"", 5),
            ("text:\"rust async\"", 5),
            ("state-of-the-art", 5),
            ("#open_source", 5),
            ("café", 5),
            ("\"Rust's\"", 5),
            (r"Rust\'s", 5),
            (r#""guide to \"quoted\" text""#, 5),
            ("rusta*", 5),
            ("text:rusta*", 5),
            ("\"async run\"*", 5),
            ("text:\"async run\"*", 5),
            ("* NOT rust", 15),
            ("type:tweet NOT rust", 3),
            ("(type:tweet OR type:dm) NOT (rust OR python)", 4),
            ("type:tweet OR (* NOT python)", 22),
            ("(* NOT rust) OR (* NOT python)", 25),
            ("type:tweet AND text:rust", 3),
            ("(type:tweet OR type:dm) AND rust", 6),
            ("type:tweet OR python", 14),
            ("type:tweet AND (-python)", 0),
            ("type:tweet OR (-python)", 6),
            ("type:tweet", 6),
            ("type:twee*", 0),
            ("type:absent AND rust", 0),
            ("identifierneedle", 0),
            ("*", 30),
            ("", 30),
        ] {
            let actual = storage.search_fts(query, None, 100)?;
            assert_eq!(actual.len(), count, "{query}");
            assert_eq!(
                keys(actual),
                keys(engine.search(query, None, 100)?),
                "{query}"
            );
        }
        let filtered = storage.search_fts(
            "type:tweet OR python",
            Some(&[crate::search::DocType::Like]),
            100,
        )?;
        assert_eq!(filtered.len(), 2);
        assert!(
            filtered
                .iter()
                .all(|r| r.result_type == crate::SearchResultType::Like)
        );
        Ok(())
    }

    #[test]
    fn fts_fallback_reports_unsupported_or_invalid_queries() -> Result<()> {
        let (storage, _) = fts_query_corpus()?;
        for query in [
            "rust OR",
            "\"unterminated",
            "rust AND (python",
            "-rust",
            "-type:tweet",
        ] {
            let error = storage.search_fts(query, None, 10).unwrap_err();
            assert!(
                error.to_string().contains("Invalid search query"),
                "{query}: {error:#}"
            );
        }
        for query in [
            "id:1",
            "unknown:rust",
            "created_at:[0 TO 100]",
            "rust^2",
            "\"rust python\"~3",
            "ru*st",
            r"text:rusta\*",
            "* OR unknown:rust",
            "\"rusta\"*",
            "text:\"rusta\"*",
            "rust AND \"\"",
            "rust OR \"---\"",
            "+rust \"\"",
        ] {
            let error = storage.search_fts(query, None, 10).unwrap_err();
            assert!(
                error.to_string().contains("xf doctor --fix"),
                "{query}: {error:#}"
            );
        }
        // Quoted operator words remain ordinary text, not invalid syntax.
        assert!(storage.search_fts("\"OR\"", None, 10)?.is_empty());
        assert!(storage.search_fts("\"\"", None, 10)?.is_empty());
        assert!(storage.search_fts("rust", None, 0)?.is_empty());
        Ok(())
    }

    #[test]
    fn fts_match_all_applies_limit_after_skipping_textless_records() {
        use crate::search::DocType;

        let mut storage = Storage::open_memory().unwrap();
        for (id, text) in [("01", None), ("02", Some("")), ("03", Some("found"))] {
            storage
                .store_likes(&[Like {
                    tweet_id: id.into(),
                    full_text: text.map(str::to_string),
                    expanded_url: None,
                }])
                .unwrap();
            storage
                .store_bookmarks(&[Bookmark {
                    tweet_id: id.into(),
                    full_text: text.map(str::to_string),
                }])
                .unwrap();
        }
        for (kind, expected) in [(DocType::Like, "03"), (DocType::Bookmark, "bm_03")] {
            for query in ["", "* NOT excluded"] {
                let results = storage.search_fts(query, Some(&[kind]), 1).unwrap();
                assert_eq!(results.len(), 1);
                assert_eq!(results[0].id, expected);
            }
        }
        assert_eq!(storage.get_all_likes(None).unwrap().len(), 3);
        assert_eq!(storage.get_all_bookmarks(None).unwrap().len(), 3);
    }

    #[test]
    fn conversation_search_scopes_rank_and_limit_before_returning_messages() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let room = "room's (one)";
        let mut newest = create_test_dm("latest", "unrelated");
        newest.created_at = DateTime::from_timestamp(300, 0).unwrap();
        let mut relevant = create_test_dm("match", "needle plus several extra words for length");
        relevant.created_at = DateTime::from_timestamp(100, 0).unwrap();
        let mut strong = create_test_dm("other-match", "needle needle needle needle");
        strong.created_at = DateTime::from_timestamp(500, 0).unwrap();
        storage.store_dm_conversations(&[
            DmConversation {
                conversation_id: room.to_owned(),
                messages: vec![newest, relevant],
            },
            DmConversation {
                conversation_id: "other".into(),
                messages: vec![strong],
            },
        ])?;
        let complement = storage.search_filtered_dms_fts(
            "type:dm NOT unrelated",
            Some(room),
            Some("user1"),
            1,
        )?;
        assert_eq!(complement.len(), 1);
        assert_eq!(complement[0].id, "match");
        assert_eq!(
            storage.conversation_message_ids(room)?,
            HashSet::from(["match".to_owned(), "latest".to_owned()])
        );
        assert!(storage.conversation_message_ids("missing")?.is_empty());
        assert_eq!(storage.search_dms("needle", 1)?[0].id, "other-match");
        let hits = storage.search_conversation_fts("type:dm AND text:needle", room, 1)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "match");
        assert_eq!(hits[0].metadata["conversation_id"], room);
        assert_eq!(hits[0].metadata["sender_id"], "user1");
        assert_eq!(hits[0].score.to_bits(), 1.0_f32.to_bits());
        for query in ["", "type:dm"] {
            assert_eq!(
                storage.search_conversation_fts(query, room, 1)?[0].id,
                "latest"
            );
        }
        assert!(
            storage
                .search_conversation_fts("type:tweet", room, 10)?
                .is_empty()
        );
        assert!(
            storage
                .search_conversation_fts("needle", "missing", 10)?
                .is_empty()
        );
        assert!(
            storage
                .search_conversation_fts("needle", room, 0)?
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn incremental_messages_skip_unchanged_and_recovered_rows_without_writes() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut dm = create_test_dm("saved", "searchable");
        dm.urls.push(shared_url("https://example.org/retainedlink"));
        dm.media_urls.push("photo".into());
        let mut grok = create_test_grok_message("room", "original");
        grok.created_at = epoch_utc() + Duration::nanoseconds(17);
        let mut archive = dm_archive_for_test(vec![dm.clone()]);
        let mut chats = vec![grok.clone()];
        assert_eq!(storage.store_changed_dm_archive(&mut archive)?, 1);
        assert_eq!(storage.store_changed_grok_archive(&mut chats)?, 1);
        let generation = storage.ensure_lexical_generation()?;
        let total = |storage: &Storage| {
            storage
                .conn
                .query_row("SELECT total_changes()", [], |row| row.get::<_, i64>(0))
        };
        let writes = total(&storage)?;
        assert_eq!(storage.store_changed_dm_archive(&mut archive)?, 0);
        assert_eq!(storage.store_changed_grok_archive(&mut chats)?, 0);
        assert!(archive.conversations.is_empty() && chats.is_empty());

        dm.text.clear();
        dm.urls.clear();
        dm.media_urls.clear();
        dm.recipient_id = "group".into();
        grok.message.clear();
        grok.grok_mode = None;
        let mut sparse = dm_archive_for_test(vec![dm]);
        let mut chats = vec![grok];
        assert_eq!(storage.store_changed_dm_archive(&mut sparse)?, 0);
        assert_eq!(storage.store_changed_grok_archive(&mut chats)?, 0);
        assert!(sparse.conversations.is_empty() && chats.is_empty());
        assert_eq!(total(&storage)?, writes);
        assert_eq!(storage.ensure_lexical_generation()?, generation);
        assert_eq!(storage.search_dms("retainedlink", 5)?.len(), 1);
        assert_eq!(storage.search_grok("original", 5)?.len(), 1);
        Ok(())
    }

    #[test]
    fn dm_media_paths_refresh_metadata_preserve_vectors_and_survive_sparse_imports() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let url = "https://ton.twitter.com/dm/photo.jpg?download=1";
        let path = "data/direct_messages_media/saved-photo.jpg";
        let mut original = create_test_dm("saved", "Retained photo message");
        original.media_urls.push(url.into());
        let mut archive = dm_archive_for_test(vec![original.clone()]);
        storage.store_changed_dm_archive(&mut archive)?;
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            storage.store_embedding_with_model("saved", "dm", &[1.0, 0.0], None, slot)?;
        }
        let lexical = storage.ensure_lexical_generation()?;
        let vectors = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<Vec<_>>>()?;

        let mut resolved = original.clone();
        resolved.media_paths.insert(url.into(), path.into());
        let mut archive = dm_archive_for_test(vec![resolved.clone()]);
        assert_eq!(storage.store_changed_dm_archive(&mut archive)?, 1);
        assert_eq!(archive.conversations[0].messages, [resolved.clone()]);
        let updated = storage.ensure_lexical_generation()?;
        assert_ne!(updated, lexical);
        assert_eq!(
            Storage::embedding_source_id(&updated),
            Storage::embedding_source_id(&lexical)
        );
        assert_eq!(storage.get_all_dms(None)?, [resolved.clone()]);
        assert_eq!(
            storage.get_conversation_messages("test_conv")?,
            [resolved.clone()]
        );
        assert_eq!(storage.search_dms("Retained", 10)?, [resolved.clone()]);
        let hydrated = storage
            .get_search_results_by_ids(&[crate::search::DocLookup::with_type("saved", "dm")])?;
        for query in ["Retained", "", "* -absent"] {
            let hits =
                storage.search_fts(query, Some(&[crate::search::DocType::DirectMessage]), 10)?;
            assert_eq!(hits[0].metadata["media_paths"][url], path);
            assert_eq!(hits[0].metadata["media_urls"], serde_json::json!([url]));
            assert_eq!(hits[0].metadata, hydrated[0].as_ref().unwrap().metadata);
        }

        let mut sparse = original.clone();
        sparse.text.clear();
        sparse.media_urls.clear();
        let mut sparse = dm_archive_for_test(vec![sparse]);
        assert_eq!(storage.store_changed_dm_archive(&mut sparse)?, 0);
        assert!(sparse.conversations.is_empty());
        assert_eq!(storage.ensure_lexical_generation()?, updated);
        assert_eq!(storage.get_all_dms(None)?, [resolved.clone()]);

        let mut another_source = resolved.clone();
        another_source.media_paths.insert(
            url.into(),
            "data/direct_messages_media/saved-new-photo.jpg".into(),
        );
        let failed = storage.with_archive_transaction(|storage| -> Result<()> {
            let mut incoming = dm_archive_for_test(vec![another_source]);
            storage.store_changed_dm_archive(&mut incoming)?;
            anyhow::bail!("injected archive failure")
        });
        assert!(
            failed
                .unwrap_err()
                .to_string()
                .contains("injected archive failure")
        );
        assert_eq!(storage.get_all_dms(None)?, [resolved]);
        assert_eq!(storage.ensure_lexical_generation()?, updated);
        for (slot, generation) in slots.iter().zip(&vectors) {
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
            assert_eq!(storage.embedding_count_for_model(slot)?, 1);
        }

        // A real message revision cannot inherit another revision's attachment paths.
        let mut revision = original;
        revision.text = "Revised message".into();
        let mut revised = dm_archive_for_test(vec![revision]);
        storage.store_changed_dm_archive(&mut revised)?;
        assert!(storage.get_all_dms(None)?[0].media_paths.is_empty());
        for slot in slots {
            assert_eq!(storage.embedding_count_for_model(slot)?, 0);
        }
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn dm_media_schema_upgrade_is_atomic_and_refreshes_legacy_search_metadata() -> Result<()> {
        use crate::search::{DocType, SearchEngine};

        for previous_version in [18, 19] {
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("archive.db");
            let mut storage = Storage::open(&path)?;
            let url = "https://ton.twitter.com/dm/photo.jpg";
            let mut original = create_test_dm("legacy", "Retained message");
            original.media_urls.push(url.into());
            storage.store_dm_archive(&dm_archive_for_test(vec![original.clone()]))?;
            let slots = ["default", "fast", "quality"];
            for slot in slots {
                storage.store_embedding_with_model("legacy", "dm", &[1.0, 0.0], None, slot)?;
            }
            let lexical = storage.ensure_lexical_generation()?;
            let vectors = slots
                .iter()
                .map(|slot| storage.get_embedding_generation(slot))
                .collect::<Result<Vec<_>>>()?;

            // Model an attachment-blind index whose source generation is current.
            let engine = SearchEngine::open_memory()?;
            let mut writer = engine.writer(15_000_000)?;
            let mut indexed = original.clone();
            indexed.media_urls.clear();
            engine.index_stored_dms(&mut writer, &[indexed])?;
            engine.commit_for_storage(&mut writer, &storage)?;
            assert!(engine.is_current_for_storage(&storage)?);
            assert_eq!(
                engine.search("Retained", Some(&[DocType::DirectMessage]), 10)?[0].metadata["media_urls"],
                serde_json::json!([])
            );

            if previous_version == 18 {
                storage.conn.execute(
                    "ALTER TABLE direct_messages DROP COLUMN media_paths_json",
                    [],
                )?;
            }
            storage.set_schema_version(previous_version)?;
            storage.conn.execute_batch(
                "CREATE TRIGGER fail_upgrade BEFORE INSERT ON meta
                 WHEN NEW.key = 'schema_version' BEGIN SELECT RAISE(ABORT, 'injected failure'); END;",
            )?;
            assert!(storage.migrate().is_err());
            assert_eq!(storage.get_schema_version()?, previous_version);
            assert_eq!(storage.ensure_lexical_generation()?, lexical);
            assert!(engine.is_current_for_storage(&storage)?);
            assert_eq!(
                storage
                    .conn
                    .prepare("SELECT media_paths_json FROM direct_messages")
                    .is_ok(),
                previous_version == 19
            );
            for (slot, generation) in slots.iter().zip(&vectors) {
                assert_eq!(&storage.get_embedding_generation(slot)?, generation);
                assert_eq!(storage.embedding_count_for_model(slot)?, 1);
            }
            storage.conn.execute_batch("DROP TRIGGER fail_upgrade")?;
            drop(storage);

            // Reopening upgrades both databases which lack the column and those
            // already stamped v19 while retaining an older lexical index.
            let mut storage = Storage::open(&path)?;
            assert_eq!(storage.get_schema_version()?, SCHEMA_VERSION);
            assert_eq!(storage.get_all_dms(None)?, [original.clone()]);
            assert_eq!(storage.search_dms("Retained", 10)?, [original.clone()]);
            let updated = storage.ensure_lexical_generation()?;
            assert_ne!(updated, lexical);
            assert_eq!(
                Storage::embedding_source_id(&updated),
                Storage::embedding_source_id(&lexical)
            );
            assert!(!engine.is_current_for_storage(&storage)?);
            for (slot, generation) in slots.iter().zip(&vectors) {
                assert_eq!(&storage.get_embedding_generation(slot)?, generation);
                assert_eq!(storage.embedding_count_for_model(slot)?, 1);
            }
            let fallback = storage.search_fts("Retained", Some(&[DocType::DirectMessage]), 10)?;
            assert_eq!(fallback.len(), 1);
            assert_eq!(fallback[0].metadata["media_urls"], serde_json::json!([url]));
            assert_eq!(fallback[0].metadata["media_paths"], serde_json::json!({}));

            // An unchanged reimport must not re-certify old index metadata.
            let mut unchanged = dm_archive_for_test(vec![original]);
            assert_eq!(storage.store_changed_dm_archive(&mut unchanged)?, 0);
            assert!(unchanged.conversations.is_empty());
            assert_eq!(storage.ensure_lexical_generation()?, updated);
            assert!(!engine.is_current_for_storage(&storage)?);
            storage.with_archive_transaction(|storage| {
                writer.delete_all_documents()?;
                engine.index_stored_dms(&mut writer, &storage.get_all_dms(None)?)?;
                engine.commit_for_storage(&mut writer, storage)
            })?;
            assert!(engine.is_current_for_storage(&storage)?);
            let rebuilt = engine.search("Retained", Some(&[DocType::DirectMessage]), 10)?;
            assert_eq!(rebuilt.len(), 1);
            assert_eq!(rebuilt[0].metadata, fallback[0].metadata);
            assert_eq!(rebuilt[0].metadata["media_urls"], serde_json::json!([url]));
            drop(storage);

            let storage = Storage::open(&path)?;
            assert_eq!(storage.ensure_lexical_generation()?, updated);
            assert!(engine.is_current_for_storage(&storage)?);
            for (slot, generation) in slots.iter().zip(&vectors) {
                assert_eq!(&storage.get_embedding_generation(slot)?, generation);
                assert_eq!(storage.embedding_count_for_model(slot)?, 1);
            }
        }
        Ok(())
    }

    #[test]
    fn dm_media_metadata_upgrade_keeps_generation_without_messages() -> Result<()> {
        let storage = Storage::open_memory()?;
        let lexical = storage.ensure_lexical_generation()?;
        storage.set_schema_version(19)?;
        storage.migrate()?;
        assert_eq!(storage.get_schema_version()?, SCHEMA_VERSION);
        assert_eq!(storage.ensure_lexical_generation()?, lexical);
        Ok(())
    }

    #[test]
    fn incremental_messages_keep_only_revisions_and_refresh_both_rooms() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let stable = create_test_dm("same", "unchanged");
        let mut moved = create_test_dm("moved", "relocated");
        storage.store_dm_archive(&dm_archive_for_test(vec![stable.clone(), moved.clone()]))?;
        let first = create_test_grok_message("same", "unchanged");
        let mut second = create_test_grok_message("revised", "oldneedle");
        storage.store_grok_messages(&[first.clone(), second.clone()])?;
        let before = storage.ensure_lexical_generation()?;

        let mut events = dm_archive_for_test(vec![stable.clone()]);
        events
            .groups
            .entry("test_conv".into())
            .or_default()
            .latest_name = Some((epoch_utc(), "Group".into()));
        assert_eq!(storage.store_changed_dm_archive(&mut events)?, 0);
        assert!(events.conversations.is_empty());
        let named = storage.ensure_lexical_generation()?;
        assert_ne!(named, before);
        assert_eq!(
            Storage::embedding_source_id(&named),
            Storage::embedding_source_id(&before)
        );

        moved.conversation_id = "destination".into();
        let mut update = dm_archive_for_test(vec![stable, moved.clone()]);
        assert_eq!(storage.store_changed_dm_archive(&mut update)?, 1);
        assert_eq!(update.conversations.len(), 1);
        assert_eq!(update.conversations[0].messages, [moved]);
        let rooms = storage.get_dm_conversation_summaries(None)?;
        assert_eq!(rooms.len(), 2);
        assert!(rooms.iter().all(|room| room.message_count == 1));
        assert!(
            rooms
                .iter()
                .any(|room| room.name.as_deref() == Some("Group"))
        );

        second.message = "newneedle".into();
        let mut chats = vec![first, second.clone()];
        assert_eq!(storage.store_changed_grok_archive(&mut chats)?, 1);
        assert_eq!(chats, [second]);
        assert!(storage.search_grok("oldneedle", 10)?.is_empty());
        assert_eq!(storage.search_grok("newneedle", 10)?, chats);
        Ok(())
    }

    #[test]
    fn incremental_empty_messages_still_remove_stale_vectors() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut archive = dm_archive_for_test(vec![create_test_dm("empty", "")]);
        let mut chats = vec![create_test_grok_message("chat", "")];
        let id = chats[0].search_document_id();
        storage.store_changed_dm_archive(&mut archive)?;
        storage.store_changed_grok_archive(&mut chats)?;
        let before = storage.ensure_lexical_generation()?;
        storage.store_embedding_with_model("empty", "dm", &[1.0], None, "fast")?;
        storage.store_embedding_with_model(&id, "grok", &[1.0], None, "fast")?;
        assert_eq!(storage.store_changed_dm_archive(&mut archive)?, 0);
        assert_eq!(storage.store_changed_grok_archive(&mut chats)?, 0);
        assert_eq!(storage.ensure_lexical_generation()?, before);
        assert_eq!(storage.embedding_count_for_model("fast")?, 0);
        Ok(())
    }

    #[test]
    fn referenced_tweet_imports_invalidate_only_changed_content_and_roll_back() -> Result<()> {
        use crate::model::{TweetReferenceAuthor, TweetReferenceKind};

        let mut storage = Storage::open_memory()?;
        let mut original = create_test_tweet("outer", "Authored commentary");
        original.referenced_tweets.push(TweetReference {
            kind: TweetReferenceKind::Quote,
            id: "quoted".into(),
            full_text: Some("oldquoteneedle".into()),
            created_at: Some(epoch_utc()),
            author: Some(TweetReferenceAuthor {
                id: Some("author-id".into()),
                screen_name: Some("old_handle".into()),
                name: None,
            }),
            urls: vec![shared_url("https://source.example/quoteddestination")],
            media: Vec::new(),
        });
        let archive = |tweet: Tweet| TweetArchive { tweets: vec![tweet], ..TweetArchive::default() };
        assert_eq!(storage.store_changed_tweet_archive(archive(original.clone()))?.len(), 1);
        storage.store_likes(&[create_test_like("outer", Some("Independent like"))])?;
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            storage.store_embedding_with_model("outer", "tweet", &[1.0, 0.0], None, slot)?;
            storage.store_embedding_with_model("outer", "like", &[0.0, 1.0], None, slot)?;
        }
        let before = storage.ensure_lexical_generation()?;
        let generations = slots.iter().map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<Vec<_>>>()?;
        let mut sparse = original.clone();
        sparse.referenced_tweets.clear();
        assert!(storage.store_changed_tweet_archive(archive(sparse))?.is_empty());
        assert_eq!(storage.ensure_lexical_generation()?, before);
        assert_eq!(storage.get_tweet("outer")?, Some(original.clone()));

        let mut metadata = original.clone();
        metadata.referenced_tweets[0].author.as_mut().unwrap().screen_name = Some("new_handle".into());
        assert_eq!(storage.store_changed_tweet_archive(archive(metadata.clone()))?.len(), 1);
        let named = storage.ensure_lexical_generation()?;
        assert_ne!(named, before);
        assert_eq!(Storage::embedding_source_id(&named), Storage::embedding_source_id(&before));

        let mut revised = metadata.clone();
        revised.referenced_tweets[0].full_text = Some("newquoteneedle".into());
        revised.referenced_tweets[0].urls.clear();
        let failure = storage.with_archive_transaction(|storage| -> Result<()> {
            storage.store_changed_tweet_archive(archive(revised.clone()))?;
            anyhow::bail!("injected import failure")
        });
        assert!(failure.unwrap_err().to_string().contains("injected import failure"));
        assert_eq!(storage.get_tweet("outer")?, Some(metadata));
        assert_eq!(storage.ensure_lexical_generation()?, named);
        assert_eq!(storage.search_tweets("oldquoteneedle", 5)?.len(), 1);
        assert!(storage.search_tweets("newquoteneedle", 5)?.is_empty());
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
            assert_eq!(storage.embedding_count_for_model(slot)?, 2);
        }

        assert_eq!(storage.store_changed_tweet_archive(archive(revised.clone()))?.len(), 1);
        assert!(storage.search_tweets("oldquoteneedle", 5)?.is_empty());
        assert_eq!(storage.search_tweets("newquoteneedle", 5)?, [revised.clone()]);
        assert_eq!(storage.get_tweet_thread("outer")?, [revised.clone()]);
        assert_eq!(storage.get_tweet_with_replies("outer")?, [revised]);
        let fts = storage.search_fts("newquoteneedle", Some(&[crate::search::DocType::Tweet]), 5)?;
        let hydrated = storage.get_search_results_by_ids(&[crate::search::DocLookup { id: "outer", doc_type: Some("tweet") }])?;
        assert_eq!(fts[0].text, hydrated[0].as_ref().unwrap().text);
        assert_eq!(fts[0].metadata, hydrated[0].as_ref().unwrap().metadata);
        storage.rebuild_fts_tables()?;
        assert_eq!(storage.search_tweets("newquoteneedle", 5)?.len(), 1);
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_ne!(&storage.get_embedding_generation(slot)?, generation);
            assert_eq!(storage.load_all_embeddings_filtered(Some(slot))?, [("outer".into(), "like".into(), vec![0.0, 1.0])]);
        }
        Ok(())
    }

    #[test]
    fn referenced_tweet_schema_upgrade_preserves_legacy_indexes_and_vectors() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let original = create_test_tweet("existing", "retained archive");
        storage.store_tweets(std::slice::from_ref(&original))?;
        storage.store_embedding_with_model("existing", "tweet", &[1.0, 0.0], None, "default")?;
        let lexical = storage.ensure_lexical_generation()?;
        let vector = storage.get_embedding_generation("default")?;
        storage.conn.execute("ALTER TABLE tweets DROP COLUMN referenced_tweets_json", [])?;
        storage.set_schema_version(17)?;
        storage.migrate()?;
        assert_eq!(storage.get_schema_version()?, SCHEMA_VERSION);
        assert_eq!(storage.get_tweet("existing")?, Some(original));
        assert_eq!(storage.ensure_lexical_generation()?, lexical);
        assert_eq!(storage.get_embedding_generation("default")?, vector);
        assert_eq!(storage.search_tweets("retained", 5)?.len(), 1);
        storage.migrate()?;
        assert_eq!(storage.embedding_count_for_model("default")?, 1);
        Ok(())
    }

    #[test]
    fn malformed_reference_json_matches_legacy_optional_metadata_behavior() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_tweets(&[create_test_tweet("legacy", "original body")])?;
        for json in ["", "malformed", "null", "{}", "[{}]"] {
            storage.conn.execute("UPDATE tweets SET referenced_tweets_json=?1 WHERE id='legacy'", [json])?;
            assert!(storage.get_tweet("legacy")?.unwrap().referenced_tweets.is_empty());
            storage.rebuild_fts_tables()?;
            assert_eq!(storage.search_tweets("body", 5)?.len(), 1);
            let hydrated = storage.get_search_results_by_ids(&[crate::search::DocLookup { id: "legacy", doc_type: Some("tweet") }])?;
            assert_eq!(hydrated[0].as_ref().unwrap().text, "original body");
            assert!(hydrated[0].as_ref().unwrap().metadata.get("referenced_tweets").is_none());
        }
        storage.conn.execute("UPDATE tweets SET referenced_tweets_json=X'00' WHERE id='legacy'", [])?;
        assert!(storage.get_tweet("legacy").is_err());
        assert!(storage.get_search_results_by_ids(&[crate::search::DocLookup { id: "legacy", doc_type: Some("tweet") }]).is_err());
        assert!(storage.rebuild_fts_tables().is_err());
        Ok(())
    }

    #[test]
    fn bookmark_hydration_uses_the_complete_local_search_input() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut tweet = tweet_with_description("shared", "My authored body", "auroralimage");
        tweet
            .urls
            .push(shared_url("https://example.test/expandedarticle"));
        tweet
            .referenced_tweets
            .push(serde_json::from_value(serde_json::json!({
                "kind": "quote", "id": "quoted", "full_text": "quoteddiscovery"
            }))?);
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        storage.store_likes(&[create_test_like("shared", Some("lower priority like"))])?;
        let projection = tweet.searchable_text().into_owned();

        // Repair bookmarks stored before richer tweet inputs were searchable,
        // including callers that already filled the parser's plain-text lookup.
        let mut incoming = vec![Bookmark {
            tweet_id: "shared".into(),
            full_text: Some(tweet.full_text.clone()),
        }];
        storage.store_bookmarks(&incoming)?;
        let changed = storage.changed_bookmark_texts()?;
        assert_eq!(changed.len(), 1);
        assert_eq!(changed[0].full_text.as_deref(), Some(projection.as_str()));
        storage.hydrate_bookmarks(&mut incoming)?;
        assert_eq!(incoming, changed);
        assert_eq!(storage.store_changed_bookmarks(&mut incoming)?, 1);
        assert!(storage.changed_bookmark_texts()?.is_empty());
        assert_eq!(
            storage.load_tweet_text_lookup()?.get("shared"),
            Some(&projection)
        );

        for needle in ["auroralimage", "expandedarticle", "quoteddiscovery"] {
            let hits = storage.search_fts(needle, Some(&[crate::search::DocType::Bookmark]), 5)?;
            assert_eq!(hits.len(), 1, "{needle}");
            assert_eq!(hits[0].id, "bm_shared");
            assert_eq!(hits[0].text, projection);
            let hydrated =
                storage.get_search_results_by_ids(&[crate::search::DocLookup::with_type(
                    "bm_shared",
                    "bookmark",
                )])?;
            assert_eq!(hydrated[0].as_ref().unwrap().text, projection);
        }
        storage.rebuild_fts_tables()?;
        assert_eq!(storage.search_bookmarks("quoteddiscovery", 5)?, changed);
        let mut documents = storage.embedding_documents();
        let mut bookmark_input = None;
        while let Some(batch) = documents.next_batch()? {
            for (id, text, kind) in batch {
                if id == "bm_shared" && kind == "bookmark" {
                    bookmark_input = Some(text);
                }
            }
        }
        assert_eq!(bookmark_input.as_deref(), Some(projection.as_str()));
        assert_eq!(
            storage.get_tweet("shared")?.unwrap().full_text,
            tweet.full_text
        );
        Ok(())
    }

    #[test]
    fn bookmark_hydration_distinguishes_missing_sources_from_empty_sources() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        storage.store_tweets(&[
            tweet_with_description("media-only", "", "attachmentneedle"),
            create_test_tweet("like-fallback", ""),
            create_test_tweet("empty", ""),
        ])?;
        storage.store_likes(&[
            create_test_like("media-only", Some("a less complete like")),
            create_test_like("like-fallback", Some("likedneedle")),
            create_test_like("like-only", Some("independentlike")),
            create_test_like("empty", Some("")),
        ])?;
        storage.store_bookmarks(&[Bookmark {
            tweet_id: "orphan".into(),
            full_text: Some("retainedneedle".into()),
        }])?;
        let mut bookmarks: Vec<_> = ["media-only", "like-fallback", "like-only", "empty"]
            .into_iter()
            .map(|id| Bookmark {
                tweet_id: id.into(),
                full_text: Some("stale lookup".into()),
            })
            .chain(["orphan", "unknown"].into_iter().map(|id| Bookmark {
                tweet_id: id.into(),
                full_text: None,
            }))
            .collect();
        storage.hydrate_bookmarks(&mut bookmarks)?;
        let expected = [
            Some("attachmentneedle"),
            Some("likedneedle"),
            Some("independentlike"),
            None,
            Some("retainedneedle"),
            None,
        ];
        for (bookmark, expected) in bookmarks.iter().zip(expected) {
            assert_eq!(
                bookmark.full_text.as_deref(),
                expected,
                "{}",
                bookmark.tweet_id
            );
        }
        storage.store_bookmarks(&bookmarks)?;
        assert!(storage.changed_bookmark_texts()?.is_empty());
        let lookup = storage.load_tweet_text_lookup()?;
        for bookmark in &bookmarks[..4] {
            assert_eq!(lookup.get(&bookmark.tweet_id), bookmark.full_text.as_ref());
        }
        for explicit in ["new incoming text", ""] {
            let mut incoming = [Bookmark {
                tweet_id: "orphan".into(),
                full_text: Some(explicit.into()),
            }];
            storage.hydrate_bookmarks(&mut incoming)?;
            assert_eq!(incoming[0].full_text.as_deref(), Some(explicit));
        }

        // An explicit source removal retracts the derived body instead of
        // resurrecting the retained bookmark's older value.
        storage.store_likes(&[create_test_like("like-fallback", None)])?;
        let changed = storage.changed_bookmark_texts()?;
        assert_eq!(
            changed,
            [Bookmark {
                tweet_id: "like-fallback".into(),
                full_text: None
            }]
        );
        let mut incoming = [Bookmark {
            tweet_id: "like-fallback".into(),
            full_text: Some("stale lookup".into()),
        }];
        storage.hydrate_bookmarks(&mut incoming)?;
        assert_eq!(incoming.as_slice(), changed.as_slice());

        let mut another_account = Storage::open_memory()?;
        another_account.store_tweets(&[create_test_tweet("unknown", "other account content")])?;
        let mut missing = [Bookmark {
            tweet_id: "unknown".into(),
            full_text: None,
        }];
        storage.hydrate_bookmarks(&mut missing)?;
        assert!(missing[0].full_text.is_none());
        another_account.hydrate_bookmarks(&mut missing)?;
        assert_eq!(
            missing[0].full_text.as_deref(),
            Some("other account content")
        );
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn bookmark_projection_edits_roll_back_and_invalidate_only_their_typed_vectors() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut tweet = tweet_with_description("shared", "Unchanged authored body", "oldaltneedle");
        tweet
            .urls
            .push(shared_url("https://example.test/oldlinkneedle"));
        tweet
            .referenced_tweets
            .push(serde_json::from_value(serde_json::json!({
                "kind": "retweet", "id": "original", "full_text": "oldreferenceneedle"
            }))?);
        tweet.is_retweet = true;
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        let mut bookmarks = vec![Bookmark {
            tweet_id: "shared".into(),
            full_text: None,
        }];
        storage.hydrate_bookmarks(&mut bookmarks)?;
        storage.store_bookmarks(&bookmarks)?;
        // An unrelated type deliberately shares the bookmark's vector ID.
        storage.store_likes(&[create_test_like("bm_shared", Some("independent like"))])?;
        let slots = ["default", "fast", "quality"];
        for slot in slots {
            storage.store_embedding_with_model("bm_shared", "bookmark", &[1.0, 0.0], None, slot)?;
            storage.store_embedding_with_model("bm_shared", "like", &[0.0, 1.0], None, slot)?;
        }
        let generations = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<Vec<_>>>()?;
        let lexical = storage.lexical_generation()?;
        let mut revised = tweet.clone();
        revised.media[0].alt_text = Some("newaltneedle".into());
        revised.urls[0].expanded_url = Some("https://example.test/newlinkneedle".into());
        revised.referenced_tweets[0].full_text = Some("newreferenceneedle".into());

        let failure = storage.with_archive_transaction(|storage| -> Result<()> {
            storage.store_tweets(std::slice::from_ref(&revised))?;
            let changed = storage.changed_bookmark_texts()?;
            assert_eq!(changed.len(), 1);
            storage.store_bookmarks(&changed)?;
            anyhow::bail!("abort derived bookmark update")
        });
        assert!(
            failure
                .unwrap_err()
                .to_string()
                .contains("abort derived bookmark update")
        );
        assert_eq!(storage.get_tweet("shared")?, Some(tweet));
        assert_eq!(storage.get_all_bookmarks(None)?, bookmarks);
        assert_eq!(storage.lexical_generation()?, lexical);
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
            assert_eq!(storage.embedding_count_for_model(slot)?, 2);
        }
        storage.with_archive_transaction(|storage| {
            storage.store_tweets(std::slice::from_ref(&revised))?;
            let changed = storage.changed_bookmark_texts()?;
            storage.store_bookmarks(&changed)?;
            Ok(())
        })?;
        for (previous, current) in [
            ("oldaltneedle", "newaltneedle"),
            ("oldlinkneedle", "newlinkneedle"),
            ("oldreferenceneedle", "newreferenceneedle"),
        ] {
            assert!(storage.search_bookmarks(previous, 5)?.is_empty());
            let hits = storage.search_bookmarks(current, 5)?;
            assert_eq!(hits.len(), 1);
            assert_eq!(
                hits[0].full_text.as_deref(),
                Some(revised.searchable_text().as_ref())
            );
        }
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_ne!(&storage.get_embedding_generation(slot)?, generation);
            assert_eq!(
                storage.load_all_embeddings_filtered(Some(slot))?,
                [("bm_shared".into(), "like".into(), vec![0.0, 1.0]),]
            );
            storage.store_embedding_with_model("bm_shared", "bookmark", &[1.0, 0.0], None, slot)?;
        }

        let generations = slots
            .iter()
            .map(|slot| storage.get_embedding_generation(slot))
            .collect::<Result<Vec<_>>>()?;
        let lexical = storage.lexical_generation()?;
        let mut sparse = revised.clone();
        sparse.media.clear();
        sparse.urls.clear();
        sparse.referenced_tweets.clear();
        assert!(
            storage
                .store_changed_tweet_archive(TweetArchive {
                    tweets: vec![sparse],
                    ..TweetArchive::default()
                })?
                .is_empty()
        );
        assert!(storage.changed_bookmark_texts()?.is_empty());
        let mut sparse_bookmarks = vec![Bookmark {
            tweet_id: "shared".into(),
            full_text: None,
        }];
        storage.hydrate_bookmarks(&mut sparse_bookmarks)?;
        assert_eq!(storage.store_changed_bookmarks(&mut sparse_bookmarks)?, 0);
        assert!(sparse_bookmarks.is_empty());
        assert_eq!(storage.lexical_generation()?, lexical);
        for (slot, generation) in slots.iter().zip(&generations) {
            assert_eq!(&storage.get_embedding_generation(slot)?, generation);
            assert_eq!(storage.embedding_count_for_model(slot)?, 2);
        }
        Ok(())
    }

    #[test]
    fn test_search_fts_and_bookmark_text_lookup() {
        use crate::model::{Bookmark, Like, SearchResultType};

        let mut storage = Storage::open_memory().unwrap();

        storage
            .store_tweets(&[create_test_tweet("101", "Rust async runtime performance")])
            .unwrap();
        storage
            .store_likes(&[Like {
                tweet_id: "202".to_string(),
                full_text: Some("Zero copy serialization in Rust".to_string()),
                expanded_url: None,
            }])
            .unwrap();

        let lookup = storage.load_tweet_text_lookup().unwrap();
        assert_eq!(
            lookup.get("101").map(String::as_str),
            Some("Rust async runtime performance")
        );
        assert_eq!(
            lookup.get("202").map(String::as_str),
            Some("Zero copy serialization in Rust")
        );

        storage
            .store_bookmarks(&[Bookmark {
                tweet_id: "202".to_string(),
                full_text: lookup.get("202").cloned(),
            }])
            .unwrap();

        let all_results = storage.search_fts("Rust", None, 10).unwrap();
        assert_eq!(all_results.len(), 3);

        let bookmark_results = storage
            .search_fts(
                "serialization",
                Some(&[crate::search::DocType::Bookmark]),
                10,
            )
            .unwrap();
        assert_eq!(bookmark_results.len(), 1);
        assert_eq!(bookmark_results[0].result_type, SearchResultType::Bookmark);
        assert_eq!(bookmark_results[0].id, "bm_202");
    }
}
