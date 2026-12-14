//! Tantivy-based full-text search engine for X data.
//!
//! Provides ultra-fast search with BM25 ranking, prefix matching, and phrase queries.

use crate::doctor::{CheckCategory, CheckStatus, HealthCheck};
use crate::format_bytes;
use crate::model::{
    Bookmark, DirectMessage, DmConversation, GrokMessage, Like, SearchResult, SearchResultType,
    Tweet,
};
use crate::storage::Storage;
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use parking_lot::RwLock;
use std::collections::{HashMap, HashSet};
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tantivy::collector::TopDocs;
use tantivy::collector::sort_key::{SortBySimilarityScore, SortByStaticFastValue};
use tantivy::query::{
    AllQuery, BooleanQuery, ConstScoreQuery, EmptyQuery, Occur, Query, QueryParser,
    QueryParserError, RangeQuery, TermQuery, TermSetQuery,
};
use tantivy::query_grammar::{Delimiter, UserInputAst, UserInputLeaf};
use tantivy::schema::{
    FAST, Field, INDEXED, IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing,
    TextOptions, Value,
};
use tantivy::snippet::SnippetGenerator;
use tantivy::tokenizer::TextAnalyzer;
use tantivy::{DocSet, Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term, doc};
use tracing::info;

/// Parse metadata JSON, avoiding parse overhead for empty objects.
#[inline]
fn parse_metadata(s: &str) -> serde_json::Value {
    // Fast path: empty metadata is common, skip parsing entirely.
    // Preserve original semantics: "{}" → empty object, "null" → null.
    match s {
        "{}" => serde_json::Value::Object(serde_json::Map::new()),
        "null" => serde_json::Value::Null,
        _ => serde_json::from_str(s).unwrap_or_default(),
    }
}

/// Schema field names
const FIELD_ID: &str = "id";
const FIELD_TEXT: &str = "text";
const FIELD_TEXT_PREFIX: &str = "text_prefix";
const FIELD_TYPE: &str = "type";
const FIELD_CREATED_AT: &str = "created_at";
const FIELD_METADATA: &str = "metadata";

const LARGE_INDEX_BYTES: u64 = 500 * 1024 * 1024;
const MAX_DOC_TYPES: usize = 4;

/// Bare trailing stars are ordinary literals in Tantivy's grammar. Resolve them
/// against the complete text term dictionary, not the bounded autocomplete field.
/// Keep the native AST so grouping, occurrences, boosts, and field scopes retain
/// their normal meaning. Only internally generated, escaped regexes are enabled.
fn rewrite_text_prefixes(ast: &mut UserInputAst, analyzer: &mut TextAnalyzer) -> Result<bool> {
    match ast {
        UserInputAst::Clause(children) => {
            let mut rewritten = false;
            for (_, child) in children {
                rewritten |= rewrite_text_prefixes(child, analyzer)?;
            }
            Ok(rewritten)
        }
        UserInputAst::Boost(child, _) => rewrite_text_prefixes(child, analyzer),
        UserInputAst::Leaf(leaf) => {
            anyhow::ensure!(
                !matches!(leaf.as_ref(), UserInputLeaf::Regex { .. }),
                "Invalid search query: Regular expression queries are not allowed"
            );
            let UserInputLeaf::Literal(literal) = leaf.as_mut() else {
                return Ok(false);
            };
            if literal.delimiter != Delimiter::None
                || !matches!(literal.field_name.as_deref(), None | Some(FIELD_TEXT))
            {
                return Ok(false);
            }
            let Some(phrase) = literal
                .phrase
                .strip_suffix('*')
                .filter(|phrase| !phrase.contains('*') && !phrase.ends_with('\\'))
            else {
                return Ok(false);
            };
            let (first, multiple) = {
                let mut stream = analyzer.token_stream(phrase);
                if !stream.advance() {
                    return Ok(false);
                }
                (stream.token().text.clone(), stream.advance())
            };
            if multiple {
                // Punctuation can yield several tokens. Keep their positions
                // and the native phrase-prefix expansion limit.
                literal.phrase = phrase.to_owned();
                literal.field_name = Some(FIELD_TEXT.to_owned());
                literal.prefix = true;
            } else {
                // An FST automaton visits matching terms without allocating an
                // expanded Boolean clause per term or changing the index schema.
                **leaf = UserInputLeaf::Regex {
                    field: Some(FIELD_TEXT.to_owned()),
                    pattern: format!("{}.*", regex::escape(&first)),
                };
            }
            Ok(true)
        }
    }
}

const fn epoch_utc() -> DateTime<Utc> {
    DateTime::<Utc>::from_timestamp(0, 0).unwrap()
}

fn build_lookup_query(
    id_field: Field,
    type_field: Field,
    lookups: &[DocLookup<'_>],
) -> Option<Box<dyn Query>> {
    let mut untyped_ids: Vec<&str> = Vec::new();
    let mut typed_ids: HashMap<&str, Vec<&str>> = HashMap::new();

    for lookup in lookups {
        if let Some(doc_type) = lookup.doc_type {
            typed_ids.entry(doc_type).or_default().push(lookup.id);
        } else {
            untyped_ids.push(lookup.id);
        }
    }

    let mut subqueries: Vec<(Occur, Box<dyn Query>)> = Vec::new();

    if !untyped_ids.is_empty() {
        let terms = untyped_ids
            .iter()
            .map(|id| Term::from_field_text(id_field, id));
        let id_query = TermSetQuery::new(terms);
        subqueries.push((Occur::Should, Box::new(id_query)));
    }

    for (doc_type, ids) in typed_ids {
        let terms = ids.iter().map(|id| Term::from_field_text(id_field, id));
        let id_query = TermSetQuery::new(terms);
        let type_query = TermQuery::new(
            Term::from_field_text(type_field, doc_type),
            IndexRecordOption::Basic,
        );
        let typed_filter_query = BooleanQuery::new(vec![
            (Occur::Must, Box::new(id_query)),
            (Occur::Must, Box::new(type_query)),
        ]);
        subqueries.push((Occur::Should, Box::new(typed_filter_query)));
    }

    if subqueries.is_empty() {
        return None;
    }

    if subqueries.len() == 1 {
        Some(subqueries.swap_remove(0).1)
    } else {
        Some(Box::new(BooleanQuery::new(subqueries)))
    }
}

/// Restrict lexical matches using the indexed second-resolution timestamps. The
/// zero timestamp on undated likes and bookmarks is a placeholder, but a tweet
/// or message at the Unix epoch is a real dated record.
fn with_date_filter(
    query: Box<dyn Query>,
    created_at_field: Field,
    type_field: Field,
    since: Option<DateTime<Utc>>,
    until: Option<DateTime<Utc>>,
) -> Box<dyn Query> {
    if since.is_none() && until.is_none() {
        return query;
    }
    let first = since.map(|dt| dt.timestamp() + i64::from(dt.timestamp_subsec_nanos() != 0));
    let last = until.map(|dt| dt.timestamp());
    if first.zip(last).is_some_and(|(lo, hi)| lo > hi) {
        return Box::new(EmptyQuery);
    }
    let bound = |second| Bound::Included(Term::from_field_i64(created_at_field, second));
    let range = RangeQuery::new(
        first.map_or(Bound::Unbounded, bound),
        last.map_or(Bound::Unbounded, bound),
    );
    let undated = TermSetQuery::new(
        [DocType::Like, DocType::Bookmark]
            .map(|kind| Term::from_field_text(type_field, kind.as_str())),
    );
    Box::new(BooleanQuery::new(vec![
        (Occur::Must, query),
        (
            Occur::Must,
            Box::new(ConstScoreQuery::new(Box::new(range), 0.0)),
        ),
        (Occur::MustNot, Box::new(undated)),
    ]))
}

fn doc_to_search_result(
    doc: &TantivyDocument,
    id_field: Field,
    text_field: Field,
    type_field: Field,
    created_at_field: Field,
    metadata_field: Field,
) -> (SearchResult, String) {
    let id = doc
        .get_first(id_field)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let text = doc
        .get_first(text_field)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let doc_type_str = doc
        .get_first(type_field)
        .and_then(|v| v.as_str())
        .unwrap_or("tweet");

    let created_at_ts = doc
        .get_first(created_at_field)
        .and_then(|v| v.as_i64())
        .unwrap_or(0);

    let metadata_str = doc
        .get_first(metadata_field)
        .and_then(|v| v.as_str())
        .unwrap_or("{}");

    let result_type = match doc_type_str {
        "like" => SearchResultType::Like,
        "dm" => SearchResultType::DirectMessage,
        "grok" => SearchResultType::GrokMessage,
        "bookmark" => SearchResultType::Bookmark,
        _ => SearchResultType::Tweet,
    };

    let result = SearchResult {
        result_type,
        id,
        text,
        created_at: DateTime::from_timestamp(created_at_ts, 0).unwrap_or_else(epoch_utc),
        score: 1.0,
        highlights: vec![],
        metadata: parse_metadata(metadata_str),
        rerank_score: None,
    };

    (result, doc_type_str.to_string())
}

/// Document types stored in the index
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocType {
    Tweet,
    Like,
    DirectMessage,
    GrokMessage,
    Bookmark,
}

/// A lexical rank entry without the document body, snippets, or metadata.
/// Complete rankings can be fused before hydrating only the requested winners.
#[derive(Debug, Clone)]
pub struct RankedDocument {
    pub id: String,
    pub doc_type: DocType,
    pub score: f32,
}

/// Document lookup key for batch retrieval.
#[derive(Debug, Clone, Copy)]
pub struct DocLookup<'a> {
    pub id: &'a str,
    pub doc_type: Option<&'a str>,
}

impl<'a> DocLookup<'a> {
    #[must_use]
    pub const fn new(id: &'a str) -> Self {
        Self { id, doc_type: None }
    }

    #[must_use]
    pub const fn with_type(id: &'a str, doc_type: &'a str) -> Self {
        Self {
            id,
            doc_type: Some(doc_type),
        }
    }
}

impl DocType {
    /// Get the string representation of the doc type.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tweet => "tweet",
            Self::Like => "like",
            Self::DirectMessage => "dm",
            Self::GrokMessage => "grok",
            Self::Bookmark => "bookmark",
        }
    }

    #[cfg(test)]
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "tweet" => Some(Self::Tweet),
            "like" => Some(Self::Like),
            "dm" => Some(Self::DirectMessage),
            "grok" => Some(Self::GrokMessage),
            "bookmark" => Some(Self::Bookmark),
            _ => None,
        }
    }
}

/// Check ownership from the saved schema without opening any segment files.
///
/// # Errors
///
/// Returns an error if the metadata is unreadable or describes another schema.
pub fn validate_index_schema(meta_path: &std::path::Path) -> anyhow::Result<()> {
    #[derive(serde::Deserialize)]
    struct Metadata {
        schema: Schema,
    }
    let metadata: Metadata =
        serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(meta_path)?))?;
    anyhow::ensure!(
        metadata.schema == build_schema(),
        "Unexpected search index schema"
    );
    Ok(())
}

/// Build the Tantivy schema
fn build_schema() -> Schema {
    let mut schema_builder = Schema::builder();

    // ID field - stored but not indexed for search
    schema_builder.add_text_field(FIELD_ID, STRING | STORED);

    // Main text field - tokenized for full-text search
    let text_options = TextOptions::default()
        .set_indexing_options(
            TextFieldIndexing::default()
                .set_tokenizer("default")
                .set_index_option(IndexRecordOption::WithFreqsAndPositions),
        )
        .set_stored();
    schema_builder.add_text_field(FIELD_TEXT, text_options);

    // Prefix text field - for edge n-gram style prefix matching
    let prefix_options = TextOptions::default().set_indexing_options(
        TextFieldIndexing::default()
            .set_tokenizer("default")
            .set_index_option(IndexRecordOption::Basic),
    );
    schema_builder.add_text_field(FIELD_TEXT_PREFIX, prefix_options);

    // Document type - exact match only
    schema_builder.add_text_field(FIELD_TYPE, STRING | STORED);

    // Created at timestamp - for sorting and range queries
    schema_builder.add_i64_field(FIELD_CREATED_AT, INDEXED | STORED | FAST);

    // Metadata JSON - stored for retrieval
    schema_builder.add_text_field(FIELD_METADATA, STORED);

    schema_builder.build()
}

/// Search engine wrapping Tantivy
pub struct SearchEngine {
    index: Index,
    schema: Schema,
    reader: IndexReader,
    commit_payload: RwLock<Option<String>>,
    index_path: Option<PathBuf>,
    fuzzy: bool,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct LexicalIdentity {
    account_id: Option<String>,
    generation: String,
}

impl SearchEngine {
    /// Create or open an index at the given path.
    ///
    /// # Errors
    ///
    /// Returns an error if the index directory cannot be created or opened.
    pub fn open(index_path: impl AsRef<Path>) -> Result<Self> {
        let index_path = index_path.as_ref();
        std::fs::create_dir_all(index_path)?;

        if index_path.join("meta.json").exists() {
            return Self::open_existing(index_path);
        }
        let schema = build_schema();
        let index = Index::create_in_dir(index_path, schema.clone())
            .with_context(|| format!("Failed to create index at {}", index_path.display()))?;
        Self::from_index(index, schema, Some(index_path.to_path_buf()))
    }

    /// Open a committed index for reading without creating an empty index.
    ///
    /// # Errors
    ///
    /// Returns an error when the index is absent or unreadable.
    pub fn open_existing(index_path: &Path) -> Result<Self> {
        let index = Index::open_in_dir(index_path)
            .with_context(|| format!("Failed to open index at {}", index_path.display()))?;
        Self::from_index(index, build_schema(), Some(index_path.to_path_buf()))
    }

    /// Create an in-memory index (for testing).
    ///
    /// # Errors
    ///
    /// Returns an error if the in-memory index cannot be created.
    pub fn open_memory() -> Result<Self> {
        let schema = build_schema();
        Self::from_index(Index::create_in_ram(schema.clone()), schema, None)
    }

    fn from_index(index: Index, schema: Schema, index_path: Option<PathBuf>) -> Result<Self> {
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;

        let engine = Self {
            index,
            schema,
            reader,
            commit_payload: RwLock::new(None),
            index_path,
            fuzzy: false,
        };
        engine.reload()?;
        Ok(engine)
    }

    /// Return the on-disk index path when available.
    #[must_use]
    pub fn index_path(&self) -> Option<&Path> {
        self.index_path.as_deref()
    }

    /// Allow a single edit (including a transposition) in unquoted text queries.
    /// Prefixes and structured fields such as document IDs remain exact.
    pub const fn set_fuzzy(&mut self, enabled: bool) {
        self.fuzzy = enabled;
    }

    /// Account ID published with the indexed documents. Older indexes have no payload.
    pub fn account_id(&self) -> Result<Option<String>> {
        let payload = self.commit_payload.read();
        match payload.as_deref() {
            Some(payload) if payload.starts_with('{') => {
                Ok(serde_json::from_str::<LexicalIdentity>(payload)?.account_id)
            }
            Some(account_id) => Ok(Some(account_id.to_string())),
            None => Ok(None),
        }
    }

    /// Whether this reader represents the current `SQLite` source generation.
    /// Legacy, interrupted, or independently rebuilt indexes must use FTS5 until
    /// they can be reconstructed from the complete stored archive.
    /// This check is invalidated by a reload; callers sharing an engine must
    /// synchronize reloads with their queries.
    ///
    /// # Errors
    ///
    /// Returns an error if either identity cannot be read.
    pub fn is_current_for_storage(&self, storage: &Storage) -> Result<bool> {
        let payload = self.commit_payload.read();
        let Some(payload) = payload.as_deref().filter(|value| value.starts_with('{')) else {
            return Ok(false);
        };
        let identity: LexicalIdentity = serde_json::from_str(payload)?;
        Ok(storage.lexical_generation()?.as_deref() == Some(identity.generation.as_str()))
    }

    /// Publish documents with the identity of their source transaction.
    /// The caller holds the `SQLite` archive transaction until this succeeds.
    ///
    /// # Errors
    ///
    /// Returns an error if source metadata or the index commit fails.
    pub fn commit_for_storage(&self, writer: &mut IndexWriter, storage: &Storage) -> Result<()> {
        let identity = LexicalIdentity {
            account_id: storage.get_archive_info()?.map(|info| info.account_id),
            generation: storage.ensure_lexical_generation()?,
        };
        let payload = serde_json::to_string(&identity)?;
        let mut commit = writer.prepare_commit()?;
        commit.set_payload(&payload);
        commit.commit()?;
        self.reload()
    }

    /// Check ownership before combining search hits with records from SQLite.
    pub fn check_database_account(&self, storage: &Storage) -> Result<()> {
        if let Some(owner) = self.account_id()? {
            anyhow::ensure!(
                storage
                    .get_archive_info()?
                    .is_some_and(|info| info.account_id == owner),
                "The search index and database belong to different accounts. Check --db and --index."
            );
        }
        Ok(())
    }

    /// Get a writer for indexing.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer cannot be created.
    pub fn writer(&self, heap_size: usize) -> Result<IndexWriter> {
        self.index
            .writer(heap_size)
            .context("Failed to create index writer")
    }

    /// Reload the reader to see committed changes.
    ///
    /// # Errors
    ///
    /// Returns an error if the reader cannot be reloaded.
    pub fn reload(&self) -> Result<()> {
        // The identity must describe this reader, never a newer commit it has
        // not loaded yet. Clear the old identity on every failure path.
        let mut payload = self.commit_payload.write();
        *payload = None;
        for _ in 0..3 {
            let before = self.index.load_metas()?;
            self.reader.reload()?;
            let after = self.index.load_metas()?;
            if before.opstamp == after.opstamp && before.payload == after.payload {
                *payload = after.payload;
                return Ok(());
            }
        }
        anyhow::bail!("Search index changed repeatedly while loading; retry the operation")
    }

    /// Get schema fields
    fn get_fields(&self) -> (Field, Field, Field, Field, Field, Field) {
        (
            self.schema.get_field(FIELD_ID).unwrap(),
            self.schema.get_field(FIELD_TEXT).unwrap(),
            self.schema.get_field(FIELD_TEXT_PREFIX).unwrap(),
            self.schema.get_field(FIELD_TYPE).unwrap(),
            self.schema.get_field(FIELD_CREATED_AT).unwrap(),
            self.schema.get_field(FIELD_METADATA).unwrap(),
        )
    }

    /// Delete all indexed documents of a given [`DocType`].
    pub fn clear_doc_type(&self, writer: &IndexWriter, doc_type: DocType) {
        let (_, _, _, type_field, _, _) = self.get_fields();
        writer.delete_term(Term::from_field_text(type_field, doc_type.as_str()));
    }

    /// Delete any existing documents matching `(doc_type, id)` before re-inserting.
    fn delete_existing_docs<'a>(
        writer: &IndexWriter,
        id_field: Field,
        type_field: Field,
        doc_type: DocType,
        ids: impl IntoIterator<Item = &'a str>,
    ) -> Result<()> {
        let terms: Vec<Term> = ids
            .into_iter()
            .map(|id| Term::from_field_text(id_field, id))
            .collect();
        if terms.is_empty() {
            return Ok(());
        }
        let type_query = TermQuery::new(
            Term::from_field_text(type_field, doc_type.as_str()),
            IndexRecordOption::Basic,
        );
        let id_query = TermSetQuery::new(terms);
        let delete_query = BooleanQuery::new(vec![
            (Occur::Must, Box::new(type_query)),
            (Occur::Must, Box::new(id_query)),
        ]);
        writer.delete_query(Box::new(delete_query))?;
        Ok(())
    }

    /// Index tweets.
    ///
    /// # Errors
    ///
    /// Returns an error if any document cannot be added to the index.
    pub fn index_tweets(&self, writer: &mut IndexWriter, tweets: &[Tweet]) -> Result<usize> {
        let (id_field, text_field, prefix_field, type_field, created_at_field, metadata_field) =
            self.get_fields();

        Self::delete_existing_docs(
            writer,
            id_field,
            type_field,
            DocType::Tweet,
            tweets.iter().map(|t| t.id.as_str()),
        )?;

        let mut count = 0;
        for tweet in tweets {
            let text = tweet.searchable_text();
            // Generate prefix terms
            let prefixes = generate_prefixes(&text);

            let in_reply_to = tweet
                .in_reply_to_screen_name
                .as_deref()
                .or(tweet.in_reply_to_status_id.as_deref())
                .or(tweet.in_reply_to_user_id.as_deref());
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

            writer.add_document(doc!(
                id_field => tweet.id.clone(),
                text_field => text.into_owned(),
                prefix_field => prefixes,
                type_field => DocType::Tweet.as_str(),
                created_at_field => tweet.created_at.timestamp(),
                metadata_field => metadata.to_string(),
            ))?;
            count += 1;
        }

        info!("Indexed {} tweets", count);
        Ok(count)
    }

    /// Index likes.
    ///
    /// # Errors
    ///
    /// Returns an error if any document cannot be added to the index.
    pub fn index_likes(&self, writer: &mut IndexWriter, likes: &[Like]) -> Result<usize> {
        let (id_field, text_field, prefix_field, type_field, created_at_field, metadata_field) =
            self.get_fields();

        Self::delete_existing_docs(
            writer,
            id_field,
            type_field,
            DocType::Like,
            likes.iter().map(|l| l.tweet_id.as_str()),
        )?;

        let mut count = 0;
        for like in likes {
            if let Some(text) = &like.full_text {
                if text.is_empty() {
                    continue;
                }

                let prefixes = generate_prefixes(text);

                let metadata = serde_json::json!({
                    "expanded_url": like.expanded_url,
                });

                writer.add_document(doc!(
                    id_field => like.tweet_id.clone(),
                    text_field => text.clone(),
                    prefix_field => prefixes,
                    type_field => DocType::Like.as_str(),
                    created_at_field => 0i64, // Likes don't have timestamps
                    metadata_field => metadata.to_string(),
                ))?;
                count += 1;
            }
        }

        info!("Indexed {} likes", count);
        Ok(count)
    }

    /// Index direct messages.
    ///
    /// # Errors
    ///
    /// Returns an error if any document cannot be added to the index.
    pub fn index_dms(
        &self,
        writer: &mut IndexWriter,
        conversations: &[DmConversation],
    ) -> Result<usize> {
        self.index_dm_rows(
            writer,
            conversations.iter().flat_map(|conv| {
                conv.messages
                    .iter()
                    .map(move |msg| (conv.conversation_id.as_str(), msg))
            }),
        )
    }

    /// Index a batch of stored messages with their original conversation IDs.
    pub fn index_stored_dms(
        &self,
        writer: &mut IndexWriter,
        messages: &[DirectMessage],
    ) -> Result<usize> {
        self.index_dm_rows(
            writer,
            messages
                .iter()
                .map(|msg| (msg.conversation_id.as_str(), msg)),
        )
    }

    fn index_dm_rows<'a>(
        &self,
        writer: &mut IndexWriter,
        messages: impl Iterator<Item = (&'a str, &'a DirectMessage)> + Clone,
    ) -> Result<usize> {
        let (id_field, text_field, prefix_field, type_field, created_at_field, metadata_field) =
            self.get_fields();
        Self::delete_existing_docs(
            writer,
            id_field,
            type_field,
            DocType::DirectMessage,
            messages.clone().map(|(_, msg)| msg.id.as_str()),
        )?;
        let mut count = 0;
        for (conversation_id, msg) in messages {
            let text = msg.searchable_text();
            let prefixes = generate_prefixes(&text);

            let metadata = serde_json::json!({
                "conversation_id": conversation_id,
                "sender_id": msg.sender_id,
                "recipient_id": msg.recipient_id,
                "urls": msg.urls,
                "media_urls": msg.media_urls,
                "media_paths": msg.media_paths,
            });

            writer.add_document(doc!(
                id_field => msg.id.clone(),
                text_field => text.into_owned(),
                prefix_field => prefixes,
                type_field => DocType::DirectMessage.as_str(),
                created_at_field => msg.created_at.timestamp(),
                metadata_field => metadata.to_string(),
            ))?;
            count += 1;
        }
        info!("Indexed {} DMs", count);
        Ok(count)
    }

    /// Index Grok messages.
    ///
    /// # Errors
    ///
    /// Returns an error if any document cannot be added to the index.
    pub fn index_grok_messages(
        &self,
        writer: &mut IndexWriter,
        messages: &[GrokMessage],
    ) -> Result<usize> {
        let (id_field, text_field, prefix_field, type_field, created_at_field, metadata_field) =
            self.get_fields();

        let doc_ids: Vec<String> = messages.iter().map(GrokMessage::search_document_id).collect();
        Self::delete_existing_docs(
            writer,
            id_field,
            type_field,
            DocType::GrokMessage,
            doc_ids.iter().map(String::as_str),
        )?;

        let mut count = 0;
        for (msg, doc_id) in messages.iter().zip(doc_ids) {
            let prefixes = generate_prefixes(&msg.message);

            let metadata = serde_json::json!({
                "chat_id": msg.chat_id,
                "sender": msg.sender,
                "grok_mode": msg.grok_mode,
            });

            writer.add_document(doc!(
                id_field => doc_id,
                text_field => msg.message.clone(),
                prefix_field => prefixes,
                type_field => DocType::GrokMessage.as_str(),
                created_at_field => msg.created_at.timestamp(),
                metadata_field => metadata.to_string(),
            ))?;
            count += 1;
        }

        info!("Indexed {} Grok messages", count);
        Ok(count)
    }

    /// Index bookmarks (only those with full text from cross-referencing tweets.js).
    ///
    /// # Errors
    ///
    /// Returns an error if any document cannot be added to the index.
    pub fn index_bookmarks(
        &self,
        writer: &mut IndexWriter,
        bookmarks: &[Bookmark],
    ) -> Result<usize> {
        let (id_field, text_field, prefix_field, type_field, created_at_field, metadata_field) =
            self.get_fields();

        let doc_ids: Vec<String> = bookmarks
            .iter()
            .map(|b| format!("bm_{}", b.tweet_id))
            .collect();
        Self::delete_existing_docs(
            writer,
            id_field,
            type_field,
            DocType::Bookmark,
            doc_ids.iter().map(String::as_str),
        )?;

        let mut count = 0;
        for (bookmark, doc_id) in bookmarks.iter().zip(doc_ids) {
            if let Some(text) = &bookmark.full_text {
                if text.is_empty() {
                    continue;
                }

                let prefixes = generate_prefixes(text);

                let metadata = serde_json::json!({
                    "tweet_id": bookmark.tweet_id,
                });

                writer.add_document(doc!(
                    id_field => doc_id,
                    text_field => text.clone(),
                    prefix_field => prefixes,
                    type_field => DocType::Bookmark.as_str(),
                    created_at_field => 0i64, // Bookmarks don't have timestamps
                    metadata_field => metadata.to_string(),
                ))?;
                count += 1;
            }
        }

        info!("Indexed {} bookmarks", count);
        Ok(count)
    }

    /// Search the index.
    ///
    /// # Errors
    ///
    /// Returns an error if the query cannot be parsed or the search fails.
    pub fn search(
        &self,
        query_str: &str,
        doc_types: Option<&[DocType]>,
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        self.search_ordered(query_str, doc_types, limit, None)
    }

    /// Search the index with optional fast-field date ordering (`created_at`).
    ///
    /// When `date_order` is `Some(tantivy::Order::Asc | tantivy::Order::Desc)`,
    /// the collector selects by timestamp across the matching corpus, breaking
    /// ties by relevance and retaining the original query score.
    ///
    /// # Errors
    ///
    /// Returns an error if the query cannot be parsed or the search fails.
    pub fn search_ordered(
        &self,
        query_str: &str,
        doc_types: Option<&[DocType]>,
        limit: usize,
        date_order: Option<tantivy::Order>,
    ) -> Result<Vec<SearchResult>> {
        self.search_date_range(query_str, doc_types, limit, date_order, None, None)
    }

    /// Search an inclusive date range before collecting and highlighting the top hits.
    /// Supplying either bound excludes likes and bookmarks, which have no timestamp.
    ///
    /// # Errors
    ///
    /// Returns an error if the query cannot be parsed or the search fails.
    pub fn search_date_range(
        &self,
        query_str: &str,
        doc_types: Option<&[DocType]>,
        limit: usize,
        date_order: Option<tantivy::Order>,
        since: Option<DateTime<Utc>>,
        until: Option<DateTime<Utc>>,
    ) -> Result<Vec<SearchResult>> {
        self.search_date_range_in_ids(query_str, doc_types, limit, date_order, since, until, None)
    }

    /// Search within an optional set of exact document IDs. Specify the document
    /// type as well when IDs can overlap across types. The ID restriction is
    /// applied before ranking and pagination and does not contribute to scores.
    ///
    /// # Errors
    ///
    /// Returns an error if the query cannot be parsed or the search fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn search_date_range_in_ids(
        &self,
        query_str: &str,
        doc_types: Option<&[DocType]>,
        limit: usize,
        date_order: Option<tantivy::Order>,
        since: Option<DateTime<Utc>>,
        until: Option<DateTime<Utc>>,
        ids: Option<&HashSet<String>>,
    ) -> Result<Vec<SearchResult>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let searcher = self.reader.searcher();
        let (id_field, text_field, _prefix_field, type_field, created_at_field, metadata_field) =
            self.get_fields();
        let (query, enable_highlights) =
            self.build_search_query(query_str, doc_types, since, until, ids)?;

        // Execute search
        let top_docs: Vec<(f32, tantivy::DocAddress)> = if let Some(order) = date_order {
            searcher
                .search(
                    &query,
                    &TopDocs::with_limit(limit).order_by((
                        (
                            SortByStaticFastValue::<i64>::for_field(FIELD_CREATED_AT),
                            order,
                        ),
                        (SortBySimilarityScore, tantivy::Order::Desc),
                    )),
                )?
                .into_iter()
                .map(|((_timestamp, score), addr)| (score, addr))
                .collect()
        } else {
            searcher.search(&query, &TopDocs::with_limit(limit).order_by_score())?
        };

        // Create snippet generator for highlighting when query has terms
        let snippet_generator = if enable_highlights {
            Some(SnippetGenerator::create(&searcher, &query, text_field)?)
        } else {
            None
        };

        // Collect results
        let mut results = Vec::with_capacity(top_docs.len());
        for (score, doc_address) in top_docs {
            let doc: TantivyDocument = searcher.doc(doc_address)?;

            let id = doc
                .get_first(id_field)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            let text = doc
                .get_first(text_field)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            let doc_type_str = doc
                .get_first(type_field)
                .and_then(|v| v.as_str())
                .unwrap_or("tweet");

            let created_at_ts = doc
                .get_first(created_at_field)
                .and_then(|v| v.as_i64())
                .unwrap_or(0);

            let metadata_str = doc
                .get_first(metadata_field)
                .and_then(|v| v.as_str())
                .unwrap_or("{}");

            let result_type = match doc_type_str {
                "like" => SearchResultType::Like,
                "dm" => SearchResultType::DirectMessage,
                "grok" => SearchResultType::GrokMessage,
                "bookmark" => SearchResultType::Bookmark,
                _ => SearchResultType::Tweet,
            };

            let highlights = snippet_generator
                .as_ref()
                .map_or_else(Vec::new, |generator| {
                    let snippet = generator.snippet_from_doc(&doc);
                    if snippet.is_empty() {
                        vec![]
                    } else {
                        let html = snippet.to_html();
                        vec![html]
                    }
                });

            results.push(SearchResult {
                result_type,
                id,
                text,
                created_at: DateTime::from_timestamp(created_at_ts, 0).unwrap_or_else(epoch_utc),
                score,
                highlights,
                metadata: parse_metadata(metadata_str),
                rerank_score: None,
            });
        }

        Ok(results)
    }

    /// Read every matching lexical identity without decoding stored text or
    /// metadata. The same parser and filters serve ordinary lexical retrieval.
    /// Equal scores use a stable typed identity, independent of index segments.
    ///
    /// # Errors
    ///
    /// Returns query, index-read, or missing-identity errors.
    #[allow(clippy::too_many_lines)]
    pub fn search_ranked_in_ids(
        &self,
        query_str: &str,
        doc_types: Option<&[DocType]>,
        ids: Option<&HashSet<String>>,
    ) -> Result<Vec<RankedDocument>> {
        let (query, _) = self.build_search_query(query_str, doc_types, None, None, ids)?;
        let searcher = self.reader.searcher();
        let limit = usize::try_from(searcher.num_docs())?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let hits = searcher.search(&query, &TopDocs::with_limit(limit).order_by_score())?;
        let mut by_segment = vec![HashMap::new(); searcher.segment_readers().len()];
        for (rank, (_, address)) in hits.iter().enumerate() {
            by_segment[address.segment_ord as usize].insert(address.doc_id, rank);
        }
        let mut identities = vec![(None, None); hits.len()];
        let (id_field, _, _, type_field, _, _) = self.get_fields();
        for (segment, ranks) in searcher.segment_readers().iter().zip(by_segment) {
            if ranks.is_empty() {
                continue;
            }
            // IDs are indexed strings in existing archives, but are not fast
            // fields. Reverse their postings rather than loading every stored
            // document merely to discover its identity; no rebuild is required.
            let index = segment.inverted_index(id_field)?;
            let mut terms = index.terms().stream()?;
            let mut missing = ranks.len();
            while missing > 0 && terms.advance() {
                let mut postings =
                    index.read_postings_from_terminfo(terms.value(), IndexRecordOption::Basic)?;
                while postings.doc() != tantivy::TERMINATED {
                    if let Some(&rank) = ranks.get(&postings.doc())
                        && identities[rank].0.is_none()
                    {
                        identities[rank].0 = Some(std::str::from_utf8(terms.key())?.to_owned());
                        missing -= 1;
                    }
                    postings.advance();
                }
            }
            let index = segment.inverted_index(type_field)?;
            for kind in [
                DocType::Tweet,
                DocType::Like,
                DocType::DirectMessage,
                DocType::GrokMessage,
                DocType::Bookmark,
            ] {
                let term = Term::from_field_text(type_field, kind.as_str());
                if let Some(mut postings) = index.read_postings(&term, IndexRecordOption::Basic)? {
                    while postings.doc() != tantivy::TERMINATED {
                        if let Some(&rank) = ranks.get(&postings.doc()) {
                            identities[rank].1 = Some(kind);
                        }
                        postings.advance();
                    }
                }
            }
        }
        let mut ranked = Vec::with_capacity(hits.len());
        for ((score, _), (id, doc_type)) in hits.into_iter().zip(identities) {
            ranked.push(RankedDocument {
                id: id.context("Search index document has no indexed ID")?,
                doc_type: doc_type.context("Search index document has no indexed type")?,
                score,
            });
        }
        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_type.as_str().cmp(b.doc_type.as_str()))
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(ranked)
    }

    fn build_search_query(
        &self,
        query_str: &str,
        doc_types: Option<&[DocType]>,
        since: Option<DateTime<Utc>>,
        until: Option<DateTime<Utc>>,
        ids: Option<&HashSet<String>>,
    ) -> Result<(Box<dyn Query>, bool)> {
        let (id_field, text_field, prefix_field, type_field, created_at_field, _) =
            self.get_fields();
        let trimmed = query_str.trim();
        let base_query: Box<dyn Query> = if trimmed.is_empty() {
            Box::new(AllQuery)
        } else {
            // Prefix fields do not store positions and cannot execute phrases.
            let has_phrase = trimmed.contains('"');
            let fields = if has_phrase {
                vec![text_field]
            } else {
                vec![text_field, prefix_field]
            };
            let mut parser = QueryParser::for_index(&self.index, fields);
            if self.fuzzy && !has_phrase {
                parser.set_field_fuzzy(text_field, false, 1, true);
            }
            let parsed = if trimmed.contains('*') {
                let mut ast = tantivy::query_grammar::parse_query(trimmed).map_err(|_| {
                    anyhow::anyhow!(
                        "Invalid search query: {}",
                        QueryParserError::SyntaxError(trimmed.to_owned())
                    )
                })?;
                let mut analyzer = self.index.tokenizer_for_field(text_field)?;
                if rewrite_text_prefixes(&mut ast, &mut analyzer)? {
                    parser.allow_regexes();
                }
                parser.build_query_from_user_input_ast(ast)
            } else {
                parser.parse_query(trimmed)
            };
            parsed.map_err(|error| anyhow::anyhow!("Invalid search query: {error}"))?
        };
        // Collection and ID restrictions affect membership, never query scores.
        let query: Box<dyn Query> = if let Some(types) = doc_types {
            let terms = types
                .iter()
                .map(|kind| Term::from_field_text(type_field, kind.as_str()));
            let filter = ConstScoreQuery::new(Box::new(TermSetQuery::new(terms)), 0.0);
            Box::new(BooleanQuery::new(vec![
                (Occur::Must, base_query),
                (Occur::Must, Box::new(filter)),
            ]))
        } else {
            base_query
        };
        let query = with_date_filter(query, created_at_field, type_field, since, until);
        let query: Box<dyn Query> = if let Some(ids) = ids {
            if ids.is_empty() {
                Box::new(EmptyQuery)
            } else {
                let terms = ids.iter().map(|id| Term::from_field_text(id_field, id));
                let filter = ConstScoreQuery::new(Box::new(TermSetQuery::new(terms)), 0.0);
                Box::new(BooleanQuery::new(vec![
                    (Occur::Must, query),
                    (Occur::Must, Box::new(filter)),
                ]))
            }
        } else {
            query
        };
        Ok((query, !trimmed.is_empty()))
    }

    /// Get a single document by its ID.
    ///
    /// Returns the document if found, None if not found.
    ///
    /// # Errors
    ///
    /// Returns an error if the search operation fails.
    pub fn get_by_id(&self, doc_id: &str) -> Result<Option<SearchResult>> {
        self.get_by_id_impl(doc_id, None)
    }

    /// Get a single document by its ID and type.
    ///
    /// Useful when multiple document types can share the same ID
    /// (e.g., tweets vs likes).
    ///
    /// # Errors
    ///
    /// Returns an error if the search operation fails.
    pub fn get_by_id_and_type(&self, doc_id: &str, doc_type: &str) -> Result<Option<SearchResult>> {
        self.get_by_id_impl(doc_id, Some(doc_type))
    }

    /// Get multiple documents by ID in a single query.
    ///
    /// Returns results aligned to the input order. Missing IDs yield `None`.
    ///
    /// # Errors
    ///
    /// Returns an error if the search operation fails.
    pub fn get_by_ids(&self, lookups: &[DocLookup<'_>]) -> Result<Vec<Option<SearchResult>>> {
        self.get_by_ids_impl(lookups, None)
    }

    /// Hydrate selected identities and generate their query snippets, without
    /// highlighting or decoding bodies for the rest of a complete ranking.
    ///
    /// # Errors
    ///
    /// Returns query, snippet generation, or document retrieval errors.
    pub fn get_by_ids_with_highlights(
        &self,
        lookups: &[DocLookup<'_>],
        query: &str,
    ) -> Result<Vec<Option<SearchResult>>> {
        self.get_by_ids_impl(lookups, Some(query))
    }

    fn get_by_ids_impl(
        &self,
        lookups: &[DocLookup<'_>],
        highlight_query: Option<&str>,
    ) -> Result<Vec<Option<SearchResult>>> {
        if lookups.is_empty() {
            return Ok(Vec::new());
        }

        let searcher = self.reader.searcher();
        let (id_field, text_field, _prefix_field, type_field, created_at_field, metadata_field) =
            self.get_fields();

        let Some(query) = build_lookup_query(id_field, type_field, lookups) else {
            return Ok(vec![None; lookups.len()]);
        };

        let max_docs = lookups
            .iter()
            .map(|lookup| {
                if lookup.doc_type.is_some() {
                    1
                } else {
                    MAX_DOC_TYPES
                }
            })
            .sum::<usize>()
            .max(lookups.len());

        let top_docs = searcher.search(&query, &TopDocs::with_limit(max_docs).order_by_score())?;
        let snippet_generator = highlight_query
            .filter(|query| !query.trim().is_empty())
            .map(|query| {
                let (query, _) = self.build_search_query(query, None, None, None, None)?;
                Ok::<_, anyhow::Error>(SnippetGenerator::create(&searcher, &query, text_field)?)
            })
            .transpose()?;

        // Single map: id -> (doc_type -> result). Eliminates redundant clones.
        let mut results_by_type: HashMap<String, HashMap<String, SearchResult>> =
            HashMap::with_capacity(lookups.len());

        for (_score, doc_address) in top_docs {
            let doc: TantivyDocument = searcher.doc(doc_address)?;
            let (mut result, doc_type) = doc_to_search_result(
                &doc,
                id_field,
                text_field,
                type_field,
                created_at_field,
                metadata_field,
            );
            if let Some(generator) = &snippet_generator {
                let snippet = generator.snippet_from_doc(&doc);
                if !snippet.is_empty() {
                    result.highlights.push(snippet.to_html());
                }
            }

            results_by_type
                .entry(result.id.clone())
                .or_default()
                .entry(doc_type)
                .or_insert(result);
        }

        let mut ordered = Vec::with_capacity(lookups.len());
        for lookup in lookups {
            let result = results_by_type.get(lookup.id).and_then(|by_type| {
                lookup.doc_type.map_or_else(
                    // No specific type requested: return any result for this id
                    || by_type.values().next().cloned(),
                    // Specific type requested: look it up
                    |doc_type| by_type.get(doc_type).cloned(),
                )
            });
            ordered.push(result);
        }

        Ok(ordered)
    }

    fn get_by_id_impl(&self, doc_id: &str, doc_type: Option<&str>) -> Result<Option<SearchResult>> {
        let searcher = self.reader.searcher();
        let (id_field, text_field, _prefix_field, type_field, created_at_field, metadata_field) =
            self.get_fields();

        let id_query = TermQuery::new(
            Term::from_field_text(id_field, doc_id),
            IndexRecordOption::Basic,
        );

        let query: Box<dyn Query> = if let Some(doc_type) = doc_type {
            let type_query = TermQuery::new(
                Term::from_field_text(type_field, doc_type),
                IndexRecordOption::Basic,
            );
            Box::new(BooleanQuery::new(vec![
                (Occur::Must, Box::new(id_query)),
                (Occur::Must, Box::new(type_query)),
            ]))
        } else {
            Box::new(id_query)
        };

        // Execute search (limit 1 since IDs should be unique per type)
        let top_docs = searcher.search(&query, &TopDocs::with_limit(1).order_by_score())?;

        if let Some((_score, doc_address)) = top_docs.into_iter().next() {
            let doc: TantivyDocument = searcher.doc(doc_address)?;

            let id = doc
                .get_first(id_field)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            let text = doc
                .get_first(text_field)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            let doc_type_str = doc
                .get_first(type_field)
                .and_then(|v| v.as_str())
                .unwrap_or("tweet");

            let created_at_ts = doc
                .get_first(created_at_field)
                .and_then(|v| v.as_i64())
                .unwrap_or(0);

            let metadata_str = doc
                .get_first(metadata_field)
                .and_then(|v| v.as_str())
                .unwrap_or("{}");

            let result_type = match doc_type_str {
                "like" => SearchResultType::Like,
                "dm" => SearchResultType::DirectMessage,
                "grok" => SearchResultType::GrokMessage,
                "bookmark" => SearchResultType::Bookmark,
                _ => SearchResultType::Tweet,
            };

            Ok(Some(SearchResult {
                result_type,
                id,
                text,
                created_at: DateTime::from_timestamp(created_at_ts, 0).unwrap_or_else(epoch_utc),
                score: 1.0, // ID lookup has no relevance score
                highlights: vec![],
                metadata: parse_metadata(metadata_str),
                rerank_score: None,
            }))
        } else {
            Ok(None)
        }
    }

    /// Run Tantivy index health checks for `xf doctor`.
    #[must_use]
    pub fn index_health_checks(&self, storage: &Storage) -> Vec<HealthCheck> {
        vec![
            self.check_index_directory(),
            self.check_index_version(),
            self.check_segment_count(),
            self.check_document_count(storage),
            self.check_source_consistency(storage),
            self.check_sample_query(),
            self.check_index_size(),
        ]
    }

    fn check_source_consistency(&self, storage: &Storage) -> HealthCheck {
        let current = self
            .check_database_account(storage)
            .and_then(|()| self.is_current_for_storage(storage));
        let (status, message, suggestion) = match current {
            Ok(true) => (
                CheckStatus::Pass,
                "Index matches the current SQLite archive generation".to_string(),
                None,
            ),
            Ok(false) => (
                CheckStatus::Warning,
                "Index is stale or has no trusted SQLite source generation".to_string(),
                Some(
                    "Run 'xf doctor --fix' to rebuild the index from the retained SQLite archive"
                        .to_string(),
                ),
            ),
            Err(err) => (
                CheckStatus::Error,
                format!("Cannot verify the index source: {err}"),
                Some(
                    "Use matching --db and --index paths; check database and index permissions."
                        .to_string(),
                ),
            ),
        };
        HealthCheck {
            category: CheckCategory::Index,
            name: "Source Consistency".to_string(),
            status,
            message,
            suggestion,
        }
    }

    fn check_index_directory(&self) -> HealthCheck {
        let Some(index_path) = self.index_path.as_deref() else {
            return HealthCheck {
                category: CheckCategory::Index,
                name: "Index Directory".to_string(),
                status: CheckStatus::Warning,
                message: "In-memory index; no directory to inspect".to_string(),
                suggestion: None,
            };
        };

        if !index_path.exists() {
            return HealthCheck {
                category: CheckCategory::Index,
                name: "Index Directory".to_string(),
                status: CheckStatus::Error,
                message: format!("Index not found at {}", index_path.display()),
                suggestion: Some("Run 'xf index' to create the index".to_string()),
            };
        }

        if !index_path.is_dir() {
            return HealthCheck {
                category: CheckCategory::Index,
                name: "Index Directory".to_string(),
                status: CheckStatus::Error,
                message: format!("Index path is not a directory: {}", index_path.display()),
                suggestion: Some("Run 'xf index --force' to rebuild the index".to_string()),
            };
        }

        let meta_path = index_path.join("meta.json");
        if !meta_path.exists() {
            return HealthCheck {
                category: CheckCategory::Index,
                name: "Index Directory".to_string(),
                status: CheckStatus::Error,
                message: "Missing meta.json - index may be corrupted".to_string(),
                suggestion: Some("Run 'xf index --force' to rebuild the index".to_string()),
            };
        }

        HealthCheck {
            category: CheckCategory::Index,
            name: "Index Directory".to_string(),
            status: CheckStatus::Pass,
            message: format!("Found at {}", index_path.display()),
            suggestion: None,
        }
    }

    fn check_index_version(&self) -> HealthCheck {
        match self.index.load_metas() {
            Ok(_) => HealthCheck {
                category: CheckCategory::Index,
                name: "Index Version".to_string(),
                status: CheckStatus::Pass,
                message: format!("Compatible with {}", tantivy::version_string()),
                suggestion: None,
            },
            Err(err) => HealthCheck {
                category: CheckCategory::Index,
                name: "Index Version".to_string(),
                status: CheckStatus::Error,
                message: format!("Index metadata unreadable: {err}"),
                suggestion: Some("Run 'xf index --force' to rebuild the index".to_string()),
            },
        }
    }

    fn check_segment_count(&self) -> HealthCheck {
        let segment_count = self.reader.searcher().segment_readers().len();
        let (status, suggestion) = if segment_count == 0 {
            (
                CheckStatus::Warning,
                Some("Run 'xf index --force' to rebuild the index".to_string()),
            )
        } else if segment_count <= 10 {
            (CheckStatus::Pass, None)
        } else {
            (
                CheckStatus::Warning,
                Some("Run 'xf index --force' to rebuild and compact the index".to_string()),
            )
        };

        HealthCheck {
            category: CheckCategory::Index,
            name: "Segment Count".to_string(),
            status,
            message: format!("{segment_count} segments"),
            suggestion,
        }
    }

    fn check_document_count(&self, storage: &Storage) -> HealthCheck {
        let index_count = i64::try_from(self.reader.searcher().num_docs()).unwrap_or(i64::MAX);

        match storage.indexable_document_count() {
            Ok(db_count) => {
                let diff = (index_count - db_count).abs();
                let percent = if db_count > 0 {
                    diff.saturating_mul(100) / db_count
                } else {
                    0
                };

                let status = if diff == 0 {
                    CheckStatus::Pass
                } else if percent <= 1 || diff <= 10 {
                    CheckStatus::Warning
                } else {
                    CheckStatus::Error
                };

                let suggestion = if diff == 0 {
                    None
                } else {
                    Some(
                        "Run 'xf doctor --fix' to rebuild the index from the retained SQLite archive"
                            .to_string(),
                    )
                };

                HealthCheck {
                    category: CheckCategory::Index,
                    name: "Document Count".to_string(),
                    status,
                    message: format!(
                        "Index: {index_count}, DB indexable: {db_count} (diff: {diff})"
                    ),
                    suggestion,
                }
            }
            Err(err) => HealthCheck {
                category: CheckCategory::Index,
                name: "Document Count".to_string(),
                status: CheckStatus::Error,
                message: format!("Failed to read DB counts: {err}"),
                suggestion: Some("Run 'xf doctor' after fixing database errors".to_string()),
            },
        }
    }

    fn check_sample_query(&self) -> HealthCheck {
        let start = Instant::now();
        let result = self.search("test", None, 1);
        let duration_ms = start.elapsed().as_millis();

        match result {
            Ok(_) => {
                let status = if duration_ms < 10 {
                    CheckStatus::Pass
                } else {
                    CheckStatus::Warning
                };

                let suggestion = if duration_ms >= 10 {
                    Some("Consider rebuilding the index with 'xf index --force'".to_string())
                } else {
                    None
                };

                HealthCheck {
                    category: CheckCategory::Index,
                    name: "Sample Query".to_string(),
                    status,
                    message: format!("{duration_ms}ms"),
                    suggestion,
                }
            }
            Err(err) => HealthCheck {
                category: CheckCategory::Index,
                name: "Sample Query".to_string(),
                status: CheckStatus::Error,
                message: format!("Query failed: {err}"),
                suggestion: Some("Index may be corrupted. Try 'xf index --force'".to_string()),
            },
        }
    }

    fn check_index_size(&self) -> HealthCheck {
        let Some(index_path) = self.index_path.as_deref() else {
            return HealthCheck {
                category: CheckCategory::Index,
                name: "Index Size".to_string(),
                status: CheckStatus::Warning,
                message: "In-memory index; size unavailable".to_string(),
                suggestion: None,
            };
        };

        match directory_size_bytes(index_path) {
            Ok(size_bytes) => {
                let is_large = size_bytes > LARGE_INDEX_BYTES;
                let status = if is_large {
                    CheckStatus::Warning
                } else {
                    CheckStatus::Pass
                };
                let suggestion = if is_large {
                    Some("Large index. Consider 'xf index --force' to rebuild".to_string())
                } else {
                    None
                };

                HealthCheck {
                    category: CheckCategory::Index,
                    name: "Index Size".to_string(),
                    status,
                    message: format_bytes(size_bytes),
                    suggestion,
                }
            }
            Err(err) => HealthCheck {
                category: CheckCategory::Index,
                name: "Index Size".to_string(),
                status: CheckStatus::Error,
                message: format!("Failed to read index size: {err}"),
                suggestion: Some("Check index directory permissions".to_string()),
            },
        }
    }

    /// Get document count.
    #[must_use]
    pub fn doc_count(&self) -> u64 {
        self.reader.searcher().num_docs()
    }

    /// Delete all documents and reset the index.
    ///
    /// # Errors
    ///
    /// Returns an error if the index cannot be cleared or committed.
    pub fn clear(&self) -> Result<()> {
        let mut writer = self.writer(50_000_000)?;
        writer.delete_all_documents()?;
        writer.commit()?;
        self.reload()?;
        Ok(())
    }
}

fn directory_size_bytes(path: &Path) -> std::io::Result<u64> {
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];

    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let metadata = entry.metadata()?;
            if metadata.is_dir() {
                stack.push(entry.path());
            } else if metadata.is_file() {
                total = total.saturating_add(metadata.len());
            }
        }
    }

    Ok(total)
}

/// Generate prefix terms for edge n-gram style matching.
/// Uses character count (not byte count) to properly handle UTF-8.
fn generate_prefixes(text: &str) -> String {
    // Estimate capacity: ~7 prefixes per word on average, ~9 chars each
    let word_count_estimate = text.split(|c: char| !c.is_alphanumeric()).take(100).count();
    let capacity_estimate = word_count_estimate * 7 * 9;

    let mut result = String::with_capacity(capacity_estimate);
    let mut chars_buf: Vec<char> = Vec::with_capacity(32);

    for word in text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 2)
        .take(100)
    {
        // Reuse char buffer instead of allocating new String per word
        chars_buf.clear();
        chars_buf.extend(word.chars().flat_map(char::to_lowercase));
        let char_count = chars_buf.len();

        // Generate 2-char to 15-char prefixes (by character count)
        for len in 2..=char_count.min(15) {
            if !result.is_empty() {
                result.push(' ');
            }
            // Write directly to result instead of allocating intermediate String
            for &c in &chars_buf[..len] {
                result.push(c);
            }
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::DirectMessage;

    fn create_test_tweet(id: &str, text: &str) -> Tweet {
        Tweet {
            id: id.to_string(),
            referenced_tweets: Vec::new(),
            created_at: Utc::now(),
            full_text: text.to_string(),
            source: Some("test".to_string()),
            favorite_count: 0,
            retweet_count: 0,
            lang: Some("en".to_string()),
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: vec![],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
        }
    }

    fn create_test_like(tweet_id: &str, text: Option<&str>) -> Like {
        Like {
            tweet_id: tweet_id.to_string(),
            full_text: text.map(str::to_string),
            expanded_url: None,
        }
    }

    fn create_test_grok_message(chat_id: &str, message: &str) -> GrokMessage {
        GrokMessage {
            chat_id: chat_id.to_string(),
            message: message.to_string(),
            sender: "user".to_string(),
            created_at: Utc::now(),
            grok_mode: None,
        }
    }

    #[test]
    fn complete_ranked_readers_preserve_types_scopes_and_query_grammar() -> Result<()> {
        let engine = SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        writer.set_merge_policy(Box::new(tantivy::merge_policy::NoMergePolicy));
        let mut storage = Storage::open_memory()?;
        let tweets = [
            create_test_tweet("shared", "needle phrase"),
            create_test_tweet("other-tweet", "elsewhere"),
        ];
        storage.store_tweets(&tweets)?;
        engine.index_tweets(&mut writer, &tweets)?;
        writer.commit()?;
        let likes = [
            create_test_like("shared", Some("needle phrase")),
            create_test_like("textless", None),
        ];
        storage.store_likes(&likes)?;
        engine.index_likes(&mut writer, &likes)?;
        writer.commit()?;
        let conversations: Vec<_> = [
            ("alice-bob", "shared", "bob"),
            ("alice-carol", "outside", "carol"),
        ]
        .into_iter()
        .map(|(room, id, recipient)| DmConversation {
            conversation_id: room.into(),
            messages: vec![DirectMessage {
                id: id.into(),
                conversation_id: room.into(),
                sender_id: "alice".into(),
                recipient_id: recipient.into(),
                text: "needle phrase".into(),
                created_at: DateTime::from_timestamp(1_700_000_000, 0).unwrap(),
                urls: Vec::new(),
                media_urls: Vec::new(),
                media_paths: Default::default(),
            }],
        })
        .collect();
        storage.store_dm_conversations(&conversations)?;
        engine.index_dms(&mut writer, &conversations)?;
        let grok: Vec<_> = [123_456_789, 987_654_321]
            .into_iter()
            .map(|nanos| GrokMessage {
                chat_id: "chat_with_underscores".into(),
                message: "needle phrase".into(),
                sender: "assistant".into(),
                created_at: DateTime::from_timestamp(1_700_000_000, nanos).unwrap(),
                grok_mode: None,
            })
            .collect();
        storage.store_grok_messages(&grok)?;
        engine.index_grok_messages(&mut writer, &grok)?;
        let bookmarks = [Bookmark {
            tweet_id: "shared".into(),
            full_text: Some("needle phrase".into()),
        }];
        storage.store_bookmarks(&bookmarks)?;
        engine.index_bookmarks(&mut writer, &bookmarks)?;
        engine.commit_for_storage(&mut writer, &storage)?;
        assert!(engine.reader.searcher().segment_readers().len() >= 3);

        let ranked_keys = |rows: &[RankedDocument]| {
            let mut keys: Vec<_> = rows
                .iter()
                .map(|row| (row.doc_type.as_str().to_owned(), row.id.clone()))
                .collect();
            keys.sort();
            keys
        };
        let full_keys = |rows: &[SearchResult]| {
            let mut keys: Vec<_> = rows
                .iter()
                .map(|row| (row.result_type.to_string(), row.id.clone()))
                .collect();
            keys.sort();
            keys
        };
        for query in [
            "",
            "needle",
            "\"needle phrase\"",
            "needle AND phrase",
            "type:tweet NOT needle",
            "(type:tweet OR type:dm) AND needle",
        ] {
            let indexed = engine.search_ranked_in_ids(query, None, None)?;
            let sqlite = storage.search_fts_ranked(query, None, None)?;
            assert_eq!(
                ranked_keys(&indexed),
                full_keys(&engine.search(query, None, 100)?),
                "{query}"
            );
            assert_eq!(
                ranked_keys(&sqlite),
                full_keys(&storage.search_fts(query, None, 100)?),
                "{query}"
            );
            assert_eq!(ranked_keys(&indexed), ranked_keys(&sqlite), "{query}");
        }
        let all = engine.search_ranked_in_ids("", None, None)?;
        assert_eq!(all.iter().filter(|row| row.id == "shared").count(), 3);
        for message in &grok {
            assert!(all.iter().any(|row| row.id == message.search_document_id()));
        }
        let scope = storage
            .dm_search_scope(None, Some("alice"), Some("bob"))?
            .unwrap();
        for query in ["", "needle", "type:dm NOT absent"] {
            let indexed = engine.search_ranked_in_ids(
                query,
                Some(&[DocType::DirectMessage]),
                Some(scope.message_ids.as_ref()),
            )?;
            let sqlite = storage.search_fts_ranked(query, None, Some(&scope))?;
            assert_eq!(
                ranked_keys(&indexed),
                vec![("dm".to_owned(), "shared".to_owned())]
            );
            assert_eq!(ranked_keys(&indexed), ranked_keys(&sqlite));
        }
        assert!(
            engine
                .search_ranked_in_ids("needle", None, Some(&HashSet::new()))?
                .is_empty()
        );
        assert!(storage.search_fts_ranked("needle^2", None, None).is_err());

        let lookups = [
            DocLookup::with_type("shared", "tweet"),
            DocLookup::with_type("shared", "like"),
        ];
        let hydrated = engine.get_by_ids_with_highlights(&lookups, "needle")?;
        for row in hydrated.into_iter().flatten() {
            assert!(
                row.highlights
                    .iter()
                    .any(|snippet| snippet.contains("<b>needle</b>"))
            );
        }
        Ok(())
    }

    #[test]
    fn complete_ranked_reader_uses_stable_identity_ties_and_fuzzy_queries() -> Result<()> {
        let mut engine = SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        writer.set_merge_policy(Box::new(tantivy::merge_policy::NoMergePolicy));
        for id in ["c", "a", "b"] {
            engine.index_tweets(&mut writer, &[create_test_tweet(id, "Rust indexing")])?;
            writer.commit()?;
        }
        engine.reload()?;
        engine.set_fuzzy(true);
        let rows = engine.search_ranked_in_ids("Ruts AND indexing", None, None)?;
        assert_eq!(
            rows.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
        assert!(
            engine
                .search_ranked_in_ids("\"Ruts indexing\"", None, None)?
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn tweet_descriptions_match_keyword_prefix_and_sqlite_hydration() -> Result<()> {
        let engine = SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        let mut storage = Storage::open_memory()?;
        let mut tweet = create_test_tweet("photo", "Original body 🦀");
        tweet.media.push(crate::model::TweetMedia {
            id: "image".into(),
            media_type: "photo".into(),
            url: "https://example.test/unsearchableurlmarker.jpg".into(),
            local_path: None,
            alt_text: Some("山 auroramarker reflected in a lake".into()),
            video_variants: Vec::new(),
        });
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        engine.index_tweets(&mut writer, std::slice::from_ref(&tweet))?;
        engine.commit_for_storage(&mut writer, &storage)?;
        let expected = "Original body 🦀\n山 auroramarker reflected in a lake";
        let hits = engine.search("auroramarker", None, 10)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].text, expected);
        assert!(
            hits[0]
                .highlights
                .iter()
                .any(|s| s.contains("auroramarker"))
        );
        assert_eq!(engine.search("auror", None, 10)?[0].id, "photo");
        assert!(engine.search("unsearchableurlmarker", None, 10)?.is_empty());
        let fallback = storage.search_fts("auroramarker", None, 10)?;
        let lookups = [DocLookup {
            id: "photo",
            doc_type: Some("tweet"),
        }];
        let indexed = engine.get_by_ids(&lookups)?;
        let stored = storage.get_search_results_by_ids(&lookups)?;
        for result in [
            &fallback[0],
            indexed[0].as_ref().unwrap(),
            stored[0].as_ref().unwrap(),
        ] {
            assert_eq!(result.text, expected);
            assert_eq!(result.metadata, hits[0].metadata);
        }
        tweet.media[0].alt_text = Some("nebulamarker 星".into());
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        engine.index_tweets(&mut writer, &[tweet])?;
        engine.commit_for_storage(&mut writer, &storage)?;
        assert!(engine.search("auror", None, 10)?.is_empty());
        assert_eq!(engine.search("nebulamarker", None, 10)?[0].id, "photo");
        assert!(engine.is_current_for_storage(&storage)?);
        Ok(())
    }

    #[test]
    fn shared_urls_match_keyword_prefix_and_sqlite_hydration() -> Result<()> {
        let engine = SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        let mut storage = Storage::open_memory()?;
        let mut tweet = create_test_tweet("shared", "Post https://t.co/post");
        tweet.urls.push(crate::model::TweetUrl {
            url: "https://t.co/post".into(),
            expanded_url: Some("https://library.example/articles/tweetdestination".into()),
            display_url: Some("displayonlymarker".into()),
        });
        let mut message = DirectMessage {
            id: "shared".into(),
            conversation_id: "room".into(),
            sender_id: "alice".into(),
            recipient_id: "bob".into(),
            text: String::new(),
            created_at: tweet.created_at,
            urls: vec![crate::model::TweetUrl {
                url: "https://t.co/message".into(),
                expanded_url: Some("https://library.example/manuals/dmdestination".into()),
                display_url: Some("displayonlymarker".into()),
            }],
            media_urls: vec!["https://cdn.test/mediasonlymarker.jpg".into()],
            media_paths: [(
                "https://cdn.test/mediasonlymarker.jpg".into(),
                "data/direct_messages_media/shared-mediasonlymarker.jpg".into(),
            )]
            .into(),
        };
        let conversation = |message: DirectMessage| DmConversation {
            conversation_id: message.conversation_id.clone(),
            messages: vec![message],
        };
        storage.store_tweets(std::slice::from_ref(&tweet))?;
        storage.store_dm_conversations(&[conversation(message.clone())])?;
        engine.index_tweets(&mut writer, std::slice::from_ref(&tweet))?;
        engine.index_dms(&mut writer, &[conversation(message.clone())])?;
        engine.commit_for_storage(&mut writer, &storage)?;

        for (kind, query, expected) in [
            (DocType::Tweet, "tweetdestination", tweet.searchable_text().into_owned()),
            (DocType::DirectMessage, "dmdestination", message.searchable_text().into_owned()),
        ] {
            let hits = engine.search(query, Some(&[kind]), 10)?;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].text, expected);
            assert!(hits[0].highlights.iter().any(|snippet| snippet.contains(query)));
            let lookups = [DocLookup::with_type("shared", kind.as_str())];
            let indexed = engine.get_by_ids_with_highlights(&lookups, query)?;
            let stored = storage.get_search_results_by_ids(&lookups)?;
            let fallback = storage.search_fts(query, Some(&[kind]), 10)?;
            for result in [indexed[0].as_ref().unwrap(), stored[0].as_ref().unwrap(), &fallback[0]] {
                assert_eq!(result.text, expected);
                assert_eq!(result.metadata, hits[0].metadata);
            }
        }
        for query in ["library.example", "\"https://library.example\""] {
            assert_eq!(engine.search(query, None, 10)?.len(), 2);
            assert_eq!(storage.search_fts(query, None, 10)?.len(), 2);
        }
        assert_eq!(engine.search("tweetdest", None, 10)?.len(), 1);
        assert_eq!(engine.search("dmdest", None, 10)?.len(), 1);
        for query in ["displayonlymarker", "mediasonlymarker"] {
            assert!(engine.search(query, None, 10)?.is_empty());
            assert!(storage.search_fts(query, None, 10)?.is_empty());
        }
        message.urls[0].expanded_url = Some("https://updated.test/replacementdestination".into());
        storage.store_dm_conversations(&[conversation(message.clone())])?;
        assert!(!engine.is_current_for_storage(&storage)?);
        engine.index_stored_dms(&mut writer, &[message])?;
        engine.commit_for_storage(&mut writer, &storage)?;
        assert!(engine.search("dmdestination", None, 10)?.is_empty());
        assert!(storage.search_fts("dmdestination", None, 10)?.is_empty());
        assert_eq!(engine.search("replacementdestination", None, 10)?.len(), 1);
        assert_eq!(engine.search("tweetdestination", None, 10)?.len(), 1);
        assert_eq!(storage.get_tweet("shared")?.unwrap().full_text, tweet.full_text);
        assert!(storage.get_all_dms(None)?[0].text.is_empty());
        Ok(())
    }

    #[test]
    fn test_generate_prefixes_punctuation() {
        let text = "hello,world";
        let prefixes = generate_prefixes(text);
        assert!(prefixes.contains("he"));
        assert!(prefixes.contains("hello"));
        assert!(prefixes.contains("wo"));
        assert!(prefixes.contains("world"));
    }

    #[test]
    fn test_generate_prefixes() {
        let text = "hello world";
        let prefixes = generate_prefixes(text);
        assert!(prefixes.contains("he"));
        assert!(prefixes.contains("hel"));
        assert!(prefixes.contains("hell"));
        assert!(prefixes.contains("hello"));
        assert!(prefixes.contains("wo"));
        assert!(prefixes.contains("wor"));
        assert!(prefixes.contains("worl"));
        assert!(prefixes.contains("world"));
    }

    #[test]
    fn test_generate_prefixes_short_words() {
        // Words shorter than 2 chars should be skipped
        let text = "a b c hello";
        let prefixes = generate_prefixes(text);
        assert!(!prefixes.contains('a'));
        assert!(!prefixes.contains('b'));
        assert!(!prefixes.contains('c'));
        assert!(prefixes.contains("he"));
    }

    #[test]
    fn test_generate_prefixes_empty() {
        let text = "";
        let prefixes = generate_prefixes(text);
        assert_eq!(prefixes, "");
    }

    #[test]
    fn test_generate_prefixes_long_word() {
        // Prefixes should be capped at 15 chars
        let text = "supercalifragilisticexpialidocious";
        let prefixes = generate_prefixes(text);
        assert!(prefixes.contains("su"));
        assert!(prefixes.contains("supercalifragil")); // 15 chars
        // Should not contain full word (>15 chars)
    }

    #[test]
    fn test_doc_type_as_str() {
        assert_eq!(DocType::Tweet.as_str(), "tweet");
        assert_eq!(DocType::Like.as_str(), "like");
        assert_eq!(DocType::DirectMessage.as_str(), "dm");
        assert_eq!(DocType::GrokMessage.as_str(), "grok");
    }

    #[test]
    fn test_doc_type_from_str() {
        assert_eq!(DocType::from_str("tweet"), Some(DocType::Tweet));
        assert_eq!(DocType::from_str("like"), Some(DocType::Like));
        assert_eq!(DocType::from_str("dm"), Some(DocType::DirectMessage));
        assert_eq!(DocType::from_str("grok"), Some(DocType::GrokMessage));
        assert_eq!(DocType::from_str("invalid"), None);
    }

    #[test]
    fn test_search_engine_memory() {
        let engine = SearchEngine::open_memory().unwrap();
        assert_eq!(engine.doc_count(), 0);
    }

    #[test]
    fn lexical_generation_tracks_the_reader_and_exact_source_database() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let engine = SearchEngine::open(dir.path())?;
        let mut writer = engine.writer(15_000_000)?;
        let mut storage = Storage::open_memory()?;
        let original = create_test_tweet("same-id", "originalmarker");
        storage.with_archive_transaction(|storage| {
            storage.store_tweets(std::slice::from_ref(&original))?;
            engine.index_tweets(&mut writer, std::slice::from_ref(&original))?;
            engine.commit_for_storage(&mut writer, storage)
        })?;
        let older_reader = SearchEngine::open(dir.path())?;
        assert!(older_reader.is_current_for_storage(&storage)?);

        let mut different_db = Storage::open_memory()?;
        different_db.store_tweets(std::slice::from_ref(&original))?;
        assert!(!engine.is_current_for_storage(&different_db)?);

        let changed = create_test_tweet("same-id", "replacementmarker");
        storage.with_archive_transaction(|storage| {
            storage.store_tweets(std::slice::from_ref(&changed))?;
            engine.index_tweets(&mut writer, std::slice::from_ref(&changed))?;
            engine.commit_for_storage(&mut writer, storage)
        })?;
        assert!(engine.is_current_for_storage(&storage)?);
        assert!(!older_reader.is_current_for_storage(&storage)?);
        assert_eq!(older_reader.search("originalmarker", None, 10)?.len(), 1);
        assert!(
            older_reader
                .search("replacementmarker", None, 10)?
                .is_empty()
        );
        older_reader.reload()?;
        assert!(older_reader.is_current_for_storage(&storage)?);
        assert_eq!(older_reader.search("replacementmarker", None, 10)?.len(), 1);
        Ok(())
    }

    #[test]
    fn lexical_generation_rejects_index_published_before_source_rollback() -> Result<()> {
        let engine = SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        let mut storage = Storage::open_memory()?;
        let original = [
            create_test_tweet("changed", "originalmarker"),
            create_test_tweet("retained", "retainedmarker"),
        ];
        storage.with_archive_transaction(|storage| {
            storage.store_tweets(&original)?;
            engine.index_tweets(&mut writer, &original)?;
            engine.commit_for_storage(&mut writer, storage)
        })?;
        let generation = storage.lexical_generation()?;
        let result: Result<()> = storage.with_archive_transaction(|storage| {
            let changed = create_test_tweet("changed", "uncommittedmarker");
            storage.store_tweets(std::slice::from_ref(&changed))?;
            engine.index_tweets(&mut writer, &[changed])?;
            engine.commit_for_storage(&mut writer, storage)?;
            anyhow::bail!("injected failure after Tantivy publication")
        });
        assert!(result.is_err());
        assert_eq!(storage.lexical_generation()?, generation);
        assert!(!engine.is_current_for_storage(&storage)?);
        assert_eq!(engine.search("uncommittedmarker", None, 10)?.len(), 1);
        assert!(
            storage
                .search_fts("uncommittedmarker", None, 10)?
                .is_empty()
        );
        assert_eq!(storage.search_fts("originalmarker", None, 10)?.len(), 1);

        // Recovery uses the full retained corpus, including records absent from
        // the failed import, and removes the unpublished source revision.
        storage.with_archive_transaction(|storage| {
            writer.delete_all_documents()?;
            engine.index_tweets(&mut writer, &storage.get_all_tweets(None)?)?;
            engine.commit_for_storage(&mut writer, storage)
        })?;
        assert!(engine.is_current_for_storage(&storage)?);
        assert_eq!(engine.doc_count(), 2);
        assert_eq!(engine.search("retainedmarker", None, 10)?.len(), 1);
        assert!(engine.search("uncommittedmarker", None, 10)?.is_empty());
        Ok(())
    }

    #[test]
    fn lexical_generation_accepts_empty_archives_but_not_legacy_payloads() -> Result<()> {
        let engine = SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        let mut storage = Storage::open_memory()?;
        let mut legacy = writer.prepare_commit()?;
        legacy.set_payload("account-123");
        legacy.commit()?;
        engine.reload()?;
        assert_eq!(engine.account_id()?.as_deref(), Some("account-123"));
        assert!(!engine.is_current_for_storage(&storage)?);
        storage
            .with_archive_transaction(|storage| engine.commit_for_storage(&mut writer, storage))?;
        assert!(storage.lexical_generation()?.is_some());
        assert!(engine.is_current_for_storage(&storage)?);
        assert_eq!(engine.doc_count(), 0);
        Ok(())
    }

    #[test]
    fn test_search_engine_index_and_search() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![create_test_tweet("123", "Hello world this is a test tweet")];

        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let results = engine.search("hello", None, 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "123");
    }

    #[test]
    fn test_search_engine_empty_query_returns_all() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![
            create_test_tweet("1", "First tweet"),
            create_test_tweet("2", "Second tweet"),
        ];

        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let results = engine.search("", None, 10).unwrap();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_search_engine_multiple_tweets() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![
            create_test_tweet("1", "Rust programming language is great"),
            create_test_tweet("2", "Python is also a programming language"),
            create_test_tweet("3", "Hello world example"),
        ];

        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        // Search for "programming" should find 2 tweets
        let results = engine.search("programming", None, 10).unwrap();
        assert_eq!(results.len(), 2);

        // Search for "rust" should find 1 tweet
        let results = engine.search("rust", None, 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "1");
    }

    #[test]
    fn test_search_engine_prefix_matching() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![create_test_tweet("1", "Hello world example")];
        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        // Prefix matches should work on the edge n-gram field.
        let results = engine.search("he", None, 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "1");

        let results = engine.search("wor", None, 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "1");

        let results = engine.search("xq", None, 10).unwrap();
        assert!(results.is_empty());
    }

    fn explicit_prefix_corpus() -> Result<(Storage, SearchEngine)> {
        let text = format!(
            "{} anchor phrase astronomy internationalization Überraschungen 東京タワー見学 state of the artifact",
            "background ".repeat(120)
        );
        let mut storage = Storage::open_memory()?;
        let engine = SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        let tweets = [
            create_test_tweet("CaseSensitiveID", &text),
            create_test_tweet("unrelated", "anchor phrase ordinary ending"),
        ];
        let likes = [create_test_like("prefix-like", Some(&text))];
        let conversations = [DmConversation {
            conversation_id: "alice-bob".into(),
            messages: vec![DirectMessage {
                id: "prefix-dm".into(),
                conversation_id: "alice-bob".into(),
                sender_id: "alice".into(),
                recipient_id: "bob".into(),
                text: text.clone(),
                created_at: Utc::now(),
                urls: Vec::new(),
                media_urls: Vec::new(),
                media_paths: Default::default(),
            }],
        }];
        let grok = [create_test_grok_message("prefix-chat", &text)];
        let bookmarks = [Bookmark {
            tweet_id: "prefix-bookmark".into(),
            full_text: Some(text),
        }];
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
        engine.commit_for_storage(&mut writer, &storage)?;
        Ok((storage, engine))
    }

    #[test]
    fn explicit_prefixes_search_complete_text_in_all_collections() -> Result<()> {
        let (storage, engine) = explicit_prefix_corpus()?;
        let keys = |rows: Vec<SearchResult>| -> std::collections::BTreeSet<_> {
            rows.into_iter()
                .map(|row| (row.result_type.to_string(), row.id))
                .collect()
        };
        for (query, count) in [
            ("astro*", 5),
            ("text:ASTRO*", 5),
            ("INTERNATIONALIZATIO*", 5),
            ("ÜBERRASCH*", 5),
            ("東京タワー*", 5),
            ("state-of-the-ar*", 5),
            ("\"anchor phrase\" AND astro*", 5),
            ("text:(astro* OR absent*)", 5),
            ("(type:tweet OR type:grok) AND astro*", 2),
            ("astro* NOT type:like", 4),
            ("astro* NOT (type:tweet OR type:bookmark)", 3),
            ("* NOT astro*", 1),
            ("type:TWEET AND astro*", 0),
            ("type:twee* AND astro*", 0),
            ("\"astro*\"", 0),
        ] {
            let indexed = engine.search(query, None, 100)?;
            assert_eq!(indexed.len(), count, "{query}");
            assert_eq!(
                keys(indexed),
                keys(storage.search_fts(query, None, 100)?),
                "{query}"
            );
            // The complete lexical ranking is also used by hybrid search and
            // cached REPL refinements, before page selection or hydration.
            assert_eq!(
                engine.search_ranked_in_ids(query, None, None)?.len(),
                count,
                "{query}"
            );
            assert_eq!(
                storage.search_fts_ranked(query, None, None)?.len(),
                count,
                "{query}"
            );
        }
        Ok(())
    }

    #[test]
    fn explicit_prefixes_preserve_query_controls_and_literal_fields() -> Result<()> {
        let (_, mut engine) = explicit_prefix_corpus()?;
        for (query, count) in [
            ("id:CaseSensitiveID AND astro*", 1),
            ("id:casesensitiveid AND astro*", 0),
            ("id:Case* AND astro*", 0),
            ("type:tweet AND astro*^2", 1),
            (r"text:astro\*", 0),
            ("astro* OR (-type:tweet)", 5),
        ] {
            assert_eq!(engine.search(query, None, 100)?.len(), count, "{query}");
        }
        for query in ["-astro*", "astro* AND (", "text:/astro.*/ OR astro*"] {
            assert!(engine.search(query, None, 100).is_err(), "{query}");
        }
        let ids = HashSet::from(["CaseSensitiveID".to_owned()]);
        let scoped = engine.search_date_range_in_ids(
            "ASTRO*",
            Some(&[DocType::Tweet]),
            1,
            Some(tantivy::Order::Desc),
            Some(epoch_utc()),
            None,
            Some(&ids),
        )?;
        assert_eq!(scoped.len(), 1);
        assert_eq!(scoped[0].id, "CaseSensitiveID");
        assert!(
            engine
                .search_date_range_in_ids("astro*", None, 1, None, None, Some(epoch_utc()), None)?
                .is_empty()
        );
        engine.set_fuzzy(true);
        assert_eq!(engine.search("astro*", None, 100)?.len(), 5);
        assert!(engine.search("atsro*", None, 100)?.is_empty());
        Ok(())
    }

    #[test]
    fn typo_tolerance_is_opt_in_and_respects_phrase_and_type_constraints() {
        let mut engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();
        let tweets = [
            create_test_tweet("1", "Rust indexing"),
            create_test_tweet("2", "Rust retrieval"),
        ];
        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let query = "Ruts AND indexing";
        assert!(engine.search(query, None, 10).unwrap().is_empty());
        engine.set_fuzzy(true);
        let matches = engine.search(query, None, 10).unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].id, "1");
        assert!(
            engine
                .search(query, Some(&[DocType::Like]), 10)
                .unwrap()
                .is_empty()
        );
        assert!(
            engine
                .search(r#""Ruts indexing""#, None, 10)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            engine.search(r#""Rust indexing""#, None, 10).unwrap().len(),
            1
        );
    }

    #[test]
    fn test_search_engine_type_filter() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        // Index tweets and likes
        let tweets = vec![create_test_tweet("tweet1", "Hello world tweet")];
        let likes = vec![create_test_like("like1", Some("Hello world like"))];

        engine.index_tweets(&mut writer, &tweets).unwrap();
        engine.index_likes(&mut writer, &likes).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        // Search without filter should find both
        let results = engine.search("hello", None, 10).unwrap();
        assert_eq!(results.len(), 2);

        // Search with tweet filter should find only tweets
        let results = engine.search("hello", Some(&[DocType::Tweet]), 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].result_type, SearchResultType::Tweet);

        // Search with like filter should find only likes
        let results = engine.search("hello", Some(&[DocType::Like]), 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].result_type, SearchResultType::Like);
    }

    #[test]
    fn test_search_engine_limit() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets: Vec<Tweet> = (0..10)
            .map(|i| create_test_tweet(&format!("{i}"), "common search term"))
            .collect();

        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        // Limit to 5 results
        let results = engine.search("common", None, 5).unwrap();
        assert_eq!(results.len(), 5);
    }

    #[test]
    fn test_search_engine_no_results() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![create_test_tweet("1", "Hello world")];
        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        // Search for something not in the index
        let results = engine.search("nonexistent", None, 10).unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn test_search_engine_index_likes() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let likes = vec![
            create_test_like("like1", Some("Great Rust content")),
            create_test_like("like2", None), // Likes without text should be skipped
        ];

        let count = engine.index_likes(&mut writer, &likes).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        assert_eq!(count, 1); // Only one like has text

        let results = engine.search("rust", None, 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].result_type, SearchResultType::Like);
    }

    #[test]
    fn test_search_engine_index_dms() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let conversations = vec![DmConversation {
            conversation_id: "conv1".to_string(),
            messages: vec![
                DirectMessage {
                    id: "dm1".to_string(),
                    conversation_id: "conv1".to_string(),
                    sender_id: "user1".to_string(),
                    recipient_id: "user2".to_string(),
                    text: "Hello from direct message".to_string(),
                    created_at: Utc::now(),
                    urls: vec![],
                    media_urls: vec![],
                    media_paths: Default::default(),
                },
                DirectMessage {
                    id: "dm2".to_string(),
                    conversation_id: "conv1".to_string(),
                    sender_id: "user2".to_string(),
                    recipient_id: "user1".to_string(),
                    text: "Reply to direct message".to_string(),
                    created_at: Utc::now(),
                    urls: vec![],
                    media_urls: vec![],
                    media_paths: Default::default(),
                },
            ],
        }];

        let count = engine.index_dms(&mut writer, &conversations).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        assert_eq!(count, 2);

        let results = engine.search("direct", None, 10).unwrap();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_search_engine_index_grok() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let messages = vec![
            create_test_grok_message("chat1", "What is artificial intelligence?"),
            create_test_grok_message("chat1", "AI is a field of computer science"),
        ];

        let count = engine.index_grok_messages(&mut writer, &messages).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        assert_eq!(count, 2);

        let results = engine.search("artificial", None, 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].result_type, SearchResultType::GrokMessage);
    }

    #[test]
    fn grok_identity_collisions_cannot_replace_another_chat() -> Result<()> {
        let engine = SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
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
                ..create_test_grok_message("unused", "needle original response")
            },
        ];
        let ids = messages.each_ref().map(GrokMessage::search_document_id);
        assert_ne!(ids[0], ids[1]);
        // Separate import commits exercise deletion of an existing typed ID.
        for message in &messages {
            engine.index_grok_messages(&mut writer, std::slice::from_ref(message))?;
            writer.commit()?;
        }
        engine.reload()?;
        assert_eq!(engine.doc_count(), 2);
        assert_eq!(
            engine
                .search("needle", Some(&[DocType::GrokMessage]), 10)?
                .len(),
            2
        );
        let lookups = [
            DocLookup::with_type(&ids[1], "grok"),
            DocLookup::with_type(&ids[0], "grok"),
            DocLookup::with_type(&ids[1], "grok"),
        ];
        let hydrated = engine.get_by_ids(&lookups)?;
        for (row, expected) in hydrated
            .iter()
            .zip([&messages[1], &messages[0], &messages[1]])
        {
            let row = row.as_ref().unwrap();
            assert_eq!(row.text, expected.message);
            assert_eq!(row.metadata["chat_id"], expected.chat_id);
            assert_eq!(row.metadata["sender"], expected.sender);
        }

        messages[1].message = "needle updated response".into();
        engine.index_grok_messages(&mut writer, std::slice::from_ref(&messages[1]))?;
        writer.commit()?;
        engine.reload()?;
        assert_eq!(engine.doc_count(), 2);
        assert!(engine.search("original", None, 10)?.is_empty());
        assert_eq!(engine.search("updated", None, 10)?[0].id, ids[1]);
        assert_eq!(engine.search("retained", None, 10)?[0].id, ids[0]);
        Ok(())
    }

    #[test]
    fn test_search_engine_clear() {
        let engine = SearchEngine::open_memory().unwrap();

        // Use a scope to ensure writer is dropped before clear
        {
            let mut writer = engine.writer(15_000_000).unwrap();
            let tweets = vec![create_test_tweet("1", "Hello world")];
            engine.index_tweets(&mut writer, &tweets).unwrap();
            writer.commit().unwrap();
        }
        engine.reload().unwrap();

        assert_eq!(engine.doc_count(), 1);

        engine.clear().unwrap();
        assert_eq!(engine.doc_count(), 0);
    }

    #[test]
    fn test_search_engine_doc_count() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        assert_eq!(engine.doc_count(), 0);

        let tweets = vec![
            create_test_tweet("1", "Tweet one"),
            create_test_tweet("2", "Tweet two"),
        ];
        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        assert_eq!(engine.doc_count(), 2);
    }

    #[test]
    fn test_search_result_metadata() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![Tweet {
            id: "123".to_string(),
            referenced_tweets: Vec::new(),
            created_at: Utc::now(),
            full_text: "Hello world".to_string(),
            source: Some("Web".to_string()),
            favorite_count: 10,
            retweet_count: 5,
            lang: Some("en".to_string()),
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: Some("someone".to_string()),
            is_retweet: false,
            hashtags: vec!["test".to_string()],
            user_mentions: vec![],
            urls: vec![],
            media: vec![],
        }];
        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let results = engine.search("hello", None, 10).unwrap();
        assert_eq!(results.len(), 1);

        let metadata = &results[0].metadata;
        assert_eq!(metadata["favorite_count"], 10);
        assert_eq!(metadata["retweet_count"], 5);
        assert_eq!(metadata["in_reply_to"], "someone");
        assert_eq!(metadata["source"], "Web");
    }

    #[test]
    fn test_search_with_multiple_type_filters() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![create_test_tweet("tweet1", "common search term")];
        let likes = vec![create_test_like("like1", Some("common search term"))];
        let grok = vec![create_test_grok_message("chat1", "common search term")];

        engine.index_tweets(&mut writer, &tweets).unwrap();
        engine.index_likes(&mut writer, &likes).unwrap();
        engine.index_grok_messages(&mut writer, &grok).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        // Filter by tweet and like (exclude grok)
        let results = engine
            .search("common", Some(&[DocType::Tweet, DocType::Like]), 10)
            .unwrap();
        assert_eq!(results.len(), 2);

        let has_tweet = results
            .iter()
            .any(|r| r.result_type == SearchResultType::Tweet);
        let has_like = results
            .iter()
            .any(|r| r.result_type == SearchResultType::Like);
        let has_grok = results
            .iter()
            .any(|r| r.result_type == SearchResultType::GrokMessage);

        assert!(has_tweet);
        assert!(has_like);
        assert!(!has_grok);
    }

    #[test]
    fn type_filters_preserve_text_scores_order_and_top_hit() -> Result<()> {
        let engine = SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        let mut tweets: Vec<_> = (0..64)
            .map(|i| create_test_tweet(&format!("filler-{i}"), "other"))
            .collect();
        tweets.push(create_test_tweet("strong", "needle needle needle"));
        engine.index_tweets(&mut writer, &tweets)?;
        engine.index_likes(
            &mut writer,
            &[create_test_like(
                "weak",
                Some("needle among many other words"),
            )],
        )?;
        engine.index_grok_messages(&mut writer, &[create_test_grok_message("chat", "needle")])?;
        writer.commit()?;
        engine.reload()?;

        let expected: Vec<_> = engine
            .search("needle", None, 10)?
            .into_iter()
            .filter(|r| {
                matches!(
                    r.result_type,
                    SearchResultType::Tweet | SearchResultType::Like
                )
            })
            .map(|r| (r.id, r.score.to_bits()))
            .collect();
        assert_eq!(expected.len(), 2);
        assert_eq!(expected[0].0, "strong");
        for limit in [1, 2] {
            let hits = engine.search("needle", Some(&[DocType::Tweet, DocType::Like]), limit)?;
            let actual: Vec<_> = hits
                .into_iter()
                .map(|r| (r.id, r.score.to_bits()))
                .collect();
            assert_eq!(actual.as_slice(), &expected[..limit]);
        }
        Ok(())
    }

    #[test]
    fn test_get_by_id_and_type_disambiguates() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![create_test_tweet("42", "tweet text")];
        let likes = vec![create_test_like("42", Some("like text"))];

        engine.index_tweets(&mut writer, &tweets).unwrap();
        engine.index_likes(&mut writer, &likes).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let tweet = engine
            .get_by_id_and_type("42", DocType::Tweet.as_str())
            .unwrap()
            .unwrap();
        assert_eq!(tweet.result_type, SearchResultType::Tweet);
        assert_eq!(tweet.text, "tweet text");

        let like = engine
            .get_by_id_and_type("42", DocType::Like.as_str())
            .unwrap()
            .unwrap();
        assert_eq!(like.result_type, SearchResultType::Like);
        assert_eq!(like.text, "like text");
    }

    #[test]
    fn test_get_by_ids_empty() {
        let engine = SearchEngine::open_memory().unwrap();
        let results = engine.get_by_ids(&[]).unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn test_get_by_ids_preserves_order_and_duplicates() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![
            create_test_tweet("1", "tweet one"),
            create_test_tweet("2", "tweet two"),
        ];

        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let lookups = vec![
            DocLookup::new("2"),
            DocLookup::new("1"),
            DocLookup::new("1"),
        ];

        let results = engine.get_by_ids(&lookups).unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].as_ref().unwrap().id, "2");
        assert_eq!(results[1].as_ref().unwrap().id, "1");
        assert_eq!(results[2].as_ref().unwrap().id, "1");
    }

    #[test]
    fn test_get_by_ids_missing_ids() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![create_test_tweet("1", "tweet one")];
        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let lookups = vec![DocLookup::new("1"), DocLookup::new("missing")];
        let results = engine.get_by_ids(&lookups).unwrap();

        assert!(results[0].is_some());
        assert!(results[1].is_none());
    }

    #[test]
    fn test_get_by_ids_mixed_types() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![
            create_test_tweet("42", "tweet 42"),
            create_test_tweet("99", "tweet 99"),
        ];
        let likes = vec![create_test_like("42", Some("like text"))];

        engine.index_tweets(&mut writer, &tweets).unwrap();
        engine.index_likes(&mut writer, &likes).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let lookups = vec![
            DocLookup::with_type("42", DocType::Like.as_str()),
            DocLookup::with_type("42", DocType::Tweet.as_str()),
            DocLookup::with_type("99", DocType::Tweet.as_str()),
        ];

        let results = engine.get_by_ids(&lookups).unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(
            results[0].as_ref().unwrap().result_type,
            SearchResultType::Like
        );
        assert_eq!(results[0].as_ref().unwrap().text, "like text");
        assert_eq!(
            results[1].as_ref().unwrap().result_type,
            SearchResultType::Tweet
        );
        assert_eq!(results[1].as_ref().unwrap().text, "tweet 42");
        assert_eq!(
            results[2].as_ref().unwrap().result_type,
            SearchResultType::Tweet
        );
        assert_eq!(results[2].as_ref().unwrap().text, "tweet 99");
    }

    #[test]
    fn test_get_by_ids_untyped_handles_multiple_doc_types() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![
            create_test_tweet("42", "tweet 42"),
            create_test_tweet("99", "tweet 99"),
        ];
        let likes = vec![create_test_like("42", Some("like text"))];

        engine.index_tweets(&mut writer, &tweets).unwrap();
        engine.index_likes(&mut writer, &likes).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let lookups = vec![DocLookup::new("42"), DocLookup::new("99")];
        let results = engine.get_by_ids(&lookups).unwrap();

        assert_eq!(results.len(), 2);
        assert!(results[0].is_some());
        assert_eq!(results[1].as_ref().unwrap().id, "99");
    }

    #[test]
    fn test_search_engine_highlights() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![create_test_tweet(
            "123",
            "The Rust programming language is fast and memory-safe",
        )];

        engine.index_tweets(&mut writer, &tweets).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let results = engine.search("rust", None, 10).unwrap();
        assert_eq!(results.len(), 1);

        // Highlights should contain the search term wrapped in <b> tags
        assert_ne!(results[0].highlights, Vec::<String>::new());
        let highlight = &results[0].highlights[0];
        assert!(highlight.contains("<b>"));
        assert!(highlight.contains("</b>"));
        // The highlight should contain "Rust" (case-insensitive match)
        assert!(highlight.to_lowercase().contains("rust"));
    }

    #[test]
    fn test_reindex_does_not_duplicate_documents() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let tweets = vec![
            create_test_tweet("t1", "Rust systems programming"),
            create_test_tweet("t2", "Zero cost abstractions in Rust"),
        ];
        let likes = vec![create_test_like("t1", Some("Liked Rust tweet"))];
        let grok = vec![create_test_grok_message("chat1", "Explain Rust lifetimes")];
        let bookmarks = vec![Bookmark {
            tweet_id: "t1".to_string(),
            full_text: Some("Rust systems programming".to_string()),
        }];

        // Pass 1
        engine.index_tweets(&mut writer, &tweets).unwrap();
        engine.index_likes(&mut writer, &likes).unwrap();
        engine.index_grok_messages(&mut writer, &grok).unwrap();
        engine.index_bookmarks(&mut writer, &bookmarks).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();
        assert_eq!(engine.doc_count(), 5);

        // Pass 2: re-indexing identical documents without clearing index
        engine.index_tweets(&mut writer, &tweets).unwrap();
        engine.index_likes(&mut writer, &likes).unwrap();
        engine.index_grok_messages(&mut writer, &grok).unwrap();
        engine.index_bookmarks(&mut writer, &bookmarks).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();
        assert_eq!(engine.doc_count(), 5);

        let results = engine.search("rust", None, 20).unwrap();
        assert_eq!(results.len(), 5);
    }

    #[test]
    fn lexical_date_range_preserves_scores_and_limits_only_eligible_hits() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();
        let epoch = DateTime::from_timestamp(0, 0).unwrap();
        let later = DateTime::from_timestamp(5, 0).unwrap();
        let mut a = create_test_tweet("epoch", "rust in a long sentence");
        a.created_at = epoch;
        let mut b = create_test_tweet("later", "rust rust rust");
        b.created_at = later;
        engine.index_tweets(&mut writer, &[a, b]).unwrap();
        engine
            .index_likes(&mut writer, &[create_test_like("like", Some("rust"))])
            .unwrap();
        engine
            .index_bookmarks(
                &mut writer,
                &[Bookmark {
                    tweet_id: "bookmark".into(),
                    full_text: Some("rust".into()),
                }],
            )
            .unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let unfiltered = engine.search("rust", None, 10).unwrap();
        assert_eq!(unfiltered.len(), 4);
        let eligible = unfiltered.iter().find(|hit| hit.id == "epoch").unwrap();
        let at_epoch = engine
            .search_date_range("rust", None, 1, None, None, Some(epoch))
            .unwrap();
        assert_eq!(at_epoch.len(), 1);
        assert_eq!(at_epoch[0].id, eligible.id);
        assert_eq!(at_epoch[0].score.to_bits(), eligible.score.to_bits());
        assert_eq!(at_epoch[0].highlights, eligible.highlights);

        let after_epoch = DateTime::from_timestamp(0, 1).unwrap();
        let hits = engine
            .search_date_range(
                "",
                None,
                1,
                Some(tantivy::Order::Asc),
                Some(after_epoch),
                Some(later),
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "later");
        assert!(
            engine
                .search_date_range("", None, 10, None, Some(after_epoch), Some(epoch))
                .unwrap()
                .is_empty()
        );
        assert!(
            engine
                .search_date_range("rust", Some(&[DocType::Like]), 10, None, Some(epoch), None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn conversation_ids_filter_before_top_hits_and_preserve_scores() -> Result<()> {
        let engine = SearchEngine::open_memory()?;
        let mut writer = engine.writer(15_000_000)?;
        let message = |id: &str, room: &str, text: &str, second: i64| DirectMessage {
            id: id.to_owned(),
            conversation_id: room.to_owned(),
            sender_id: "sender".into(),
            recipient_id: "recipient".into(),
            text: text.to_owned(),
            created_at: DateTime::from_timestamp(second, 0).unwrap(),
            urls: vec![],
            media_urls: vec![],
            media_paths: Default::default(),
        };
        engine.index_stored_dms(
            &mut writer,
            &[
                message(
                    "shared",
                    "selected",
                    "rust appears once in a much longer sentence",
                    3,
                ),
                message("shared-other", "elsewhere", "rust rust rust rust", 4),
            ],
        )?;
        // A different type can carry exactly the same ID as the selected DM.
        engine.index_tweets(&mut writer, &[create_test_tweet("shared", "rust rust")])?;
        writer.commit()?;
        engine.reload()?;

        let types = [DocType::DirectMessage];
        let dms = Some(types.as_slice());
        let baseline = engine.search("rust", dms, 2)?;
        assert_eq!(baseline.len(), 2);
        assert_eq!(baseline[0].id, "shared-other");
        assert_eq!(baseline[1].id, "shared");
        let ids = HashSet::from(["shared".to_owned()]);
        for order in [None, Some(tantivy::Order::Desc)] {
            let hits =
                engine.search_date_range_in_ids("rust", dms, 1, order, None, None, Some(&ids))?;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].id, "shared");
            assert_eq!(hits[0].result_type, SearchResultType::DirectMessage);
            assert_eq!(hits[0].score.to_bits(), baseline[1].score.to_bits());
            assert_eq!(hits[0].highlights, baseline[1].highlights);
        }
        let after = DateTime::from_timestamp(4, 0);
        assert!(
            engine
                .search_date_range_in_ids("rust", dms, 10, None, after, None, Some(&ids))?
                .is_empty()
        );
        let empty = HashSet::new();
        assert!(
            engine
                .search_date_range_in_ids("rust", dms, 10, None, None, None, Some(&empty))?
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn date_sorted_page_breaks_timestamp_ties_by_original_relevance() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();
        let timestamp = DateTime::from_timestamp(5, 0).unwrap();
        let mut low = create_test_tweet("low", "rust mentioned once in a long sentence");
        low.created_at = timestamp;
        let mut high = create_test_tweet("high", "rust rust rust rust");
        high.created_at = timestamp;
        engine.index_tweets(&mut writer, &[low, high]).unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        let ranked = engine.search("rust", None, 2).unwrap();
        assert_eq!(ranked[0].id, "high");
        assert!(ranked[0].score > ranked[1].score);
        for order in [tantivy::Order::Asc, tantivy::Order::Desc] {
            let page = engine
                .search_date_range(
                    "rust",
                    None,
                    1,
                    Some(order),
                    Some(timestamp),
                    Some(timestamp),
                )
                .unwrap();
            assert_eq!(page.len(), 1);
            assert_eq!(page[0].id, ranked[0].id);
            assert_eq!(page[0].score.to_bits(), ranked[0].score.to_bits());
        }
    }

    #[test]
    fn test_search_ordered_by_date_and_reply_metadata_fallback() {
        let engine = SearchEngine::open_memory().unwrap();
        let mut writer = engine.writer(15_000_000).unwrap();

        let mut old_tweet = create_test_tweet("old", "rust once in a long unrelated sentence");
        old_tweet.created_at = DateTime::from_timestamp(1_700_000_000, 0).unwrap();
        old_tweet.in_reply_to_screen_name = None;
        old_tweet.in_reply_to_status_id = Some("99999".to_string());

        let mut new_tweet = create_test_tweet("new", "rust rust rust");
        new_tweet.created_at = DateTime::from_timestamp(1_710_000_000, 0).unwrap();

        engine
            .index_tweets(&mut writer, &[old_tweet, new_tweet])
            .unwrap();
        writer.commit().unwrap();
        engine.reload().unwrap();

        // With limit=1 and Order::Asc, fast-field sorting must return the older tweet
        // even though new_tweet has higher BM25 score.
        let asc = engine
            .search_ordered("rust", None, 1, Some(tantivy::Order::Asc))
            .unwrap();
        assert_eq!(asc.len(), 1);
        assert_eq!(asc[0].id, "old");
        assert_eq!(
            asc[0].metadata.get("in_reply_to").and_then(|v| v.as_str()),
            Some("99999")
        );

        let desc = engine
            .search_ordered("rust", None, 1, Some(tantivy::Order::Desc))
            .unwrap();
        assert_eq!(desc.len(), 1);
        assert_eq!(desc[0].id, "new");
    }
}
