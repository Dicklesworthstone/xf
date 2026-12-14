//! Typed cursors for scanning archived records without collecting an entire table.

use super::{FtsQuery, MessageSearchScope, Storage, parse_rfc3339_opt, parse_rfc3339_or_epoch};
use crate::model::{
    Block, Bookmark, DirectMessage, DmConversationSummary, DmGroupDetails, Follower, Following,
    GrokMessage, Like, Mute, Tweet,
};
use crate::search::{DocType, RankedDocument};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::Row;

const DM_TRANSCRIPT_QUERY: &str = "SELECT id, conversation_id, sender_id, recipient_id, text,
    created_at, urls_json, media_urls_json, media_paths_json FROM direct_messages
    WHERE conversation_id = ? ORDER BY created_at ASC, id ASC LIMIT ?";
const GROK_TRANSCRIPT_QUERY: &str = "SELECT chat_id, message, sender, created_at, grok_mode
    FROM grok_messages WHERE chat_id = ?
    ORDER BY created_at ASC, sender ASC, id ASC LIMIT ?";

/// A record that can be scanned in the same order as its archive listing.
pub trait ArchiveRecord: Sized {
    /// Ordered listing query with one LIMIT parameter.
    const LIST_QUERY: &'static str;

    /// Column containing the record's own archived timestamp, when it has one.
    const TIMESTAMP_COLUMN: Option<usize> = None;

    /// Ordered transcript query with conversation and LIMIT parameters.
    const TRANSCRIPT_QUERY: Option<&'static str> = None;

    /// Decode one result from the listing query.
    fn read(row: &Row<'_>) -> rusqlite::Result<Self>;
}

impl Storage {
    /// Read the complete SQLite lexical ranking using only IDs and timestamps.
    /// The query grammar and per-collection rank scores match `search_fts`;
    /// document bodies are fetched only after fusion chooses eligible winners.
    /// Exact DM or Grok membership is applied before assigning collection ranks.
    ///
    /// # Errors
    ///
    /// Returns unsupported-query or SQLite read errors.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn search_fts_ranked(
        &self,
        query: &str,
        doc_types: Option<&[DocType]>,
        scope: Option<&MessageSearchScope<'_>>,
    ) -> Result<Vec<RankedDocument>> {
        use tantivy::query_grammar::{UserInputAst, UserInputLeaf};

        let trimmed = query.trim();
        let ast = if trimmed.is_empty() {
            UserInputAst::Leaf(Box::new(UserInputLeaf::All))
        } else {
            tantivy::query_grammar::parse_query(trimmed)
                .map_err(|_| anyhow::anyhow!("Invalid search query: {trimmed}"))?
        };
        anyhow::ensure!(
            super::fts_has_positive_clause(&ast),
            "Invalid search query: only excluding terms given"
        );
        // Validate every branch, including excluded types, as search_fts does.
        let queries = [
            DocType::Tweet,
            DocType::Like,
            DocType::DirectMessage,
            DocType::GrokMessage,
            DocType::Bookmark,
        ]
        .into_iter()
        .map(|kind| {
            Ok((kind, super::prepare_fts_query(&ast, kind, false)
                .context("SQLite fallback cannot execute this query; run 'xf doctor --fix' to restore the Tantivy index")?))
        })
        .collect::<Result<Vec<_>>>()?;
        let mut ranked = Vec::new();
        for (kind, query) in queries {
            if doc_types.is_some_and(|types| !types.contains(&kind))
                || scope.is_some_and(|scope| kind != scope.doc_type)
                || matches!(query, FtsQuery::Empty)
            {
                continue;
            }
            // These are trusted schema identifiers, never user query text.
            let (table, key, fts_table, fts_key, text, identity, date, sender, eligible) =
                match kind {
                    DocType::Tweet => (
                        "tweets",
                        "id",
                        "fts_tweets",
                        "tweet_id",
                        "full_text",
                        "d.id",
                        "d.created_at",
                        "NULL",
                        "1",
                    ),
                    DocType::Like => (
                        "likes",
                        "tweet_id",
                        "fts_likes",
                        "tweet_id",
                        "full_text",
                        "d.tweet_id",
                        "NULL",
                        "NULL",
                        "d.full_text <> ''",
                    ),
                    DocType::DirectMessage => (
                        "direct_messages",
                        "id",
                        "fts_dms",
                        "dm_id",
                        "text",
                        "d.id",
                        "d.created_at",
                        "NULL",
                        "1",
                    ),
                    DocType::GrokMessage => (
                        "grok_messages",
                        "id",
                        "fts_grok",
                        "grok_id",
                        "message",
                        "d.chat_id",
                        "d.created_at",
                        "d.sender",
                        "1",
                    ),
                    DocType::Bookmark => (
                        "bookmarks",
                        "tweet_id",
                        "fts_bookmarks",
                        "tweet_id",
                        "full_text",
                        "d.tweet_id",
                        "NULL",
                        "NULL",
                        "d.full_text <> ''",
                    ),
                };
            let fts_id = if kind == DocType::GrokMessage {
                format!("CAST(fts.{fts_key} AS INTEGER)")
            } else {
                format!("fts.{fts_key}")
            };
            let default_order = if matches!(kind, DocType::Like | DocType::Bookmark) {
                format!("d.{key}")
            } else {
                format!("d.created_at DESC, d.{key}")
            };
            let (join, predicate, order, expression) = match query {
                FtsQuery::All => (String::new(), "?1 IS NULL".into(), default_order, None),
                FtsQuery::Empty => unreachable!("empty collections were skipped"),
                FtsQuery::Text {
                    expression,
                    excluded: true,
                } => (
                    String::new(),
                    format!(
                        "d.{key} NOT IN (SELECT {fts_id} FROM {fts_table} fts WHERE fts.{text} MATCH ?1 AND fts.{fts_key} IS NOT NULL)"
                    ),
                    default_order,
                    Some(expression),
                ),
                FtsQuery::Text {
                    expression,
                    excluded: false,
                } => (
                    format!("JOIN {fts_table} fts ON d.{key} = {fts_id}"),
                    format!("fts.{text} MATCH ?1"),
                    format!("fts.rank, d.{key}"),
                    Some(expression),
                ),
            };
            let message_predicate = match kind {
                DocType::DirectMessage => "AND (?2 IS NULL OR d.conversation_id = ?2)
                 AND (?3 IS NULL OR d.sender_id = ?3)
                 AND (?4 IS NULL OR d.conversation_id IN (SELECT value FROM json_each(?4)))",
                DocType::GrokMessage => "AND (?2 IS NULL OR d.chat_id = ?2)
                 AND (?3 IS NULL OR d.sender = ?3)",
                _ => "",
            };
            let sql = format!(
                "SELECT {identity}, {date}, {sender} FROM {table} d {join}
                 WHERE {eligible} AND {predicate} {message_predicate} ORDER BY {order}"
            );
            let mut statement = self.conn.prepare_cached(&sql)?;
            let mut rows = if kind == DocType::DirectMessage {
                statement.query(rusqlite::params![
                    expression,
                    scope.and_then(|scope| scope.conversation_id),
                    scope.and_then(|scope| scope.sender_id),
                    scope.and_then(|scope| scope.participant_rooms.as_deref()),
                ])?
            } else if kind == DocType::GrokMessage {
                statement.query(rusqlite::params![
                    expression,
                    scope.and_then(|scope| scope.conversation_id),
                    scope.and_then(|scope| scope.sender_id),
                ])?
            } else {
                statement.query([expression])?
            };
            let mut rank = 0usize;
            while let Some(row) = rows.next()? {
                let mut id: String = row.get(0)?;
                let created_at = parse_rfc3339_or_epoch(row.get::<_, Option<String>>(1)?);
                if kind == DocType::GrokMessage {
                    let sender: String = row.get(2)?;
                    id = GrokMessage::document_id(&id, created_at, &sender);
                } else if kind == DocType::Bookmark {
                    id.insert_str(0, "bm_");
                }
                ranked.push((
                    created_at,
                    RankedDocument {
                        id,
                        doc_type: kind,
                        score: 1.0 / (1.0 + rank as f32),
                    },
                ));
                rank += 1;
            }
        }
        ranked.sort_by(|(a_time, a), (b_time, b)| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b_time.cmp(a_time))
                .then_with(|| a.id.cmp(&b.id))
                .then_with(|| a.doc_type.as_str().cmp(b.doc_type.as_str()))
        });
        Ok(ranked.into_iter().map(|(_, hit)| hit).collect())
    }

    /// Visit records in listing order, keeping the SQLite statement open for the scan.
    pub fn visit_records<R: ArchiveRecord>(
        &self,
        limit: Option<usize>,
        visit: impl FnMut(R) -> Result<()>,
    ) -> Result<()> {
        let limit = limit.map_or(-1, super::limit_to_i64);
        self.visit_query(R::LIST_QUERY, [limit], visit)
    }

    /// Stream dated records, applying inclusive bounds before the matched-row limit.
    /// Conversation scans keep transcript order. Other scans keep listing order.
    /// Timestamps are decoded with the same precision and legacy fallback as record readers.
    ///
    /// # Errors
    /// Returns an error for unsupported selections, reversed bounds, or failed reads or visits.
    pub fn visit_records_in_range<R: ArchiveRecord>(
        &self,
        limit: Option<usize>,
        conversation: Option<&str>,
        since: Option<DateTime<Utc>>,
        until: Option<DateTime<Utc>>,
        mut visit: impl FnMut(R) -> Result<()>,
    ) -> Result<()> {
        let column = R::TIMESTAMP_COLUMN.context("This collection has no record timestamp")?;
        anyhow::ensure!(
            since.zip(until).is_none_or(|(start, end)| start <= end),
            "The --since date must not be later than --until"
        );
        let query = if conversation.is_some() {
            R::TRANSCRIPT_QUERY
                .context("This collection does not support conversation selection")?
        } else {
            R::LIST_QUERY
        };
        if limit == Some(0) {
            return Ok(());
        }
        let mut statement = self.conn.prepare_cached(query)?;
        let mut rows = if let Some(id) = conversation {
            statement.query(rusqlite::params![id, -1])?
        } else {
            statement.query([-1])?
        };
        let mut remaining = limit;
        while let Some(row) = rows.next()? {
            let created_at = parse_rfc3339_or_epoch(row.get::<_, Option<String>>(column)?);
            if since.is_some_and(|start| created_at < start)
                || until.is_some_and(|end| created_at > end)
            {
                continue;
            }
            // Do not decode bodies outside the range, or scan past a completed page.
            visit(R::read(row)?)?;
            if let Some(left) = remaining.as_mut() {
                *left -= 1;
                if *left == 0 {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Visit one DM conversation in transcript order, oldest messages first.
    pub fn visit_conversation_messages(
        &self,
        conversation_id: &str,
        limit: Option<usize>,
        visit: impl FnMut(DirectMessage) -> Result<()>,
    ) -> Result<()> {
        let limit = limit.map_or(-1, super::limit_to_i64);
        self.visit_query(
            DM_TRANSCRIPT_QUERY,
            rusqlite::params![conversation_id, limit],
            visit,
        )
    }

    /// Visit one Grok chat in transcript order, retaining full timestamp precision.
    /// The exact chat restriction and limit are applied by the same cursor.
    pub fn visit_grok_conversation_messages(
        &self,
        chat_id: &str,
        limit: Option<usize>,
        visit: impl FnMut(GrokMessage) -> Result<()>,
    ) -> Result<()> {
        // Stored timestamps are normalized UTC RFC3339 strings. Their lexical
        // order preserves the subsecond precision that SQLite date functions lose.
        let limit = limit.map_or(-1, super::limit_to_i64);
        self.visit_query(
            GROK_TRANSCRIPT_QUERY,
            rusqlite::params![chat_id, limit],
            visit,
        )
    }

    fn visit_query<R: ArchiveRecord>(
        &self,
        query: &str,
        params: impl rusqlite::Params,
        mut visit: impl FnMut(R) -> Result<()>,
    ) -> Result<()> {
        let mut stmt = self.conn.prepare_cached(query)?;
        let mut rows = stmt.query(params)?;
        while let Some(row) = rows.next()? {
            visit(R::read(row)?)?;
        }
        Ok(())
    }

    pub(super) fn collect_records<R: ArchiveRecord>(
        &self,
        query: &str,
        limit: Option<usize>,
    ) -> Result<Vec<R>> {
        self.collect_query(query, [limit.map_or(-1, super::limit_to_i64)])
    }

    pub(super) fn collect_query<R: ArchiveRecord>(
        &self,
        query: &str,
        params: impl rusqlite::Params,
    ) -> Result<Vec<R>> {
        let mut stmt = self.conn.prepare_cached(query)?;
        let rows = stmt.query_map(params, R::read)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }
}

// Older rows may omit these optional archive arrays entirely. Invalid JSON
// text retains the historical empty-array fallback; SQL type errors propagate.
fn read_array<T: serde::de::DeserializeOwned>(
    row: &Row<'_>,
    column: usize,
) -> rusqlite::Result<Vec<T>> {
    let json: Option<String> = row.get(column)?;
    Ok(json
        .as_deref()
        .and_then(|text| serde_json::from_str(text).ok())
        .unwrap_or_default())
}

impl ArchiveRecord for Tweet {
    const TIMESTAMP_COLUMN: Option<usize> = Some(1);

    const LIST_QUERY: &'static str = r"SELECT id, created_at, full_text, source, favorite_count, retweet_count,
                   lang, in_reply_to_status_id, in_reply_to_user_id, in_reply_to_screen_name,
                   is_retweet, hashtags_json, mentions_json, urls_json, media_json, referenced_tweets_json
                FROM tweets ORDER BY created_at DESC LIMIT ?";

    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            id: row.get(0)?,
            created_at: parse_rfc3339_or_epoch(row.get::<_, Option<String>>(1)?),
            full_text: row.get(2)?,
            source: row.get(3)?,
            favorite_count: row.get(4)?,
            retweet_count: row.get(5)?,
            lang: row.get(6)?,
            in_reply_to_status_id: row.get(7)?,
            in_reply_to_user_id: row.get(8)?,
            in_reply_to_screen_name: row.get(9)?,
            is_retweet: row.get::<_, i32>(10)? != 0,
            hashtags: read_array(row, 11)?,
            user_mentions: read_array(row, 12)?,
            urls: read_array(row, 13)?,
            media: read_array(row, 14)?,
            referenced_tweets: read_array(row, 15)?,
        })
    }
}

impl ArchiveRecord for Like {
    const LIST_QUERY: &'static str = "SELECT tweet_id, full_text, expanded_url FROM likes LIMIT ?";

    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            tweet_id: row.get(0)?,
            full_text: row.get(1)?,
            expanded_url: row.get(2)?,
        })
    }
}

impl ArchiveRecord for DirectMessage {
    const TIMESTAMP_COLUMN: Option<usize> = Some(5);
    const TRANSCRIPT_QUERY: Option<&'static str> = Some(DM_TRANSCRIPT_QUERY);

    const LIST_QUERY: &'static str = r"SELECT id, conversation_id, sender_id, recipient_id, text,
                   created_at, urls_json, media_urls_json, media_paths_json
                FROM direct_messages ORDER BY created_at DESC LIMIT ?";

    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            id: row.get(0)?,
            conversation_id: row.get(1)?,
            sender_id: row.get(2)?,
            recipient_id: row.get(3)?,
            text: row.get(4)?,
            created_at: parse_rfc3339_or_epoch(row.get::<_, Option<String>>(5)?),
            urls: read_array(row, 6)?,
            media_urls: read_array(row, 7)?,
            media_paths: row
                .get::<_, Option<String>>(8)?
                .and_then(|json| serde_json::from_str(&json).ok())
                .unwrap_or_default(),
        })
    }
}

impl ArchiveRecord for DmConversationSummary {
    const LIST_QUERY: &'static str = r"SELECT conversation_id, participant_ids, message_count,
                   first_message_at, last_message_at, details_json
                FROM dm_conversations
                LEFT JOIN dm_group_metadata USING (conversation_id)
                ORDER BY last_message_at DESC, conversation_id LIMIT ?";

    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        let mut details: DmGroupDetails = row
            .get::<_, Option<String>>(5)?
            .map(|json| serde_json::from_str(&json))
            .transpose()
            .map_err(|err| {
                rusqlite::Error::FromSqlConversionFailure(
                    5,
                    rusqlite::types::Type::Text,
                    Box::new(err),
                )
            })?
            .unwrap_or_default();
        let participants: Option<String> = row.get(1)?;
        details.participant_ids.extend(
            participants
                .as_deref()
                .unwrap_or_default()
                .split(',')
                .map(str::trim)
                .filter(|id| !id.is_empty() && *id != "group")
                .map(str::to_owned),
        );
        Ok(Self {
            conversation_id: row.get(0)?,
            name: details
                .latest_name
                .map(|(_, name)| name)
                .filter(|name| !name.is_empty()),
            participant_ids: details.participant_ids.into_iter().collect(),
            message_count: row.get(2)?,
            first_message_at: parse_rfc3339_opt(row.get::<_, Option<String>>(3)?),
            last_message_at: parse_rfc3339_opt(row.get::<_, Option<String>>(4)?),
        })
    }
}

impl ArchiveRecord for GrokMessage {
    const TIMESTAMP_COLUMN: Option<usize> = Some(3);
    const TRANSCRIPT_QUERY: Option<&'static str> = Some(GROK_TRANSCRIPT_QUERY);

    const LIST_QUERY: &'static str = r"SELECT chat_id, message, sender, created_at, grok_mode
                FROM grok_messages ORDER BY created_at DESC LIMIT ?";

    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            chat_id: row.get(0)?,
            message: row.get(1)?,
            sender: row.get(2)?,
            created_at: parse_rfc3339_or_epoch(row.get::<_, Option<String>>(3)?),
            grok_mode: row.get(4)?,
        })
    }
}

impl ArchiveRecord for Bookmark {
    const LIST_QUERY: &'static str = "SELECT tweet_id, full_text FROM bookmarks LIMIT ?";

    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            tweet_id: row.get(0)?,
            full_text: row.get(1)?,
        })
    }
}

impl ArchiveRecord for Follower {
    const LIST_QUERY: &'static str = "SELECT account_id, user_link FROM followers LIMIT ?";

    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            account_id: row.get(0)?,
            user_link: row.get(1)?,
        })
    }
}

impl ArchiveRecord for Following {
    const LIST_QUERY: &'static str = "SELECT account_id, user_link FROM following LIMIT ?";

    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            account_id: row.get(0)?,
            user_link: row.get(1)?,
        })
    }
}

impl ArchiveRecord for Block {
    const LIST_QUERY: &'static str = "SELECT account_id, user_link FROM blocks LIMIT ?";

    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            account_id: row.get(0)?,
            user_link: row.get(1)?,
        })
    }
}

impl ArchiveRecord for Mute {
    const LIST_QUERY: &'static str = "SELECT account_id, user_link FROM mutes LIMIT ?";

    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            account_id: row.get(0)?,
            user_link: row.get(1)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grok_message(chat_id: &str, body: &str, sender: &str, nanos: u32) -> GrokMessage {
        GrokMessage {
            chat_id: chat_id.into(),
            message: body.into(),
            sender: sender.into(),
            created_at: chrono::DateTime::from_timestamp(1_700_000_000, nanos).unwrap(),
            grok_mode: None,
        }
    }

    #[test]
    fn grok_search_scopes_preserve_exact_identity_before_fts_ranking_and_limits() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let chat = "chat_%'雪_under_score";
        let sender = "assistant_role";
        let selected = [
            grok_message(chat, "needle first", sender, 1),
            grok_message(chat, "needle second", sender, 2),
            grok_message(chat, "needle omit", sender, 3),
        ];
        let mut messages: Vec<_> = (0..130)
            .map(|i| grok_message("outside", "needle", "user", i))
            .collect();
        messages.extend(selected.iter().cloned());
        messages.extend([
            grok_message(chat, "needle other role", "user", 1),
            grok_message(chat, "needle case differs", "Assistant_role", 1),
            grok_message("chat_A'雪_under_score", "needle other chat", sender, 1),
        ]);
        storage.store_grok_messages(&messages)?;
        let scope = storage.grok_search_scope(Some(chat), Some(sender))?.unwrap();
        assert_eq!(scope.doc_type(), DocType::GrokMessage);
        assert_eq!(
            *scope.message_ids,
            selected.iter().map(GrokMessage::search_document_id).collect()
        );
        for (query, count) in [("needle", 3), ("type:grok", 3), ("* NOT omit", 2), ("type:dm", 0)] {
            let all = scope.search_fts(&storage, query, usize::MAX)?;
            let ranked = storage.search_fts_ranked(query, None, Some(&scope))?;
            assert_eq!(all.len(), count, "{query}");
            assert_eq!(ranked.len(), count, "{query}");
            assert!(all.iter().all(|row| scope.message_ids.contains(&row.id)
                && row.metadata["chat_id"] == chat && row.metadata["sender"] == sender));
            assert_eq!(
                ranked.iter().map(|row| (&row.id, row.score)).collect::<Vec<_>>(),
                all.iter().map(|row| (&row.id, row.score)).collect::<Vec<_>>(),
                "{query}"
            );
            let page = scope.search_fts(&storage, query, 1)?;
            assert_eq!(page.len(), count.min(1), "{query}");
            assert!(page.iter().all(|row| scope.message_ids.contains(&row.id)));
        }
        assert_eq!(storage.grok_search_scope(Some(chat), None)?.unwrap().message_ids.len(), 5);
        assert_eq!(storage.grok_search_scope(None, Some(sender))?.unwrap().message_ids.len(), 4);
        assert!(storage.grok_search_scope(None, None)?.is_none());
        let empty = storage.grok_search_scope(Some("missing"), Some(sender))?.unwrap();
        assert!(empty.message_ids.is_empty());
        assert!(empty.search_fts(&storage, "needle", 1)?.is_empty());
        assert!(storage.search_fts_ranked("needle", None, Some(&empty))?.is_empty());
        assert!(scope.search_fts(&storage, "needle", 0)?.is_empty());
        Ok(())
    }

    #[test]
    fn grok_transcript_filters_exact_chat_before_limit_and_preserves_nanoseconds() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let mut storage = Storage::open(temp.path().join("archive.db"))?;
        let chat = "chat_%'雪";
        storage.store_grok_messages(&[
            grok_message(chat, "last", "assistant", 100_000_001),
            grok_message("chat_A'雪", "unrelated", "user", 0),
            grok_message(chat, "one tenth", "user", 100_000_000),
            grok_message(chat, "two nanos", "user", 2),
            grok_message(chat, "first", "user", 0),
            grok_message(chat, "one nano user", "user", 1),
            grok_message(chat, "one nano assistant", "assistant", 1),
        ])?;

        let mut rows = Vec::new();
        storage.visit_grok_conversation_messages(chat, None, |message| {
            rows.push(message);
            Ok(())
        })?;
        assert!(rows.iter().all(|message| message.chat_id == chat));
        assert_eq!(
            rows.iter()
                .map(|message| message.message.as_str())
                .collect::<Vec<_>>(),
            [
                "first",
                "one nano assistant",
                "one nano user",
                "two nanos",
                "one tenth",
                "last"
            ]
        );
        assert_eq!(
            rows.iter()
                .map(|message| message.created_at.timestamp_subsec_nanos())
                .collect::<Vec<_>>(),
            [0, 1, 1, 2, 100_000_000, 100_000_001]
        );

        let mut limited = Vec::new();
        storage.visit_grok_conversation_messages(chat, Some(2), |message| {
            limited.push(message.message);
            Ok(())
        })?;
        assert_eq!(limited, ["first", "one nano assistant"]);
        for (id, limit) in [(chat, Some(0)), ("missing", None)] {
            storage.visit_grok_conversation_messages(id, limit, |_| {
                anyhow::bail!("empty transcript must not visit a record")
            })?;
        }
        Ok(())
    }

    #[test]
    fn grok_transcript_keeps_one_snapshot_and_propagates_consumer_errors() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("archive.db");
        let mut storage = Storage::open(&path)?;
        storage.store_grok_messages(&[
            grok_message("chat", "first", "user", 0),
            grok_message("chat", "second", "assistant", 1),
        ])?;
        let mut peer = Storage::open(&path)?;
        let mut rows = Vec::new();
        storage.visit_grok_conversation_messages("chat", None, |message| {
            if rows.is_empty() {
                peer.store_grok_messages(&[grok_message("chat", "later", "user", 2)])?;
            }
            rows.push(message.message);
            Ok(())
        })?;
        assert_eq!(rows, ["first", "second"]);
        let mut next = Vec::new();
        storage.visit_grok_conversation_messages("chat", None, |message| {
            next.push(message.message);
            Ok(())
        })?;
        assert_eq!(next, ["first", "second", "later"]);
        let error = storage
            .visit_grok_conversation_messages("chat", None, |_| anyhow::bail!("consumer stopped"))
            .unwrap_err();
        assert!(error.to_string().contains("consumer stopped"));
        Ok(())
    }

    #[test]
    fn date_bounded_visits_filter_before_limit_with_exact_nanoseconds() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let chat = "chat_%'雪";
        storage.store_grok_messages(&[
            grok_message(chat, "before", "user", 0),
            grok_message(chat, "first", "user", 1),
            grok_message(chat, "second", "assistant", 2),
            grok_message(chat, "after", "user", 3),
            grok_message("chat_A'雪", "unrelated", "user", 1),
        ])?;
        // An excluded row must not have its body decoded.
        storage.connection().execute(
            "UPDATE grok_messages SET message = x'ff' WHERE message IN ('before', 'after')",
            [],
        )?;
        let start = grok_message(chat, "", "", 1).created_at;
        let end = grok_message(chat, "", "", 2).created_at;
        let mut rows = Vec::new();
        storage.visit_records_in_range::<GrokMessage>(
            None,
            Some(chat),
            Some(start),
            Some(end),
            |record| {
                rows.push(record.message);
                Ok(())
            },
        )?;
        assert_eq!(rows, ["first", "second"]);

        // A completed page must not read the next matching row's corrupt body.
        storage.connection().execute(
            "UPDATE grok_messages SET message = x'ff' WHERE message = 'second'",
            [],
        )?;
        rows.clear();
        storage.visit_records_in_range::<GrokMessage>(
            Some(1),
            Some(chat),
            Some(start),
            Some(end),
            |record| {
                rows.push(record.message);
                Ok(())
            },
        )?;
        assert_eq!(rows, ["first"]);
        assert!(
            storage
                .visit_records_in_range::<GrokMessage>(
                    None,
                    Some(chat),
                    Some(start),
                    Some(end),
                    |_| Ok(()),
                )
                .is_err()
        );
        storage.visit_records_in_range::<GrokMessage>(
            Some(0),
            Some(chat),
            Some(start),
            Some(end),
            |_| anyhow::bail!("zero limit visited"),
        )?;
        Ok(())
    }

    #[test]
    fn date_bounded_visits_validate_selection_and_keep_legacy_timestamp_fallback() -> Result<()> {
        let storage = Storage::open_memory()?;
        storage.connection().execute_batch(
            "INSERT INTO tweets(id, full_text, created_at) VALUES ('legacy', 'body', 'invalid')",
        )?;
        let epoch = DateTime::from_timestamp(0, 0).unwrap();
        let later = DateTime::from_timestamp(1, 0).unwrap();
        let mut rows = Vec::new();
        storage.visit_records_in_range::<Tweet>(
            None,
            None,
            Some(epoch),
            Some(epoch),
            |record| {
                rows.push(record);
                Ok(())
            },
        )?;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].created_at, epoch);
        storage.visit_records_in_range::<Tweet>(None, None, Some(later), None, |_| {
            anyhow::bail!("legacy date matched modern range")
        })?;
        assert!(
            storage
                .visit_records_in_range::<Tweet>(None, None, Some(later), Some(epoch), |_| Ok(()),)
                .is_err()
        );
        assert!(
            storage
                .visit_records_in_range::<Like>(None, None, Some(epoch), None, |_| Ok(()),)
                .is_err()
        );
        assert!(
            storage
                .visit_records_in_range::<Tweet>(None, Some("room"), Some(epoch), None, |_| Ok(()),)
                .is_err()
        );
        Ok(())
    }
}
