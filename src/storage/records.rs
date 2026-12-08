//! Typed cursors for scanning archived records without collecting an entire table.

use super::{Storage, parse_rfc3339_opt, parse_rfc3339_or_epoch};
use crate::model::{
    Block, Bookmark, DirectMessage, DmConversationSummary, DmGroupDetails, Follower, Following,
    GrokMessage, Like, Mute, Tweet,
};
use anyhow::Result;
use rusqlite::Row;

/// A record that can be scanned in the same order as its archive listing.
pub trait ArchiveRecord: Sized {
    /// Ordered listing query with one LIMIT parameter.
    const LIST_QUERY: &'static str;

    /// Decode one result from the listing query.
    fn read(row: &Row<'_>) -> rusqlite::Result<Self>;
}

impl Storage {
    /// Visit records in listing order, keeping the SQLite statement open for the scan.
    pub fn visit_records<R: ArchiveRecord>(
        &self,
        limit: Option<usize>,
        visit: impl FnMut(R) -> Result<()>,
    ) -> Result<()> {
        let limit = limit.map_or(-1, super::limit_to_i64);
        self.visit_query(R::LIST_QUERY, [limit], visit)
    }

    /// Visit one DM conversation in transcript order, oldest messages first.
    pub fn visit_conversation_messages(
        &self,
        conversation_id: &str,
        limit: Option<usize>,
        visit: impl FnMut(DirectMessage) -> Result<()>,
    ) -> Result<()> {
        const QUERY: &str = "SELECT id, conversation_id, sender_id, recipient_id, text,
            created_at, urls_json, media_urls_json FROM direct_messages
            WHERE conversation_id = ? ORDER BY created_at ASC, id ASC LIMIT ?";
        let limit = limit.map_or(-1, super::limit_to_i64);
        self.visit_query(QUERY, rusqlite::params![conversation_id, limit], visit)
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
        const QUERY: &str = "SELECT chat_id, message, sender, created_at, grok_mode
            FROM grok_messages WHERE chat_id = ?
            ORDER BY created_at ASC, sender ASC, id ASC LIMIT ?";
        let limit = limit.map_or(-1, super::limit_to_i64);
        self.visit_query(QUERY, rusqlite::params![chat_id, limit], visit)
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
    const LIST_QUERY: &'static str = r"SELECT id, created_at, full_text, source, favorite_count, retweet_count,
                   lang, in_reply_to_status_id, in_reply_to_user_id, in_reply_to_screen_name,
                   is_retweet, hashtags_json, mentions_json, urls_json, media_json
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
    const LIST_QUERY: &'static str = r"SELECT id, conversation_id, sender_id, recipient_id, text,
                   created_at, urls_json, media_urls_json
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
}
