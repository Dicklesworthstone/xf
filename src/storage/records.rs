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
