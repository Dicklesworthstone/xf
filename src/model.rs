//! Data models for X archive data.
//!
//! These structures represent the normalized form of X data after parsing
//! from the JavaScript export format.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// A tweet from the archive
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tweet {
    pub id: String,
    pub created_at: DateTime<Utc>,
    pub full_text: String,
    pub source: Option<String>,
    pub favorite_count: i64,
    pub retweet_count: i64,
    pub lang: Option<String>,
    pub in_reply_to_status_id: Option<String>,
    pub in_reply_to_user_id: Option<String>,
    pub in_reply_to_screen_name: Option<String>,
    pub is_retweet: bool,
    pub hashtags: Vec<String>,
    pub user_mentions: Vec<UserMention>,
    pub urls: Vec<TweetUrl>,
    pub media: Vec<TweetMedia>,
}

/// Status records and the unresolved truncation markers in this archive.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct TweetArchive {
    pub tweets: Vec<Tweet>,
    pub(crate) unresolved_previews: Vec<usize>,
    pub(crate) confirmed_notes: Vec<usize>,
    #[serde(default)]
    pub(crate) original_previews: std::collections::HashMap<usize, String>,
    #[serde(default)]
    pub(crate) notes: std::collections::HashMap<String, Vec<NoteTweet>>,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct NoteTweet {
    pub(crate) id: String,
    pub(crate) created_at: DateTime<Utc>,
    pub(crate) text: String,
}

/// A user mention in a tweet
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserMention {
    pub id: String,
    pub screen_name: String,
    pub name: Option<String>,
}

/// A URL in a tweet
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TweetUrl {
    pub url: String,
    pub expanded_url: Option<String>,
    pub display_url: Option<String>,
}

/// Media attached to a tweet
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TweetMedia {
    pub id: String,
    pub media_type: String,
    /// Original image, or the poster image for a video or animated GIF.
    pub url: String,
    /// Path relative to the archive root, including the data directory.
    pub local_path: Option<String>,
    #[serde(default)]
    pub alt_text: Option<String>,
    #[serde(default)]
    pub video_variants: Vec<VideoVariant>,
}

/// An archived playback URL. HLS playlists and some animated GIFs omit the bitrate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoVariant {
    pub url: String,
    pub content_type: String,
    pub bitrate: Option<u64>,
}

impl TweetMedia {
    #[must_use]
    pub fn playback_url(&self) -> Option<&str> {
        self.video_variants
            .iter()
            .filter(|variant| variant.content_type == "video/mp4")
            .max_by_key(|variant| variant.bitrate)
            .or_else(|| self.video_variants.first())
            .map(|variant| variant.url.as_str())
    }
}

/// A liked tweet
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Like {
    pub tweet_id: String,
    pub full_text: Option<String>,
    pub expanded_url: Option<String>,
}

/// A bookmarked tweet
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bookmark {
    pub tweet_id: String,
    /// Full text from cross-referencing with tweets.js, if available
    pub full_text: Option<String>,
}

/// A direct message conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DmConversation {
    pub conversation_id: String,
    pub messages: Vec<DirectMessage>,
}

/// Direct messages and the group metadata carried by separate archive events.
#[derive(Debug, Serialize, Deserialize)]
pub struct DmArchive {
    pub conversations: Vec<DmConversation>,
    pub groups: std::collections::BTreeMap<String, DmGroupDetails>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DmGroupDetails {
    /// Timestamp and value of the most recent archived rename.
    pub latest_name: Option<(DateTime<Utc>, String)>,
    /// All participants observed in membership events, including former members.
    pub participant_ids: std::collections::BTreeSet<String>,
}

impl DmGroupDetails {
    pub(crate) fn merge(&mut self, other: Self) {
        self.participant_ids.extend(other.participant_ids);
        // The name breaks equal-timestamp ties consistently across archive imports.
        if other.latest_name > self.latest_name {
            self.latest_name = other.latest_name;
        }
    }
}

/// Summary information for a DM conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DmConversationSummary {
    pub conversation_id: String,
    #[serde(default)]
    pub name: Option<String>,
    pub participant_ids: Vec<String>,
    pub message_count: i64,
    pub first_message_at: Option<DateTime<Utc>>,
    pub last_message_at: Option<DateTime<Utc>>,
}

/// A direct message
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectMessage {
    pub id: String,
    pub conversation_id: String,
    pub sender_id: String,
    pub recipient_id: String,
    pub text: String,
    pub created_at: DateTime<Utc>,
    pub urls: Vec<TweetUrl>,
    pub media_urls: Vec<String>,
}

impl DirectMessage {
    /// Recover optional fields from another copy of the same archived revision.
    pub(crate) fn merge_duplicate_metadata(&mut self, other: Self) -> bool {
        if self.id != other.id
            || self.conversation_id != other.conversation_id
            || self.sender_id != other.sender_id
            || self.created_at != other.created_at
            || self.text != other.text
            || (self.recipient_id != "group"
                && other.recipient_id != "group"
                && self.recipient_id != other.recipient_id)
        {
            return false;
        }
        let mut changed = false;
        if self.recipient_id == "group" && other.recipient_id != "group" {
            self.recipient_id = other.recipient_id;
            changed = true;
        }
        for url in other.urls {
            if let Some(known) = self.urls.iter_mut().find(|known| known.url == url.url) {
                for (field, value) in [
                    (&mut known.expanded_url, url.expanded_url),
                    (&mut known.display_url, url.display_url),
                ] {
                    if field.as_deref().is_none_or(str::is_empty)
                        && value.as_deref().is_some_and(|s| !s.is_empty())
                    {
                        *field = value;
                        changed = true;
                    }
                }
            } else {
                self.urls.push(url);
                changed = true;
            }
        }
        for url in other.media_urls {
            if !self.media_urls.contains(&url) {
                self.media_urls.push(url);
                changed = true;
            }
        }
        changed
    }
}

/// A follower
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Follower {
    pub account_id: String,
    pub user_link: Option<String>,
}

/// A following (account the user follows)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Following {
    pub account_id: String,
    pub user_link: Option<String>,
}

/// A blocked account
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Block {
    pub account_id: String,
    pub user_link: Option<String>,
}

/// A muted account
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mute {
    pub account_id: String,
    pub user_link: Option<String>,
}

/// Account information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Account {
    pub account_id: String,
    pub username: String,
    pub display_name: Option<String>,
    pub email: Option<String>,
    pub created_at: Option<DateTime<Utc>>,
    pub created_via: Option<String>,
}

/// Profile information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub bio: Option<String>,
    pub website: Option<String>,
    pub location: Option<String>,
    pub avatar_url: Option<String>,
    pub header_url: Option<String>,
}

/// Grok chat message
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrokMessage {
    pub chat_id: String,
    pub message: String,
    pub sender: String,
    pub created_at: DateTime<Utc>,
    pub grok_mode: Option<String>,
}

/// Archive metadata from manifest.js
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchiveInfo {
    pub account_id: String,
    pub username: String,
    pub display_name: Option<String>,
    pub archive_size_bytes: i64,
    pub generation_date: DateTime<Utc>,
    pub is_partial: bool,
}

/// Statistics about the indexed archive
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchiveStats {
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
    pub index_built_at: DateTime<Utc>,
}

/// Search result item
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub result_type: SearchResultType,
    pub id: String,
    pub text: String,
    pub created_at: DateTime<Utc>,
    pub score: f32,
    pub highlights: Vec<String>,
    pub metadata: serde_json::Value,
    /// Reranker score if reranking was applied, None otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank_score: Option<f32>,
}

/// Type of search result
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SearchResultType {
    Tweet,
    Like,
    DirectMessage,
    GrokMessage,
    Bookmark,
}

impl std::fmt::Display for SearchResultType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tweet => write!(f, "tweet"),
            Self::Like => write!(f, "like"),
            Self::DirectMessage => write!(f, "dm"),
            Self::GrokMessage => write!(f, "grok"),
            Self::Bookmark => write!(f, "bookmark"),
        }
    }
}
