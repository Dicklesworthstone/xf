//! Data models for X archive data.
//!
//! These structures represent the normalized form of X data after parsing
//! from the JavaScript export format.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// A tweet from the archive
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Direct quoted and retweeted statuses included in the archive. Their
    /// authors and bodies remain distinct from the outer account's own post.
    #[serde(default)]
    pub referenced_tweets: Vec<TweetReference>,
}

impl Tweet {
    /// Text used by keyword search, embedding chunks, and reranking.
    /// The archived body remains unchanged in `full_text` and exports.
    #[must_use]
    pub fn searchable_text(&self) -> Cow<'_, str> {
        tweet_searchable_text(
            &self.full_text,
            &self.media,
            &self.urls,
            &self.referenced_tweets,
        )
    }

    /// Enrich metadata only when both exports describe the same revision. A
    /// restored Note may have a different full body but the same saved preview.
    pub(crate) fn merge_archived_metadata(
        &mut self,
        other: Self,
        preview: Option<&str>,
        other_preview: Option<&str>,
    ) -> bool {
        // Older imports used the viewer's `retweeted` bit as status identity.
        // A corrected original can recover metadata from that same revision
        // without inheriting its stale flag. A newly identified retweet still
        // must not borrow metadata from a record classified as an original.
        if self.id != other.id
            || self.created_at != other.created_at
            || (self.is_retweet && !other.is_retweet)
            || (self.full_text != other.full_text
                && preview.unwrap_or(&self.full_text) != other_preview.unwrap_or(&other.full_text))
        {
            return false;
        }

        // A partial export can omit the immutable reply target. Preserve it
        // only when the supplied status and user IDs agree: otherwise borrowing
        // even a screen name could attach another target's identity to this reply.
        let conflicting_reply = [
            (
                self.in_reply_to_status_id.as_deref(),
                other.in_reply_to_status_id.as_deref(),
            ),
            (
                self.in_reply_to_user_id.as_deref(),
                other.in_reply_to_user_id.as_deref(),
            ),
        ]
        .into_iter()
        .any(|(incoming, stored)| {
            incoming
                .filter(|id| !id.is_empty())
                .zip(stored.filter(|id| !id.is_empty()))
                .is_some_and(|(incoming, stored)| incoming != stored)
        });
        // Sparse exports can omit the detected language. Keep a supplied value
        // authoritative while retaining a known language for this same revision.
        let mut changed = fill_missing(&mut self.lang, other.lang);
        if !conflicting_reply {
            changed |= fill_missing(&mut self.in_reply_to_status_id, other.in_reply_to_status_id);
            changed |= fill_missing(&mut self.in_reply_to_user_id, other.in_reply_to_user_id);
            changed |= fill_missing(
                &mut self.in_reply_to_screen_name,
                other.in_reply_to_screen_name,
            );
        }
        changed |= merge_urls(&mut self.urls, other.urls);
        for tag in other.hashtags {
            if !self
                .hashtags
                .iter()
                .any(|known| known.eq_ignore_ascii_case(&tag))
            {
                self.hashtags.push(tag);
                changed = true;
            }
        }
        for mention in other.user_mentions {
            if let Some(known) = self.user_mentions.iter_mut().find(|m| m.id == mention.id) {
                changed |= fill_missing(&mut known.name, mention.name);
                if known.indices.is_none() && mention.indices.is_some()
                    && known.screen_name.eq_ignore_ascii_case(&mention.screen_name)
                {
                    known.indices = mention.indices;
                    changed = true;
                }
            } else {
                self.user_mentions.push(mention);
                changed = true;
            }
        }
        changed |= merge_media(&mut self.media, other.media);
        let retweet_changed = self
            .referenced_tweets
            .iter()
            .find(|reference| reference.kind == TweetReferenceKind::Retweet)
            .zip(
                other
                    .referenced_tweets
                    .iter()
                    .find(|reference| reference.kind == TweetReferenceKind::Retweet),
            )
            .is_some_and(|(incoming, previous)| !incoming.has_compatible_revision(previous));
        for reference in other.referenced_tweets {
            if let Some(known) = self
                .referenced_tweets
                .iter_mut()
                .find(|known| known.kind == reference.kind)
            {
                changed |= known.merge_archived_metadata(reference);
            } else if !(retweet_changed && reference.kind == TweetReferenceKind::Quote) {
                self.referenced_tweets.push(reference);
                changed = true;
            }
        }
        if !self
            .referenced_tweets
            .is_sorted_by(|a, b| (&a.kind, &a.id) <= (&b.kind, &b.id))
        {
            self.referenced_tweets
                .sort_by(|a, b| a.kind.cmp(&b.kind).then_with(|| a.id.cmp(&b.id)));
            changed = true;
        }
        if !self.is_retweet && self.referenced_tweets.iter().any(|r| r.kind == TweetReferenceKind::Retweet) {
            self.is_retweet = true;
            changed = true;
        }
        changed
    }
}

/// A retweet, a quote, or the direct quote inside an archived retweet. The
/// payload has no further references, so archive objects cannot expand recursively.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TweetReference {
    pub kind: TweetReferenceKind,
    pub id: String,
    pub full_text: Option<String>,
    pub created_at: Option<DateTime<Utc>>,
    pub author: Option<TweetReferenceAuthor>,
    #[serde(default)]
    pub urls: Vec<TweetUrl>,
    #[serde(default)]
    pub media: Vec<TweetMedia>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TweetReferenceKind {
    Retweet,
    Quote,
}

/// Only identity and display fields recorded with the referenced status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TweetReferenceAuthor {
    pub id: Option<String>,
    pub screen_name: Option<String>,
    pub name: Option<String>,
}

impl TweetReference {
    fn has_compatible_revision(&self, other: &Self) -> bool {
        // A nonempty replacement body is a new revision. Do not attach older
        // links, media, or author evidence to a conflicting identity or revision.
        !(self.kind != other.kind
            || self.id != other.id
            || self
                .created_at
                .zip(other.created_at)
                .is_some_and(|(a, b)| a != b)
            || self
                .full_text
                .as_deref()
                .filter(|body| !body.is_empty())
                .zip(other.full_text.as_deref().filter(|body| !body.is_empty()))
                .is_some_and(|(a, b)| a != b)
            || self
                .author
                .as_ref()
                .and_then(|author| author.id.as_deref())
                .filter(|id| !id.is_empty())
                .zip(
                    other
                        .author
                        .as_ref()
                        .and_then(|author| author.id.as_deref())
                        .filter(|id| !id.is_empty()),
                )
                .is_some_and(|(a, b)| a != b))
    }

    pub(crate) fn merge_archived_metadata(&mut self, other: Self) -> bool {
        if !self.has_compatible_revision(&other) {
            return false;
        }
        let mut changed = if self.created_at.is_none() && other.created_at.is_some() {
            self.created_at = other.created_at;
            true
        } else {
            false
        };
        changed |= fill_missing(&mut self.full_text, other.full_text);
        if let Some(author) = other.author {
            if let Some(known) = &mut self.author {
                changed |= fill_missing(&mut known.id, author.id);
                changed |= fill_missing(&mut known.screen_name, author.screen_name);
                changed |= fill_missing(&mut known.name, author.name);
            } else {
                self.author = Some(author);
                changed = true;
            }
        }
        changed |= merge_urls(&mut self.urls, other.urls);
        changed |= merge_media(&mut self.media, other.media);
        changed
    }
}

pub(crate) fn merge_media(media: &mut Vec<TweetMedia>, previous: Vec<TweetMedia>) -> bool {
    let mut changed = false;
    for attachment in previous {
        if let Some(known) = media.iter_mut().find(|m| m.id == attachment.id) {
            // Basic tweet entities represent a video's poster as a photo.
            let old_video = matches!(attachment.media_type.as_str(), "video" | "animated_gif");
            let new_video = matches!(known.media_type.as_str(), "video" | "animated_gif");
            if known.media_type == "photo" && old_video {
                known.media_type = attachment.media_type;
                // A matched JPEG is a poster, never a playable local video.
                known.local_path = attachment.local_path;
                changed = true;
            } else if old_video == new_video {
                changed |= fill_missing(&mut known.local_path, attachment.local_path);
            }
            changed |= fill_missing(&mut known.alt_text, attachment.alt_text);
            for variant in attachment.video_variants {
                if let Some(existing) = known
                    .video_variants
                    .iter_mut()
                    .find(|v| v.url == variant.url)
                {
                    if existing.bitrate.is_none() && variant.bitrate.is_some() {
                        existing.bitrate = variant.bitrate;
                        changed = true;
                    }
                } else {
                    known.video_variants.push(variant);
                    changed = true;
                }
            }
        } else {
            media.push(attachment);
            changed = true;
        }
    }
    changed
}

/// Preserve authored descriptions in attachment order and shared destinations.
/// Machine-generated attachment URLs, filenames, and playback metadata stay out.
pub(crate) fn tweet_searchable_text<'a>(
    body: &'a str,
    media: &[TweetMedia],
    urls: &[TweetUrl],
    references: &[TweetReference],
) -> Cow<'a, str> {
    let mut text = tweet_content_text(body, media, urls);
    // Stable type order keeps keyword and semantic inputs independent of JSON
    // property order. The archive parser retains at most one of each kind.
    for kind in [TweetReferenceKind::Retweet, TweetReferenceKind::Quote] {
        for reference in references.iter().filter(|reference| reference.kind == kind) {
            let content = tweet_content_text(
                reference.full_text.as_deref().unwrap_or_default(),
                &reference.media,
                &reference.urls,
            );
            if !content.is_empty() {
                let text = text.to_mut();
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&content);
            }
        }
    }
    text
}

fn tweet_content_text<'a>(
    body: &'a str,
    media: &[TweetMedia],
    urls: &[TweetUrl],
) -> Cow<'a, str> {
    let mut text = Cow::Borrowed(body);
    for description in media
        .iter()
        .filter_map(|attachment| attachment.alt_text.as_deref())
        .filter(|description| !description.trim().is_empty())
    {
        let text = text.to_mut();
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(description);
    }
    append_shared_urls(text, urls)
}

pub(crate) fn dm_searchable_text<'a>(body: &'a str, urls: &[TweetUrl]) -> Cow<'a, str> {
    append_shared_urls(Cow::Borrowed(body), urls)
}

/// Archive URL entities contain the original destination hidden by t.co links.
/// Sort distinct destinations so aliases and metadata ordering do not churn
/// embedding inputs, and leave the source body byte-for-byte intact.
fn append_shared_urls<'a>(mut text: Cow<'a, str>, urls: &[TweetUrl]) -> Cow<'a, str> {
    let destinations: std::collections::BTreeSet<_> = urls
        .iter()
        .filter_map(|url| url.expanded_url.as_deref())
        .map(str::trim)
        .filter(|destination| !destination.is_empty() && !text.contains(*destination))
        .collect();
    for destination in destinations {
        let text = text.to_mut();
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(destination);
    }
    text
}

fn fill_missing(field: &mut Option<String>, value: Option<String>) -> bool {
    if field.as_deref().is_none_or(str::is_empty) && value.as_deref().is_some_and(|v| !v.is_empty())
    {
        *field = value;
        true
    } else {
        false
    }
}

pub(crate) fn merge_urls(urls: &mut Vec<TweetUrl>, other: Vec<TweetUrl>) -> bool {
    let mut changed = false;
    for url in other {
        if let Some(known) = urls.iter_mut().find(|known| known.url == url.url) {
            changed |= fill_missing(&mut known.expanded_url, url.expanded_url);
            changed |= fill_missing(&mut known.display_url, url.display_url);
        } else {
            urls.push(url);
            changed = true;
        }
    }
    changed
}

/// Status records and the unresolved truncation markers in this archive.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct TweetArchive {
    pub tweets: Vec<Tweet>,
    pub(crate) unresolved_previews: Vec<usize>,
    pub(crate) confirmed_notes: Vec<usize>,
    #[serde(default)]
    pub(crate) original_previews: std::collections::HashMap<usize, String>,
    /// Status URL entities before adding destinations from a confirmed Note.
    #[serde(default)]
    pub(crate) original_urls: std::collections::HashMap<usize, Vec<TweetUrl>>,
    #[serde(default)]
    pub(crate) notes: std::collections::HashMap<String, Vec<NoteTweet>>,
    #[serde(default)]
    pub(crate) matched_note_statuses: std::collections::HashMap<String, usize>,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct NoteTweet {
    pub(crate) id: String,
    pub(crate) created_at: DateTime<Utc>,
    pub(crate) text: String,
    /// The Note and timeline may use different t.co links for the same destination.
    #[serde(default)]
    pub(crate) url_aliases: Vec<(String, String)>,
}

/// A user mention in a tweet
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserMention {
    pub id: String,
    pub screen_name: String,
    pub name: Option<String>,
    /// Start and end offsets supplied by the archive for this mention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indices: Option<[u32; 2]>,
}

/// A URL in a tweet
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TweetUrl {
    pub url: String,
    pub expanded_url: Option<String>,
    pub display_url: Option<String>,
}

/// Media attached to a tweet
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Like {
    pub tweet_id: String,
    pub full_text: Option<String>,
    pub expanded_url: Option<String>,
}

/// A bookmarked tweet
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bookmark {
    pub tweet_id: String,
    /// Searchable text resolved from a local tweet (including its descriptions,
    /// destinations, and referenced posts), or from an archived like. Bookmark
    /// files contain IDs; the source tweet's authored `full_text` stays unchanged.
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectMessage {
    pub id: String,
    pub conversation_id: String,
    pub sender_id: String,
    pub recipient_id: String,
    pub text: String,
    pub created_at: DateTime<Utc>,
    pub urls: Vec<TweetUrl>,
    pub media_urls: Vec<String>,
    /// Exact archived media URL to an existing file relative to its source
    /// archive root. Missing files keep their remote URL without a path entry.
    #[serde(default)]
    pub media_paths: std::collections::BTreeMap<String, String>,
}

impl DirectMessage {
    /// Search shared link destinations while preserving the archived body in
    /// `text`, conversation transcripts, and exports.
    #[must_use]
    pub fn searchable_text(&self) -> Cow<'_, str> {
        dm_searchable_text(&self.text, &self.urls)
    }

    /// Recover an empty body and optional fields from the same archived message.
    /// Conflicting identities or two different nonempty bodies are never merged.
    pub(crate) fn merge_archived_record(&mut self, other: Self) -> bool {
        if self.id != other.id
            || self.conversation_id != other.conversation_id
            || self.sender_id != other.sender_id
            || self.created_at != other.created_at
            || (!self.text.is_empty() && !other.text.is_empty() && self.text != other.text)
            || (self.recipient_id != "group"
                && other.recipient_id != "group"
                && self.recipient_id != other.recipient_id)
        {
            return false;
        }
        let mut changed = false;
        if self.text.is_empty() && !other.text.is_empty() {
            self.text = other.text;
            changed = true;
        }
        if self.recipient_id == "group" && other.recipient_id != "group" {
            self.recipient_id = other.recipient_id;
            changed = true;
        }
        changed |= merge_urls(&mut self.urls, other.urls);
        for url in other.media_urls {
            if !self.media_urls.contains(&url) {
                self.media_urls.push(url);
                changed = true;
            }
        }
        for (url, path) in other.media_paths {
            if self.media_urls.contains(&url)
                && let std::collections::btree_map::Entry::Vacant(entry) =
                    self.media_paths.entry(url)
            {
                entry.insert(path);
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrokMessage {
    pub chat_id: String,
    pub message: String,
    pub sender: String,
    pub created_at: DateTime<Utc>,
    pub grok_mode: Option<String>,
}

impl GrokMessage {
    /// Recover an empty body and omitted mode from the exact archived identity.
    /// A nonempty replacement body does not inherit metadata from another revision.
    pub(crate) fn merge_archived_record(&mut self, other: Self) -> bool {
        if self.chat_id != other.chat_id
            || self.created_at != other.created_at
            || self.sender != other.sender
            || (!self.message.is_empty()
                && !other.message.is_empty()
                && self.message != other.message)
        {
            return false;
        }
        let mut changed = false;
        if self.message.is_empty() && !other.message.is_empty() {
            self.message = other.message;
            changed = true;
        }
        if self.grok_mode.as_deref().is_none_or(str::is_empty)
            && other
                .grok_mode
                .as_deref()
                .is_some_and(|mode| !mode.is_empty())
        {
            self.grok_mode = other.grok_mode;
            changed = true;
        }
        changed
    }

    /// Identity shared by indexed hits and archived transcript messages.
    #[must_use]
    pub fn search_document_id(&self) -> String {
        Self::document_id(&self.chat_id, self.created_at, &self.sender)
    }

    /// Escape the final component so chat IDs and sender names cannot move
    /// the timestamp boundaries. Ordinary `user`/`assistant` IDs stay stable.
    pub(crate) fn document_id(chat_id: &str, created_at: DateTime<Utc>, sender: &str) -> String {
        let sender = sender.replace('%', "%25").replace('_', "%5F");
        format!(
            "{chat_id}_{}_{}_{sender}",
            created_at.timestamp(),
            created_at.timestamp_subsec_nanos()
        )
    }

    pub(crate) fn chat_id_from_document_id(id: &str) -> Option<&str> {
        id.rsplitn(4, '_').nth(3)
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grok_document_ids_preserve_boundaries_and_literal_escape_sequences() {
        let cases = [
            ("a_1_0_user", 2, 0, "assistant"),
            ("a", 1, 0, "user_2_0_assistant"),
            ("chat_雪_%", -1, 123_456_789, "user_name"),
            ("chat_雪_%", -1, 123_456_789, "user%5Fname"),
            ("chat_雪_%", -1, 123_456_789, "user%255Fname"),
            ("chat_雪_%", -1, 123_456_789, "_%雪"),
            ("", 0, 0, ""),
        ];
        let mut identities = std::collections::HashSet::new();
        for (chat, seconds, nanos, sender) in cases {
            let message = GrokMessage {
                chat_id: chat.into(),
                message: String::new(),
                sender: sender.into(),
                created_at: DateTime::from_timestamp(seconds, nanos).unwrap(),
                grok_mode: None,
            };
            let id = message.search_document_id();
            assert!(identities.insert(id.clone()), "duplicate identity: {id}");
            assert_eq!(GrokMessage::chat_id_from_document_id(&id), Some(chat));
        }
        let epoch = DateTime::from_timestamp(0, 0).unwrap();
        assert_eq!(
            GrokMessage::document_id("chat", epoch, "user"),
            "chat_0_0_user"
        );
        assert_eq!(
            GrokMessage::document_id(
                "a_1_0_user",
                DateTime::from_timestamp(2, 0).unwrap(),
                "assistant"
            ),
            "a_1_0_user_2_0_assistant"
        );
        assert_eq!(
            GrokMessage::document_id("chat", epoch, "user_name"),
            "chat_0_0_user%5Fname"
        );
        assert_eq!(
            GrokMessage::document_id("chat", epoch, "user%5Fname"),
            "chat_0_0_user%255Fname"
        );
        assert_eq!(
            GrokMessage::chat_id_from_document_id("missing_components"),
            None
        );
    }

    #[test]
    fn archived_dm_body_recovery_requires_the_same_message_identity() {
        let original = DirectMessage {
            id: "message".into(),
            conversation_id: "room".into(),
            sender_id: "sender".into(),
            recipient_id: "recipient".into(),
            text: "Complete archived body 🐦".into(),
            created_at: DateTime::from_timestamp(1_700_000_000, 123).unwrap(),
            urls: Vec::new(),
            media_urls: vec!["attachment".into()],
            media_paths: [(
                "attachment".into(),
                "data/direct_messages_media/message-photo.jpg".into(),
            )]
            .into(),
        };
        let mut sparse = original.clone();
        sparse.text.clear();
        sparse.recipient_id = "group".into();
        sparse.media_urls.clear();
        sparse.media_paths.clear();
        assert!(sparse.merge_archived_record(original.clone()));
        assert_eq!(sparse.text, original.text);
        assert_eq!(sparse.recipient_id, original.recipient_id);
        assert_eq!(sparse.media_urls, original.media_urls);
        assert_eq!(sparse.media_paths, original.media_paths);

        let mut current = original.clone();
        current.media_paths.insert(
            "attachment".into(),
            "data/direct_messages_media/message-new.jpg".into(),
        );
        let mut previous = original.clone();
        previous.media_paths.insert(
            "unrelated-url".into(),
            "data/direct_messages_media/unrelated.jpg".into(),
        );
        assert!(!current.merge_archived_record(previous));
        assert_eq!(
            current.media_paths["attachment"],
            "data/direct_messages_media/message-new.jpg"
        );
        assert!(!current.media_paths.contains_key("unrelated-url"));

        let mut legacy = serde_json::to_value(&original).unwrap();
        legacy.as_object_mut().unwrap().remove("media_paths");
        assert!(
            serde_json::from_value::<DirectMessage>(legacy)
                .unwrap()
                .media_paths
                .is_empty()
        );

        for conflict in 0..7 {
            let mut incoming = original.clone();
            incoming.text.clear();
            incoming.media_urls.clear();
            incoming.media_paths.clear();
            match conflict {
                0 => incoming.id = "another-message".into(),
                1 => incoming.conversation_id = "another-room".into(),
                2 => incoming.sender_id = "another-sender".into(),
                3 => incoming.recipient_id = "another-recipient".into(),
                4 => incoming.created_at += chrono::Duration::nanoseconds(1),
                5 => incoming.text = "A new body".into(),
                _ => incoming.text = " ".into(),
            }
            let before = serde_json::to_value(&incoming).unwrap();
            assert!(!incoming.merge_archived_record(original.clone()));
            assert_eq!(serde_json::to_value(&incoming).unwrap(), before);
        }
    }

    #[test]
    fn archived_grok_body_recovery_requires_the_same_message_identity() {
        let original = GrokMessage {
            chat_id: "chat".into(),
            message: "Complete response 🐦".into(),
            sender: "grok".into(),
            created_at: DateTime::from_timestamp(1_700_000_000, 123).unwrap(),
            grok_mode: Some("normal".into()),
        };
        for mode in [None, Some("")] {
            let mut incoming = original.clone();
            incoming.message.clear();
            incoming.grok_mode = mode.map(str::to_owned);
            assert!(incoming.merge_archived_record(original.clone()));
            assert_eq!(incoming.message, original.message);
            assert_eq!(incoming.grok_mode, original.grok_mode);
        }

        for conflict in 0..5 {
            let mut incoming = original.clone();
            incoming.message.clear();
            incoming.grok_mode = None;
            match conflict {
                0 => incoming.chat_id = "another-chat".into(),
                1 => incoming.sender = "user".into(),
                2 => incoming.created_at += chrono::Duration::nanoseconds(1),
                3 => incoming.message = "A new body".into(),
                _ => incoming.message = " ".into(),
            }
            let before = serde_json::to_value(&incoming).unwrap();
            assert!(!incoming.merge_archived_record(original.clone()));
            assert_eq!(serde_json::to_value(&incoming).unwrap(), before);
        }
    }

    fn archived_reply() -> Tweet {
        Tweet {
            id: "reply".into(),
            created_at: DateTime::from_timestamp(1_700_000_000, 0).unwrap(),
            full_text: "An archived reply".into(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: None,
            in_reply_to_status_id: Some("9007199254740995".into()),
            in_reply_to_user_id: Some("9007199254740993".into()),
            in_reply_to_screen_name: Some("original_handle".into()),
            is_retweet: false,
            hashtags: Vec::new(),
            user_mentions: Vec::new(),
            urls: Vec::new(),
            media: Vec::new(),
            referenced_tweets: Vec::new(),
        }
    }

    fn archived_reference(kind: TweetReferenceKind, id: &str, body: &str) -> TweetReference {
        TweetReference {
            kind,
            id: id.into(),
            full_text: Some(body.into()),
            created_at: Some(DateTime::from_timestamp(1_600_000_000, 0).unwrap()),
            author: Some(TweetReferenceAuthor {
                id: Some("another-account".into()),
                screen_name: Some("original_author".into()),
                name: Some("Original Author".into()),
            }),
            urls: vec![TweetUrl {
                url: "https://t.co/short".into(),
                expanded_url: Some("https://example.org/archiveddestination".into()),
                display_url: None,
            }],
            media: Vec::new(),
        }
    }

    #[test]
    fn referenced_tweet_search_content_is_ordered_without_rewriting_authored_text() {
        let mut tweet = archived_reply();
        let original = tweet.full_text.clone();
        let quote = archived_reference(TweetReferenceKind::Quote, "quoted", "Quoted 雲");
        let mut retweet = archived_reference(TweetReferenceKind::Retweet, "retweeted", "Retweeted 🐦");
        retweet.urls.clear();
        tweet.referenced_tweets = vec![quote, retweet];
        let expected = format!("{original}\nRetweeted 🐦\nQuoted 雲\nhttps://example.org/archiveddestination");
        assert_eq!(tweet.searchable_text(), expected);
        tweet.referenced_tweets.reverse();
        assert_eq!(tweet.searchable_text(), expected);
        assert_eq!(tweet.full_text, original);
        assert!(!tweet.searchable_text().contains("original_author"));
        let mut without_content = tweet.clone();
        for reference in &mut without_content.referenced_tweets {
            reference.full_text = None;
            reference.urls.clear();
        }
        assert!(matches!(without_content.searchable_text(), Cow::Borrowed(_)));
        assert_eq!(serde_json::to_value(archived_reply()).unwrap()["referenced_tweets"], serde_json::json!([]));
    }

    #[test]
    fn referenced_tweet_sparse_merges_require_agreeing_targets_and_revisions() {
        let mut original = archived_reply();
        original.is_retweet = true;
        original.referenced_tweets = vec![
            archived_reference(TweetReferenceKind::Retweet, "retweeted", "Original retweet"),
            archived_reference(TweetReferenceKind::Quote, "quoted", "Original quote"),
        ];
        let mut omitted = original.clone();
        omitted.is_retweet = false;
        omitted.referenced_tweets.clear();
        assert!(omitted.merge_archived_metadata(original.clone(), None, None));
        assert_eq!(omitted, original);

        let mut sparse = original.clone();
        for reference in &mut sparse.referenced_tweets {
            reference.full_text = None;
            reference.author = None;
            reference.created_at = None;
            reference.urls.clear();
        }
        assert!(sparse.merge_archived_metadata(original.clone(), None, None));
        assert_eq!(sparse, original);
        assert!(!sparse.merge_archived_metadata(original.clone(), None, None));

        // A changed retweet identity or revision cannot inherit its old quote.
        for conflict in 0..4 {
            let mut changed = original.clone();
            changed.referenced_tweets.truncate(1);
            let retweet = &mut changed.referenced_tweets[0];
            retweet.full_text = None;
            retweet.urls.clear();
            match conflict {
                0 => retweet.id = "replacement".into(),
                1 => retweet.full_text = Some("Edited retweet".into()),
                2 => retweet.created_at = DateTime::from_timestamp(1_600_000_001, 0),
                _ => retweet.author.as_mut().unwrap().id = Some("conflicting-author".into()),
            }
            let expected = changed.clone();
            assert!(!changed.merge_archived_metadata(original.clone(), None, None));
            assert_eq!(changed, expected);
        }

        for conflict in 0..3 {
            let mut changed = original.clone();
            let quote = &mut changed.referenced_tweets[1];
            quote.full_text = None;
            quote.urls.clear();
            match conflict {
                0 => quote.id = "another-quote".into(),
                1 => quote.full_text = Some("Edited quote".into()),
                _ => quote.author.as_mut().unwrap().id = Some("conflicting-author".into()),
            }
            let expected = changed.clone();
            assert!(!changed.merge_archived_metadata(original.clone(), None, None));
            assert_eq!(changed, expected);
        }

        let mut reordered = original.clone();
        reordered.referenced_tweets.reverse();
        assert!(reordered.merge_archived_metadata(original.clone(), None, None));
        assert_eq!(reordered, original);
        assert!(!reordered.merge_archived_metadata(original, None, None));
    }

    #[test]
    fn archived_language_metadata_fills_only_missing_values() {
        let mut original = archived_reply();
        original.lang = Some("en".into());
        for missing in [None, Some("")] {
            let mut incoming = original.clone();
            incoming.lang = missing.map(str::to_owned);
            assert!(incoming.merge_archived_metadata(original.clone(), None, None));
            assert_eq!(incoming.lang.as_deref(), Some("en"));
            assert!(!incoming.merge_archived_metadata(original.clone(), None, None));

            let mut unknown = original.clone();
            unknown.lang = missing.map(str::to_owned);
            let mut incoming = unknown.clone();
            assert!(!incoming.merge_archived_metadata(unknown, None, None));
            assert_eq!(incoming.lang.as_deref(), missing);
        }
        for supplied in ["fr", "EN"] {
            let mut incoming = original.clone();
            incoming.lang = Some(supplied.into());
            assert!(!incoming.merge_archived_metadata(original.clone(), None, None));
            assert_eq!(incoming.lang.as_deref(), Some(supplied));
        }
    }

    #[test]
    fn archived_reply_metadata_fills_sparse_fields_without_replacing_known_values() {
        let original = archived_reply();
        for sparse in [None, Some("")] {
            let mut incoming = original.clone();
            incoming.in_reply_to_status_id = sparse.map(str::to_owned);
            incoming.in_reply_to_user_id = sparse.map(str::to_owned);
            incoming.in_reply_to_screen_name = sparse.map(str::to_owned);
            assert!(incoming.merge_archived_metadata(original.clone(), None, None));
            assert_eq!(
                incoming.in_reply_to_status_id,
                original.in_reply_to_status_id
            );
            assert_eq!(incoming.in_reply_to_user_id, original.in_reply_to_user_id);
            assert_eq!(
                incoming.in_reply_to_screen_name,
                original.in_reply_to_screen_name
            );
            assert!(!incoming.merge_archived_metadata(original.clone(), None, None));
        }

        // A changed handle need not mean a different account. Keep the supplied
        // label while recovering the stable account ID for the same parent.
        let mut renamed = original.clone();
        renamed.in_reply_to_user_id = None;
        renamed.in_reply_to_screen_name = Some("current_handle".into());
        assert!(renamed.merge_archived_metadata(original.clone(), None, None));
        assert_eq!(renamed.in_reply_to_user_id, original.in_reply_to_user_id);
        assert_eq!(
            renamed.in_reply_to_screen_name.as_deref(),
            Some("current_handle")
        );
    }

    #[test]
    fn archived_reply_metadata_never_combines_conflicting_target_ids() {
        let original = archived_reply();
        for (parent, user) in [
            (Some("different-parent"), None),
            (None, Some("different-user")),
            (Some("9007199254740995"), Some("different-user")),
            (Some("different-parent"), Some("9007199254740993")),
        ] {
            let mut incoming = original.clone();
            incoming.in_reply_to_status_id = parent.map(str::to_owned);
            incoming.in_reply_to_user_id = user.map(str::to_owned);
            incoming.in_reply_to_screen_name = None;
            assert!(!incoming.merge_archived_metadata(original.clone(), None, None));
            assert_eq!(incoming.in_reply_to_status_id.as_deref(), parent);
            assert_eq!(incoming.in_reply_to_user_id.as_deref(), user);
            assert!(incoming.in_reply_to_screen_name.is_none());
        }
    }

    #[test]
    fn archived_reply_metadata_requires_the_same_status_revision() {
        let mut original = archived_reply();
        original.lang = Some("en".into());
        for revision in 0..4 {
            let mut incoming = original.clone();
            incoming.lang = None;
            incoming.in_reply_to_status_id = None;
            incoming.in_reply_to_user_id = None;
            incoming.in_reply_to_screen_name = None;
            match revision {
                0 => incoming.id = "different-status".into(),
                1 => incoming.created_at += chrono::Duration::seconds(1),
                2 => incoming.full_text = "A different revision".into(),
                _ => incoming.is_retweet = true,
            }
            assert!(!incoming.merge_archived_metadata(original.clone(), None, None));
            assert!(incoming.lang.is_none());
            assert!(incoming.in_reply_to_status_id.is_none());
            assert!(incoming.in_reply_to_user_id.is_none());
            assert!(incoming.in_reply_to_screen_name.is_none());
        }
    }

    #[test]
    fn archived_reply_metadata_survives_a_corrected_viewer_retweet_flag() {
        let mut historical = archived_reply();
        historical.full_text = "An archived reply…".into();
        historical.is_retweet = true;
        for restored in [false, true] {
            let mut incoming = historical.clone();
            incoming.is_retweet = false;
            incoming.in_reply_to_status_id = None;
            incoming.in_reply_to_user_id = None;
            incoming.in_reply_to_screen_name = None;
            let preview = if restored {
                incoming.full_text = "An archived reply with its complete Note body".into();
                Some(historical.full_text.as_str())
            } else {
                None
            };
            let body = incoming.full_text.clone();
            assert!(incoming.merge_archived_metadata(historical.clone(), preview, None));
            assert!(!incoming.is_retweet);
            assert_eq!(incoming.full_text, body);
            assert_eq!(incoming.in_reply_to_status_id, historical.in_reply_to_status_id);
            assert_eq!(incoming.in_reply_to_user_id, historical.in_reply_to_user_id);
            assert_eq!(incoming.in_reply_to_screen_name, historical.in_reply_to_screen_name);
        }
        for revision in 0..3 {
            let mut incoming = historical.clone();
            incoming.is_retweet = false;
            incoming.in_reply_to_status_id = None;
            incoming.in_reply_to_user_id = None;
            incoming.in_reply_to_screen_name = None;
            match revision {
                0 => incoming.id = "different-status".into(),
                1 => incoming.created_at += chrono::Duration::seconds(1),
                _ => incoming.full_text = "A different revision".into(),
            }
            assert!(!incoming.merge_archived_metadata(historical.clone(), None, None));
            assert!(incoming.in_reply_to_status_id.is_none());
            assert!(incoming.in_reply_to_user_id.is_none());
            assert!(incoming.in_reply_to_screen_name.is_none());
        }
    }

    #[test]
    fn archived_reply_metadata_matches_a_restored_note_to_its_saved_preview() {
        let mut original = archived_reply();
        original.full_text = "A saved preview…".into();
        original.lang = Some("en".into());
        let mut incoming = original.clone();
        incoming.full_text = "A saved preview with its complete Note continuation".into();
        incoming.lang = None;
        incoming.in_reply_to_status_id = None;
        incoming.in_reply_to_user_id = None;
        incoming.in_reply_to_screen_name = None;
        assert!(incoming.merge_archived_metadata(
            original.clone(),
            Some(&original.full_text),
            None,
        ));
        assert_eq!(incoming.lang.as_deref(), Some("en"));
        assert_eq!(
            incoming.in_reply_to_status_id,
            original.in_reply_to_status_id
        );
        assert_eq!(incoming.in_reply_to_user_id, original.in_reply_to_user_id);
        assert_eq!(
            incoming.in_reply_to_screen_name,
            original.in_reply_to_screen_name
        );
    }

    #[test]
    fn tweet_descriptions_preserve_source_bytes_and_ignore_blank_metadata() {
        let mut media = TweetMedia {
            id: "1".into(),
            media_type: "photo".into(),
            url: "https://example.test/image.jpg".into(),
            local_path: None,
            alt_text: Some(" \n\t".into()),
            video_variants: Vec::new(),
        };
        let body = "Original\r\n原文 🦀";
        assert!(matches!(tweet_searchable_text(body, &[], &[], &[]), Cow::Borrowed(_)));
        assert!(matches!(
            tweet_searchable_text(body, std::slice::from_ref(&media), &[], &[]),
            Cow::Borrowed(_)
        ));
        media.alt_text = Some(" 雲 aurora 🪐 ".into());
        assert_eq!(
            tweet_searchable_text(body, std::slice::from_ref(&media), &[], &[]),
            "Original\r\n原文 🦀\n 雲 aurora 🪐 "
        );
        assert_eq!(tweet_searchable_text("", &[media], &[], &[]), " 雲 aurora 🪐 ");
    }

    #[test]
    fn shared_url_destinations_preserve_bodies_and_ignore_non_destination_metadata() {
        let body = "原文\r\nhttps://t.co/A and https://already.test/report 🦀";
        let url = |short: &str, expanded: Option<&str>| TweetUrl {
            url: short.into(),
            expanded_url: expanded.map(str::to_owned),
            display_url: Some("unsearchabledisplay.test".into()),
        };
        let mut urls = vec![
            url("https://t.co/Z", Some("https://zebra.test/記事")),
            url("https://t.co/A", Some(" https://alpha.test/report ")),
            url("https://t.co/alias", Some("https://alpha.test/report")),
            url("https://t.co/existing", Some("https://already.test/report")),
            url("unsearchableshort.test", None),
            url("https://t.co/blank", Some("\t \n")),
        ];
        let expected = format!("{body}\nhttps://alpha.test/report\nhttps://zebra.test/記事");
        assert_eq!(dm_searchable_text(body, &urls), expected);
        assert_eq!(tweet_searchable_text(body, &[], &urls, &[]), expected);
        urls.reverse();
        assert_eq!(dm_searchable_text(body, &urls), expected);
        assert_eq!(dm_searchable_text("", &urls),
            "https://alpha.test/report\nhttps://already.test/report\nhttps://zebra.test/記事");
        for urls in [
            vec![],
            vec![url("ignored", None), url("blank", Some(" \n"))],
            vec![url("existing", Some("https://already.test/report"))],
        ] {
            assert!(matches!(dm_searchable_text(body, &urls), Cow::Borrowed(_)));
        }
    }
}
