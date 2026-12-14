//! X archive data parser.
//!
//! Handles parsing the JavaScript-wrapped JSON format used in X data exports.
//! Files are formatted as: `window.YTD.<datatype>.part0 = [...]`

mod grailbird;
pub use grailbird::is_grailbird_data_file;

use crate::model::{
    Account, ArchiveInfo, Block, Bookmark, DirectMessage, DmArchive, DmConversation,
    DmGroupDetails, Follower, Following, GrokMessage, Like, Mute, NoteTweet, Profile, Tweet, TweetArchive,
    TweetMedia, TweetReference, TweetReferenceAuthor, TweetReferenceKind, TweetUrl, UserMention,
    VideoVariant, merge_media, merge_urls,
};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use tracing::{info, warn};
use walkdir::WalkDir;

// Prefer a live timeline, Community, or Circle copy when an export also includes an
// overlapping deleted record. The same discovery list drives archive checks.
const TWEET_STEMS: &[&str] = &[
    "tweets",
    "tweet",
    "community-tweet",
    "community_tweet",
    "twitter-circle-tweet",
    "deleted-tweets",
    "deleted-tweet",
];

const NOTE_TWEET_STEMS: &[&str] = &["note-tweet", "deleted-note-tweet"];
const DM_STEMS: &[&str] = &[
    "direct-messages",
    "direct-messages-group",
    "direct-message",
    "direct-message-group",
];

/// Parser for X archive data
pub struct ArchiveParser {
    archive_path: std::path::PathBuf,
    zip_media: Option<TweetMediaFiles>,
    manifest: std::sync::OnceLock<Value>,
    grailbird: std::sync::OnceLock<Option<grailbird::Grailbird>>,
}

const TWEET_MEDIA_DIRS: &[&str] = &[
    "tweets_media",
    "tweet_media",
    "community_tweet_media",
    "twitter_circle_tweet_media",
    "deleted_tweets_media",
];
const DM_MEDIA_DIRS: &[&str] = &["direct_messages_media", "direct_messages_group_media"];

/// Names of tweet and DM media files actually present in the archive. ZIP indexing
/// only needs its central directory to build this list, regardless of attachment size.
#[derive(Default)]
pub struct TweetMediaFiles {
    by_tweet: HashMap<String, Vec<String>>,
    by_dm: HashMap<String, Vec<String>>,
    by_group_dm: HashMap<String, Vec<String>>,
}

impl TweetMediaFiles {
    /// Register a regular file relative to the archive's data directory.
    pub fn register(&mut self, relative: &Path) {
        let Some(directory) = relative.parent().and_then(Path::to_str) else {
            return;
        };
        let inventory = if TWEET_MEDIA_DIRS.contains(&directory) {
            &mut self.by_tweet
        } else if directory == "direct_messages_media" {
            &mut self.by_dm
        } else if directory == "direct_messages_group_media" {
            &mut self.by_group_dm
        } else {
            return;
        };
        let Some(filename) = relative.file_name().and_then(|s| s.to_str()) else {
            return;
        };
        let Some((id, name)) = filename.split_once('-') else {
            return;
        };
        if id.is_empty() || name.is_empty() {
            return;
        }
        inventory
            .entry(id.to_owned())
            .or_default()
            .push(format!("data/{directory}/{filename}"));
    }

    fn from_directory(archive: &Path) -> Result<Self> {
        Self::from_directories(archive, TWEET_MEDIA_DIRS)
    }

    fn from_dm_directory(archive: &Path) -> Result<Self> {
        Self::from_directories(archive, DM_MEDIA_DIRS)
    }

    fn from_directories(archive: &Path, directories: &[&str]) -> Result<Self> {
        let mut files = Self::default();
        for dir in directories {
            let folder = archive.join("data").join(dir);
            let entries = match std::fs::read_dir(&folder) {
                Ok(entries) => entries,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    return Err(err).with_context(|| format!("Reading {}", folder.display()));
                }
            };
            for entry in entries {
                let entry = entry?;
                if entry.file_type()?.is_file() {
                    files.register(&Path::new(dir).join(entry.file_name()));
                }
            }
        }
        Ok(files)
    }

    fn resolve_dm(&self, message: &mut DirectMessage) {
        let inventory = if message.recipient_id == "group" {
            &self.by_group_dm
        } else {
            &self.by_dm
        };
        let Some(files) = inventory.get(&message.id) else {
            return;
        };
        for url in &message.media_urls {
            let Some(name) = url
                .split(['?', '#'])
                .next()
                .and_then(|url| url.rsplit('/').next())
            else {
                continue;
            };
            let expected = format!("{}-{name}", message.id);
            let mut matches = files
                .iter()
                .filter(|file| file.rsplit('/').next() == Some(&expected));
            if let Some(path) = matches.next()
                && matches.next().is_none()
            {
                message.media_paths.insert(url.clone(), path.clone());
            }
        }
    }

    fn resolve(&self, tweet: &mut Tweet) {
        self.resolve_media(&tweet.id, &mut tweet.media);
        for reference in &mut tweet.referenced_tweets {
            self.resolve_media(&reference.id, &mut reference.media);
        }
    }

    fn resolve_media(&self, tweet_id: &str, media: &mut [TweetMedia]) {
        let Some(files) = self.by_tweet.get(tweet_id) else {
            return;
        };
        let match_url = |url: &str| {
            let name = url.split(['?', '#']).next()?.rsplit('/').next()?;
            let expected = format!("{tweet_id}-{name}");
            let mut matches = files
                .iter()
                .filter(|file| file.rsplit('/').next() == Some(&expected));
            let path = matches.next()?;
            matches.next().is_none().then_some(path)
        };
        for media in &mut *media {
            let path = if matches!(media.media_type.as_str(), "video" | "animated_gif") {
                media
                    .video_variants
                    .iter()
                    .filter(|v| v.content_type == "video/mp4")
                    .filter_map(|v| Some((v.bitrate, match_url(&v.url)?)))
                    .max_by_key(|(bitrate, _)| *bitrate)
                    .map(|(_, path)| path)
            } else {
                match_url(&media.url)
            };
            media.local_path = path.cloned();
        }
        // Some archives use a different filename for the packaged MP4. Infer its
        // association only when the tweet and its archived files each have one video.
        let mut mp4s = files.iter().filter(|path| {
            Path::new(path)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
        });
        let Some(path) = mp4s.next() else { return };
        if mp4s.next().is_some() {
            return;
        }
        let mut videos = media
            .iter_mut()
            .filter(|m| matches!(m.media_type.as_str(), "video" | "animated_gif"));
        if let Some(media) = videos.next()
            && media.local_path.is_none()
            && videos.next().is_none()
        {
            media.local_path = Some(path.clone());
        }
    }
}

impl ArchiveParser {
    pub fn new(archive_path: impl AsRef<Path>) -> Self {
        Self {
            archive_path: archive_path.as_ref().to_path_buf(),
            zip_media: None,
            manifest: std::sync::OnceLock::new(),
            grailbird: std::sync::OnceLock::new(),
        }
    }

    /// Supply the media filenames from a ZIP whose JS records were staged separately.
    #[must_use]
    pub fn with_zip_media(mut self, files: TweetMediaFiles) -> Self {
        self.zip_media = Some(files);
        self
    }

    /// Parse the JavaScript file format and extract JSON
    #[allow(clippy::unused_self)]
    fn parse_js_file(&self, content: &str) -> Result<Value> {
        // Format: window.YTD.<type>.part<n> = [...]
        // Extract everything after the first '=' and trim whitespace/semicolon.
        let mut parts = content.splitn(2, '=');
        let _prefix = parts
            .next()
            .context("Invalid JS file format: missing prefix")?;
        let json_part = parts
            .next()
            .context("Invalid JS file format: no '=' found")?;

        let mut json_str = json_part.trim();
        if let Some(stripped) = json_str.strip_suffix(';') {
            json_str = stripped.trim_end();
        }

        serde_json::from_str(json_str).context("Failed to parse JSON from JS file")
    }

    /// Read and parse a JS data file
    fn read_data_file(&self, filename: &str) -> Result<Value> {
        let path = self.archive_path.join("data").join(filename);
        if !path.exists() {
            return Ok(Value::Array(vec![]));
        }
        let content = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        self.parse_js_file(&content)
    }

    /// Read and parse a required JS data file.
    fn read_required_data_file(&self, filename: &str) -> Result<Value> {
        let path = self.archive_path.join("data").join(filename);
        if !path.exists() {
            anyhow::bail!("Required archive file missing: {}", path.display());
        }
        let content = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        self.parse_js_file(&content)
    }

    /// Parse X's date format: "Fri Jan 09 15:12:21 +0000 2026"
    fn parse_x_date(date_str: &str) -> Option<DateTime<Utc>> {
        // X format: "Fri Jan 09 15:12:21 +0000 2026"
        DateTime::parse_from_str(date_str, "%a %b %d %H:%M:%S %z %Y")
            .ok()
            .map(|dt| dt.with_timezone(&Utc))
    }

    /// Parse ISO 8601 date format
    fn parse_iso_date(date_str: &str) -> Option<DateTime<Utc>> {
        DateTime::parse_from_rfc3339(date_str)
            .ok()
            .map(|dt| dt.with_timezone(&Utc))
    }

    fn grailbird(&self) -> Result<Option<&grailbird::Grailbird>> {
        if let Some(archive) = self.grailbird.get() {
            return Ok(archive.as_ref());
        }
        let archive = grailbird::Grailbird::read(self)?;
        Ok(self.grailbird.get_or_init(|| archive).as_ref())
    }

    /// Difference between the old payload total and the available monthly inventory.
    pub(crate) fn grailbird_tweet_shortfall(&self) -> Result<Option<(u64, u64)>> {
        Ok(self.grailbird()?.and_then(|archive| archive.shortfall))
    }

    /// Use one manifest snapshot for account identity and declared input files.
    fn manifest_data(&self) -> Result<&Value> {
        if let Some(data) = self.manifest.get() {
            return Ok(data);
        }
        let data = self.read_required_data_file("manifest.js")?;
        anyhow::ensure!(data.is_object(), "Invalid manifest format: expected JSON object");
        Ok(self.manifest.get_or_init(|| data))
    }

    /// Parse archive metadata from manifest.js.
    ///
    /// # Errors
    ///
    /// Returns an error if the manifest file cannot be read or parsed.
    pub fn parse_manifest(&self) -> Result<ArchiveInfo> {
        if let Some(archive) = self.grailbird()? {
            return Ok(archive.info.clone());
        }
        let data = self.manifest_data()?;
        let user_info = &data["userInfo"];
        let archive_info = &data["archiveInfo"];

        Ok(ArchiveInfo {
            account_id: user_info["accountId"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            username: user_info["userName"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            display_name: user_info["displayName"].as_str().map(String::from),
            archive_size_bytes: Self::parse_i64(&archive_info["sizeBytes"]).unwrap_or(0),
            generation_date: archive_info["generationDate"]
                .as_str()
                .and_then(Self::parse_iso_date)
                .unwrap_or_else(|| DateTime::<Utc>::from_timestamp(0, 0).unwrap_or_else(Utc::now)),
            is_partial: archive_info["isPartialArchive"].as_bool().unwrap_or(false),
        })
    }

    /// Parse timeline, Community, Circle, and deleted posts, including numbered parts.
    ///
    /// # Errors
    ///
    /// Returns an error if the tweets file cannot be read or parsed.
    pub fn parse_tweets(&self) -> Result<Vec<Tweet>> {
        Ok(self.parse_tweet_archive()?.tweets)
    }

    /// Keep unresolved previews so an incremental import can consult prior bodies.
    pub fn parse_tweet_archive(&self) -> Result<TweetArchive> {
        info!("Parsing tweets...");

        let mut tweets: Vec<Tweet> = Vec::new();
        let mut positions = HashMap::<String, usize>::new();
        let mut alternate_bodies: HashMap<usize, Vec<Tweet>> = HashMap::new();
        for tweet in self.parse_tweet_records()? {
            if let Some(&index) = positions.get(&tweet.id) {
                let primary = &mut tweets[index];
                if primary.full_text == tweet.full_text {
                    primary.merge_archived_metadata(tweet, None, None);
                } else if primary.created_at == tweet.created_at
                    && !primary.is_retweet
                    && !tweet.is_retweet
                    && !primary.full_text.starts_with("RT @")
                    && !tweet.full_text.starts_with("RT @")
                    && (Self::status_note_preview(primary).is_some()
                        || Self::status_note_preview(&tweet).is_some())
                {
                    alternate_bodies.entry(index).or_default().push(tweet);
                }
            } else {
                positions.insert(tweet.id.clone(), tweets.len());
                tweets.push(tweet);
            }
        }
        for (index, copies) in alternate_bodies {
            let primary = &mut tweets[index];
            if Self::status_note_preview(primary).is_some() {
                // Decide after seeing every part. Repeated copies of one complete
                // body corroborate it; two different completions are ambiguous.
                let mut matches = copies.iter().filter(|copy| {
                    Self::stored_body_extends_preview(primary, &copy.full_text, false)
                });
                let Some(complete) = matches.next() else { continue };
                if matches.any(|copy| copy.full_text != complete.full_text) {
                    continue;
                }
                primary.full_text.clone_from(&complete.full_text);
            }
            for mut copy in copies {
                if Self::stored_body_extends_preview(&copy, &primary.full_text, false) {
                    copy.full_text.clone_from(&primary.full_text);
                }
                primary.merge_archived_metadata(copy, None, None);
            }
        }
        let mut archive = TweetArchive {
            tweets,
            ..TweetArchive::default()
        };
        self.restore_note_tweet_text(&mut archive)?;
        if archive.tweets.iter().any(|tweet| {
            !tweet.media.is_empty()
                || tweet.referenced_tweets.iter().any(|reference| !reference.media.is_empty())
        }) {
            let directory_media;
            let files = match &self.zip_media {
                Some(files) => files,
                None => {
                    directory_media = TweetMediaFiles::from_directory(&self.archive_path)?;
                    &directory_media
                }
            };
            for tweet in &mut archive.tweets {
                files.resolve(tweet);
            }
        }
        info!("Parsed {} tweets", archive.tweets.len());
        Ok(archive)
    }

    /// Restore only unambiguous long-form bodies; never substitute a note ID for
    /// a status ID. Dates in the tweet export have second precision, so require
    /// the same UTC second AND the complete prefix before a truncation marker.
    /// Both sides of the match must be unique. Ordinary posts and retweets keep
    /// their original text. A confirmed Note may supplement the status's URL
    /// entities; its identity and other archived metadata remain unchanged.
    fn restore_note_tweet_text(&self, archive: &mut TweetArchive) -> Result<()> {
        let mut notes: HashMap<String, Vec<NoteTweet>> = HashMap::new();
        let mut invalid_records = 0;
        self.visit_parts(NOTE_TWEET_STEMS, |_, _, items| {
            for item in items {
                let Some(note) = Self::parse_note_tweet(item) else {
                    invalid_records += 1;
                    continue;
                };
                let variants = notes.entry(note.id.clone()).or_default();
                // Identical copies in overlapping parts are harmless. Keep
                // conflicting variants as candidates so their ambiguity cannot
                // accidentally make a different note look like a unique match.
                if let Some(copy) = variants.iter_mut().find(|copy| {
                    copy.created_at == note.created_at && copy.text == note.text
                }) {
                    copy.url_aliases.extend(note.url_aliases);
                    copy.url_aliases.sort_unstable();
                    copy.url_aliases.dedup();
                } else {
                    variants.push(note);
                }
            }
            Ok(())
        })?;
        let note_count = notes.len();
        let restored = Self::match_note_bodies(archive, &notes, &HashSet::new());
        archive.notes = notes;
        let unmatched = note_count - restored;
        if unmatched > 0 || invalid_records > 0 {
            warn!(restored, unmatched, invalid_records,
                "Some long-form notes could not be uniquely matched within this archive");
        }
        Ok(())
    }

    pub(crate) fn match_note_bodies(
        archive: &mut TweetArchive,
        notes: &HashMap<String, Vec<NoteTweet>>,
        blocked: &HashSet<String>,
    ) -> usize {
        let tweets = &mut archive.tweets;
        archive.unresolved_previews = tweets
            .iter()
            .enumerate()
            .filter_map(|(index, tweet)| Self::status_note_preview(tweet).map(|_| index))
            .collect();
        if notes.is_empty() {
            return 0;
        }
        let notes: Vec<_> = notes
            .values()
            .flat_map(|variants| variants.iter().map(move |note| (note, variants.len() == 1 && !blocked.contains(&note.id))))
            .collect();
        let mut matches = vec![Vec::new(); tweets.len()];
        let mut note_matches = vec![0; notes.len()];

        let mut tweets_by_second: HashMap<i64, Vec<(usize, &str)>> = HashMap::new();
        for &index in &archive.unresolved_previews {
            let tweet = &tweets[index];
            if let Some(prefix) = Self::note_tweet_prefix(&tweet.full_text, &tweet.urls) {
                tweets_by_second
                    .entry(tweet.created_at.timestamp())
                    .or_default()
                    .push((index, prefix));
            }
        }
        for (note_index, (note, _)) in notes.iter().enumerate() {
            if let Some(candidates) = tweets_by_second.get(&note.created_at.timestamp()) {
                for &(tweet_index, prefix) in candidates {
                    let tweet = &tweets[tweet_index];
                    let matches_body = |authored| {
                        Self::match_note_preview(authored, &tweet.urls, &note.text, &note.url_aliases)
                    };
                    let matched = matches_body(prefix).map(|certain| (0, certain)).or_else(|| {
                        let recipients = Self::reply_recipients(tweet, prefix)?;
                        let authored = &prefix[recipients.len()..];
                        matches_body(authored).map(|certain| (recipients.len(), certain))
                    });
                    if let Some((recipient_bytes, certain)) = matched {
                        matches[tweet_index].push((note_index, recipient_bytes, certain));
                        note_matches[note_index] += 1;
                    }
                }
            }
        }

        // A supplied note, even an ambiguous one, takes precedence over history.
        archive
            .unresolved_previews
            .retain(|&index| matches[index].is_empty());
        for (index, (tweet, candidates)) in tweets.iter_mut().zip(matches).enumerate() {
            if let [(note_index, recipient_bytes, true)] = candidates.as_slice()
                && note_matches[*note_index] == 1
                && notes[*note_index].1
            {
                let note = notes[*note_index].0;
                let mut restored = tweet.full_text[..*recipient_bytes].to_owned();
                restored.push_str(&note.text);
                archive.original_previews.insert(index, std::mem::replace(&mut tweet.full_text, restored));
                archive.original_urls.insert(index, tweet.urls.clone());
                Self::enrich_note_urls(tweet, note);
                archive.matched_note_statuses.insert(note.id.clone(), index);
                archive.confirmed_notes.push(index);
            }
        }
        archive.confirmed_notes.len()
    }

    /// Keep Note destinations searchable without promoting conflicting alias evidence.
    /// The caller records the status's original URLs before adding derived metadata.
    fn enrich_note_urls(tweet: &mut Tweet, note: &NoteTweet) {
        let mut aliases = std::collections::BTreeMap::new();
        for (short, expanded) in &note.url_aliases {
            aliases
                .entry(short.as_str())
                .and_modify(|known| {
                    if *known != Some(expanded.as_str()) {
                        *known = None;
                    }
                })
                .or_insert(Some(expanded.as_str()));
        }
        for (short, expanded) in aliases {
            let Some(expanded) = expanded.filter(|value| !value.trim().is_empty()) else {
                continue;
            };
            if short.is_empty()
                || tweet.urls.iter().any(|url| {
                    url.url == short
                        && url.expanded_url.as_deref().is_some_and(|known| {
                            !known.is_empty() && known != expanded
                        })
                })
            {
                continue;
            }
            let mut present = false;
            for url in tweet.urls.iter_mut().filter(|url| url.url == short) {
                present = true;
                if url.expanded_url.as_deref().is_none_or(str::is_empty) {
                    url.expanded_url = Some(expanded.to_owned());
                }
            }
            if !present {
                tweet.urls.push(TweetUrl {
                    url: short.to_owned(),
                    expanded_url: Some(expanded.to_owned()),
                    display_url: None,
                });
            }
        }
    }

    pub(crate) fn status_note_preview(tweet: &Tweet) -> Option<&str> {
        if tweet.is_retweet || tweet.full_text.starts_with("RT @") {
            return None;
        }
        Self::note_tweet_prefix(&tweet.full_text, &tweet.urls)
    }

    pub(crate) fn stored_body_extends_preview(tweet: &Tweet, body: &str, confirmed: bool) -> bool {
        // Prior to schema v10 a stored body has no provenance. Only an unmarked
        // body is evidence of a longer post. A confirmed Note can itself end in an ellipsis.
        (confirmed || Self::note_tweet_prefix(body, &tweet.urls).is_none())
            && Self::status_note_preview(tweet)
                .is_some_and(|prefix| Self::match_note_preview(prefix, &tweet.urls, body, &[]) == Some(true))
    }

    fn parse_note_tweet(item: &Value) -> Option<NoteTweet> {
        let note = &item["noteTweet"];
        Some(NoteTweet {
            id: note["noteTweetId"]
                .as_str()
                .filter(|id| !id.is_empty())?
                .to_owned(),
            created_at: note["createdAt"].as_str().and_then(Self::parse_iso_date)?,
            url_aliases: Self::as_array_or_empty(&note["core"]["urls"])
                .iter()
                .filter_map(|url| Some((
                    url["shortUrl"].as_str()?.to_owned(), url["expandedUrl"].as_str()?.to_owned(),
                )))
                .collect(),
            text: note["core"]["text"]
                .as_str()
                .filter(|text| !text.is_empty())?
                .to_owned(),
        })
    }

    /// Return the exact visible prefix that X added to a reply when the Note's
    /// own body omits its recipients. ASCII handles and spaces have identical
    /// byte, code point and UTF-16 offsets. Reject missing or conflicting ranges.
    pub(crate) fn reply_recipients<'a>(tweet: &Tweet, text: &'a str) -> Option<&'a str> {
        tweet.in_reply_to_status_id.as_deref().filter(|id| !id.is_empty())?;
        let mut start = 0;
        while let Some(rest) = text.get(start..)?.strip_prefix('@') {
            let (handle, _) = rest.split_once(' ')?;
            if handle.is_empty() || !handle.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return None;
            }
            let end = start + 1 + handle.len();
            let span = [u32::try_from(start).ok()?, u32::try_from(end).ok()?];
            let mut mentions = tweet.user_mentions.iter().filter(|m| m.indices == Some(span));
            let mention = mentions.next()?;
            if !handle.eq_ignore_ascii_case(&mention.screen_name)
                || mentions.any(|other| other.id != mention.id || !handle.eq_ignore_ascii_case(&other.screen_name))
            {
                return None;
            }
            if start == 0 {
                let user = tweet.in_reply_to_user_id.as_deref().filter(|id| !id.is_empty());
                let name = tweet.in_reply_to_screen_name.as_deref().filter(|name| !name.is_empty());
                if (user.is_none() && name.is_none()) || user.is_some_and(|id| id != mention.id)
                    || name.is_some_and(|name| !handle.eq_ignore_ascii_case(name))
                {
                    return None;
                }
            }
            start = end + 1;
        }
        (start > 0 && !text[start..].trim().is_empty()).then_some(&text[..start])
    }

    /// A single link can follow the ellipsis. For multiple appended links,
    /// require a complete list of shortened URLs corroborated by this status.
    fn note_tweet_prefix<'a>(text: &'a str, urls: &[TweetUrl]) -> Option<&'a str> {
        let text = text.trim_end();
        let prefix = text.strip_suffix('…').or_else(|| {
            let (preview, url) = text.rsplit_once(char::is_whitespace)?;
            if url.starts_with("https://") || url.starts_with("http://") {
                preview.trim_end().strip_suffix('…')
            } else {
                None
            }
        }).or_else(|| {
            let (preview, suffix) = text.rsplit_once('…')?;
            let mut links = suffix.split_whitespace();
            if !suffix.starts_with(char::is_whitespace) || links.clone().nth(1).is_none() {
                return None;
            }
            links.all(|link| {
                let token = link.strip_prefix("https://t.co/").or_else(|| link.strip_prefix("http://t.co/"));
                token.is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric()))
                    && urls.iter().any(|entity| entity.url == link)
            }).then_some(preview)
        })?;
        (!prefix.trim().is_empty()).then_some(prefix)
    }

    /// Compare the entire preview, allowing the status export's HTML escapes
    /// and shortened URLs to represent literal text in the note export.
    /// A possible match with conflicting URL evidence participates in ambiguity
    /// checks, but cannot supply a body, even if it is the sole candidate.
    fn match_note_preview(
        prefix: &str, urls: &[TweetUrl], body: &str, note_aliases: &[(String, String)],
    ) -> Option<bool> {
        static TOKENS: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new(r"&(?:amp|lt|gt);|https?://t\.co/[A-Za-z0-9]+")
                .expect("valid preview token regex")
        });
        let mut remaining = body;
        let mut offset = 0;
        let mut certain = true;
        for token in TOKENS.find_iter(prefix) {
            let after_literal = remaining.strip_prefix(&prefix[offset..token.start()])?;
            offset = token.end();
            let raw = token.as_str();
            let equivalent = match raw {
                literal if after_literal.starts_with(literal) && (!literal.starts_with("http")
                    || !after_literal.as_bytes().get(literal.len()).is_some_and(u8::is_ascii_alphanumeric))
                    => literal,
                "&amp;" => "&",
                "&lt;" => "<",
                "&gt;" => ">",
                short_url => {
                    let mut expansions = urls
                        .iter()
                        .filter(|url| url.url == short_url)
                        .filter_map(|url| url.expanded_url.as_deref());
                    let expanded = expansions.next()?;
                    if !(expanded.starts_with("https://") || expanded.starts_with("http://"))
                        || expansions.any(|other| other != expanded)
                    {
                        return None;
                    }
                    if after_literal.starts_with(expanded) {
                        expanded
                    } else {
                        // Only use the complete token at this position. Short
                        // links from different exports can share a prefix.
                        let alias = TOKENS.find(after_literal)
                            .filter(|token| token.start() == 0 && token.as_str().starts_with("http"))?
                            .as_str();
                        let mut corroborated = false;
                        for (_, target) in note_aliases.iter().filter(|(short, _)| short == alias) {
                            if target == expanded {
                                corroborated = true;
                            } else {
                                certain = false;
                            }
                        }
                        if !corroborated {
                            return None;
                        }
                        alias
                    }
                }
            };
            let tail = after_literal.strip_prefix(equivalent)?;
            // If the preview ends at this shortened link, do not mistake a
            // longer URL with the same initial path for the archived URL.
            if offset == prefix.len() && raw.starts_with("http") {
                let after_punctuation =
                    tail.trim_start_matches(['.', ',', '!', '?', ')', ']', ':', ';']);
                if !after_punctuation.is_empty()
                    && !after_punctuation.starts_with(char::is_whitespace)
                {
                    return None;
                }
            }
            remaining = tail;
        }
        remaining
            .strip_prefix(&prefix[offset..])
            .filter(|tail| !tail.is_empty())
            .map(|_| certain)
    }

    /// Retain overlapping records so archive diagnostics can detect duplicate IDs.
    pub(crate) fn parse_tweet_records(&self) -> Result<Vec<Tweet>> {
        let legacy = self.grailbird()?.is_some();
        self.parse_records(TWEET_STEMS, |item| {
            let tweet = if legacy {
                item
            } else {
                item.get("tweet")
                    .or_else(|| item.get("communityTweet"))
                    .filter(|value| value.is_object())
                    .context("Expected a tweet or communityTweet object")?
            };
            let id = Self::status_id(tweet, "id_str", "id")
                .filter(|id| !id.trim().is_empty())
                .context("Missing or invalid tweet identifier in 'id_str' or 'id'")?;
            let timestamp = Self::required_string(tweet, "created_at")?;
            let created_at = if legacy {
                grailbird::parse_date(timestamp)
            } else {
                Self::parse_x_date(timestamp)
            }.context("Invalid X timestamp in 'created_at'")?;
            let text_field = if legacy && tweet.get("full_text").is_none() { "text" } else { "full_text" };
            let full_text = Self::required_string(tweet, text_field)?;
            Ok(Tweet {
                id,
                created_at,
                full_text: full_text.to_string(),
                source: tweet["source"].as_str().map(|s| {
                    // Extract text from HTML anchor tag
                    s.split('>')
                        .nth(1)
                        .and_then(|s| s.split('<').next())
                        .unwrap_or(s)
                        .to_string()
                }),
                favorite_count: Self::parse_i64(&tweet["favorite_count"]).unwrap_or(0),
                retweet_count: Self::parse_i64(&tweet["retweet_count"]).unwrap_or(0),
                lang: tweet["lang"].as_str().map(String::from),
                in_reply_to_status_id: Self::status_id(
                    tweet,
                    "in_reply_to_status_id_str",
                    "in_reply_to_status_id",
                ),
                in_reply_to_user_id: Self::status_id(
                    tweet,
                    "in_reply_to_user_id_str",
                    "in_reply_to_user_id",
                ),
                in_reply_to_screen_name: tweet["in_reply_to_screen_name"]
                    .as_str()
                    .map(String::from),
                is_retweet: Self::is_archived_retweet(tweet, full_text),
                hashtags: Self::parse_hashtags(&tweet["entities"]["hashtags"]),
                user_mentions: Self::parse_user_mentions(&tweet["entities"]["user_mentions"]),
                urls: Self::parse_status_urls(tweet),
                media: Self::parse_tweet_media(tweet),
                referenced_tweets: Self::parse_tweet_references(tweet),
            })
        })
    }

    /// Retain the two relevant identities without recursively parsing status
    /// trees. A retweet can carry the quoted post inside its original status.
    fn parse_tweet_references(tweet: &Value) -> Vec<TweetReference> {
        let mut references = Vec::with_capacity(2);
        let own_id = Self::status_id(tweet, "id_str", "id");
        let retweeted = &tweet["retweeted_status"];
        if let Some(reference) = Self::parse_tweet_reference(
            TweetReferenceKind::Retweet,
            retweeted,
            Self::status_id(tweet, "retweeted_status_id_str", "retweeted_status_id"),
        ).filter(|reference| Some(&reference.id) != own_id.as_ref()) {
            references.push(reference);
        }
        let mut quoted = Self::parse_tweet_reference(
            TweetReferenceKind::Quote,
            &tweet["quoted_status"],
            Self::status_id(tweet, "quoted_status_id_str", "quoted_status_id"),
        );
        // Some exports put the quote's pointer on the outer retweet and its
        // complete body on the original status. Merge only agreeing identities
        // and revisions, keeping explicit top-level fields authoritative.
        if references.first().is_some_and(|reference| {
            Self::status_id(retweeted, "id_str", "id").as_deref() == Some(reference.id.as_str())
        }) && let Some(nested) = Self::parse_tweet_reference(
                TweetReferenceKind::Quote,
                &retweeted["quoted_status"],
                Self::status_id(retweeted, "quoted_status_id_str", "quoted_status_id"),
            )
        {
            if let Some(known) = &mut quoted {
                known.merge_archived_metadata(nested);
            } else {
                quoted = Some(nested);
            }
        }
        if let Some(reference) = quoted {
            references.push(reference);
        }
        if let Some(own_id) = own_id {
            references.retain(|reference| reference.id != own_id);
        }
        references
    }

    fn parse_tweet_reference(
        kind: TweetReferenceKind,
        status: &Value,
        declared_id: Option<String>,
    ) -> Option<TweetReference> {
        let nested_id = Self::status_id(status, "id_str", "id")
            .filter(|id| !id.trim().is_empty());
        let declared_id = declared_id.filter(|id| !id.trim().is_empty());
        let conflicting_id = declared_id.as_ref().zip(nested_id.as_ref())
            .is_some_and(|(declared, nested)| declared != nested);
        let id = declared_id.or(nested_id)?;
        // Preserve an explicit target even if the expanded object disagrees or
        // is unavailable. Never attach the other status's body to that target.
        let status = if conflicting_id { &Value::Null } else { status };
        let content = if status["extended_tweet"]["full_text"].is_string() {
            &status["extended_tweet"]
        } else {
            status
        };
        let user = &status["user"];
        let author = TweetReferenceAuthor {
            id: Self::status_id(user, "id_str", "id").filter(|id| !id.trim().is_empty()),
            screen_name: user["screen_name"].as_str().filter(|value| !value.is_empty()).map(str::to_owned),
            name: user["name"].as_str().filter(|value| !value.is_empty()).map(str::to_owned),
        };
        let mut urls = Self::parse_status_urls(content);
        let mut media = Self::parse_tweet_media(content);
        if !std::ptr::eq(content, status) {
            merge_urls(&mut urls, Self::parse_status_urls(status));
            merge_media(&mut media, Self::parse_tweet_media(status));
        }
        Some(TweetReference {
            kind,
            id,
            full_text: content["full_text"].as_str().or_else(|| content["text"].as_str()).map(str::to_owned),
            created_at: status["created_at"].as_str().and_then(|value| {
                grailbird::parse_date(value).or_else(|| Self::parse_iso_date(value))
            }),
            author: (author.id.is_some() || author.screen_name.is_some() || author.name.is_some())
                .then_some(author),
            urls,
            media,
        })
    }

    fn is_archived_retweet(tweet: &Value, text: &str) -> bool {
        // `retweeted` is the viewing account's action, not the status type.
        // Prefer structural status objects; modern exports may instead flatten
        // a retweet to "RT @handle: ...". Null/scalar fields are not status objects.
        if tweet["retweeted_status"].is_object()
            || Self::status_id(tweet, "retweeted_status_id_str", "retweeted_status_id")
                .is_some_and(|id| !id.trim().is_empty())
        {
            return true;
        }
        if tweet["quoted_status"].is_object()
            || Self::status_id(tweet, "quoted_status_id_str", "quoted_status_id")
                .is_some_and(|id| !id.trim().is_empty())
        {
            return false;
        }
        let Some((handle, body)) = text
            .strip_prefix("RT @")
            .and_then(|rest| rest.split_once(": "))
        else {
            return false;
        };
        (1..=15).contains(&handle.len())
            && handle
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
            && !body.trim().is_empty()
    }

    // Prefer the exported string ID. Some records carry only the unsuffixed
    // field, either a string or a JSON integer larger than 2^53.
    fn status_id(tweet: &Value, string_key: &str, alternate_key: &str) -> Option<String> {
        match tweet.get(string_key) {
            None | Some(Value::Null) => {
                let value = tweet.get(alternate_key)?;
                value
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| value.as_u64().map(|id| id.to_string()))
            }
            Some(value) => value.as_str().map(str::to_owned),
        }
    }

    fn parse_hashtags(value: &Value) -> Vec<String> {
        Self::as_array_or_empty(value)
            .iter()
            .filter_map(|h| h["text"].as_str().map(String::from))
            .collect()
    }

    fn parse_user_mentions(value: &Value) -> Vec<UserMention> {
        Self::as_array_or_empty(value)
            .iter()
            .filter_map(|m| {
                Some(UserMention {
                    id: Self::status_id(m, "id_str", "id").filter(|id| !id.trim().is_empty())?,
                    screen_name: m["screen_name"].as_str()?.to_string(),
                    name: m["name"].as_str().map(String::from),
                    indices: m["indices"].as_array().and_then(|range| {
                        let [start, end] = range.as_slice() else { return None };
                        Some([u32::try_from(Self::parse_i64(start)?).ok()?,
                              u32::try_from(Self::parse_i64(end)?).ok()?])
                    }),
                })
            })
            .collect()
    }

    fn parse_status_urls(tweet: &Value) -> Vec<TweetUrl> {
        let mut urls = Self::parse_urls(&tweet["entities"]["urls"]);
        // Attachment permalinks can appear only in the media entities. Keep
        // their t.co links alongside ordinary links across database reimports.
        for group in ["entities", "extended_entities"] {
            for url in Self::parse_urls(&tweet[group]["media"]) {
                if !urls.iter().any(|known| known.url == url.url) {
                    urls.push(url);
                }
            }
        }
        urls
    }

    fn parse_urls(value: &Value) -> Vec<TweetUrl> {
        Self::as_array_or_empty(value)
            .iter()
            .filter_map(|u| {
                Some(TweetUrl {
                    url: u["url"].as_str()?.to_string(),
                    expanded_url: u["expanded_url"].as_str().map(String::from),
                    display_url: u["display_url"].as_str().map(String::from),
                })
            })
            .collect()
    }

    fn parse_tweet_media(tweet: &Value) -> Vec<TweetMedia> {
        let mut media = Self::parse_media(&tweet["extended_entities"]["media"]);
        let basic = Self::parse_media(&tweet["entities"]["media"]);
        if media.is_empty() {
            return basic;
        }
        // The basic list often contains just a photo preview of the first video.
        // Keep the extended media type and ordering when the IDs overlap.
        for attachment in basic {
            if let Some(existing) = media.iter_mut().find(|m| m.id == attachment.id) {
                if existing.alt_text.is_none() {
                    existing.alt_text = attachment.alt_text;
                }
                if existing.video_variants.is_empty() {
                    existing.video_variants = attachment.video_variants;
                }
            } else {
                media.push(attachment);
            }
        }
        media
    }

    fn parse_media(value: &Value) -> Vec<TweetMedia> {
        Self::as_array_or_empty(value)
            .iter()
            .filter_map(|m| {
                Some(TweetMedia {
                    id: Self::status_id(m, "id_str", "id").filter(|id| !id.trim().is_empty())?,
                    media_type: m["type"].as_str().unwrap_or("photo").to_string(),
                    url: m["media_url_https"]
                        .as_str()
                        .or_else(|| m["media_url"].as_str())?
                        .to_string(),
                    local_path: None,
                    alt_text: m["ext_alt_text"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned),
                    video_variants: Self::as_array_or_empty(&m["video_info"]["variants"])
                        .iter()
                        .filter_map(|v| {
                            Some(VideoVariant {
                                url: v["url"].as_str().filter(|url| !url.is_empty())?.to_owned(),
                                content_type: v["content_type"]
                                    .as_str()
                                    .filter(|kind| !kind.is_empty())?
                                    .to_owned(),
                                bitrate: Self::parse_i64(&v["bitrate"])
                                    .and_then(|rate| u64::try_from(rate).ok()),
                            })
                        })
                        .collect(),
                })
            })
            .collect()
    }

    fn as_array_or_empty(value: &Value) -> &[Value] {
        value.as_array().map_or(&[], |items| items.as_slice())
    }

    fn parse_i64(value: &Value) -> Option<i64> {
        if let Some(n) = value.as_i64() {
            return Some(n);
        }
        value.as_str().and_then(|s| s.parse().ok())
    }

    fn required_string<'a>(value: &'a Value, field: &str) -> Result<&'a str> {
        value[field]
            .as_str()
            .with_context(|| format!("Missing or invalid string field '{field}'"))
    }

    fn required_id<'a>(value: &'a Value, field: &str) -> Result<&'a str> {
        let id = Self::required_string(value, field)?;
        anyhow::ensure!(!id.trim().is_empty(), "Empty identifier in '{field}'");
        Ok(id)
    }

    fn optional_string<'a>(value: &'a Value, field: &str) -> Result<Option<&'a str>> {
        match value.get(field) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(text)) => Ok(Some(text)),
            _ => anyhow::bail!("Invalid string field '{field}'"),
        }
    }

    /// Parse all likes from like.js or likes.js.
    ///
    /// # Errors
    ///
    /// Returns an error if the likes file cannot be read or parsed.
    pub fn parse_likes(&self) -> Result<Vec<Like>> {
        info!("Parsing likes...");

        let records = self.parse_records(&["like", "likes"], |item| {
            let like = &item["like"];
            Ok(Like {
                tweet_id: Self::required_id(like, "tweetId")?.to_string(),
                full_text: Self::optional_string(like, "fullText")?.map(String::from),
                expanded_url: like["expandedUrl"].as_str().map(String::from),
            })
        })?;
        let mut likes: Vec<Like> = Vec::new();
        let mut positions = HashMap::new();
        for like in records {
            match positions.entry(like.tweet_id.clone()) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(likes.len());
                    likes.push(like);
                }
                std::collections::hash_map::Entry::Occupied(entry) => {
                    let existing = &mut likes[*entry.get()];
                    // Preserve first-seen order and each first nonempty field.
                    // An ID-only copy must not hide text present in another part.
                    for (stored, incoming) in [
                        (&mut existing.full_text, like.full_text),
                        (&mut existing.expanded_url, like.expanded_url),
                    ] {
                        if stored.as_deref().is_none_or(str::is_empty)
                            && incoming.as_deref().is_some_and(|value| !value.is_empty())
                        {
                            *stored = incoming;
                        }
                    }
                }
            }
        }

        info!("Parsed {} likes", likes.len());
        Ok(likes)
    }

    /// Parse direct and group conversations from all archived DM parts.
    ///
    /// # Errors
    ///
    /// Returns an error if the direct messages file cannot be read or parsed.
    pub fn parse_direct_messages(&self) -> Result<Vec<DmConversation>> {
        Ok(self.parse_dm_archive()?.conversations)
    }

    /// Parse message bodies and observed group names and participants in one pass.
    pub fn parse_dm_archive(&self) -> Result<DmArchive> {
        info!("Parsing direct messages...");

        let mut parsed: Vec<DirectMessage> = Vec::new();
        let mut groups = std::collections::BTreeMap::<String, DmGroupDetails>::new();
        let mut positions: HashMap<String, usize> = HashMap::new();
        let mut invalid_messages = Vec::new();

        self.visit_parts(
            DM_STEMS,
            |path, offset, items| {
                for (index, item) in items.iter().enumerate() {
                    let record_index = offset + index;
                    let conv = &item["dmConversation"];
                    let conversation_id =
                        Self::required_id(conv, "conversationId").with_context(|| {
                            format!("Invalid DM conversation at record {}", record_index + 1)
                        })?;
                    let messages = conv["messages"].as_array().with_context(|| {
                        format!(
                            "Expected messages array in DM conversation at record {}",
                            record_index + 1
                        )
                    })?;
                    for (message_index, message) in messages.iter().enumerate() {
                        let context = || {
                            format!(
                                "Invalid DM message {} at record {} in {}",
                                message_index + 1,
                                record_index + 1,
                                path.display()
                            )
                        };
                        anyhow::ensure!(
                            message.is_object(),
                            "{}: expected an event object",
                            context()
                        );
                        let Some(mc) = message
                            .get("messageCreate")
                            .or_else(|| message.get("welcomeMessageCreate"))
                        else {
                            if let Some(details) = Self::parse_dm_group_event(message) {
                                groups
                                    .entry(conversation_id.to_string())
                                    .or_default()
                                    .merge(details);
                            }
                            continue;
                        };
                        let id = Self::required_id(mc, "id")
                            .with_context(context)?
                            .to_string();
                        match Self::parse_direct_message(mc, &id, conversation_id) {
                            Ok(dm) => {
                                if let Some(&index) = positions.get(&id) {
                                    parsed[index].merge_archived_record(dm);
                                } else {
                                    positions.insert(id, parsed.len());
                                    parsed.push(dm);
                                }
                            }
                            Err(error) => invalid_messages.push((id, error.context(context()))),
                        }
                    }
                }
                Ok(())
            },
        )?;

        // Overlapping export parts can contain an incomplete copy followed by
        // a complete record. Only that exact, recoverable identity may be skipped.
        for (id, error) in invalid_messages {
            if !positions.contains_key(&id) {
                return Err(error);
            }
        }

        let directory_media;
        let media = if let Some(files) = &self.zip_media {
            files
        } else {
            directory_media = TweetMediaFiles::from_dm_directory(&self.archive_path)?;
            &directory_media
        };
        for message in &mut parsed {
            media.resolve_dm(message);
        }

        // Membership or rename events can be the only records for a room.
        let mut conversations: HashMap<_, Vec<_>> =
            groups.keys().cloned().map(|id| (id, Vec::new())).collect();
        for message in parsed {
            conversations
                .entry(message.conversation_id.clone())
                .or_default()
                .push(message);
        }
        let mut output: Vec<DmConversation> = conversations
            .into_iter()
            .map(|(conversation_id, mut messages)| {
                messages.sort_by_key(|m| m.created_at);
                DmConversation {
                    conversation_id,
                    messages,
                }
            })
            .collect();

        output.sort_by(|a, b| a.conversation_id.cmp(&b.conversation_id));

        let total_messages: usize = output.iter().map(|c| c.messages.len()).sum();
        info!(
            "Parsed {} DM conversations with {} total messages",
            output.len(),
            total_messages
        );
        Ok(DmArchive {
            conversations: output,
            groups,
        })
    }

    fn parse_dm_group_event(message: &Value) -> Option<DmGroupDetails> {
        let mut details = DmGroupDetails::default();
        let (event, members_field) = if let Some(rename) = message.get("conversationNameUpdate") {
            details.latest_name = rename["createdAt"]
                .as_str()
                .and_then(Self::parse_iso_date)
                .zip(rename["name"].as_str().map(str::to_owned));
            (rename, None)
        } else if let Some(join) = message.get("joinConversation") {
            (join, Some("participantsSnapshot"))
        } else {
            let event = message
                .get("participantsJoin")
                .or_else(|| message.get("participantsLeave"))?;
            (event, Some("userIds"))
        };
        if let Some(members_field) = members_field {
            details.participant_ids.extend(
                Self::as_array_or_empty(&event[members_field])
                    .iter()
                    .filter_map(Value::as_str)
                    .filter(|id| !id.is_empty())
                    .map(str::to_owned),
            );
        }
        if let Some(actor) = event["initiatingUserId"]
            .as_str()
            .filter(|id| !id.is_empty())
        {
            details.participant_ids.insert(actor.to_owned());
        }
        (details.latest_name.is_some() || !details.participant_ids.is_empty()).then_some(details)
    }

    fn parse_direct_message(
        message: &Value,
        id: &str,
        conversation_id: &str,
    ) -> Result<DirectMessage> {
        Ok(DirectMessage {
            id: id.to_string(),
            conversation_id: conversation_id.to_string(),
            sender_id: Self::required_id(message, "senderId")?.to_string(),
            // Group events omit the recipient or use "0" in its place.
            recipient_id: Self::optional_string(message, "recipientId")?
                .filter(|id| *id != "0")
                .unwrap_or("group")
                .to_string(),
            text: Self::required_string(message, "text")?.to_string(),
            created_at: Self::parse_iso_date(Self::required_string(message, "createdAt")?)
                .context("Invalid ISO timestamp in 'createdAt'")?,
            urls: Self::parse_dm_urls(&message["urls"]),
            media_urls: Self::as_array_or_empty(&message["mediaUrls"])
                .iter()
                .filter_map(|url| url.as_str().map(String::from))
                .collect(),
            media_paths: std::collections::BTreeMap::new(),
        })
    }

    fn parse_dm_urls(value: &Value) -> Vec<TweetUrl> {
        Self::as_array_or_empty(value)
            .iter()
            .filter_map(|u| {
                Some(TweetUrl {
                    url: u["url"].as_str()?.to_string(),
                    expanded_url: u["expanded"].as_str().map(String::from),
                    display_url: u["display"].as_str().map(String::from),
                })
            })
            .collect()
    }

    /// Parse followers from follower.js.
    ///
    /// # Errors
    ///
    /// Returns an error if the followers file cannot be read or parsed.
    pub fn parse_followers(&self) -> Result<Vec<Follower>> {
        info!("Parsing follower.js...");
        let mut followers = self.parse_records(&["follower"], |item| {
            let f = &item["follower"];
            Ok(Follower {
                account_id: Self::required_id(f, "accountId")?.to_string(),
                user_link: Self::optional_string(f, "userLink")?.map(String::from),
            })
        })?;
        let mut seen = HashSet::new();
        followers.retain(|f| seen.insert(f.account_id.clone()));

        info!("Parsed {} followers", followers.len());
        Ok(followers)
    }

    /// Parse following from following.js.
    ///
    /// # Errors
    ///
    /// Returns an error if the following file cannot be read or parsed.
    pub fn parse_following(&self) -> Result<Vec<Following>> {
        info!("Parsing following.js...");
        let mut following = self.parse_records(&["following"], |item| {
            let f = &item["following"];
            Ok(Following {
                account_id: Self::required_id(f, "accountId")?.to_string(),
                user_link: Self::optional_string(f, "userLink")?.map(String::from),
            })
        })?;
        let mut seen = HashSet::new();
        following.retain(|f| seen.insert(f.account_id.clone()));

        info!("Parsed {} following", following.len());
        Ok(following)
    }

    /// Parse blocks from block.js.
    ///
    /// # Errors
    ///
    /// Returns an error if the blocks file cannot be read or parsed.
    pub fn parse_blocks(&self) -> Result<Vec<Block>> {
        info!("Parsing block.js...");
        let mut blocks = self.parse_records(&["block"], |item| {
            let b = &item["blocking"];
            Ok(Block {
                account_id: Self::required_id(b, "accountId")?.to_string(),
                user_link: Self::optional_string(b, "userLink")?.map(String::from),
            })
        })?;
        let mut seen = HashSet::new();
        blocks.retain(|b| seen.insert(b.account_id.clone()));

        info!("Parsed {} blocks", blocks.len());
        Ok(blocks)
    }

    /// Parse mutes from mute.js.
    ///
    /// # Errors
    ///
    /// Returns an error if the mutes file cannot be read or parsed.
    pub fn parse_mutes(&self) -> Result<Vec<Mute>> {
        info!("Parsing mute.js...");
        let mut mutes = self.parse_records(&["mute"], |item| {
            let m = &item["muting"];
            Ok(Mute {
                account_id: Self::required_id(m, "accountId")?.to_string(),
                user_link: Self::optional_string(m, "userLink")?.map(String::from),
            })
        })?;
        let mut seen = HashSet::new();
        mutes.retain(|m| seen.insert(m.account_id.clone()));

        info!("Parsed {} mutes", mutes.len());
        Ok(mutes)
    }

    /// Parse account info from account.js.
    ///
    /// # Errors
    ///
    /// Returns an error if the account file cannot be read or parsed.
    pub fn parse_account(&self) -> Result<Option<Account>> {
        if let Some(archive) = self.grailbird()? {
            return Ok(Some(archive.account.clone()));
        }
        info!("Parsing account.js...");
        let data = self.read_data_file("account.js")?;

        let account = data.as_array().and_then(|arr| arr.first()).map(|item| {
            let a = &item["account"];
            Account {
                account_id: a["accountId"].as_str().unwrap_or_default().to_string(),
                username: a["username"].as_str().unwrap_or_default().to_string(),
                display_name: a["accountDisplayName"].as_str().map(String::from),
                email: a["email"].as_str().map(String::from),
                created_at: a["createdAt"].as_str().and_then(Self::parse_iso_date),
                created_via: a["createdVia"].as_str().map(String::from),
            }
        });

        Ok(account)
    }

    /// Parse profile info from profile.js.
    ///
    /// # Errors
    ///
    /// Returns an error if the profile file cannot be read or parsed.
    pub fn parse_profile(&self) -> Result<Option<Profile>> {
        if let Some(archive) = self.grailbird()? {
            return Ok(Some(archive.profile.clone()));
        }
        info!("Parsing profile.js...");
        let data = self.read_data_file("profile.js")?;

        let profile = data.as_array().and_then(|arr| arr.first()).map(|item| {
            let p = &item["profile"];
            let desc = &p["description"];
            Profile {
                bio: desc["bio"].as_str().map(String::from),
                website: desc["website"].as_str().map(String::from),
                location: desc["location"].as_str().map(String::from),
                avatar_url: p["avatarMediaUrl"].as_str().map(String::from),
                header_url: p["headerMediaUrl"].as_str().map(String::from),
            }
        });

        Ok(profile)
    }

    /// Parse Grok chat messages from grok-chat-item.js.
    ///
    /// # Errors
    ///
    /// Returns an error if the Grok messages file cannot be read or parsed.
    pub fn parse_grok_messages(&self) -> Result<Vec<GrokMessage>> {
        info!("Parsing grok-chat-item.js...");
        let records = self.parse_records(&["grok-chat-item"], |item| {
            let g = &item["grokChatItem"];
            Ok(GrokMessage {
                chat_id: Self::required_id(g, "chatId")?.to_string(),
                message: Self::required_string(g, "message")?.to_string(),
                sender: Self::optional_string(g, "sender")?
                    .unwrap_or("unknown")
                    .to_string(),
                created_at: Self::parse_iso_date(Self::required_string(g, "createdAt")?)
                    .context("Invalid ISO timestamp in 'createdAt'")?,
                grok_mode: g["grokMode"].as_str().map(String::from),
            })
        })?;
        // Match the index identity, retaining a complete body or mode supplied
        // by another part instead of letting an empty first copy hide it.
        let mut messages: Vec<GrokMessage> = Vec::new();
        let mut positions = HashMap::new();
        for message in records {
            let identity = (
                message.chat_id.clone(),
                message.created_at,
                message.sender.clone(),
            );
            match positions.entry(identity) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(messages.len());
                    messages.push(message);
                }
                std::collections::hash_map::Entry::Occupied(entry) => {
                    messages[*entry.get()].merge_archived_record(message);
                }
            }
        }

        info!("Parsed {} Grok messages", messages.len());
        Ok(messages)
    }

    /// Parse bookmarks from bookmarks.js.
    ///
    /// Bookmarks only contain tweet IDs, so we cross-reference with the provided
    /// tweet lookup to get full text when the bookmarked tweet is in the user's archive.
    ///
    /// # Errors
    ///
    /// Returns an error if the bookmarks file cannot be read or parsed.
    pub fn parse_bookmarks(&self, tweet_texts: &HashMap<String, String>) -> Result<Vec<Bookmark>> {
        info!("Parsing bookmarks...");
        let mut bookmarks = self.parse_records(&["bookmarks", "bookmark"], |item| {
            let tweet_id = Self::required_id(&item["bookmark"], "tweetId")?.to_string();
            let full_text = tweet_texts.get(&tweet_id).cloned();
            Ok(Bookmark {
                tweet_id,
                full_text,
            })
        })?;
        let mut seen_ids = HashSet::new();
        bookmarks.retain(|b| seen_ids.insert(b.tweet_id.clone()));

        let with_text = bookmarks.iter().filter(|b| b.full_text.is_some()).count();
        info!(
            "Parsed {} bookmarks ({} with full text from tweets.js)",
            bookmarks.len(),
            with_text
        );
        Ok(bookmarks)
    }

    /// List all available data files in the archive.
    ///
    /// # Errors
    ///
    /// Returns an error if the archive directory cannot be read.
    pub fn list_data_files(&self) -> Result<Vec<String>> {
        let data_path = self.archive_path.join("data");
        if let Some(archive) = self.grailbird()? {
            let mut files = vec!["js/user_details.js".to_owned(), "js/tweet_index.js".to_owned()];
            if data_path.join("js/payload_details.js").try_exists()? {
                files.push("js/payload_details.js".to_owned());
            }
            for month in archive.months.keys() {
                let name = month.file_name().context("Missing Grailbird month filename")?;
                files.push(format!("js/tweets/{}", name.to_string_lossy()));
            }
            files.sort();
            return Ok(files);
        }
        let mut files = Vec::new();

        for entry in WalkDir::new(&data_path).max_depth(1) {
            let entry = entry?;
            if entry.file_type().is_file() {
                if let Some(name) = entry.file_name().to_str() {
                    if std::path::Path::new(name)
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("js"))
                    {
                        files.push(name.to_string());
                    }
                }
            }
        }

        files.sort();
        Ok(files)
    }

    pub(crate) fn tweet_files(&self) -> Result<Vec<PathBuf>> {
        self.data_parts(TWEET_STEMS)
    }

    pub(crate) fn direct_message_files(&self) -> Result<Vec<PathBuf>> {
        self.data_parts(DM_STEMS)
    }

    pub(crate) fn note_tweet_files(&self) -> Result<Vec<PathBuf>> {
        self.data_parts(NOTE_TWEET_STEMS)
    }

    /// Match only data parts so similarly named media and header files stay out.
    fn data_parts(&self, stems: &[&str]) -> Result<Vec<PathBuf>> {
        Ok(self.part_inventory(stems)?.into_iter().map(|(path, _)| path).collect())
    }

    /// Each modern part may declare its own minimum number of records.
    fn part_inventory(&self, stems: &[&str]) -> Result<Vec<(PathBuf, Option<u64>)>> {
        if let Some(archive) = self.grailbird()? {
            return Ok(if stems == TWEET_STEMS {
                archive.months.keys().cloned().map(|path| (path, None)).collect()
            } else {
                Vec::new()
            });
        }
        let dir = self.archive_path.join("data");
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => Some(entries),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e).with_context(|| format!("Failed to list {}", dir.display())),
        };
        let mut parts = Vec::new();
        for entry in entries.into_iter().flatten() {
            let path = entry?.path();
            if path.extension().is_none_or(|ext| ext != "js") {
                continue;
            }
            let Some(name) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            for (order, &stem) in stems.iter().enumerate() {
                let Some(suffix) = name.strip_prefix(stem) else {
                    continue;
                };
                let part = if suffix.is_empty() {
                    None
                } else {
                    // Older group DM archives use direct-messages-group1.js.
                    let digits = suffix
                        .strip_prefix("-part")
                        .or_else(|| (stem == "direct-messages-group").then_some(suffix));
                    let Some(number) = digits
                        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                        .and_then(|s| s.parse::<u64>().ok())
                    else {
                        continue;
                    };
                    Some(number)
                };
                if path
                    .metadata()
                    .with_context(|| format!("Failed to inspect {}", path.display()))?
                    .is_file()
                {
                    parts.push((order, part, path));
                }
                break;
            }
        }
        let mut minimums = self.add_declared_parts(&dir, stems, &mut parts)?;
        parts.sort_unstable();
        Ok(parts.into_iter().map(|(_, _, path)| {
            let minimum = minimums.remove(&path);
            (path, minimum)
        }).collect())
    }

    /// A nonempty file listed by a selected dataset must be present even if
    /// other parts were extracted successfully. Standalone dataset readers
    /// also support collections with no usable manifest. The index command
    /// requires a valid manifest before preparing any collection.
    fn add_declared_parts(
        &self,
        data_dir: &Path,
        stems: &[&str],
        parts: &mut Vec<(usize, Option<u64>, PathBuf)>,
    ) -> Result<HashMap<PathBuf, u64>> {
        let mut minimums = HashMap::new();
        let Ok(manifest) = self.manifest_data() else { return Ok(minimums) };
        let Some(datasets) = manifest["dataTypes"].as_object() else { return Ok(minimums) };
        let mut found: HashSet<_> = parts.iter().map(|(_, _, path)| path.clone()).collect();
        for (dataset, inventory) in datasets {
            // Manifest keys use lowerCamelCase, e.g. directMessagesGroup.
            let name = dataset.replace(['-', '_'], "");
            let Some(order) = stems.iter().position(|stem| {
                name.eq_ignore_ascii_case(&stem.replace(['-', '_'], ""))
            }) else { continue };
            let Some(files) = inventory.get("files") else { continue };
            let files = files.as_array().with_context(|| {
                format!("Expected files array for {dataset} in manifest.js")
            })?;
            for (index, entry) in files.iter().enumerate() {
                let raw = entry["fileName"].as_str().with_context(|| {
                    format!("Missing fileName for {dataset} in manifest.js")
                })?;
                // Media may accompany an inventory. Only local JS record files
                // can be consumed by the parser and ZIP staging path.
                if raw.starts_with("https://") || raw.starts_with("http://")
                    || Path::new(raw).extension().is_none_or(|ext| ext != "js")
                {
                    continue;
                }
                let filename = raw.strip_prefix("data/")
                    .filter(|file| !file.contains(['/', '\\', ':', '\0']))
                    .with_context(|| format!("Invalid data filename for {dataset} in manifest.js"))?;
                let path = data_dir.join(filename);
                let count = entry["count"].as_u64()
                    .or_else(|| entry["count"].as_str()?.parse::<u64>().ok());
                if let Some(count) = count {
                    let minimum = minimums.entry(path.clone()).or_insert(count);
                    *minimum = (*minimum).max(count);
                }
                if found.contains(&path) {
                    continue;
                }
                match path.symlink_metadata() {
                    Ok(metadata) => anyhow::ensure!(
                        metadata.is_file(),
                        "Expected regular file data/{filename} for {dataset} declared in manifest.js"
                    ),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound
                        && Self::parse_i64(&entry["count"]) == Some(0) => continue,
                    Err(e) => return Err(e).with_context(|| format!(
                        "Could not read data/{filename} for {dataset} declared in manifest.js"
                    )),
                }
                let part = entry["globalName"].as_str()
                    .and_then(|global| global.rsplit_once(".part"))
                    .and_then(|(_, n)| n.parse().ok())
                    .unwrap_or(index as u64);
                found.insert(path.clone());
                parts.push((order, Some(part), path));
            }
        }
        Ok(minimums)
    }

    /// Decode a bounded batch at a time, in base-file then numeric part order.
    fn visit_parts(
        &self,
        stems: &[&str],
        mut visit: impl FnMut(&Path, usize, &[Value]) -> Result<()>,
    ) -> Result<()> {
        let is_dm = stems == DM_STEMS;
        for (path, minimum) in self.part_inventory(stems)? {
            let file = std::fs::File::open(&path)
                .with_context(|| format!("Failed to open {}", path.display()))?;
            let mut reader = BufReader::new(file);
            let mut records = 0;
            let mut dm_events = 0;
            read_part_batches(&mut reader, |offset, items| {
                records += items.len() as u64;
                // X exports count conversations. Earlier perf corpora declared
                // the number of nested messages instead. Count raw events so
                // only an exact match can explain a conversation shortfall.
                if is_dm && minimum.is_some_and(|count| count > 0) {
                    dm_events += items.iter()
                        .filter_map(|item| item["dmConversation"]["messages"].as_array())
                        .map(|messages| messages.len() as u64)
                        .sum::<u64>();
                }
                visit(&path, offset, items)
            }).with_context(|| format!("Failed to parse {}", path.display()))?;
            if let Some(expected) = self.grailbird()?.and_then(|archive| archive.months.get(&path)).copied().flatten() {
                anyhow::ensure!(expected == records,
                    "{} contains {records} records, tweet_index.js declares {expected}", path.display());
            }
            if let Some(expected) = minimum
                && records < expected
                && !(is_dm && dm_events == expected)
            {
                let events = if is_dm { format!(" ({dm_events} nested DM events)") } else { String::new() };
                anyhow::bail!("{} contains {records} records{events}, manifest.js declares {expected}", path.display());
            }
        }
        Ok(())
    }

    /// A recognized record must either be preserved or reject the
    /// import. Filtering parse errors out would make preflight report success
    /// while silently omitting archived content.
    fn parse_records<T: Send>(
        &self,
        stems: &[&str],
        parse: impl Fn(&Value) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let mut records = Vec::new();
        self.visit_parts(stems, |_, offset, items| {
            // Keep indexed order so the first invalid record is deterministic,
            // regardless of which Rayon worker finishes parsing first.
            let parsed: Vec<_> = items
                .par_iter()
                .enumerate()
                .map(|(index, item)| {
                    parse(item).with_context(|| format!("Invalid record {}", offset + index + 1))
                })
                .collect();
            for record in parsed {
                records.push(record?);
            }
            Ok(())
        })?;
        Ok(records)
    }
}

const PART_BATCH_SIZE: usize = 128;

/// Stream the top-level array after the JavaScript assignment. A part can
/// include hundreds of megabytes of fields we discard during normalization.
fn read_part_batches(
    reader: &mut impl BufRead,
    visit: impl FnMut(usize, &[Value]) -> Result<()>,
) -> Result<()> {
    use serde::de::{Deserializer, Error, SeqAccess, Visitor};

    struct Batches<F>(F);
    impl<'de, F: FnMut(usize, &[Value]) -> Result<()>> Visitor<'de> for Batches<F> {
        type Value = ();

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an array of archive records")
        }

        fn visit_seq<A: SeqAccess<'de>>(mut self, mut seq: A) -> Result<(), A::Error> {
            let mut offset = 0;
            let mut batch = Vec::with_capacity(PART_BATCH_SIZE);
            while let Some(item) = seq.next_element()? {
                batch.push(item);
                if batch.len() == PART_BATCH_SIZE {
                    (self.0)(offset, &batch).map_err(|e| A::Error::custom(format!("{e:#}")))?;
                    offset += batch.len();
                    batch.clear();
                }
            }
            if !batch.is_empty() {
                (self.0)(offset, &batch).map_err(|e| A::Error::custom(format!("{e:#}")))?;
            }
            Ok(())
        }
    }

    loop {
        let Some(&first) = reader.fill_buf()?.first() else {
            anyhow::bail!("Invalid JS file format: no '=' found");
        };
        if read_wrapper_scalar(reader, first)? == '=' {
            break;
        }
    }
    anyhow::ensure!(
        next_wrapper_token(reader)? == Some(b'['),
        "Expected JSON array of archive records"
    );
    serde_json::Deserializer::from_reader(&mut *reader).deserialize_seq(Batches(visit))?;
    if next_wrapper_token(reader)? == Some(b';') {
        reader.consume(1);
    }
    anyhow::ensure!(
        next_wrapper_token(reader)?.is_none(),
        "Unexpected data after archive record array"
    );
    Ok(())
}

/// Match the whitespace accepted by `str::trim` around the JSON payload.
/// The actual array uses JSON's own whitespace and UTF-8 validation rules.
fn next_wrapper_token(reader: &mut impl BufRead) -> Result<Option<u8>> {
    loop {
        let Some(&first) = reader.fill_buf()?.first() else {
            return Ok(None);
        };
        if first.is_ascii() && !char::from(first).is_whitespace() {
            return Ok(Some(first));
        }
        anyhow::ensure!(
            read_wrapper_scalar(reader, first)?.is_whitespace(),
            "Unexpected token in archive wrapper"
        );
    }
}

fn read_wrapper_scalar(reader: &mut impl BufRead, first: u8) -> Result<char> {
    if first.is_ascii() {
        reader.consume(1);
        return Ok(char::from(first));
    }
    let width = first.leading_ones() as usize;
    anyhow::ensure!((2..=4).contains(&width), "Invalid UTF-8 in archive wrapper");
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes[..width])?;
    std::str::from_utf8(&bytes[..width])?
        .chars()
        .next()
        .context("Missing UTF-8 character")
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{Datelike, Timelike};
    use tempfile::TempDir;

    fn write_part(dir: &Path, name: &str, data: &Value) {
        std::fs::write(dir.join(name), format!("window.YTD.test.part0 = {data};")).unwrap();
    }

    #[test]
    fn streaming_archive_parts_preserve_order_and_validate_the_complete_wrapper() {
        let count = PART_BATCH_SIZE * 2 + 3;
        let rows: Vec<_> = (0..count)
            .map(|id| serde_json::json!({"id": id, "body": r#"é 🐦 ],;=""#}))
            .collect();
        let text = format!(
            "window.YTD.test.part4 =\u{2003}{}\u{00a0};\r\n",
            Value::Array(rows.clone())
        );
        // Split both UTF-8 characters and the JS wrapper across buffer boundaries.
        let mut reader = BufReader::with_capacity(3, text.as_bytes());
        let mut batches = Vec::new();
        read_part_batches(&mut reader, |offset, items| {
            assert_eq!(items, &rows[offset..offset + items.len()]);
            batches.push((offset, items.len()));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            batches,
            [
                (0, PART_BATCH_SIZE),
                (PART_BATCH_SIZE, PART_BATCH_SIZE),
                (PART_BATCH_SIZE * 2, 3)
            ]
        );
        for data in ["[1]x", "[1]; ;", "[1] []", "[1,]", "[", "{}", "null"] {
            let text = format!("window.YTD.test.part0 = {data}");
            assert!(read_part_batches(&mut text.as_bytes(), |_, _| Ok(())).is_err(), "{data}");
        }
        for bytes in [&b"\xff = []"[..], b"part = [] ;\xff", b"part = [\"\xff\"]"] {
            let mut reader = BufReader::with_capacity(1, bytes);
            assert!(read_part_batches(&mut reader, |_, _| Ok(())).is_err());
        }
    }

    #[test]
    fn large_archive_records_reach_the_consumer_before_an_invalid_tail() {
        let body = "ignored archive metadata".repeat(80_000);
        let first = serde_json::json!({"ignored": body}).to_string();
        let input = format!(
            "window.YTD.test.part0 = [{first},{}broken]",
            "0,".repeat(PART_BATCH_SIZE - 1)
        );
        let mut delivered = 0;
        let result = read_part_batches(&mut input.as_bytes(), |offset, items| {
            assert_eq!(offset, 0);
            assert_eq!(items[0]["ignored"].as_str(), Some(body.as_str()));
            delivered += items.len();
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(delivered, PART_BATCH_SIZE);
    }

    #[test]
    fn late_record_errors_use_file_positions_across_streamed_batches() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let mut likes = vec![serde_json::json!({"like":{"tweetId":"valid"}}); PART_BATCH_SIZE + 1];
        likes.push(serde_json::json!({"like":{}}));
        write_part(&data, "like-part2.js", &Value::Array(likes));
        let parser = ArchiveParser::new(archive.path());
        let error = format!("{:#}", parser.parse_likes().unwrap_err());
        assert!(error.contains("like-part2.js"), "{error}");
        assert!(error.contains(&format!("Invalid record {}", PART_BATCH_SIZE + 2)), "{error}");
        assert!(error.contains("tweetId"), "{error}");
    }

    #[test]
    fn malformed_searchable_records_report_file_position_and_required_field() {
        let tweet = serde_json::json!({"tweet":{
            "id_str":"9007199254740993123", "full_text":"retained text",
            "created_at":"Fri Jan 09 15:12:21 +0000 2026"
        }});
        let like = serde_json::json!({"like":{"tweetId":"like", "fullText":"liked text"}});
        let grok = serde_json::json!({"grokChatItem":{
            "chatId":"chat", "message":"question", "createdAt":"2026-01-09T15:12:21Z"
        }});
        let bookmark = serde_json::json!({"bookmark":{"tweetId":"saved"}});
        for (stem, valid, invalid, field) in [
            ("tweets", &tweet, serde_json::json!({"tweet":{}}), "id_str"),
            (
                "tweets",
                &tweet,
                serde_json::json!({"tweet":{"id_str":"bad", "created_at":"not a timestamp", "full_text":"body"}}),
                "created_at",
            ),
            (
                "tweets",
                &tweet,
                serde_json::json!({"tweet":{"id_str":"bad", "created_at":"Fri Jan 09 15:12:21 +0000 2026", "full_text":12}}),
                "full_text",
            ),
            (
                "like",
                &like,
                serde_json::json!({"like":{"fullText":"lost body"}}),
                "tweetId",
            ),
            (
                "like",
                &like,
                serde_json::json!({"like":{"tweetId":"bad", "fullText":12}}),
                "fullText",
            ),
            (
                "grok-chat-item",
                &grok,
                serde_json::json!({"grokChatItem":{"chatId":"bad", "message":"body", "createdAt":"bad date"}}),
                "createdAt",
            ),
            (
                "grok-chat-item",
                &grok,
                serde_json::json!({"grokChatItem":{"chatId":"bad", "createdAt":"2026-01-09T15:12:21Z"}}),
                "message",
            ),
            (
                "bookmarks",
                &bookmark,
                serde_json::json!({"bookmark":{"tweetId":" "}}),
                "tweetId",
            ),
        ] {
            let dir = TempDir::new().unwrap();
            let data = dir.path().join("data");
            std::fs::create_dir(&data).unwrap();
            let filename = format!("{stem}-part12.js");
            // A second invalid row ensures that parallel parsing still reports
            // the first failure in archive order, not the fastest worker.
            write_part(&data, &filename, &serde_json::json!([valid, invalid, {}]));
            let parser = ArchiveParser::new(dir.path());
            let result = match stem {
                "tweets" => parser.parse_tweets().map(|_| ()),
                "like" => parser.parse_likes().map(|_| ()),
                "grok-chat-item" => parser.parse_grok_messages().map(|_| ()),
                "bookmarks" => parser.parse_bookmarks(&HashMap::new()).map(|_| ()),
                _ => unreachable!(),
            };
            let error = format!("{:#}", result.unwrap_err());
            assert!(error.contains(&filename), "{error}");
            assert!(error.contains("Invalid record 2"), "{error}");
            assert!(error.contains(field), "{error}");
        }
    }

    #[test]
    fn searchable_record_validation_preserves_empty_bodies_and_non_message_events() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        write_part(
            &data,
            "tweets.js",
            &serde_json::json!([{"tweet":{
                "id_str":"empty-tweet", "full_text":"", "created_at":"Fri Jan 09 15:12:21 +0000 2026"
            }}]),
        );
        write_part(
            &data,
            "like.js",
            &serde_json::json!([
                {"like":{"tweetId":"absent"}},
                {"like":{"tweetId":"null", "fullText":null}},
                {"like":{"tweetId":"empty", "fullText":""}}
            ]),
        );
        write_part(
            &data,
            "grok-chat-item.js",
            &serde_json::json!([{"grokChatItem":{
                "chatId":"empty-grok", "message":"", "createdAt":"2026-01-09T15:12:21Z"
            }}]),
        );
        write_part(
            &data,
            "bookmarks.js",
            &serde_json::json!([{"bookmark":{"tweetId":"saved"}}]),
        );
        write_part(
            &data,
            "direct-messages-group.js",
            &serde_json::json!([
                {"dmConversation":{"conversationId":"empty-conversation", "messages":[]}},
                {"dmConversation":{"conversationId":"group", "messages":[
                    {"joinConversation":{"initiatingUserId":"sender"}},
                    {"participantsJoin":{"userIds":["sender"]}},
                    {"reactionCreate":{"eventId":"reaction"}},
                    {"messageCreate":{"id":"empty-dm", "senderId":"sender", "text":"", "createdAt":"2026-01-09T15:12:21Z"}}
                ]}}
            ]),
        );
        // Header-only exports are not body collections and remain out of scope.
        write_part(
            &data,
            "deleted-tweet-headers.js",
            &serde_json::json!([{"tweet":{"id_str":"header"}}]),
        );

        let parser = ArchiveParser::new(dir.path());
        assert_eq!(parser.parse_tweets().unwrap()[0].full_text, "");
        let likes = parser.parse_likes().unwrap();
        assert_eq!(likes.len(), 3);
        assert_eq!(likes[0].full_text, None);
        assert_eq!(likes[1].full_text, None);
        assert_eq!(likes[2].full_text.as_deref(), Some(""));
        let grok = parser.parse_grok_messages().unwrap();
        assert_eq!(grok[0].message, "");
        assert_eq!(grok[0].sender, "unknown");
        assert_eq!(
            parser.parse_bookmarks(&HashMap::new()).unwrap()[0].full_text,
            None
        );
        let dms = parser.parse_direct_messages().unwrap();
        assert_eq!(dms.len(), 1);
        assert_eq!(dms[0].messages.len(), 1);
        assert_eq!(dms[0].messages[0].text, "");
        assert_eq!(dms[0].messages[0].recipient_id, "group");
    }

    #[test]
    fn unrecoverable_dm_messages_report_the_source_record_and_message() {
        for (invalid, field) in [
            (serde_json::json!({"id":"lost"}), "senderId"),
            (
                serde_json::json!({"id":"lost", "senderId":"sender"}),
                "text",
            ),
            (
                serde_json::json!({"id":"lost", "senderId":"sender", "text":"body", "createdAt":"invalid"}),
                "createdAt",
            ),
            (
                serde_json::json!({"senderId":"sender", "text":"body"}),
                "id",
            ),
            (
                serde_json::json!({"id":" ", "senderId":"sender", "text":"body"}),
                "id",
            ),
        ] {
            let dir = TempDir::new().unwrap();
            let data = dir.path().join("data");
            std::fs::create_dir(&data).unwrap();
            write_part(
                &data,
                "direct-messages-part12.js",
                &serde_json::json!([
                    {"dmConversation":{"conversationId":"empty", "messages":[]}},
                    {"dmConversation":{"conversationId":"conversation", "messages":[
                        {"messageCreate":{"id":"valid", "senderId":"sender", "text":"retained", "createdAt":"2026-01-09T15:12:21Z"}},
                        {"messageCreate":invalid}
                    ]}}
                ]),
            );
            let error = ArchiveParser::new(dir.path())
                .parse_direct_messages()
                .unwrap_err();
            let error = format!("{error:#}");
            assert!(error.contains("direct-messages-part12.js"), "{error}");
            assert!(error.contains("message 2 at record 2"), "{error}");
            assert!(error.contains(field), "{error}");
        }
    }

    #[test]
    fn malformed_dm_conversations_do_not_become_empty_imports() {
        for (invalid, expected) in [
            (
                serde_json::json!({"dmConversation":{"messages":[]}}),
                "conversationId",
            ),
            (
                serde_json::json!({"dmConversation":{"conversationId":"c"}}),
                "messages array",
            ),
            (
                serde_json::json!({"dmConversation":{"conversationId":"c", "messages":{}}}),
                "messages array",
            ),
        ] {
            let dir = TempDir::new().unwrap();
            let data = dir.path().join("data");
            std::fs::create_dir(&data).unwrap();
            write_part(&data, "direct-messages.js", &serde_json::json!([invalid]));
            let error = ArchiveParser::new(dir.path())
                .parse_direct_messages()
                .unwrap_err();
            let error = format!("{error:#}");
            assert!(error.contains("direct-messages.js"), "{error}");
            assert!(error.contains("record 1"), "{error}");
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    fn note_tweet_parts_restore_text_without_changing_status_identity_or_metadata() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let prefix = "An extended post about Rust, Unicode 🦀, and archive preservation";
        write_part(
            &data,
            "tweets.js",
            &serde_json::json!([{"tweet": {
                "id_str":"9007199254740993123", "created_at":"Fri Jan 09 15:12:21 +0000 2026",
                "full_text":format!("{prefix}… https://t.co/preview"),
                "retweeted":true,
                "favorite_count":"9007199254740993", "retweet_count":"42", "lang":"en",
                "in_reply_to_status_id_str":"9007199254740993000",
                "entities":{"hashtags":[{"text":"Rust"}],"urls":[{
                    "url":"https://t.co/preview","expanded_url":"https://example.org/article"
                }],"media":[{"id_str":"media-id","media_url_https":"https://example.org/photo"}]}
            }}]),
        );
        write_part(
            &data,
            "deleted-tweets-part2.js",
            &serde_json::json!([{"tweet": {
                "id_str":"deleted-status", "created_at":"Fri Jan 09 15:12:22 +0000 2026",
                "full_text":"A separately deleted long post with its own full archived body…"
            }}]),
        );
        let parser = ArchiveParser::new(dir.path());
        let mut expected = parser.parse_tweets().unwrap();
        // Reposting one's own original must not hide its separately archived Note.
        assert!(!expected[0].is_retweet);
        let full_text = format!("{prefix}, followed by all of the text beyond the preview.");
        let live = serde_json::json!([{"noteTweet":{
            "noteTweetId":"different-note-id", "createdAt":"2026-01-09T10:12:21.321-05:00",
            "core":{"text":full_text}
        }}]);
        write_part(&data, "note-tweet-part2.js", &live);
        write_part(&data, "note-tweet-part10.js", &live);
        let deleted_text =
            "A separately deleted long post with its own full archived body and ending.";
        write_part(
            &data,
            "deleted-note-tweet-part1.js",
            &serde_json::json!([{"noteTweet":{
                "noteTweetId":"deleted-note-id", "createdAt":"2026-01-09T15:12:22Z",
                "core":{"text":deleted_text}
            }}]),
        );
        std::fs::write(
            data.join("note-tweet-part-old.js"),
            "invalid unrelated file",
        )
        .unwrap();
        expected[0].full_text = full_text;
        expected[1].full_text = deleted_text.to_owned();
        let actual = parser.parse_tweets().unwrap();
        assert_eq!(
            serde_json::to_value(&actual).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
        assert_eq!(parser.note_tweet_files().unwrap().len(), 3);
        // Diagnostics still see the original unexpanded records.
        assert!(
            parser.parse_tweet_records().unwrap()[0]
                .full_text
                .ends_with("https://t.co/preview")
        );
    }

    #[test]
    fn confirmed_notes_add_unambiguous_url_destinations_and_preserve_status_sources() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let preview = "A long report about the coastal census…";
        let body = "A long report about the coastal census with https://t.co/tail and https://t.co/fill.";
        write_part(&data, "tweets.js", &serde_json::json!([{"tweet":{
            "id_str":"status", "created_at":"Fri Jan 09 15:12:21 +0000 2026",
            "full_text":preview, "entities":{"urls":[
                {"url":"https://t.co/source", "expanded_url":"https://example.org/originalsource"},
                {"url":"https://t.co/fill"}
            ]}
        }}]));
        let note = serde_json::json!({"noteTweet":{
            "noteTweetId":"n", "createdAt":"2026-01-09T15:12:21.500Z", "core":{
                "text":body, "urls":[
                    {"shortUrl":"https://t.co/tail", "expandedUrl":"https://example.org/oystercatcherreference"},
                    {"shortUrl":"https://t.co/tail", "expandedUrl":"https://example.org/oystercatcherreference"},
                    {"shortUrl":"https://t.co/fill", "expandedUrl":"https://example.org/filledreference"},
                    {"shortUrl":"https://t.co/source", "expandedUrl":"https://example.org/conflictingsource"},
                    {"shortUrl":"https://t.co/conflict", "expandedUrl":"https://example.org/ambiguousone"},
                    {"shortUrl":"https://t.co/conflict", "expandedUrl":"https://example.org/ambiguoustwo"}
                ]
            }
        }});
        write_part(&data, "note-tweet.js", &serde_json::json!([note]));
        let parser = ArchiveParser::new(dir.path());
        let archive = parser.parse_tweet_archive().unwrap();
        let tweet = &archive.tweets[0];
        assert_eq!(tweet.full_text, body);
        assert_eq!(tweet.urls.len(), 3);
        let text = tweet.searchable_text();
        for destination in ["originalsource", "oystercatcherreference", "filledreference"] {
            assert!(text.contains(destination), "{text}");
        }
        for unsupported in ["conflictingsource", "ambiguousone", "ambiguoustwo"] {
            assert!(!text.contains(unsupported), "{text}");
        }
        assert_eq!(archive.original_previews[&0], preview);
        assert_eq!(archive.original_urls[&0].len(), 2);
        assert!(archive.original_urls[&0][1].expanded_url.is_none());

        let competing = serde_json::json!({"noteTweet":{
            "noteTweetId":"other", "createdAt":"2026-01-09T15:12:21Z",
            "core":{"text":format!("{body} Another continuation.")}
        }});
        write_part(&data, "note-tweet.js", &serde_json::json!([note, competing]));
        let ambiguous = parser.parse_tweet_archive().unwrap();
        assert_eq!(ambiguous.tweets[0].full_text, preview);
        assert_eq!(ambiguous.tweets[0].urls, archive.original_urls[&0]);
        assert!(ambiguous.original_urls.is_empty());
    }

    #[test]
    fn ambiguous_and_conflicting_note_tweets_leave_previews_unchanged() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let tweet = |id, text| {
            serde_json::json!({"tweet":{
                "id_str":id, "created_at":"Fri Jan 09 15:12:21 +0000 2026", "full_text":text
            }})
        };
        write_part(
            &data,
            "tweets.js",
            &serde_json::json!([
                tweet("a", "One note can match two different status records…"),
                tweet("b", "One note can match two different status records…"),
                tweet("c", "Two different notes can match this status record…"),
                tweet("d", "Conflicting copies share the same note identity…"),
                tweet("e", "A conflict whose other copy has unrelated text…")
            ]),
        );
        let parser = ArchiveParser::new(dir.path());
        let expected = serde_json::to_value(parser.parse_tweets().unwrap()).unwrap();
        let note = |id, text| {
            serde_json::json!({"noteTweet":{
                "noteTweetId":id, "createdAt":"2026-01-09T15:12:21Z", "core":{"text":text}
            }})
        };
        write_part(
            &data,
            "note-tweet.js",
            &serde_json::json!([
                note(
                    "shared",
                    "One note can match two different status records and their longer text."
                ),
                note(
                    "first",
                    "Two different notes can match this status record with one ending."
                ),
                note(
                    "second",
                    "Two different notes can match this status record with another ending."
                ),
                note(
                    "conflict",
                    "Conflicting copies share the same note identity with one ending."
                ),
                note(
                    "other",
                    "Conflicting copies share the same note identity with another note."
                ),
                note(
                    "different",
                    "A conflict whose other copy has unrelated text and a full body."
                )
            ]),
        );
        write_part(
            &data,
            "deleted-note-tweet.js",
            &serde_json::json!([
                note(
                    "conflict",
                    "Conflicting copies share the same note identity with a changed ending."
                ),
                note(
                    "different",
                    "An unrelated body under that same note identifier."
                )
            ]),
        );
        assert_eq!(
            serde_json::to_value(parser.parse_tweets().unwrap()).unwrap(),
            expected
        );
    }

    #[test]
    fn note_matching_requires_the_entire_prefix_and_excludes_retweets_and_complete_posts() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let prefix =
            "This prefix is deliberately longer than fifty characters so later words must match";
        let rows = [
            format!("{prefix} exactly…"),
            format!("RT @someone: {prefix}…"),
            format!("{prefix} with no truncation marker"),
            "…".to_owned(),
        ];
        let tweets: Vec<_> = rows.iter().enumerate().map(|(i, text)| serde_json::json!({"tweet":{
            "id_str":i.to_string(), "created_at":"Fri Jan 09 15:12:21 +0000 2026", "full_text":text
        }})).collect();
        write_part(&data, "tweets.js", &serde_json::json!(tweets));
        let notes: Vec<_> = [
            format!("{prefix} differently and more text."),
            format!("RT @someone: {prefix} with a full body."),
            format!("{prefix} with no truncation marker and more text."),
        ].iter().enumerate().map(|(i, text)| serde_json::json!({"noteTweet":{
            "noteTweetId":i.to_string(), "createdAt":"2026-01-09T15:12:21Z", "core":{"text":text}
        }})).collect();
        write_part(&data, "note-tweet.js", &serde_json::json!(notes));
        let actual = ArchiveParser::new(dir.path()).parse_tweets().unwrap();
        assert_eq!(
            actual.iter().map(|t| &t.full_text).collect::<Vec<_>>(),
            rows.iter().collect::<Vec<_>>()
        );
    }

    #[test]
    fn note_tweets_match_escaped_text_and_the_status_own_url_entities() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let preview = "🦀 A &amp; B &lt; C &gt; D https://t.co/abc (see https://t.co/Z9) summary";
        let expanded = "🦀 A & B < C > D https://example.org/a (see https://t.co/Z9) summary";
        let status = |id, text: &str| {
            serde_json::json!({"tweet":{
                "id_str":id, "created_at":"Fri Jan 09 15:12:21 +0000 2026",
                "full_text":format!("{text}… https://t.co/preview"),
                "entities":{"urls":[
                    {"url":"https://t.co/abc", "expanded_url":"https://example.org/a"},
                    {"url":"https://t.co/Z9", "expanded_url":"https://example.org/b"}
                ]}
            }})
        };
        let note = |id, text: &str| {
            serde_json::json!({"noteTweet":{
                "noteTweetId":id, "createdAt":"2026-01-09T15:12:21.321Z",
                "core":{"text":text}
            }})
        };
        let posts = serde_json::json!([status("status", preview)]);
        let full = format!("{expanded} with a searchable tail");
        let notes = serde_json::json!([
            note("full", &full),
            // Equal normalized text without a continuation is not a long-form body.
            note("short", expanded),
            note(
                "different-url",
                &full.replace("example.org/a", "example.org/z")
            ),
            note("different-ending", &full.replace("summary", "other"))
        ]);
        write_part(&data, "tweets.js", &posts);
        write_part(&data, "note-tweet.js", &notes);
        let parser = ArchiveParser::new(archive.path());
        let tweets = parser.parse_tweets().unwrap();
        assert_eq!(tweets[0].full_text, full);
        assert_eq!(tweets[0].id, "status");
        assert_eq!(tweets[0].urls.len(), 2);

        // A verbatim preview competing with a normalized one is still ambiguous.
        write_part(
            &data,
            "tweets-part1.js",
            &serde_json::json!([status("second", expanded)]),
        );
        let tweets = parser.parse_tweets().unwrap();
        assert!(
            tweets
                .iter()
                .all(|t| t.full_text.ends_with("… https://t.co/preview"))
        );
    }

    #[test]
    fn note_truncation_can_precede_multiple_attested_status_and_media_permalinks() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let body = "At the coast & the estuary we saw the whole flock";
        write_part(&data, "note-tweet.js", &serde_json::json!([{"noteTweet":{
            "noteTweetId":"n","createdAt":"2026-01-09T15:12:21.011Z","core":{"text":body}
        }}]));
        for (trailer, should_restore) in [
            ("https://t.co/Q https://t.co/P", true),
            ("https://t.co/Q https://t.co/Pextra", false),
            ("https://t.co/Q https://example.org/unverified", false),
            ("https://t.co/Q ordinary words https://t.co/P", false),
        ] {
            let preview = format!("At the coast &amp; the estuary… {trailer}");
            let post = serde_json::json!({"tweet":{
                "id_str":"status","created_at":"Fri Jan 09 15:12:21 +0000 2026","full_text":preview,
                "entities":{"urls":[{"url":"https://t.co/Q","expanded_url":"https://x.com/other/status/9"}]},
                "extended_entities":{"media":[{"id_str":"photo","type":"photo",
                    "url":"https://t.co/P","expanded_url":"https://x.com/author/status/10/photo/1",
                    "media_url_https":"https://cdn.example.org/photo.jpg"}]}
            }});
            write_part(&data, "tweets.js", &serde_json::json!([post]));
            let tweets = ArchiveParser::new(archive.path()).parse_tweets().unwrap();
            assert_eq!(tweets[0].full_text, if should_restore { body } else { &preview });
            assert_eq!(tweets[0].media.len(), 1);
            assert!(tweets[0].urls.iter().any(|u| u.url == "https://t.co/P"));
        }
    }

    #[test]
    fn replies_restore_only_after_verifying_the_original_recipients() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let preview = "@alice @Bob Building maps…";
        let body = "Building maps of the estuary 🐦";
        let restored = format!("@alice @Bob {body}");
        let post = |id: &str| serde_json::json!({"tweet":{
            "id_str":id, "created_at":"Fri Jan 09 15:12:21 +0000 2026", "full_text":preview,
            "in_reply_to_status_id_str":"parent","in_reply_to_user_id_str":"7",
            "in_reply_to_screen_name":"Alice","entities":{"user_mentions":[
                {"id_str":"7","screen_name":"alice","indices":["0","6"]},
                {"id_str":"8","screen_name":"Bob","indices":[7,11]}
            ]}
        }});
        let note = |text: &str| serde_json::json!([{"noteTweet":{
            "noteTweetId":"n","createdAt":"2026-01-09T15:12:21.501Z","core":{"text":text}
        }}]);
        let original = post("status");
        for text in [body, &restored] {
            write_part(&data, "tweets.js", &serde_json::json!([original]));
            write_part(&data, "note-tweet.js", &note(text));
            let tweets = ArchiveParser::new(archive.path()).parse_tweets().unwrap();
            assert_eq!(tweets[0].full_text, restored);
            assert_eq!(tweets[0].in_reply_to_status_id.as_deref(), Some("parent"));
        }
        write_part(&data, "note-tweet.js", &note(body));
        for (path, wrong) in [
            ("/tweet/in_reply_to_user_id_str", serde_json::json!("different")),
            ("/tweet/in_reply_to_status_id_str", Value::Null),
            ("/tweet/entities/user_mentions/1/indices", serde_json::json!([7,10])),
            ("/tweet/entities/user_mentions/1/screen_name", serde_json::json!("Bobby")),
        ] {
            let mut broken = original.clone();
            *broken.pointer_mut(path).unwrap() = wrong;
            write_part(&data, "tweets.js", &serde_json::json!([broken]));
            assert_eq!(ArchiveParser::new(archive.path()).parse_tweets().unwrap()[0].full_text, preview);
        }
        write_part(&data, "tweets.js", &serde_json::json!([original,post("competitor")]));
        assert!(ArchiveParser::new(archive.path()).parse_tweets().unwrap()
            .iter().all(|tweet| tweet.full_text == preview));
    }

    #[test]
    fn long_notes_with_independently_shortened_links_need_both_destinations() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        // The two exports assign different short links to the same URL in
        // the middle of the preview; archive Note entities use camelCase.
        let preview = "Read &gt; https://t.co/A for this week…";
        let body = "Read > https://t.co/A1 for this week's full update 🐦";
        let destination = "https://example.org/books/three";
        let post = serde_json::json!({"tweet":{
            "id_str":"status", "created_at":"Fri Jan 09 15:12:21 +0000 2026",
            "full_text":preview, "entities":{"urls":[{"url":"https://t.co/A","expanded_url":destination}]}
        }});
        let note = |urls: Value| serde_json::json!({"noteTweet":{
            "noteTweetId":"note","createdAt":"2026-01-09T15:12:21.120Z",
            "core":{"text":body,"urls":urls}
        }});
        let alias = |target: &str| serde_json::json!({
            "shortUrl":"https://t.co/A1", "expandedUrl":target, "displayUrl":"example.org/books/three"
        });
        write_part(&data, "tweets.js", &serde_json::json!([post]));
        for (entries, expected) in [
            (serde_json::json!([note(serde_json::json!([]))]), preview),
            (serde_json::json!([note(serde_json::json!([alias("https://example.org/books")]))]), preview),
            (serde_json::json!([note(serde_json::json!([])),note(serde_json::json!([alias(destination)]))]), body),
            (serde_json::json!([note(serde_json::json!([alias(destination)])),
                note(serde_json::json!([alias("https://example.org/elsewhere")]))]), preview),
        ] {
            write_part(&data, "note-tweet.js", &entries);
            let tweets = ArchiveParser::new(archive.path()).parse_tweets().unwrap();
            assert_eq!(tweets.len(), 1);
            assert_eq!(tweets[0].id, "status");
            assert_eq!(tweets[0].full_text, expected);
        }
    }

    #[test]
    fn note_body_requires_a_complete_trailing_link_for_matching_and_reimport() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let preview = "Links &amp; notes https://t.co/Ab1…";
        write_part(
            &data,
            "tweets.js",
            &serde_json::json!([{"tweet":{
                "id_str":"status", "created_at":"Fri Jan 09 15:12:21 +0000 2026",
                "full_text":preview, "entities":{"urls":[{
                    "url":"https://t.co/Ab1", "expanded_url":"https://example.org/post"
                }]}
            }}]),
        );
        let note = |id, text: &str| {
            serde_json::json!({"noteTweet":{
                "noteTweetId":id, "createdAt":"2026-01-09T15:12:21Z", "core":{"text":text}
            }})
        };
        let wrong = [
            "Links &amp; notes https://t.co/Ab12 extra",
            "Links & notes https://t.co/Ab12 extra",
            "Links & notes https://example.org/post?q=other extra",
        ];
        let mut notes: Vec<_> = wrong
            .iter()
            .enumerate()
            .map(|(i, body)| note(i.to_string(), body))
            .collect();
        write_part(&data, "note-tweet.js", &serde_json::json!(notes));
        let parser = ArchiveParser::new(archive.path());
        let parsed = parser.parse_tweets().unwrap().remove(0);
        assert_eq!(parsed.full_text, preview);
        for confirmed in [false, true] {
            for body in wrong {
                assert!(!ArchiveParser::stored_body_extends_preview(
                    &parsed, body, confirmed
                ));
            }
        }
        for full in [
            "Links &amp; notes https://t.co/Ab1 with a continuation",
            "Links & notes https://t.co/Ab1, then more",
            "Links & notes https://example.org/post.",
        ] {
            notes.push(note("matching".to_owned(), full));
            write_part(&data, "note-tweet.js", &serde_json::json!(notes));
            assert_eq!(parser.parse_tweets().unwrap()[0].full_text, full);
            assert!(ArchiveParser::stored_body_extends_preview(
                &parsed, full, true
            ));
            notes.pop();
        }
    }

    #[test]
    fn malformed_note_parts_report_their_path_even_without_tweet_records() {
        for filename in ["note-tweet-part12.js", "deleted-note-tweet-part2.js"] {
            let dir = TempDir::new().unwrap();
            let data = dir.path().join("data");
            std::fs::create_dir(&data).unwrap();
            std::fs::write(
                data.join(filename),
                "window.YTD.note_tweet.part12 = [broken]",
            )
            .unwrap();
            let err = ArchiveParser::new(dir.path()).parse_tweets().unwrap_err();
            assert!(format!("{err:#}").contains(filename));
        }
    }

    #[test]
    fn note_tweet_timestamp_mismatch_and_invalid_records_do_not_replace_text() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let preview = "A distinctive prefix does not override different creation timestamps…";
        let full_text = "A distinctive prefix does not override different creation timestamps or missing fields.";
        write_part(
            &data,
            "tweets.js",
            &serde_json::json!([{"tweet":{
                "id_str":"original-status", "created_at":"Fri Jan 09 15:12:21 +0000 2026",
                "full_text":preview
            }}]),
        );
        write_part(
            &data,
            "note-tweet.js",
            &serde_json::json!([
                {"noteTweet":{"noteTweetId":"wrong-second","createdAt":"2026-01-09T15:12:22Z","core":{"text":full_text}}},
                {"noteTweet":{"createdAt":"2026-01-09T15:12:21Z","core":{"text":full_text}}},
                {"noteTweet":{"noteTweetId":"invalid-date","createdAt":"invalid","core":{"text":full_text}}},
                {"noteTweet":{"noteTweetId":"empty-body","createdAt":"2026-01-09T15:12:21Z","core":{"text":""}}}
            ]),
        );
        let actual = ArchiveParser::new(dir.path()).parse_tweets().unwrap();
        assert_eq!(actual.len(), 1);
        assert_eq!(actual[0].id, "original-status");
        assert_eq!(actual[0].full_text, preview);
    }

    #[test]
    fn circle_parts_preserve_status_identity_and_reply_links() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let post = |id: &str, text: &str| {
            serde_json::json!({"tweet":{
                "id":id, "full_text":text, "created_at":"Fri Jan 09 15:12:21 +0000 2026"
            }})
        };
        let mut reply = post("unused", "a Circle reply");
        reply["tweet"]["id"] = serde_json::json!(9_007_199_254_740_993_u64);
        reply["tweet"]["in_reply_to_status_id"] = serde_json::json!("9007199254740992");
        reply["tweet"]["in_reply_to_user_id"] = serde_json::json!(9_007_199_254_740_995_u64);
        write_part(
            &data,
            "twitter-circle-tweet.js",
            &serde_json::json!([post("9007199254740992", "original Circle post")]),
        );
        write_part(
            &data,
            "twitter-circle-tweet-part2.js",
            &serde_json::json!([reply]),
        );
        write_part(
            &data,
            "deleted-tweets.js",
            &serde_json::json!([post("9007199254740992", "deleted copy")]),
        );
        // Membership and similarly named files contain no status bodies.
        std::fs::write(data.join("twitter-circle-member.js"), "unrelated").unwrap();
        let parser = ArchiveParser::new(archive.path());
        let tweets = parser.parse_tweets().unwrap();
        assert_eq!(tweets.len(), 2);
        assert_eq!(tweets[0].full_text, "original Circle post");
        assert_eq!(tweets[1].id, "9007199254740993");
        assert_eq!(
            tweets[1].in_reply_to_status_id.as_deref(),
            Some("9007199254740992")
        );
        assert_eq!(
            tweets[1].in_reply_to_user_id.as_deref(),
            Some("9007199254740995")
        );

        // Reject fractional IDs; never round an identifier into a different record.
        let mut invalid = post("invalid", "invalid id");
        invalid["tweet"]["id"] = serde_json::json!(1.5);
        write_part(
            &data,
            "twitter-circle-tweet-part10.js",
            &serde_json::json!([invalid]),
        );
        let error = format!("{:#}", parser.parse_tweets().unwrap_err());
        assert!(error.contains("twitter-circle-tweet-part10.js"), "{error}");
        assert!(error.contains("id_str"), "{error}");
    }

    #[test]
    fn duplicate_status_parts_restore_video_links_and_note_body() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let mut sparse = serde_json::json!({
            "id_str":"123", "full_text":"Watch https://t.co/X…", "favorite_count":"8",
            "created_at":"Fri Jan 09 15:12:21 +0000 2026",
            "entities":{"media":[{"id_str":"7", "type":"photo", "media_url_https":"https://cdn/poster.jpg"}]}
        });
        let mut rich = sparse.clone();
        rich["entities"]["urls"] =
            serde_json::json!([{"url":"https://t.co/X","expanded_url":"https://example.org/film"}]);
        rich["extended_entities"] = serde_json::json!({"media":[{"id_str":"7","type":"video",
            "media_url_https":"https://cdn/poster.jpg","ext_alt_text":"Bird in flight",
            "video_info":{"variants":[{"content_type":"video/mp4","url":"https://cdn/video.mp4","bitrate":5000}]}
        }]});
        rich["favorite_count"] = serde_json::json!("2");
        write_part(&data, "tweets.js", &serde_json::json!([{"tweet":sparse}]));
        write_part(
            &data,
            "community-tweet.js",
            &serde_json::json!([{"tweet":rich}]),
        );
        // Same ID, different body: do not attach the unrelated metadata.
        sparse["full_text"] = serde_json::json!("different copy");
        sparse["entities"]["hashtags"] = serde_json::json!([{"text":"unrelated"}]);
        write_part(
            &data,
            "deleted-tweets.js",
            &serde_json::json!([{"tweet":sparse}]),
        );
        let body = "Watch https://example.org/film and the rest of the long post";
        write_part(
            &data,
            "note-tweet.js",
            &serde_json::json!([{"noteTweet":{
                "noteTweetId":"note","createdAt":"2026-01-09T15:12:21Z","core":{"text":body}
            }}]),
        );
        let tweets = ArchiveParser::new(dir.path()).parse_tweets().unwrap();
        assert_eq!(tweets.len(), 1);
        let tweet = &tweets[0];
        assert_eq!(tweet.full_text, body);
        assert_eq!(tweet.favorite_count, 8);
        assert!(tweet.hashtags.is_empty());
        assert_eq!(tweet.media.len(), 1);
        assert_eq!(tweet.media[0].media_type, "video");
        assert_eq!(tweet.media[0].alt_text.as_deref(), Some("Bird in flight"));
        assert_eq!(tweet.media[0].playback_url(), Some("https://cdn/video.mp4"));
    }

    #[test]
    fn community_parts_join_timeline_posts_and_preserve_extended_media() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let post = |id: &str, text: &str| {
            serde_json::json!({
                "id_str": id, "full_text": text, "created_at": "Fri Jan 09 15:12:21 +0000 2026"
            })
        };
        let mut community = post("2", "community discussion");
        let attachment = |id: &str, kind: &str| serde_json::json!({"id_str": id, "type": kind, "media_url_https": "https://example.com/media"});
        community["entities"] = serde_json::json!({"media": [attachment("1", "photo")]});
        community["extended_entities"] =
            serde_json::json!({"media": [attachment("1", "video"), attachment("2", "photo")]});
        write_part(
            &data,
            "tweets.js",
            &serde_json::json!([{"tweet": post("1", "timeline")}]),
        );
        write_part(
            &data,
            "community-tweet-part2.js",
            &serde_json::json!([{"tweet": post("1", "duplicate")}, {"tweet": community}]),
        );
        write_part(
            &data,
            "community_tweet.js",
            &serde_json::json!([{"communityTweet": post("3", "older archive")}]),
        );
        write_part(
            &data,
            "community-tweet-headers.js",
            &serde_json::json!([{"tweet": post("4", "unrelated")}]),
        );

        let tweets = ArchiveParser::new(archive.path()).parse_tweets().unwrap();
        assert_eq!(tweets.len(), 3);
        assert_eq!(tweets[0].full_text, "timeline");
        assert_eq!(tweets[1].full_text, "community discussion");
        assert_eq!(tweets[2].id, "3");
        let media = &tweets[1].media;
        assert_eq!(media.len(), 2);
        assert_eq!(media[0].media_type, "video");
        assert_eq!(media[1].id, "2");
    }

    #[test]
    fn deleted_posts_join_timeline_and_community_without_overwriting_live_copies() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let post = |id: &str, text: &str| {
            serde_json::json!({"tweet": {
                "id_str": id, "full_text": text,
                "created_at": "Fri Jan 09 15:12:21 +0000 2026",
                "favorite_count": "42",
                "in_reply_to_status_id_str": "parent",
                "entities": {"hashtags": [{"text": "preserved"}]}
            }})
        };
        for (filename, records) in [
            ("tweets.js", vec![post("timeline", "live timeline")]),
            (
                "community-tweet.js",
                vec![post("community", "live community")],
            ),
            (
                "deleted-tweets.js",
                vec![
                    post("timeline", "stale timeline"),
                    post("base", "removed base"),
                ],
            ),
            (
                "deleted-tweets-part2.js",
                vec![
                    post("community", "stale community"),
                    post("split", "removed é 🦀"),
                ],
            ),
            (
                "deleted-tweets-part10.js",
                vec![post("split", "later duplicate")],
            ),
            (
                "deleted-tweet-part1.js",
                vec![post("singular", "removed alias")],
            ),
            (
                "deleted-tweet-headers.js",
                vec![post("headers", "must not become a post")],
            ),
            (
                "deleted-tweets-part-notes.js",
                vec![post("notes", "must not become a post")],
            ),
        ] {
            write_part(&data, filename, &serde_json::json!(records));
        }

        let parser = ArchiveParser::new(archive.path());
        let tweets = parser.parse_tweets().unwrap();
        let identities: Vec<_> = tweets
            .iter()
            .map(|tweet| (tweet.id.as_str(), tweet.full_text.as_str()))
            .collect();
        assert_eq!(
            identities,
            [
                ("timeline", "live timeline"),
                ("community", "live community"),
                ("base", "removed base"),
                ("split", "removed é 🦀"),
                ("singular", "removed alias"),
            ]
        );
        assert_eq!(tweets[3].favorite_count, 42);
        assert_eq!(tweets[3].in_reply_to_status_id.as_deref(), Some("parent"));
        assert_eq!(tweets[3].hashtags, ["preserved"]);
        // Diagnostics retain the raw overlapping records for duplicate checks.
        assert_eq!(parser.parse_tweet_records().unwrap().len(), 8);
        assert_eq!(parser.tweet_files().unwrap().len(), 6);
    }

    #[test]
    fn deleted_only_archive_accepts_parts_and_reports_malformed_later_parts() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        write_part(
            &data,
            "deleted-tweets-part1.js",
            &serde_json::json!([{"tweet": {
                "id_str": "deleted", "full_text": "retained in export",
                "created_at": "Fri Jan 09 15:12:21 +0000 2026"
            }}]),
        );
        let parser = ArchiveParser::new(archive.path());
        assert_eq!(parser.parse_tweets().unwrap()[0].id, "deleted");
        write_part(&data, "deleted-tweets-part20.js", &serde_json::json!({}));
        let error = parser.parse_tweets().unwrap_err();
        assert!(error.to_string().contains("deleted-tweets-part20.js"));
    }

    #[test]
    fn split_likes_follow_numeric_order_and_bookmarks_use_their_text() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        for (file, id, text) in [
            ("like-part10.js", "1", "later duplicate"),
            ("like-part2.js", "1", "earlier record"),
            ("like.js", "2", "base"),
            ("likes-part1.js", "3", "alternate"),
            ("like-part-copy.js", "4", "unrelated"),
        ] {
            write_part(
                &data,
                file,
                &serde_json::json!([{"like":{"tweetId":id, "fullText":text}}]),
            );
        }
        write_part(
            &data,
            "bookmarks-part1.js",
            &serde_json::json!([{"bookmark":{"tweetId":"1"}}]),
        );
        write_part(
            &data,
            "bookmarks-part2.js",
            &serde_json::json!([{"bookmark":{"tweetId":"1"}}, {"bookmark":{"tweetId":"3"}}]),
        );
        let parser = ArchiveParser::new(archive.path());
        let likes = parser.parse_likes().unwrap();
        assert_eq!(
            likes
                .iter()
                .map(|l| l.tweet_id.as_str())
                .collect::<Vec<_>>(),
            ["2", "1", "3"]
        );
        let texts = likes
            .into_iter()
            .map(|l| (l.tweet_id, l.full_text.unwrap()))
            .collect();
        let bookmarks = parser.parse_bookmarks(&texts).unwrap();
        assert_eq!(bookmarks.len(), 2);
        assert_eq!(bookmarks[0].full_text.as_deref(), Some("earlier record"));
        assert_eq!(bookmarks[1].full_text.as_deref(), Some("alternate"));
    }

    #[test]
    fn split_dms_merge_overlapping_conversations_using_valid_messages() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let message = |id, text, date| {
            serde_json::json!({"messageCreate":{
                "id":id, "senderId":"1", "recipientId":"2", "text":text, "createdAt":date
            }})
        };
        let later = message("later", "second", "2025-02-01T00:00:00Z");
        let earlier = message("earlier", "first", "2025-01-01T00:00:00Z");
        write_part(
            &data,
            "direct-messages.js",
            &serde_json::json!([{"dmConversation":{
                "conversationId":"1-2", "messages":[later, {"messageCreate":{"id":"earlier"}}]
            }}]),
        );
        write_part(
            &data,
            "direct-messages-part1.js",
            &serde_json::json!([{"dmConversation":{
                "conversationId":"1-2", "messages":[earlier, later]
            }}]),
        );
        let conversations = ArchiveParser::new(archive.path())
            .parse_direct_messages()
            .unwrap();
        assert_eq!(conversations.len(), 1);
        assert_eq!(conversations[0].messages.len(), 2);
        assert_eq!(conversations[0].messages[0].text, "first");
        assert_eq!(conversations[0].messages[1].id, "later");
    }

    #[test]
    fn grok_and_relationships_accept_parts_without_a_base_file() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        for (stem, key) in [
            ("follower", "follower"),
            ("following", "following"),
            ("block", "blocking"),
            ("mute", "muting"),
        ] {
            write_part(
                &data,
                &format!("{stem}-part1.js"),
                &serde_json::json!([{(key):{"accountId":"1"}}]),
            );
            write_part(
                &data,
                &format!("{stem}-part2.js"),
                &serde_json::json!([{(key):{"accountId":"1"}}, {(key):{"accountId":"2"}}]),
            );
        }
        write_part(
            &data,
            "grok-chat-item-part1.js",
            &serde_json::json!([{"grokChatItem":{
                "chatId":"c", "message":"hello", "createdAt":"2025-01-01T00:00:00Z"
            }}]),
        );
        let parser = ArchiveParser::new(archive.path());
        assert_eq!(parser.parse_followers().unwrap().len(), 2);
        assert_eq!(parser.parse_following().unwrap().len(), 2);
        assert_eq!(parser.parse_blocks().unwrap().len(), 2);
        assert_eq!(parser.parse_mutes().unwrap().len(), 2);
        assert_eq!(parser.parse_grok_messages().unwrap()[0].message, "hello");
    }

    #[test]
    fn malformed_later_part_reports_its_path() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        write_part(&data, "like.js", &serde_json::json!([]));
        write_part(&data, "like-part9.js", &serde_json::json!({}));
        let error = ArchiveParser::new(archive.path())
            .parse_likes()
            .unwrap_err();
        assert!(error.to_string().contains("like-part9.js"));
    }

    fn write_data_part(data_dir: &Path, filename: &str, data: &Value) {
        std::fs::write(
            data_dir.join(filename),
            format!("window.YTD.fixture.part0 = {data};"),
        )
        .unwrap();
    }

    #[test]
    fn modern_manifest_checks_each_part_before_deduplication() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let count = PART_BATCH_SIZE + 1;
        let row = serde_json::json!({"like":{"tweetId":"123"}});
        let rows = |n| Value::Array(vec![row.clone(); n]);
        write_part(&data, "manifest.js", &serde_json::json!({"dataTypes":{"like":{"files":[
            {"fileName":"data/like.js","count":count.to_string()},
            {"fileName":"data/custom.js","count":1}
        ]}}}));
        write_part(&data, "like.js", &rows(count));
        write_part(&data, "custom.js", &rows(2));
        let parser = ArchiveParser::new(archive.path());
        assert_eq!(parser.parse_likes().unwrap().len(), 1);

        // The surplus in the custom part cannot compensate for a short base file.
        write_part(&data, "like.js", &rows(count - 1));
        let error = format!("{:#}", parser.parse_likes().unwrap_err());
        assert!(error.contains(&format!("like.js contains {} records, manifest.js declares {count}", count - 1)), "{error}");
        write_part(&data, "like.js", &rows(count));
        write_part(&data, "custom.js", &rows(0));
        let error = format!("{:#}", parser.parse_likes().unwrap_err());
        assert!(error.contains("custom.js contains 0 records, manifest.js declares 1"), "{error}");
    }

    #[test]
    fn modern_dm_manifest_accepts_conversation_or_nested_event_counts() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let room = |messages: Vec<Value>| serde_json::json!({"dmConversation":{
            "conversationId":"room", "messages":messages
        }});
        let event = serde_json::json!({"messageCreate":{
            "id":"123", "senderId":"user", "createdAt":"2026-01-01T01:00:00Z", "text":"hello"
        }});
        let declare = |n: usize| write_part(&data, "manifest.js", &serde_json::json!({
            "dataTypes":{"directMessages":{"files":[{"fileName":"data/direct-messages.js","count":n}]}}
        }));
        declare(2);
        write_part(&data, "direct-messages.js", &Value::Array(vec![room(vec![event.clone(), event.clone()])]));
        let parser = ArchiveParser::new(archive.path());
        assert_eq!(parser.parse_direct_messages().unwrap()[0].messages.len(), 1);
        declare(3);
        let error = format!("{:#}", ArchiveParser::new(archive.path()).parse_direct_messages().unwrap_err());
        assert!(error.contains("1 records (2 nested DM events), manifest.js declares 3"), "{error}");

        // A single surviving busy room cannot hide a missing conversation.
        declare(2);
        write_part(&data, "direct-messages.js", &Value::Array(vec![
            room(vec![event.clone(), event.clone(), event])
        ]));
        let error = format!("{:#}", ArchiveParser::new(archive.path()).parse_direct_messages().unwrap_err());
        assert!(error.contains("1 records (3 nested DM events), manifest.js declares 2"), "{error}");

        write_part(&data, "direct-messages.js", &Value::Array(vec![room(vec![]), room(vec![])]));
        ArchiveParser::new(archive.path()).parse_direct_messages().unwrap();
    }

    #[test]
    fn declared_dm_parts_merge_with_discovered_files_and_decode_group_events() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let manifest = serde_json::json!({"dataTypes": {
            "directMessagesGroup": {"files": [
                {"fileName":"data/slice-z.js", "globalName":"YTD.direct_messages_group.part2", "count":1},
                {"fileName":"data/slice-a.js", "globalName":"YTD.direct_messages_group.part10", "count":"1"},
                {"fileName":"data/direct-messages-group.js", "count":1},
                {"fileName":"data/omitted-empty.js", "count":"0"},
                {"fileName":"data/direct_messages_group_media/video.mp4"},
                {"fileName":"https://example.invalid/media.js"}
            ]},
            "directMessagesGroupMedia": {"mediaDirectory":"data/direct_messages_group_media"},
            "like": {"files":[{"fileName":"data/missing-likes.js", "count":"2"}]}
        }});
        write_part(&data, "manifest.js", &manifest);
        let room = |event: Value| serde_json::json!([{"dmConversation":{
            "conversationId":"room", "messages":[event]
        }}]);
        for (name, id) in [("direct-messages-group.js", "one"), ("slice-z.js", "two")] {
            write_part(&data, name, &room(serde_json::json!({"messageCreate":{
                "id":id, "senderId":"user", "createdAt":"2026-01-01T01:00:00Z", "text":id
            }})));
        }
        write_part(&data, "slice-a.js", &room(serde_json::json!({"conversationNameUpdate":{
            "name":"archived room", "createdAt":"2026-01-01T02:00:00Z"
        }})));
        let parser = ArchiveParser::new(archive.path());
        let paths = parser.direct_message_files().unwrap();
        assert_eq!(paths, ["direct-messages-group.js", "slice-z.js", "slice-a.js"].map(|name| data.join(name)));
        let dms = parser.parse_dm_archive().unwrap();
        assert_eq!(dms.conversations[0].messages.len(), 2);
        assert_eq!(dms.groups["room"].latest_name.as_ref().unwrap().1, "archived room");
        let error = format!("{:#}", parser.parse_likes().unwrap_err());
        assert!(error.contains("data/missing-likes.js"), "{error}");
    }

    #[test]
    fn manifest_filenames_stay_inside_the_data_directory() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        std::fs::create_dir(&data).unwrap();
        for path in ["../elsewhere.js", "data/../outside.js", "data/nested/file.js",
                     "data/C:\\outside.js", "/data/absolute.js"] {
            write_part(&data, "manifest.js", &serde_json::json!({"dataTypes":{
                "like":{"files":[{"fileName":path,"count":"1"}]}
            }}));
            let error = format!("{:#}", ArchiveParser::new(archive.path()).parse_likes().unwrap_err());
            assert!(error.contains("Invalid data filename for like"), "{path}: {error}");
        }
    }

    #[test]
    fn test_multipart_discovery_is_numeric_and_excludes_unrelated_files() {
        let temp_dir = TempDir::new().unwrap();
        let archive_path = temp_dir.path().join("archive [2025] é");
        let data_dir = archive_path.join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        for filename in [
            "tweets-part10.js",
            "tweet.js",
            "tweets-part2.js",
            "tweets.js",
            "tweets-part0.js",
            "tweets-part-notes.js",
            "tweets-part.js",
            "tweets-part1.js.backup",
            "tweets-media.js",
            "direct-messages-group-headers.js",
        ] {
            write_data_part(&data_dir, filename, &serde_json::json!([filename]));
        }
        std::fs::create_dir(data_dir.join("tweets-part3.js")).unwrap();

        let parser = ArchiveParser::new(&archive_path);
        let mut names = Vec::new();
        parser
            .visit_parts(&["tweets", "tweet"], |_, _, items| {
                names.extend(items.iter().map(|item| item.as_str().unwrap().to_string()));
                Ok(())
            })
            .unwrap();
        assert_eq!(
            names,
            [
                "tweets.js",
                "tweets-part0.js",
                "tweets-part2.js",
                "tweets-part10.js",
                "tweet.js"
            ]
        );
        let mut group_records = 0;
        parser
            .visit_parts(&["direct-messages", "direct-messages-group"], |_, _, items| {
                group_records += items.len();
                Ok(())
            })
            .unwrap();
        assert_eq!(group_records, 0);
    }

    #[test]
    fn overlapping_status_parts_restore_only_unambiguous_complete_bodies() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let post = |id: &str, body: &str, tag: &str, count: &str| serde_json::json!({"tweet": {
            "id_str": id, "created_at": "Fri Jan 09 15:12:21 +0000 2026",
            "full_text": body, "favorite_count": count,
            "entities": {"hashtags": [{"text": tag}]}
        }});
        let preview = "研究 &amp; café… https://t.co/end";
        let complete = "研究 & café with the searchable tail";
        write_part(&data, "tweets.js", &serde_json::json!([
            post("short", preview, "timeline", "8"),
            post("full", complete, "timeline", "7"),
            post("ambiguous", preview, "timeline", "6"),
            post("other-time", preview, "timeline", "5"),
        ]));
        let mut newer = post("other-time", complete, "unrelated", "0");
        newer["tweet"]["created_at"] = serde_json::json!("Fri Jan 09 15:12:22 +0000 2026");
        write_part(&data, "community-tweet.js", &serde_json::json!([
            post("short", complete, "community", "0"),
            post("full", preview, "community", "0"),
            post("ambiguous", complete, "conflict1", "0"),
            newer,
        ]));
        write_part(&data, "deleted-tweets.js", &serde_json::json!([
            post("short", complete, "repeat", "0"),
            post("ambiguous", "研究 & café with a different tail", "conflict2", "0"),
        ]));
        let archive = ArchiveParser::new(dir.path()).parse_tweet_archive().unwrap();
        assert!(archive.confirmed_notes.is_empty());
        let tweets = &archive.tweets;
        assert_eq!(tweets.len(), 4);
        assert_eq!(tweets[0].full_text, complete);
        assert_eq!(tweets[0].favorite_count, 8);
        assert_eq!(tweets[0].hashtags, ["timeline", "community", "repeat"]);
        assert_eq!(tweets[1].full_text, complete);
        assert_eq!(tweets[1].favorite_count, 7);
        assert_eq!(tweets[1].hashtags, ["timeline", "community"]);
        for tweet in &tweets[2..] {
            assert_eq!(tweet.full_text, preview);
            assert_eq!(tweet.hashtags, ["timeline"]);
        }
    }

    #[test]
    fn test_multipart_tweet_aliases_preserve_first_record_and_metadata() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        for (filename, id, text) in [
            ("tweets-part10.js", "shared", "Later part"),
            ("tweet-part1.js", "alias", "Singular export"),
            ("tweets-part2.js", "shared", "Earlier part é 🦀"),
        ] {
            write_data_part(
                &data_dir,
                filename,
                &serde_json::json!([{"tweet": {
                    "id_str": id,
                    "created_at": "Fri Jan 10 12:00:00 +0000 2025",
                    "full_text": text,
                    "favorite_count": "42",
                    "entities": {"hashtags": [{"text": "archive"}]}
                }}]),
            );
        }
        let parser = ArchiveParser::new(temp_dir.path());
        let tweets = parser.parse_tweets().unwrap();
        assert_eq!(tweets.len(), 2);
        assert_eq!(tweets[0].id, "shared");
        assert_eq!(tweets[0].full_text, "Earlier part é 🦀");
        assert_eq!(tweets[0].favorite_count, 42);
        assert_eq!(tweets[0].hashtags, ["archive"]);
        assert_eq!(tweets[1].id, "alias");
    }

    #[test]
    fn multipart_tweet_copies_recover_reply_ancestry_without_mixing_conflicting_targets() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let record = |id| {
            serde_json::json!({"tweet": {
                "id_str": id,
                "created_at": "Fri Jan 10 12:00:00 +0000 2025",
                "full_text": "An unchanged archived reply"
            }})
        };
        let mut first = vec![record("missing"), record("empty"), record("conflicting")];
        for field in [
            "in_reply_to_status_id_str",
            "in_reply_to_user_id_str",
            "in_reply_to_screen_name",
        ] {
            first[1]["tweet"][field] = serde_json::json!("");
        }
        first[2]["tweet"]["in_reply_to_status_id_str"] = serde_json::json!("explicit-parent");
        write_data_part(&data_dir, "tweets.js", &serde_json::json!(first));
        let later: Vec<_> = ["missing", "empty", "conflicting"]
            .into_iter()
            .map(|id| {
                let mut value = record(id);
                value["tweet"]["in_reply_to_status_id_str"] = serde_json::json!("9007199254740995");
                value["tweet"]["in_reply_to_user_id_str"] = serde_json::json!("9007199254740993");
                value["tweet"]["in_reply_to_screen_name"] = serde_json::json!("archived_target");
                value
            })
            .collect();
        write_data_part(&data_dir, "tweets-part1.js", &serde_json::json!(later));

        let tweets = ArchiveParser::new(temp_dir.path()).parse_tweets().unwrap();
        assert_eq!(tweets.len(), 3);
        for id in ["missing", "empty"] {
            let tweet = tweets.iter().find(|tweet| tweet.id == id).unwrap();
            assert_eq!(
                tweet.in_reply_to_status_id.as_deref(),
                Some("9007199254740995")
            );
            assert_eq!(
                tweet.in_reply_to_user_id.as_deref(),
                Some("9007199254740993")
            );
            assert_eq!(
                tweet.in_reply_to_screen_name.as_deref(),
                Some("archived_target")
            );
        }
        let conflicting = tweets
            .iter()
            .find(|tweet| tweet.id == "conflicting")
            .unwrap();
        assert_eq!(
            conflicting.in_reply_to_status_id.as_deref(),
            Some("explicit-parent")
        );
        assert!(conflicting.in_reply_to_user_id.is_none());
        assert!(conflicting.in_reply_to_screen_name.is_none());
    }

    #[test]
    fn test_multipart_likes_merge_base_parts_and_alias_without_duplicates() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        write_data_part(
            &data_dir,
            "like.js",
            &serde_json::json!([
                {"like": {"tweetId": "one", "fullText": "Original"}},
                {"like": {"tweetId": "two", "fullText": ""}},
                {"like": {"tweetId": "whitespace", "fullText": " "}}
            ]),
        );
        write_data_part(
            &data_dir,
            "like-part1.js",
            &serde_json::json!([
                {"like": {"tweetId": "one", "fullText": "Duplicate", "expandedUrl": "https://x.com/u/status/one"}},
                {"like": {"tweetId": "two", "fullText": "From part"}},
                {"like": {"tweetId": "whitespace", "fullText": "Later"}}
            ]),
        );
        write_data_part(
            &data_dir,
            "likes-part2.js",
            &serde_json::json!([
                {"like": {"tweetId": "three"}}
            ]),
        );

        let parser = ArchiveParser::new(temp_dir.path());
        let likes = parser.parse_likes().unwrap();
        assert_eq!(likes.len(), 4);
        assert_eq!(likes[0].full_text.as_deref(), Some("Original"));
        assert_eq!(
            likes[0].expanded_url.as_deref(),
            Some("https://x.com/u/status/one")
        );
        assert_eq!(likes[1].tweet_id, "two");
        assert_eq!(likes[1].full_text.as_deref(), Some("From part"));
        assert_eq!(likes[2].full_text.as_deref(), Some(" "));
        assert_eq!(likes[3].tweet_id, "three");
        assert_eq!(likes[3].full_text, None);
    }

    #[test]
    fn singular_dm_archives_restore_conversations_across_parts_and_aliases() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        for (filename, conversation, id, text, time) in [
            ("direct-message.js", "direct", "a", "First", "12:00:00"),
            ("direct-message-part10.js", "direct", "b", "Last", "13:00:00"),
            ("direct-messages.js", "direct", "c", "Preferred copy", "14:00:00"),
            ("direct-message-part2.js", "direct", "c", "Duplicate", "14:00:00"),
            ("direct-message-group.js", "group", "d", "Group", "12:00:00"),
        ] {
            write_part(
                &data,
                filename,
                &serde_json::json!([{"dmConversation":{
                    "conversationId":conversation,"messages":[{"messageCreate":{
                        "id":id,"senderId":"sender","text":text,
                        "createdAt":format!("2018-12-31T{time}Z")
                    }}]
                }}]),
            );
        }
        write_part(
            &data,
            "direct-message-group-part12.js",
            &serde_json::json!([{"dmConversation":{
                "conversationId":"group","messages":[{"conversationNameUpdate":{
                    "name":"Weekend plans","createdAt":"2019-01-01T13:00:00Z",
                    "initiatingUserId":"owner"
                }}]
            }}]),
        );
        std::fs::write(data.join("direct-message-group-headers.js"), "invalid header").unwrap();
        let archive = ArchiveParser::new(dir.path()).parse_dm_archive().unwrap();
        assert_eq!(archive.conversations.len(), 2);
        let direct = &archive.conversations[0].messages;
        assert_eq!(direct.len(), 3);
        assert_eq!(direct[0].text, "First");
        assert_eq!(direct[1].text, "Last");
        assert_eq!(direct[2].text, "Preferred copy");
        let group = &archive.conversations[1].messages;
        assert_eq!(group.len(), 1);
        assert_eq!(group[0].text, "Group");
        let details = &archive.groups["group"];
        assert_eq!(
            details.latest_name.as_ref().map(|(_, name)| name.as_str()),
            Some("Weekend plans")
        );
        assert!(details.participant_ids.contains("owner"));
    }

    #[test]
    fn dm_media_paths_resolve_exact_files_in_the_matching_conversation_folder() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        for folder in [
            "direct_messages_media",
            "direct_messages_group_media",
            "tweets_media",
        ] {
            std::fs::create_dir_all(data.join(folder)).unwrap();
        }
        for file in [
            "direct_messages_media/100-photo.jpg",
            "direct_messages_media/100-movie.mp4",
            "direct_messages_media/200-group.gif",
            "direct_messages_group_media/100-wrongkind.jpg",
            "direct_messages_group_media/200-group.gif",
            "tweets_media/100-missing.jpg",
            "direct_messages_media/101-missing.jpg",
        ] {
            std::fs::write(data.join(file), b"media").unwrap();
        }
        std::fs::create_dir(data.join("direct_messages_media/100-directory.jpg")).unwrap();
        let direct_urls = [
            "https://ton.twitter.com/dm/photo.jpg?name=orig#preview",
            "https://video.twimg.com/dm_video/movie.mp4?tag=1",
            "https://ton.twitter.com/dm/missing.jpg",
            "https://ton.twitter.com/dm/wrongkind.jpg",
            "https://ton.twitter.com/dm/directory.jpg",
        ];
        write_part(
            &data,
            "direct-messages.js",
            &serde_json::json!([{"dmConversation": {
                "conversationId": "owner-friend", "messages": [{"messageCreate": {
                    "id": "100", "senderId": "owner", "recipientId": "friend", "text": "",
                    "createdAt": "2026-01-02T03:04:05Z", "mediaUrls": direct_urls
                }}]
            }}]),
        );
        let group_url = "https://video.twimg.com/dm_gif/group.gif#play";
        write_part(
            &data,
            "direct-messages-group-part1.js",
            &serde_json::json!([{"dmConversation": {
                "conversationId": "group-room", "messages": [{"messageCreate": {
                    "id": "200", "senderId": "friend", "recipientId": "0", "text": "Shared clip",
                    "createdAt": "2026-01-02T03:04:06Z", "mediaUrls": [group_url]
                }}]
            }}]),
        );

        let archive = ArchiveParser::new(dir.path()).parse_dm_archive().unwrap();
        let messages: HashMap<_, _> = archive
            .conversations
            .iter()
            .flat_map(|room| &room.messages)
            .map(|message| (message.id.as_str(), message))
            .collect();
        let direct = messages["100"];
        assert!(direct.text.is_empty());
        assert_eq!(direct.media_urls, direct_urls);
        assert_eq!(direct.media_paths.len(), 2);
        assert_eq!(
            direct.media_paths[direct_urls[0]],
            "data/direct_messages_media/100-photo.jpg"
        );
        assert_eq!(
            direct.media_paths[direct_urls[1]],
            "data/direct_messages_media/100-movie.mp4"
        );
        let group = messages["200"];
        assert_eq!(group.recipient_id, "group");
        assert_eq!(
            group.media_paths[group_url],
            "data/direct_messages_group_media/200-group.gif"
        );
    }

    #[test]
    fn dm_zip_inventory_never_guesses_ambiguous_or_unsafe_media_paths() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let urls = [
            "https://ton.twitter.com/dm/photo.jpg?download=1",
            "https://video.twimg.com/dm_video/ambiguous.mp4",
            "https://ton.twitter.com/dm/unsafe.jpg",
        ];
        write_part(
            &data,
            "direct-messages.js",
            &serde_json::json!([{"dmConversation": {
                "conversationId": "owner-friend", "messages": [{"messageCreate": {
                    "id": "100", "senderId": "owner", "recipientId": "friend", "text": "Photo",
                    "createdAt": "2026-01-02T03:04:05Z", "mediaUrls": urls
                }}]
            }}]),
        );
        let mut inventory = TweetMediaFiles::default();
        for file in [
            "direct_messages_media/100-photo.jpg",
            "direct_messages_media/100-ambiguous.mp4",
            "direct_messages_media/100-ambiguous.mp4",
            "direct_messages_media/nested/100-unsafe.jpg",
            "../direct_messages_media/100-unsafe.jpg",
            "direct_messages_group_media/100-unsafe.jpg",
        ] {
            inventory.register(Path::new(file));
        }
        let archive = ArchiveParser::new(dir.path())
            .with_zip_media(inventory)
            .parse_dm_archive()
            .unwrap();
        let message = &archive.conversations[0].messages[0];
        assert_eq!(message.media_urls, urls);
        assert_eq!(message.media_paths.len(), 1);
        assert_eq!(
            message.media_paths[urls[0]],
            "data/direct_messages_media/100-photo.jpg"
        );
        assert!(!data.join("direct_messages_media").exists());
    }

    #[test]
    fn test_multipart_direct_and_group_messages_merge_and_deduplicate() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        write_data_part(
            &data_dir,
            "direct-messages.js",
            &serde_json::json!([
                {"dmConversation": {"conversationId": "direct", "messages": [
                    {"messageCreate": {"id": "recovered", "text": "Incomplete copy"}},
                    {"messageCreate": {"id": "late", "senderId": "a", "text": "Second", "createdAt": "2025-01-10T13:00:00Z", "urls": [{"url":"short", "display":"label"}]}}
                ]}}
            ]),
        );
        write_data_part(
            &data_dir,
            "direct-messages-part1.js",
            &serde_json::json!([
                {"dmConversation": {"conversationId": "direct", "messages": [
                    {"welcomeMessageCreate": {"id": "recovered", "senderId": "b", "recipientId": "a", "text": "First 🦀", "createdAt": "2025-01-10T12:00:00Z"}},
                    {"welcomeMessageCreate": {"id": "late", "senderId": "a", "recipientId": "b", "text": "Duplicate", "createdAt": "2025-01-10T13:00:00Z", "mediaUrls":["unrelated"]}},
                    {"messageCreate": {"id":"late", "senderId":"a", "recipientId":"b", "text":"Second", "createdAt":"2025-01-10T13:00:00Z", "urls":[{"url":"short", "expanded":"destination"}], "mediaUrls":["photo"]}}
                ]}}
            ]),
        );
        write_data_part(
            &data_dir,
            "direct-messages-group-part2.js",
            &serde_json::json!([
                {"dmConversation": {"conversationId": "group", "messages": [
                    {"messageCreate": {"id": "group-message", "senderId": "c", "text": "Group message", "createdAt": "2025-01-10T14:00:00Z", "mediaUrls": ["https://example.com/photo.jpg"]}}
                ]}}
            ]),
        );

        let parser = ArchiveParser::new(temp_dir.path());
        let conversations = parser.parse_direct_messages().unwrap();
        assert_eq!(conversations.len(), 2);
        assert_eq!(conversations[0].conversation_id, "direct");
        assert_eq!(conversations[0].messages.len(), 2);
        assert_eq!(conversations[0].messages[0].id, "recovered");
        assert_eq!(conversations[0].messages[0].text, "First 🦀");
        assert_eq!(conversations[0].messages[0].recipient_id, "a");
        let overlap = &conversations[0].messages[1];
        assert_eq!(overlap.text, "Second");
        assert_eq!(overlap.recipient_id, "b");
        assert_eq!(overlap.urls.len(), 1);
        assert_eq!(overlap.urls[0].display_url.as_deref(), Some("label"));
        assert_eq!(overlap.urls[0].expanded_url.as_deref(), Some("destination"));
        assert_eq!(overlap.media_urls, ["photo"]);
        assert_eq!(conversations[1].messages[0].recipient_id, "group");
        assert_eq!(
            conversations[1].messages[0].media_urls,
            ["https://example.com/photo.jpg"]
        );
    }

    #[test]
    fn test_multipart_social_graph_merges_parts_without_base_files() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        for (stem, wrapper) in [
            ("follower", "follower"),
            ("following", "following"),
            ("block", "blocking"),
            ("mute", "muting"),
        ] {
            write_data_part(
                &data_dir,
                &format!("{stem}-part0.js"),
                &serde_json::json!([
                    {wrapper: {"accountId": "first", "userLink": "https://x.com/first"}}
                ]),
            );
            write_data_part(
                &data_dir,
                &format!("{stem}-part1.js"),
                &serde_json::json!([
                    {wrapper: {"accountId": "first", "userLink": "duplicate"}},
                    {wrapper: {"accountId": "second"}}
                ]),
            );
        }

        let parser = ArchiveParser::new(temp_dir.path());
        let followers = parser.parse_followers().unwrap();
        let following = parser.parse_following().unwrap();
        let blocks = parser.parse_blocks().unwrap();
        let mutes = parser.parse_mutes().unwrap();
        assert_eq!(followers.len(), 2);
        assert_eq!(following.len(), 2);
        assert_eq!(blocks.len(), 2);
        assert_eq!(mutes.len(), 2);
        assert_eq!(
            followers[0].user_link.as_deref(),
            Some("https://x.com/first")
        );
        assert_eq!(following[1].account_id, "second");
        assert_eq!(blocks[1].account_id, "second");
        assert_eq!(mutes[1].account_id, "second");
    }

    #[test]
    fn multipart_dm_sparse_bodies_recover_across_batches_and_parts() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let record = |id: &str, text: &str| {
            serde_json::json!({"dmConversation": {
                "conversationId": format!("room-{id}"),
                "messages": [{"messageCreate": {
                    "id": id, "senderId": "sender", "text": text,
                    "createdAt": "2025-01-10T12:00:00.123456789Z"
                }}]
            }})
        };
        let mut records = vec![record("target", "")];
        records.extend((0..PART_BATCH_SIZE).map(|i| record(&format!("filler-{i}"), "Filler")));
        let mut complete = record("target", "Recovered DM body 🐦");
        complete["dmConversation"]["messages"][0]["messageCreate"]["recipientId"] =
            "recipient".into();
        complete["dmConversation"]["messages"][0]["messageCreate"]["mediaUrls"] =
            serde_json::json!(["photo"]);
        records.push(complete);
        write_data_part(&data, "direct-messages.js", &serde_json::json!(records));

        let mut conflicting = record("target", "Different nonempty revision");
        conflicting["dmConversation"]["messages"][0]["messageCreate"]["mediaUrls"] =
            serde_json::json!(["wrong-revision"]);
        let mut sparse = record("target", "");
        sparse["dmConversation"]["messages"][0]["messageCreate"]["mediaUrls"] =
            serde_json::json!(["clip"]);
        write_data_part(
            &data,
            "direct-messages-part1.js",
            &serde_json::json!([conflicting, sparse]),
        );

        let parser = ArchiveParser::new(dir.path());
        let archive = parser.parse_dm_archive().unwrap();
        assert_eq!(archive.conversations.len(), PART_BATCH_SIZE + 1);
        let target = archive
            .conversations
            .iter()
            .find(|room| room.conversation_id == "room-target")
            .unwrap();
        assert_eq!(target.messages.len(), 1);
        assert_eq!(target.messages[0].text, "Recovered DM body 🐦");
        assert_eq!(target.messages[0].recipient_id, "recipient");
        assert_eq!(target.messages[0].media_urls, ["photo", "clip"]);

        // Missing required text remains malformed when no complete copy exists.
        let mut malformed = record("unrecoverable", "");
        malformed["dmConversation"]["messages"][0]["messageCreate"]
            .as_object_mut()
            .unwrap()
            .remove("text");
        write_data_part(
            &data,
            "direct-messages-part2.js",
            &serde_json::json!([malformed]),
        );
        assert!(format!("{:#}", parser.parse_dm_archive().unwrap_err()).contains("'text'"));
    }

    #[test]
    fn multipart_grok_sparse_bodies_recover_across_batches_and_parts() {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir(&data).unwrap();
        let record = |chat: &str, body: &str| {
            serde_json::json!({"grokChatItem": {
                "chatId": chat, "sender": "grok", "message": body,
                "createdAt": "2025-01-10T12:00:00.123456789Z"
            }})
        };
        let mut records = vec![record("target", "")];
        records.extend((0..PART_BATCH_SIZE).map(|i| record(&format!("filler-{i}"), "Filler")));
        let mut complete = record("target", "Recovered Grok body 🐦");
        complete["grokChatItem"]["grokMode"] = "normal".into();
        records.push(complete);
        write_data_part(&data, "grok-chat-item.js", &serde_json::json!(records));

        let mut conflicting = record("target", "Different nonempty revision");
        conflicting["grokChatItem"]["grokMode"] = "wrong-revision".into();
        let mut other_sender = record("target", "");
        other_sender["grokChatItem"]["sender"] = "user".into();
        let mut other_time = record("target", "");
        other_time["grokChatItem"]["createdAt"] = "2025-01-10T12:00:00.123456790Z".into();
        write_data_part(
            &data,
            "grok-chat-item-part1.js",
            &serde_json::json!([conflicting, record("target", ""), other_sender, other_time]),
        );

        let parser = ArchiveParser::new(dir.path());
        let messages = parser.parse_grok_messages().unwrap();
        assert_eq!(messages.len(), PART_BATCH_SIZE + 3);
        assert_eq!(messages[0].message, "Recovered Grok body 🐦");
        assert_eq!(messages[0].grok_mode.as_deref(), Some("normal"));
        assert!(
            messages
                .iter()
                .skip(PART_BATCH_SIZE + 1)
                .all(|message| message.message.is_empty() && message.grok_mode.is_none())
        );

        // A missing required body is not accepted as an empty archived message.
        let mut malformed = record("unrecoverable", "");
        malformed["grokChatItem"]
            .as_object_mut()
            .unwrap()
            .remove("message");
        write_data_part(
            &data,
            "grok-chat-item-part2.js",
            &serde_json::json!([malformed]),
        );
        assert!(format!("{:#}", parser.parse_grok_messages().unwrap_err()).contains("'message'"));
    }

    #[test]
    fn test_multipart_grok_preserves_distinct_messages_and_deduplicates_copies() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let question = serde_json::json!({"grokChatItem": {
            "chatId": "chat", "message": "Question?", "sender": "user",
            "createdAt": "2025-01-10T12:00:00.123Z", "grokMode": "normal"
        }});
        let answer = serde_json::json!({"grokChatItem": {
            "chatId": "chat", "message": "Answer", "sender": "grok",
            "createdAt": "2025-01-10T12:00:00.123Z", "grokMode": "normal"
        }});
        let duplicate_question = serde_json::json!({"grokChatItem": {
            "chatId": "chat", "message": "Later duplicate", "sender": "user",
            "createdAt": "2025-01-10T12:00:00.123Z", "grokMode": "other"
        }});
        let next_question = serde_json::json!({"grokChatItem": {
            "chatId": "chat", "message": "Another question?", "sender": "user",
            "createdAt": "2025-01-10T12:00:00.124Z", "grokMode": "normal"
        }});
        write_data_part(
            &data_dir,
            "grok-chat-item.js",
            &serde_json::json!([question]),
        );
        write_data_part(
            &data_dir,
            "grok-chat-item-part1.js",
            &serde_json::json!([duplicate_question, answer, next_question]),
        );

        let parser = ArchiveParser::new(temp_dir.path());
        let messages = parser.parse_grok_messages().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].message, "Question?");
        assert_eq!(messages[1].message, "Answer");
        assert_eq!(messages[2].message, "Another question?");
        assert_eq!(messages[0].created_at.timestamp_subsec_millis(), 123);
        assert_eq!(messages[2].created_at.timestamp_subsec_millis(), 124);
        assert_eq!(messages[0].grok_mode.as_deref(), Some("normal"));
        assert_eq!(messages[1].grok_mode.as_deref(), Some("normal"));
    }

    #[test]
    fn test_multipart_bookmarks_merge_aliases_and_hydrate_text() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        write_data_part(
            &data_dir,
            "bookmarks-part0.js",
            &serde_json::json!([
                {"bookmark": {"tweetId": "known"}}
            ]),
        );
        write_data_part(
            &data_dir,
            "bookmark-part1.js",
            &serde_json::json!([
                {"bookmark": {"tweetId": "known"}}, {"bookmark": {"tweetId": "unknown"}}
            ]),
        );
        let lookup = HashMap::from([("known".to_string(), "Full text 🦀".to_string())]);
        let parser = ArchiveParser::new(temp_dir.path());
        let bookmarks = parser.parse_bookmarks(&lookup).unwrap();
        assert_eq!(bookmarks.len(), 2);
        assert_eq!(bookmarks[0].full_text.as_deref(), Some("Full text 🦀"));
        assert_eq!(bookmarks[1].tweet_id, "unknown");
        assert_eq!(bookmarks[1].full_text, None);
    }

    #[test]
    fn test_multipart_invalid_parts_report_the_source_file() {
        for content in [
            "window.YTD.like.part1 = [broken",
            "window.YTD.like.part1 = {};",
        ] {
            let temp_dir = TempDir::new().unwrap();
            let data_dir = temp_dir.path().join("data");
            std::fs::create_dir_all(&data_dir).unwrap();
            write_data_part(&data_dir, "like.js", &serde_json::json!([]));
            std::fs::write(data_dir.join("like-part1.js"), content).unwrap();
            let parser = ArchiveParser::new(temp_dir.path());
            let error = parser.parse_likes().unwrap_err();
            assert!(error.to_string().contains("like-part1.js"), "{error:#}");
        }
    }

    #[test]
    fn test_multipart_missing_optional_datasets_are_empty() {
        let temp_dir = TempDir::new().unwrap();
        let parser = ArchiveParser::new(temp_dir.path());
        assert!(parser.parse_tweets().unwrap().is_empty());
        assert!(parser.parse_likes().unwrap().is_empty());
        assert!(parser.parse_direct_messages().unwrap().is_empty());
        assert!(parser.parse_grok_messages().unwrap().is_empty());
        assert!(parser.parse_bookmarks(&HashMap::new()).unwrap().is_empty());
        assert!(parser.parse_followers().unwrap().is_empty());
        assert!(parser.parse_following().unwrap().is_empty());
        assert!(parser.parse_blocks().unwrap().is_empty());
        assert!(parser.parse_mutes().unwrap().is_empty());
    }

    #[test]
    fn test_parse_x_date() {
        let date = ArchiveParser::parse_x_date("Fri Jan 09 15:12:21 +0000 2026");
        assert!(date.is_some());
        let dt = date.unwrap();
        assert_eq!(dt.year(), 2026);
        assert_eq!(dt.month(), 1);
        assert_eq!(dt.day(), 9);
        assert_eq!(dt.hour(), 15);
        assert_eq!(dt.minute(), 12);
        assert_eq!(dt.second(), 21);
    }

    #[test]
    fn test_parse_x_date_invalid() {
        let date = ArchiveParser::parse_x_date("invalid date string");
        assert!(date.is_none());
    }

    #[test]
    fn test_parse_x_date_empty() {
        let date = ArchiveParser::parse_x_date("");
        assert!(date.is_none());
    }

    #[test]
    fn test_parse_iso_date() {
        let date = ArchiveParser::parse_iso_date("2025-11-06T23:32:43.358Z");
        assert!(date.is_some());
        let dt = date.unwrap();
        assert_eq!(dt.year(), 2025);
        assert_eq!(dt.month(), 11);
        assert_eq!(dt.day(), 6);
    }

    #[test]
    fn test_parse_iso_date_invalid() {
        let date = ArchiveParser::parse_iso_date("not a date");
        assert!(date.is_none());
    }

    #[test]
    fn test_parse_js_file_valid() {
        let temp_dir = TempDir::new().unwrap();
        let parser = ArchiveParser::new(temp_dir.path());

        let content = r#"window.YTD.tweets.part0 = [{"tweet": {"id": "123"}}]"#;
        let result = parser.parse_js_file(content);
        assert!(result.is_ok());

        let value = result.unwrap();
        assert!(value.is_array());
        assert_eq!(value.as_array().unwrap().len(), 1);
    }

    #[test]
    fn test_parse_js_file_empty_array() {
        let temp_dir = TempDir::new().unwrap();
        let parser = ArchiveParser::new(temp_dir.path());

        let content = r"window.YTD.likes.part0 = []";
        let result = parser.parse_js_file(content);
        assert!(result.is_ok());

        let value = result.unwrap();
        assert!(value.is_array());
        assert_eq!(value.as_array().unwrap().len(), 0);
    }

    #[test]
    fn test_parse_js_file_invalid_no_equals() {
        let temp_dir = TempDir::new().unwrap();
        let parser = ArchiveParser::new(temp_dir.path());

        let content = r"window.YTD.tweets.part0";
        let result = parser.parse_js_file(content);
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_js_file_invalid_json() {
        let temp_dir = TempDir::new().unwrap();
        let parser = ArchiveParser::new(temp_dir.path());

        let content = r"window.YTD.tweets.part0 = {invalid json";
        let result = parser.parse_js_file(content);
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_manifest_missing_file() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let result = parser.parse_manifest();
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_hashtags() {
        let json = serde_json::json!([
            {"text": "rust"},
            {"text": "programming"},
            {"text": "code"}
        ]);
        let hashtags = ArchiveParser::parse_hashtags(&json);
        assert_eq!(hashtags.len(), 3);
        assert!(hashtags.contains(&"rust".to_string()));
        assert!(hashtags.contains(&"programming".to_string()));
        assert!(hashtags.contains(&"code".to_string()));
    }

    #[test]
    fn test_parse_hashtags_empty() {
        let json = serde_json::json!([]);
        let hashtags = ArchiveParser::parse_hashtags(&json);
        assert_eq!(hashtags, Vec::<String>::new());
    }

    #[test]
    fn test_parse_hashtags_null() {
        let json = serde_json::json!(null);
        let hashtags = ArchiveParser::parse_hashtags(&json);
        assert_eq!(hashtags, Vec::<String>::new());
    }

    #[test]
    fn test_parse_user_mentions() {
        let json = serde_json::json!([
            {"id_str": "123", "screen_name": "alice", "name": "Alice Smith"},
            {"id_str": "456", "screen_name": "bob"}
        ]);
        let mentions = ArchiveParser::parse_user_mentions(&json);
        assert_eq!(mentions.len(), 2);
        assert_eq!(mentions[0].id, "123");
        assert_eq!(mentions[0].screen_name, "alice");
        assert_eq!(mentions[0].name, Some("Alice Smith".to_string()));
        assert_eq!(mentions[1].id, "456");
        assert_eq!(mentions[1].screen_name, "bob");
        assert_eq!(mentions[1].name, None);
    }

    #[test]
    fn test_parse_user_mentions_missing_required_fields() {
        let json = serde_json::json!([
            {"id_str": "123"},  // missing screen_name
            {"screen_name": "bob"}  // missing id_str
        ]);
        let mentions = ArchiveParser::parse_user_mentions(&json);
        assert!(mentions.is_empty());
    }

    #[test]
    fn test_parse_urls() {
        let json = serde_json::json!([
            {
                "url": "https://t.co/abc",
                "expanded_url": "https://example.com/page",
                "display_url": "example.com/page"
            },
            {
                "url": "https://t.co/xyz"
            }
        ]);
        let urls = ArchiveParser::parse_urls(&json);
        assert_eq!(urls.len(), 2);
        assert_eq!(urls[0].url, "https://t.co/abc");
        assert_eq!(
            urls[0].expanded_url,
            Some("https://example.com/page".to_string())
        );
        assert_eq!(urls[0].display_url, Some("example.com/page".to_string()));
        assert_eq!(urls[1].url, "https://t.co/xyz");
        assert_eq!(urls[1].expanded_url, None);
    }

    #[test]
    fn test_parse_media() {
        let json = serde_json::json!([
            {
                "id_str": "media123",
                "type": "photo",
                "media_url_https": "https://pbs.twimg.com/media/123.jpg"
            },
            {
                "id_str": "media456",
                "type": "video",
                "media_url": "https://pbs.twimg.com/media/456.mp4"
            }
        ]);
        let media = ArchiveParser::parse_media(&json);
        assert_eq!(media.len(), 2);
        assert_eq!(media[0].id, "media123");
        assert_eq!(media[0].media_type, "photo");
        assert_eq!(media[0].url, "https://pbs.twimg.com/media/123.jpg");
        assert_eq!(media[1].id, "media456");
        assert_eq!(media[1].media_type, "video");
        assert_eq!(media[1].url, "https://pbs.twimg.com/media/456.mp4");
    }

    #[test]
    fn circle_media_and_mentions_survive_directory_and_zip_imports_with_unsuffixed_ids() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        let folder = data.join("twitter_circle_tweet_media");
        std::fs::create_dir_all(&folder).unwrap();
        let relative = Path::new("twitter_circle_tweet_media/42-circle.jpg");
        std::fs::write(data.join(relative), b"photo").unwrap();
        write_part(
            &data,
            "twitter-circle-tweet.js",
            &serde_json::json!([{"tweet":{
                "id":"42", "created_at":"Fri Jan 09 15:12:21 +0000 2026", "full_text":"Circle photo",
                "entities":{
                    "user_mentions":[{"id":9007199254740993_u64,"screen_name":"friend"}],
                    "media":[{"id":"9007199254740995","type":"photo","media_url":"https://pbs.twimg.com/media/circle.jpg","ext_alt_text":"A circle of friends"}]
                },
                "extended_entities":{"media":[{"id":9007199254740995_u64,"type":"photo","media_url_https":"https://pbs.twimg.com/media/circle.jpg"}]}
            }}]),
        );
        let directory_tweets = ArchiveParser::new(archive.path()).parse_tweets().unwrap();
        std::fs::remove_file(data.join(relative)).unwrap();
        let mut files = TweetMediaFiles::default();
        files.register(relative);
        let zip_tweets = ArchiveParser::new(archive.path())
            .with_zip_media(files)
            .parse_tweets()
            .unwrap();
        for tweets in [directory_tweets, zip_tweets] {
            let tweet = &tweets[0];
            assert_eq!(tweet.user_mentions.len(), 1);
            assert_eq!(tweet.user_mentions[0].id, "9007199254740993");
            assert_eq!(tweet.media.len(), 1);
            assert_eq!(tweet.media[0].id, "9007199254740995");
            assert_eq!(
                tweet.media[0].alt_text.as_deref(),
                Some("A circle of friends")
            );
            assert_eq!(
                tweet.media[0].local_path.as_deref(),
                Some("data/twitter_circle_tweet_media/42-circle.jpg")
            );
        }
    }

    #[test]
    fn local_media_uses_the_archived_file_and_never_guesses_between_videos() {
        let archive = TempDir::new().unwrap();
        let data = archive.path().join("data");
        let folder = data.join("community_tweet_media");
        std::fs::create_dir_all(&folder).unwrap();
        for file in [
            "21-image.jpg",
            "21-archived.mp4",
            "22-other.mp4",
            "23-first.mp4",
            "23-second.mp4",
        ] {
            std::fs::write(folder.join(file), b"media").unwrap();
        }
        let video = serde_json::json!({
            "id_str":"video", "type":"video", "media_url_https":"https://pbs.twimg.com/poster.jpg",
            "video_info":{"variants":[
                {"content_type":"application/x-mpegURL","url":"https://video.twimg.com/master.m3u8"},
                {"content_type":"video/mp4","url":"https://video.twimg.com/online.mp4","bitrate":"832000"}
            ]}
        });
        let photo = serde_json::json!({
            "id_str":"photo", "type":"photo", "media_url_https":"https://pbs.twimg.com/image.jpg?name=large"
        });
        let make = |id: &str, attachments: Vec<Value>| {
            serde_json::json!({"communityTweet":{
                "id_str": id, "created_at":"Fri Jan 10 12:00:00 +0000 2025", "full_text":"post",
                "entities":{"media":[{"id_str":"photo","type":"photo","media_url":"https://pbs.twimg.com/image.jpg","ext_alt_text":"Snow at night"}]},
                "extended_entities":{"media":attachments}
            }})
        };
        write_part(
            &data,
            "community-tweet.js",
            &serde_json::json!([
                make("21", vec![photo, video.clone()]),
                make(
                    "22",
                    vec![
                        video.clone(),
                        serde_json::json!({"id_str":"second","type":"animated_gif","media_url_https":"https://pbs.twimg.com/poster.gif"})
                    ]
                ),
                make("23", vec![video])
            ]),
        );
        let tweets = ArchiveParser::new(archive.path()).parse_tweets().unwrap();
        let media = &tweets[0].media;
        assert_eq!(
            media[0].local_path.as_deref(),
            Some("data/community_tweet_media/21-image.jpg")
        );
        assert_eq!(media[0].alt_text.as_deref(), Some("Snow at night"));
        assert_eq!(
            media[1].local_path.as_deref(),
            Some("data/community_tweet_media/21-archived.mp4")
        );
        assert_eq!(media[1].url, "https://pbs.twimg.com/poster.jpg");
        assert_eq!(
            media[1].playback_url(),
            Some("https://video.twimg.com/online.mp4")
        );
        assert_eq!(media[1].video_variants[1].bitrate, Some(832000));
        assert!(
            tweets[1..]
                .iter()
                .flat_map(|tweet| &tweet.media)
                .all(|media| media.local_path.is_none())
        );
        let legacy: TweetMedia = serde_json::from_value(serde_json::json!({
            "id":"original", "media_type":"photo", "url":"https://pbs.twimg.com/image.jpg", "local_path":null
        })).unwrap();
        assert!(legacy.video_variants.is_empty());
        assert!(legacy.alt_text.is_none());
    }

    #[test]
    fn test_parse_media_default_type() {
        let json = serde_json::json!([
            {
                "id_str": "media123",
                "media_url_https": "https://pbs.twimg.com/media/123.jpg"
            }
        ]);
        let media = ArchiveParser::parse_media(&json);
        assert_eq!(media.len(), 1);
        assert_eq!(media[0].media_type, "photo"); // default
    }

    #[test]
    fn test_parse_dm_urls() {
        let json = serde_json::json!([
            {
                "url": "https://t.co/test",
                "expanded": "https://example.com",
                "display": "example.com"
            }
        ]);
        let urls = ArchiveParser::parse_dm_urls(&json);
        assert_eq!(urls.len(), 1);
        assert_eq!(urls[0].url, "https://t.co/test");
        assert_eq!(
            urls[0].expanded_url,
            Some("https://example.com".to_string())
        );
        assert_eq!(urls[0].display_url, Some("example.com".to_string()));
    }

    #[test]
    fn test_archive_parser_new() {
        let parser = ArchiveParser::new("/some/path");
        assert_eq!(parser.archive_path, std::path::PathBuf::from("/some/path"));
    }

    #[test]
    fn test_read_data_file_nonexistent() {
        let temp_dir = TempDir::new().unwrap();
        let parser = ArchiveParser::new(temp_dir.path());

        // Reading a nonexistent file should return an empty array
        let result = parser.read_data_file("nonexistent.js");
        assert!(result.is_ok());
        let value = result.unwrap();
        assert!(value.is_array());
        assert_eq!(value.as_array().unwrap().len(), 0);
    }

    #[test]
    fn test_read_data_file_with_data() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.test.part0 = [{"key": "value"}]"#;
        std::fs::write(data_dir.join("test.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let result = parser.read_data_file("test.js");
        assert!(result.is_ok());
        let value = result.unwrap();
        assert!(value.is_array());
        assert_eq!(value.as_array().unwrap().len(), 1);
    }

    #[test]
    fn test_list_data_files() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        // Create some test files
        std::fs::write(data_dir.join("tweets.js"), "").unwrap();
        std::fs::write(data_dir.join("likes.js"), "").unwrap();
        std::fs::write(data_dir.join("other.txt"), "").unwrap(); // should be ignored

        let parser = ArchiveParser::new(temp_dir.path());
        let files = parser.list_data_files().unwrap();

        assert!(files.contains(&"tweets.js".to_string()));
        assert!(files.contains(&"likes.js".to_string()));
        assert!(!files.contains(&"other.txt".to_string()));
    }

    // =========================================================================
    // Full Parsing Tests (end-to-end)
    // =========================================================================

    #[test]
    fn test_parse_tweets_full() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.tweets.part0 = [
            {
                "tweet": {
                    "id_str": "1234567890",
                    "created_at": "Fri Jan 10 12:00:00 +0000 2025",
                    "full_text": "Hello world! #test @mention",
                    "source": "<a href=\"https://x.com\">X Web App</a>",
                    "favorite_count": "42",
                    "retweet_count": "7",
                    "lang": "en",
                    "entities": {
                        "hashtags": [{"text": "test"}],
                        "user_mentions": [{"id_str": "999", "screen_name": "mention", "name": "User"}],
                        "urls": []
                    }
                }
            }
        ]"#;
        std::fs::write(data_dir.join("tweets.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let tweets = parser.parse_tweets().unwrap();

        assert_eq!(tweets.len(), 1);
        assert_eq!(tweets[0].id, "1234567890");
        assert_eq!(tweets[0].full_text, "Hello world! #test @mention");
        assert_eq!(tweets[0].favorite_count, 42);
        assert_eq!(tweets[0].retweet_count, 7);
        assert_eq!(tweets[0].hashtags, vec!["test".to_string()]);
        assert_eq!(tweets[0].user_mentions.len(), 1);
        assert_eq!(tweets[0].user_mentions[0].screen_name, "mention");
    }

    #[test]
    fn test_parse_tweets_parts_combines_and_dedupes() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let part1 = r#"window.YTD.tweets.part0 = [
            {
                "tweet": {
                    "id_str": "t1",
                    "created_at": "Fri Jan 10 12:00:00 +0000 2025",
                    "full_text": "First part",
                    "source": "web",
                    "favorite_count": "1",
                    "retweet_count": "0",
                    "lang": "en",
                    "entities": {"hashtags": [], "user_mentions": [], "urls": []}
                }
            }
        ]"#;

        let part2 = r#"window.YTD.tweets.part1 = [
            {
                "tweet": {
                    "id_str": "t2",
                    "created_at": "Fri Jan 10 12:01:00 +0000 2025",
                    "full_text": "Second part",
                    "source": "web",
                    "favorite_count": "2",
                    "retweet_count": "0",
                    "lang": "en",
                    "entities": {"hashtags": [], "user_mentions": [], "urls": []}
                }
            },
            {
                "tweet": {
                    "id_str": "t1",
                    "created_at": "Fri Jan 10 12:00:00 +0000 2025",
                    "full_text": "Duplicate from part2",
                    "source": "web",
                    "favorite_count": "1",
                    "retweet_count": "0",
                    "lang": "en",
                    "entities": {"hashtags": [], "user_mentions": [], "urls": []}
                }
            }
        ]"#;

        std::fs::write(data_dir.join("tweets-part1.js"), part1).unwrap();
        std::fs::write(data_dir.join("tweets-part2.js"), part2).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let tweets = parser.parse_tweets().unwrap();

        let ids: std::collections::HashSet<_> = tweets.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(tweets.len(), 2);
        assert!(ids.contains("t1"));
        assert!(ids.contains("t2"));
    }

    #[test]
    fn test_parse_tweets_with_retweet() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.tweets.part0 = [
            {
                "tweet": {
                    "id_str": "111",
                    "created_at": "Fri Jan 10 12:00:00 +0000 2025",
                    "full_text": "RT @someone: Original tweet content",
                    "source": "web",
                    "favorite_count": "0",
                    "retweet_count": "0",
                    "retweeted": true,
                    "entities": {"hashtags": [], "user_mentions": [], "urls": []}
                }
            }
        ]"#;
        std::fs::write(data_dir.join("tweets.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let tweets = parser.parse_tweets().unwrap();

        assert_eq!(tweets.len(), 1);
        assert!(tweets[0].is_retweet);
    }

    #[test]
    fn archived_references_keep_complete_bodies_metadata_and_only_two_levels() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let data = dir.path().join("data");
        std::fs::create_dir_all(data.join("tweets_media"))?;
        std::fs::write(data.join("tweets_media/original-image.jpg"), b"photo")?;
        write_part(&data, "tweets.js", &serde_json::json!([{"tweet": {
            "id_str":"outer", "created_at":"Wed May 24 20:17:19 +0000 2017",
            "full_text":"RT @source: truncated preview…",
            "retweeted_status": {
                "id_str":"original", "created_at":"2017-05-23T19:00:00Z", "text":"short",
                "user":{"id":9_007_199_254_740_993_u64,"screen_name":"source","name":"原著者"},
                "entities":{"media":[{
                    "id_str":"attachment", "type":"photo",
                    "media_url_https":"https://pbs.example/image.jpg", "ext_alt_text":"referenceaurora"
                }]},
                "extended_tweet":{
                    "full_text":"Complete retweeted body with originaltailmarker 🐦",
                    "entities":{"urls":[{"url":"https://t.co/q","expanded_url":"https://source.example/originaldestination"}]}
                },
                "quoted_status":{
                    "id_str":"quote", "full_text":"Quoted text with quotetailmarker",
                    "quoted_status":{"id_str":"too-deep","full_text":"unsearchablegrandchild"},
                    "retweeted_status":{"id_str":"also-deep","text":"unsearchablegreatgrandchild"}
                }
            }
        }}]));
        let tweets = ArchiveParser::new(dir.path()).parse_tweets()?;
        assert_eq!(tweets.len(), 1);
        let tweet = &tweets[0];
        assert_eq!(tweet.id, "outer");
        assert_eq!(tweet.full_text, "RT @source: truncated preview…");
        assert_eq!(tweet.referenced_tweets.len(), 2);
        let original = &tweet.referenced_tweets[0];
        assert_eq!(original.kind, TweetReferenceKind::Retweet);
        assert_eq!(original.id, "original");
        assert_eq!(original.author.as_ref().unwrap().id.as_deref(), Some("9007199254740993"));
        assert_eq!(original.author.as_ref().unwrap().name.as_deref(), Some("原著者"));
        assert_eq!(original.created_at.unwrap().to_rfc3339(), "2017-05-23T19:00:00+00:00");
        assert_eq!(original.media[0].local_path.as_deref(), Some("data/tweets_media/original-image.jpg"));
        assert_eq!(tweet.referenced_tweets[1].kind, TweetReferenceKind::Quote);
        let text = tweet.searchable_text();
        for expected in ["originaltailmarker", "quotetailmarker", "referenceaurora", "originaldestination"] {
            assert!(text.contains(expected), "{expected}");
        }
        assert!(!text.contains("unsearchable"));
        Ok(())
    }

    #[test]
    fn archived_reference_targets_disagree_without_borrowing_nested_bodies() {
        let tweet = serde_json::json!({
            "id_str":"outer",
            "retweeted_status_id_str":"expected-retweet",
            "retweeted_status":{
                "id_str":"wrong-retweet", "full_text":"wrongbody",
                "quoted_status":{"id_str":"unrelated-quote","full_text":"wrongquote"}
            }
        });
        let references = ArchiveParser::parse_tweet_references(&tweet);
        assert_eq!(references.len(), 1);
        assert_eq!(references[0].id, "expected-retweet");
        assert!(references[0].full_text.is_none() && references[0].author.is_none());
        for quoted in [serde_json::Value::Null, serde_json::json!({"id_str":"wrong", "text":"wrongbody"})] {
            let references = ArchiveParser::parse_tweet_references(&serde_json::json!({
                "id_str":"outer", "quoted_status_id":9_007_199_254_740_995_u64, "quoted_status":quoted
            }));
            assert_eq!(references.len(), 1);
            assert_eq!(references[0].id, "9007199254740995");
            assert!(references[0].full_text.is_none());
        }
        for invalid in [serde_json::json!({}), serde_json::json!([]), serde_json::json!(true), serde_json::json!({"id_str":"outer","text":"self"})] {
            assert_eq!(
                ArchiveParser::parse_tweet_references(&serde_json::json!({
                    "id_str":"outer", "quoted_status":invalid
                })),
                Vec::<TweetReference>::new()
            );
        }
    }

    #[test]
    fn archived_quote_pointer_recovers_body_from_matching_retweet_only() {
        let nested = serde_json::json!({
            "id_str":"retweet",
            "quoted_status":{
                "id_str":"quote", "full_text":"retained tail",
                "user":{"id_str":"author", "screen_name":"quoted_author"},
                "entities":{"urls":[{
                    "url":"https://t.co/link", "expanded_url":"https://example.org/retained"
                }]}
            }
        });
        for top in [Value::Null, serde_json::json!({}), serde_json::json!({"id_str":"quote"})] {
            let references = ArchiveParser::parse_tweet_references(&serde_json::json!({
                "id_str":"outer", "quoted_status_id_str":"quote",
                "quoted_status":top, "retweeted_status":nested
            }));
            assert_eq!(references.len(), 2);
            assert_eq!(references[1].id, "quote");
            assert_eq!(references[1].full_text.as_deref(), Some("retained tail"));
            assert_eq!(references[1].author.as_ref().unwrap().id.as_deref(), Some("author"));
            assert_eq!(references[1].urls[0].expanded_url.as_deref(), Some("https://example.org/retained"));
        }
        // An empty object carries no quote identity and must not mask the
        // expanded quote belonging to a verified retweet.
        let references = ArchiveParser::parse_tweet_references(&serde_json::json!({
            "id_str":"outer", "quoted_status":{}, "retweeted_status":nested
        }));
        assert_eq!(references.len(), 2);
        assert_eq!(references[1].full_text.as_deref(), Some("retained tail"));

        for (retweet_id, quote_id, top) in [
            ("wrong-retweet", "quote", Value::Null),
            ("retweet", "another-quote", Value::Null),
            ("retweet", "quote", serde_json::json!({"id_str":"quote", "full_text":"new revision"})),
            ("retweet", "quote", serde_json::json!({"id_str":"quote", "user":{"id_str":"different-author"}})),
        ] {
            let references = ArchiveParser::parse_tweet_references(&serde_json::json!({
                "id_str":"outer", "retweeted_status_id_str":retweet_id,
                "quoted_status_id_str":quote_id, "quoted_status":top,
                "retweeted_status":nested
            }));
            assert_eq!(references.len(), 2);
            assert_eq!(references[1].id, quote_id);
            assert_eq!(references[1].full_text.as_deref(), top["full_text"].as_str());
            assert_eq!(references[1].urls, Vec::<TweetUrl>::new());
        }
    }

    #[test]
    fn retweet_identity_uses_status_evidence_in_modern_and_legacy_archives() {
        let cases = [
            ("original-true", "An original post", serde_json::json!({"retweeted":true}), false),
            ("original-false", "An original post", serde_json::json!({"retweeted":false}), false),
            ("flattened-false", "RT @Account_42: Original content 🦀", serde_json::json!({"retweeted":false}), true),
            ("flattened-absent", "RT @Abc_01234567890: Original content", serde_json::json!({}), true),
            ("structural", "An unprefixed archived retweet", serde_json::json!({
                "retweeted":false, "retweeted_status":{"id_str":"original","text":"Original content"}
            }), true),
            ("empty-retweet", "An unavailable original", serde_json::json!({"retweeted_status":{}}), true),
            ("null-retweet", "An original post", serde_json::json!({"retweeted_status":null}), false),
            ("boolean-retweet", "An original post", serde_json::json!({"retweeted_status":false}), false),
            ("string-retweet", "An original post", serde_json::json!({"retweeted_status":"original"}), false),
            ("flattened-null", "RT @someone: An unavailable original", serde_json::json!({"retweeted_status":null}), true),
            ("quote", "My own commentary", serde_json::json!({
                "retweeted":true, "quoted_status":{"id_str":"quoted","text":"RT @someone: Quoted content"}
            }), false),
            ("quote-with-rt-commentary", "RT @someone: My own quoted commentary", serde_json::json!({
                "quoted_status":{"id_str":"quoted","text":"Original content"}
            }), false),
            ("empty-quote", "RT @someone: My own quoted commentary", serde_json::json!({"quoted_status":{}}), false),
            ("retweet-of-quote", "An archived retweet of a quote", serde_json::json!({
                "retweeted_status":{"id_str":"original"}, "quoted_status":{"id_str":"quoted"}
            }), true),
            ("prose", "RT @someone means a repost", serde_json::json!({}), false),
            ("no-handle", "RT @: Original content", serde_json::json!({}), false),
            ("long-handle", "RT @abcdefghijklmnop: Original content", serde_json::json!({}), false),
            ("punctuation", "RT @some-one: Original content", serde_json::json!({}), false),
            ("unicode-handle", "RT @someóne: Original content", serde_json::json!({}), false),
            ("no-separator", "RT @someone:Original content", serde_json::json!({}), false),
            ("no-body", "RT @someone: ", serde_json::json!({}), false),
            ("blank-body", "RT @someone: \n\t", serde_json::json!({}), false),
            ("lowercase", "rt @someone: Original content", serde_json::json!({}), false),
            ("leading-space", " RT @someone: Original content", serde_json::json!({}), false),
        ];
        for legacy in [false, true] {
            let dir = TempDir::new().unwrap();
            let data = dir.path().join("data");
            std::fs::create_dir(&data).unwrap();
            let records: Vec<_> = cases
                .iter()
                .map(|(id, text, metadata, _)| {
                    let mut tweet = metadata.clone();
                    tweet["id_str"] = serde_json::json!(id);
                    tweet["created_at"] = serde_json::json!("Fri Jan 10 12:00:00 +0000 2025");
                    tweet[if legacy { "text" } else { "full_text" }] = serde_json::json!(text);
                    if legacy { tweet } else { serde_json::json!({"tweet":tweet}) }
                })
                .collect();
            if legacy {
                let js = data.join("js");
                std::fs::create_dir_all(js.join("tweets")).unwrap();
                std::fs::write(js.join("user_details.js"),
                    r#"var user_details = {"id_str":"1","screen_name":"archivist"};"#).unwrap();
                std::fs::write(js.join("tweet_index.js"), format!("var tweet_index = {};",
                    serde_json::json!([{"file_name":"data/js/tweets/2025_01.js","tweet_count":records.len()}])
                )).unwrap();
                std::fs::write(js.join("tweets/2025_01.js"), format!("Grailbird.data.tweets_2025_01 = {};",
                    serde_json::json!(records)
                )).unwrap();
            } else {
                write_part(&data, "tweets.js", &serde_json::json!(records));
            }
            let tweets = ArchiveParser::new(dir.path()).parse_tweets().unwrap();
            assert_eq!(tweets.len(), cases.len());
            for (tweet, (id, text, _, expected)) in tweets.iter().zip(&cases) {
                assert_eq!(tweet.id, *id);
                assert_eq!(tweet.full_text, *text);
                assert_eq!(tweet.is_retweet, *expected, "{id}, legacy={legacy}");
            }
        }
    }

    #[test]
    fn test_parse_tweets_reply() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.tweets.part0 = [
            {
                "tweet": {
                    "id_str": "222",
                    "created_at": "Fri Jan 10 12:00:00 +0000 2025",
                    "full_text": "@user This is a reply",
                    "source": "web",
                    "favorite_count": "5",
                    "retweet_count": "1",
                    "in_reply_to_status_id_str": "111",
                    "in_reply_to_user_id_str": "999",
                    "in_reply_to_screen_name": "user",
                    "entities": {"hashtags": [], "user_mentions": [], "urls": []}
                }
            }
        ]"#;
        std::fs::write(data_dir.join("tweets.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let tweets = parser.parse_tweets().unwrap();

        assert_eq!(tweets.len(), 1);
        assert_eq!(tweets[0].in_reply_to_status_id, Some("111".to_string()));
        assert_eq!(tweets[0].in_reply_to_user_id, Some("999".to_string()));
        assert_eq!(tweets[0].in_reply_to_screen_name, Some("user".to_string()));
    }

    #[test]
    fn test_parse_likes_full() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.like.part0 = [
            {
                "like": {
                    "tweetId": "9876543210",
                    "fullText": "Great content!",
                    "expandedUrl": "https://x.com/user/status/9876543210"
                }
            },
            {
                "like": {
                    "tweetId": "9876543211"
                }
            }
        ]"#;
        std::fs::write(data_dir.join("like.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let likes = parser.parse_likes().unwrap();

        assert_eq!(likes.len(), 2);
        assert_eq!(likes[0].tweet_id, "9876543210");
        assert_eq!(likes[0].full_text, Some("Great content!".to_string()));
        assert_eq!(
            likes[0].expanded_url,
            Some("https://x.com/user/status/9876543210".to_string())
        );
        assert_eq!(likes[1].tweet_id, "9876543211");
        assert_eq!(likes[1].full_text, None);
    }

    #[test]
    fn test_parse_likes_fallback_likes_js() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.likes.part0 = [
            {
                "like": {
                    "tweetId": "111222333",
                    "fullText": "Likes file variant",
                    "expandedUrl": "https://example.com/likes"
                }
            }
        ]"#;
        std::fs::write(data_dir.join("likes.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let likes = parser.parse_likes().unwrap();

        assert_eq!(likes.len(), 1);
        assert_eq!(likes[0].tweet_id, "111222333");
        assert_eq!(likes[0].full_text, Some("Likes file variant".to_string()));
        assert_eq!(
            likes[0].expanded_url,
            Some("https://example.com/likes".to_string())
        );
    }

    #[test]
    fn test_parse_direct_messages_full() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.direct_messages.part0 = [
            {
                "dmConversation": {
                    "conversationId": "conv123",
                    "messages": [
                        {
                            "messageCreate": {
                                "id": "msg1",
                                "senderId": "user1",
                                "recipientId": "user2",
                                "text": "Hello!",
                                "createdAt": "2025-01-10T12:00:00.000Z",
                                "urls": [],
                                "mediaUrls": []
                            }
                        },
                        {
                            "messageCreate": {
                                "id": "msg2",
                                "senderId": "user2",
                                "recipientId": "user1",
                                "text": "Hi there!",
                                "createdAt": "2025-01-10T12:01:00.000Z",
                                "urls": [],
                                "mediaUrls": []
                            }
                        }
                    ]
                }
            }
        ]"#;
        std::fs::write(data_dir.join("direct-messages.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let conversations = parser.parse_direct_messages().unwrap();

        assert_eq!(conversations.len(), 1);
        assert_eq!(conversations[0].conversation_id, "conv123");
        assert_eq!(conversations[0].messages.len(), 2);
        assert_eq!(conversations[0].messages[0].id, "msg1");
        assert_eq!(conversations[0].messages[0].text, "Hello!");
        assert_eq!(conversations[0].messages[1].id, "msg2");
        assert_eq!(conversations[0].messages[1].text, "Hi there!");
    }

    #[test]
    fn test_parse_direct_messages_group_parts() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let part1 = r#"window.YTD.direct_messages.part0 = [
            {
                "dmConversation": {
                    "conversationId": "convA",
                    "messages": [
                        {
                            "messageCreate": {
                                "id": "msg1",
                                "senderId": "user1",
                                "recipientId": "user2",
                                "text": "First",
                                "createdAt": "2025-01-10T12:00:00.000Z",
                                "urls": [],
                                "mediaUrls": []
                            }
                        }
                    ]
                }
            }
        ]"#;

        let part2 = r#"window.YTD.direct_messages.part1 = [
            {
                "dmConversation": {
                    "conversationId": "convA",
                    "messages": [
                        {
                            "messageCreate": {
                                "id": "msg2",
                                "senderId": "user2",
                                "recipientId": "user1",
                                "text": "Second",
                                "createdAt": "2025-01-10T12:01:00.000Z",
                                "urls": [],
                                "mediaUrls": []
                            }
                        }
                    ]
                }
            }
        ]"#;

        std::fs::write(data_dir.join("direct-messages-group1.js"), part1).unwrap();
        std::fs::write(data_dir.join("direct-messages-group2.js"), part2).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let conversations = parser.parse_direct_messages().unwrap();

        assert_eq!(conversations.len(), 1);
        assert_eq!(conversations[0].conversation_id, "convA");
        assert_eq!(conversations[0].messages.len(), 2);
        assert_eq!(conversations[0].messages[0].id, "msg1");
        assert_eq!(conversations[0].messages[1].id, "msg2");
    }

    #[test]
    fn test_parse_grok_messages_full() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        // Note: The actual file is grok-chat-item.js with grokChatItem key
        let content = r#"window.YTD.grok_chat_item.part0 = [
            {
                "grokChatItem": {
                    "chatId": "chat123",
                    "message": "What is Rust?",
                    "sender": "user",
                    "createdAt": "2025-01-10T12:00:00.000Z",
                    "grokMode": "regular"
                }
            },
            {
                "grokChatItem": {
                    "chatId": "chat123",
                    "message": "Rust is a programming language...",
                    "sender": "grok",
                    "createdAt": "2025-01-10T12:00:01.000Z",
                    "grokMode": "regular"
                }
            }
        ]"#;
        std::fs::write(data_dir.join("grok-chat-item.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let messages = parser.parse_grok_messages().unwrap();

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].chat_id, "chat123");
        assert_eq!(messages[0].message, "What is Rust?");
        assert_eq!(messages[0].sender, "user");
        assert_eq!(messages[1].sender, "grok");
    }

    #[test]
    fn test_parse_followers_full() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.follower.part0 = [
            {"follower": {"accountId": "111", "userLink": "https://x.com/user111"}},
            {"follower": {"accountId": "222"}}
        ]"#;
        std::fs::write(data_dir.join("follower.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let followers = parser.parse_followers().unwrap();

        assert_eq!(followers.len(), 2);
        assert_eq!(followers[0].account_id, "111");
        assert_eq!(
            followers[0].user_link,
            Some("https://x.com/user111".to_string())
        );
        assert_eq!(followers[1].account_id, "222");
        assert_eq!(followers[1].user_link, None);
    }

    #[test]
    fn test_parse_following_full() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.following.part0 = [
            {"following": {"accountId": "333", "userLink": "https://x.com/user333"}}
        ]"#;
        std::fs::write(data_dir.join("following.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let following = parser.parse_following().unwrap();

        assert_eq!(following.len(), 1);
        assert_eq!(following[0].account_id, "333");
    }

    #[test]
    fn test_parse_blocks_full() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.block.part0 = [
            {"blocking": {"accountId": "444", "userLink": "https://x.com/blocked"}}
        ]"#;
        std::fs::write(data_dir.join("block.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let blocks = parser.parse_blocks().unwrap();

        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].account_id, "444");
    }

    #[test]
    fn test_parse_mutes_full() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.mute.part0 = [
            {"muting": {"accountId": "555", "userLink": "https://x.com/muted"}}
        ]"#;
        std::fs::write(data_dir.join("mute.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let mutes = parser.parse_mutes().unwrap();

        assert_eq!(mutes.len(), 1);
        assert_eq!(mutes[0].account_id, "555");
    }

    // =========================================================================
    // Edge Case Tests
    // =========================================================================

    #[test]
    fn test_parse_tweet_with_media() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.tweets.part0 = [
            {
                "tweet": {
                    "id_str": "333",
                    "created_at": "Fri Jan 10 12:00:00 +0000 2025",
                    "full_text": "Check out this image!",
                    "source": "web",
                    "favorite_count": "10",
                    "retweet_count": "2",
                    "entities": {
                        "hashtags": [],
                        "user_mentions": [],
                        "urls": [],
                        "media": [
                            {
                                "id_str": "media111",
                                "type": "photo",
                                "media_url_https": "https://pbs.twimg.com/media/test.jpg"
                            }
                        ]
                    }
                }
            }
        ]"#;
        std::fs::write(data_dir.join("tweets.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let tweets = parser.parse_tweets().unwrap();

        assert_eq!(tweets.len(), 1);
        assert_eq!(tweets[0].media.len(), 1);
        assert_eq!(tweets[0].media[0].id, "media111");
        assert_eq!(tweets[0].media[0].media_type, "photo");
    }

    #[test]
    fn test_parse_tweet_with_urls() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.tweets.part0 = [
            {
                "tweet": {
                    "id_str": "444",
                    "created_at": "Fri Jan 10 12:00:00 +0000 2025",
                    "full_text": "Check this out: https://t.co/abc",
                    "source": "web",
                    "favorite_count": "5",
                    "retweet_count": "1",
                    "entities": {
                        "hashtags": [],
                        "user_mentions": [],
                        "urls": [
                            {
                                "url": "https://t.co/abc",
                                "expanded_url": "https://example.com/article",
                                "display_url": "example.com/article"
                            }
                        ]
                    }
                }
            }
        ]"#;
        std::fs::write(data_dir.join("tweets.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let tweets = parser.parse_tweets().unwrap();

        assert_eq!(tweets.len(), 1);
        assert_eq!(tweets[0].urls.len(), 1);
        assert_eq!(tweets[0].urls[0].url, "https://t.co/abc");
        assert_eq!(
            tweets[0].urls[0].expanded_url,
            Some("https://example.com/article".to_string())
        );
    }

    #[test]
    fn test_parse_empty_tweet_entities() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.tweets.part0 = [
            {
                "tweet": {
                    "id_str": "555",
                    "created_at": "Fri Jan 10 12:00:00 +0000 2025",
                    "full_text": "Simple tweet without entities",
                    "source": "web",
                    "favorite_count": "0",
                    "retweet_count": "0"
                }
            }
        ]"#;
        std::fs::write(data_dir.join("tweets.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let tweets = parser.parse_tweets().unwrap();

        assert_eq!(tweets.len(), 1);
        assert_eq!(tweets[0].hashtags, Vec::<String>::new());
        assert!(tweets[0].user_mentions.is_empty());
        assert!(tweets[0].urls.is_empty());
        assert!(tweets[0].media.is_empty());
    }

    #[test]
    fn test_parse_group_direct_messages_without_recipient_id() {
        let temp_dir = TempDir::new().unwrap();
        let data_dir = temp_dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let content = r#"window.YTD.direct_messages_group.part0 = [
            {
                "dmConversation": {
                    "conversationId": "group-conv-1",
                    "messages": [
                        {
                            "messageCreate": {
                                "id": "gmsg-1",
                                "senderId": "user-1",
                                "text": "Hello group chat!",
                                "createdAt": "2025-01-10T12:00:00.000Z",
                                "urls": [],
                                "mediaUrls": []
                            }
                        }
                    ]
                }
            }
        ]"#;
        std::fs::write(data_dir.join("direct-messages-group.js"), content).unwrap();

        let parser = ArchiveParser::new(temp_dir.path());
        let convos = parser.parse_direct_messages().unwrap();

        assert_eq!(convos.len(), 1);
        assert_eq!(convos[0].conversation_id, "group-conv-1");
        assert_eq!(convos[0].messages.len(), 1);
        assert_eq!(convos[0].messages[0].recipient_id, "group");
        assert_eq!(convos[0].messages[0].text, "Hello group chat!");
    }
}
