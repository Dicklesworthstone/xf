//! Archive-backed tweet predicates shared by search and cached refinement.
//!
//! Membership comes from SQLite so existing Tantivy indexes do not need new
//! metadata fields or a rebuild before these filters work.

use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use serde::Deserialize;
use std::collections::HashSet;
use std::sync::Arc;

use crate::search::{DocLookup, DocType, RankedDocument};
use crate::{SearchResult, SearchType, Storage};

/// Filters on archived tweet metadata. Any active filter implies tweet-only search.
#[derive(Args, Debug, Clone, Default)]
pub struct TweetFilters {
    /// Tweet language; repeat or use commas to match any listed language (implies --types tweet).
    #[arg(long, value_name = "LANG", value_delimiter = ',', value_parser = normalize_language)]
    pub lang: Vec<String>,

    /// Exact archived hashtag, case-insensitive; repeat or use commas for any tag (implies --types tweet).
    #[arg(long, value_name = "TAG", value_delimiter = ',', value_parser = normalize_hashtag)]
    pub hashtag: Vec<String>,

    /// Filter tweet attachments by kind, or none for tweets without media (implies --types tweet).
    #[arg(long, value_name = "KIND", value_enum)]
    pub media: Option<TweetMediaFilter>,

    /// Only archived retweets, independent of engagement counts (implies --types tweet).
    #[arg(long, conflicts_with = "no_retweets")]
    pub retweets_only: bool,

    /// Exclude archived retweets (implies --types tweet).
    #[arg(long, conflicts_with = "retweets_only")]
    pub no_retweets: bool,
}

/// Attachment kinds recorded in tweet media entities.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum TweetMediaFilter {
    /// Any attachment, including an unfamiliar archived media kind.
    Any,
    /// At least one photo.
    Photo,
    /// At least one video, excluding animated GIFs.
    Video,
    /// At least one animated GIF.
    Gif,
    /// No archived attachments.
    None,
}

/// Retain only the discriminator while skipping URLs, descriptions and variants.
#[derive(Deserialize)]
struct ArchivedMediaKind {
    #[serde(default)]
    media_type: Option<String>,
}

impl TweetMediaFilter {
    fn matches(self, media: &[ArchivedMediaKind]) -> bool {
        let expected = match self {
            Self::Any => return !media.is_empty(),
            Self::None => return media.is_empty(),
            Self::Photo => "photo",
            Self::Video => "video",
            Self::Gif => "animated_gif",
        };
        media.iter().any(|attachment| {
            attachment
                .media_type
                .as_deref()
                .is_some_and(|kind| kind.eq_ignore_ascii_case(expected))
        })
    }
}

fn normalize_language(value: &str) -> std::result::Result<String, String> {
    let normalized = value.trim().to_ascii_lowercase();
    if normalized.is_empty()
        || !normalized
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err(
            "Language must be a nonempty ASCII language tag, such as en, pt-br, or und".into(),
        );
    }
    Ok(normalized)
}

fn normalize_hashtag(value: &str) -> std::result::Result<String, String> {
    let trimmed = value.trim();
    let tag = trimmed.strip_prefix('#').unwrap_or(trimmed);
    if tag.is_empty() || tag.chars().any(|ch| ch.is_whitespace() || ch == '#') {
        return Err(
            "Hashtag must be one nonempty tag without whitespace, with an optional leading #"
                .into(),
        );
    }
    Ok(tag.to_lowercase())
}

impl TweetFilters {
    /// Whether any tweet metadata predicate was requested.
    #[must_use]
    pub fn is_active(&self) -> bool {
        !self.lang.is_empty()
            || !self.hashtag.is_empty()
            || self.media.is_some()
            || self.retweets_only
            || self.no_retweets
    }

    fn normalized_values(&self) -> Result<(HashSet<String>, HashSet<String>)> {
        anyhow::ensure!(
            !(self.retweets_only && self.no_retweets),
            "--retweets-only and --no-retweets cannot be used together"
        );
        let languages = self
            .lang
            .iter()
            .map(|value| normalize_language(value).map_err(anyhow::Error::msg))
            .collect::<Result<HashSet<_>>>()?;
        let hashtags = self
            .hashtag
            .iter()
            .map(|value| normalize_hashtag(value).map_err(anyhow::Error::msg))
            .collect::<Result<HashSet<_>>>()?;
        Ok((languages, hashtags))
    }

    /// Validate values and reject incompatible document or message scopes.
    ///
    /// An unspecified type becomes tweet-only at the caller. Explicit mixed
    /// collections are rejected instead of making their metadata ambiguous.
    pub fn validate_scope(&self, types: Option<&[SearchType]>, message_scope: bool) -> Result<()> {
        let (_languages, _hashtags) = self.normalized_values()?;
        if !self.is_active() {
            return Ok(());
        }
        anyhow::ensure!(
            types.is_none_or(|types| types == [SearchType::Tweet]),
            "Tweet metadata filters only support --types tweet"
        );
        anyhow::ensure!(
            !message_scope,
            "Tweet metadata filters cannot be combined with --conversation, --sender, or --participant"
        );
        Ok(())
    }

    /// Resolve one immutable snapshot of eligible tweet IDs from the archive.
    ///
    /// Only active predicate columns are selected. Rows are streamed, without
    /// loading tweet bodies or building SQL parameter lists from matching IDs.
    /// The caller checks the archive generation before publishing its result.
    pub fn resolve(&self, storage: &Storage) -> Result<Option<TweetSearchScope>> {
        if !self.is_active() {
            return Ok(None);
        }
        let (languages, hashtags) = self.normalized_values()?;
        let query = format!(
            "SELECT id, {}, {}, {}, {} FROM tweets",
            if languages.is_empty() { "NULL" } else { "lang" },
            if self.retweets_only || self.no_retweets {
                "is_retweet"
            } else {
                "NULL"
            },
            if hashtags.is_empty() {
                "NULL"
            } else {
                "hashtags_json"
            },
            if self.media.is_some() {
                "media_json"
            } else {
                "NULL"
            },
        );
        let mut statement = storage.connection().prepare(&query)?;
        let mut rows = statement.query([])?;
        let mut ids = HashSet::new();
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            if !languages.is_empty() {
                let language: Option<String> = row.get(1)?;
                if !language
                    .is_some_and(|value| languages.contains(&value.trim().to_ascii_lowercase()))
                {
                    continue;
                }
            }
            if self.retweets_only || self.no_retweets {
                let is_retweet = row.get::<_, Option<bool>>(2)?.unwrap_or(false);
                if (self.retweets_only && !is_retweet) || (self.no_retweets && is_retweet) {
                    continue;
                }
            }
            if !hashtags.is_empty() {
                let archived: Option<String> = row.get(3)?;
                let tags = archived
                    .as_deref()
                    .map(serde_json::from_str::<Option<Vec<String>>>)
                    .transpose()
                    .with_context(|| format!("Invalid archived hashtags for tweet {id}"))?
                    .flatten()
                    .unwrap_or_default();
                if !tags
                    .iter()
                    .any(|tag| hashtags.contains(&tag.to_lowercase()))
                {
                    continue;
                }
            }
            if let Some(media_filter) = self.media {
                let archived: Option<String> = row.get(4)?;
                let media = archived
                    .as_deref()
                    .map(serde_json::from_str::<Option<Vec<ArchivedMediaKind>>>)
                    .transpose()
                    .with_context(|| format!("Invalid archived media for tweet {id}"))?
                    .flatten()
                    .unwrap_or_default();
                if !media_filter.matches(&media) {
                    continue;
                }
            }
            ids.insert(id);
        }
        Ok(Some(TweetSearchScope { ids: Arc::new(ids) }))
    }
}

/// Exact tweet membership shared by lexical retrieval and every semantic tier.
#[derive(Debug, Clone)]
pub struct TweetSearchScope {
    /// Archived tweet IDs satisfying every requested predicate.
    pub ids: Arc<HashSet<String>>,
}

impl TweetSearchScope {
    /// Read the eligible SQLite lexical ranking without loading tweet bodies.
    ///
    /// Compress reciprocal ranks after filtering, matching scoped FTS ranking.
    #[allow(clippy::cast_precision_loss)]
    pub fn search_fts_ranked(&self, storage: &Storage, query: &str) -> Result<Vec<RankedDocument>> {
        let mut ranked = storage.search_fts_ranked(query, Some(&[DocType::Tweet]), None)?;
        ranked.retain(|hit| self.ids.contains(&hit.id));
        for (rank, hit) in ranked.iter_mut().enumerate() {
            hit.score = 1.0 / (1.0 + rank as f32);
        }
        Ok(ranked)
    }

    /// Filter before limiting and hydrate only the selected, typed tweet IDs.
    pub fn search_fts(
        &self,
        storage: &Storage,
        query: &str,
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut ranked = self.search_fts_ranked(storage, query)?;
        ranked.truncate(limit);
        let lookups = ranked
            .iter()
            .map(|hit| DocLookup::with_type(&hit.id, DocType::Tweet.as_str()))
            .collect::<Vec<_>>();
        storage
            .get_search_results_by_ids(&lookups)?
            .into_iter()
            .zip(ranked)
            .map(|(row, hit)| {
                let mut row = row.with_context(|| {
                    format!(
                        "Tweet {} is no longer in the archive; retry the search",
                        hit.id
                    )
                })?;
                row.score = hit.score;
                Ok(row)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Like, SearchResultType, Tweet, TweetMedia};
    use clap::Parser;

    #[derive(Parser)]
    struct FilterCli {
        #[command(flatten)]
        filters: TweetFilters,
    }

    fn tweet(id: &str) -> Tweet {
        Tweet {
            id: id.into(),
            created_at: chrono::DateTime::from_timestamp(1_700_000_000, 0).unwrap(),
            full_text: "needle".into(),
            source: None,
            favorite_count: 0,
            retweet_count: 0,
            lang: None,
            in_reply_to_status_id: None,
            in_reply_to_user_id: None,
            in_reply_to_screen_name: None,
            is_retweet: false,
            hashtags: Vec::new(),
            user_mentions: Vec::new(),
            urls: Vec::new(),
            media: Vec::new(),
        }
    }

    fn attachment(kind: &str) -> TweetMedia {
        TweetMedia {
            id: kind.into(),
            media_type: kind.into(),
            url: "https://example.test/media".into(),
            local_path: None,
            alt_text: None,
            video_variants: Vec::new(),
        }
    }

    fn matching_ids(filters: &TweetFilters, storage: &Storage) -> Result<Vec<String>> {
        let mut ids = filters
            .resolve(storage)?
            .unwrap()
            .ids
            .iter()
            .cloned()
            .collect::<Vec<_>>();
        ids.sort();
        Ok(ids)
    }

    #[test]
    fn flag_values_normalize_and_reject_invalid_or_incompatible_scopes() -> Result<()> {
        let filters = FilterCli::try_parse_from([
            "xf",
            "--lang",
            " EN,pt-BR",
            "--lang",
            "und",
            "--hashtag",
            "#RUST,CAFÉ",
            "--hashtag",
            "東京",
            "--media",
            "none",
            "--no-retweets",
        ])?
        .filters;
        assert_eq!(filters.lang, ["en", "pt-br", "und"]);
        assert_eq!(filters.hashtag, ["rust", "café", "東京"]);
        assert_eq!(filters.media, Some(TweetMediaFilter::None));
        filters.validate_scope(None, false)?;
        filters.validate_scope(Some(&[SearchType::Tweet]), false)?;
        for types in [
            vec![SearchType::Dm],
            vec![SearchType::All],
            vec![SearchType::Tweet, SearchType::Like],
        ] {
            assert!(filters.validate_scope(Some(&types), false).is_err());
        }
        assert!(filters.validate_scope(None, true).is_err());
        TweetFilters::default().validate_scope(Some(&[SearchType::Dm]), true)?;
        for args in [
            vec!["xf", "--lang", ""],
            vec!["xf", "--lang", "en_US"],
            vec!["xf", "--lang", "français"],
            vec!["xf", "--hashtag", "#"],
            vec!["xf", "--hashtag", "two words"],
            vec!["xf", "--retweets-only", "--no-retweets"],
        ] {
            assert!(FilterCli::try_parse_from(args).is_err());
        }
        let invalid = TweetFilters {
            hashtag: vec!["#".into()],
            ..TweetFilters::default()
        };
        assert!(invalid.validate_scope(None, false).is_err());
        assert!(invalid.resolve(&Storage::open_memory()?).is_err());
        Ok(())
    }

    #[test]
    fn languages_and_hashtags_match_entities_with_or_within_and_across_filters() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut english = tweet("english");
        english.lang = Some("EN".into());
        english.hashtags = vec!["Rust".into()];
        let mut spanish = tweet("spanish");
        spanish.lang = Some("es".into());
        spanish.hashtags = vec!["CaFÉ".into(), "東京".into()];
        let mut body_only = tweet("body-only");
        body_only.lang = Some("en".into());
        body_only.full_text = "needle #rust #café".into();
        body_only.hashtags = vec!["Rustacean".into()];
        let mut unknown = tweet("unknown-language");
        unknown.hashtags = vec!["Rust".into()];
        let mut french = tweet("french");
        french.lang = Some("fr".into());
        french.hashtags = vec!["Rust".into()];
        storage.store_tweets(&[english, spanish, body_only, unknown, french])?;
        let filters = TweetFilters {
            lang: vec![" en ".into(), "ES".into()],
            hashtag: vec!["#RUST".into(), "CAFÉ".into()],
            ..TweetFilters::default()
        };
        assert_eq!(matching_ids(&filters, &storage)?, ["english", "spanish"]);
        assert_eq!(
            matching_ids(
                &TweetFilters {
                    hashtag: vec!["東京".into()],
                    ..TweetFilters::default()
                },
                &storage
            )?,
            ["spanish"]
        );
        Ok(())
    }

    #[test]
    fn disabled_predicates_do_not_read_bodies_or_unrelated_metadata() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut record = tweet("kept");
        record.lang = Some("en".into());
        storage.store_tweets(&[record])?;
        storage.connection().execute(
            "UPDATE tweets SET full_text=X'00', hashtags_json=X'00', media_json=X'00', is_retweet=X'00'",
            [],
        )?;
        assert!(TweetFilters::default().resolve(&storage)?.is_none());
        assert_eq!(
            matching_ids(
                &TweetFilters {
                    lang: vec!["en".into()],
                    ..TweetFilters::default()
                },
                &storage
            )?,
            ["kept"]
        );
        assert!(
            TweetFilters {
                hashtag: vec!["rust".into()],
                ..TweetFilters::default()
            }
            .resolve(&storage)
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn retweet_flags_use_archived_identity_instead_of_retweet_counts() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut original = tweet("original");
        original.retweet_count = 10_000;
        let mut retweet = tweet("retweet");
        retweet.is_retweet = true;
        storage.store_tweets(&[original, retweet])?;
        assert_eq!(
            matching_ids(
                &TweetFilters {
                    retweets_only: true,
                    ..TweetFilters::default()
                },
                &storage
            )?,
            ["retweet"]
        );
        assert_eq!(
            matching_ids(
                &TweetFilters {
                    no_retweets: true,
                    ..TweetFilters::default()
                },
                &storage
            )?,
            ["original"]
        );
        assert!(
            TweetFilters {
                retweets_only: true,
                no_retweets: true,
                ..TweetFilters::default()
            }
            .resolve(&storage)
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn media_filters_distinguish_photos_videos_gifs_unknown_kinds_and_absence() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let records = ["none", "photo", "video", "animated_gif", "future-kind"]
            .into_iter()
            .map(|kind| {
                let mut record = tweet(kind);
                if kind != "none" {
                    record.media.push(attachment(kind));
                }
                record
            })
            .collect::<Vec<_>>();
        storage.store_tweets(&records)?;
        for (kind, expected) in [
            (
                TweetMediaFilter::Any,
                vec!["animated_gif", "future-kind", "photo", "video"],
            ),
            (TweetMediaFilter::Photo, vec!["photo"]),
            (TweetMediaFilter::Video, vec!["video"]),
            (TweetMediaFilter::Gif, vec!["animated_gif"]),
            (TweetMediaFilter::None, vec!["none"]),
        ] {
            assert_eq!(
                matching_ids(
                    &TweetFilters {
                        media: Some(kind),
                        ..TweetFilters::default()
                    },
                    &storage
                )?,
                expected
            );
        }
        storage
            .connection()
            .execute("UPDATE tweets SET media_json=NULL WHERE id='none'", [])?;
        assert_eq!(
            matching_ids(
                &TweetFilters {
                    media: Some(TweetMediaFilter::None),
                    ..TweetFilters::default()
                },
                &storage
            )?,
            ["none"]
        );
        storage
            .connection()
            .execute("UPDATE tweets SET media_json='{' WHERE id='none'", [])?;
        let error = TweetFilters {
            media: Some(TweetMediaFilter::None),
            ..TweetFilters::default()
        }
        .resolve(&storage)
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Invalid archived media for tweet none")
        );
        Ok(())
    }

    #[test]
    fn fallback_filters_before_limit_preserves_typed_ids_and_compresses_ranks() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        let mut excluded = tweet("a-excluded");
        excluded.lang = Some("fr".into());
        let mut first = tweet("b-first");
        first.lang = Some("en".into());
        let mut second = tweet("c-second");
        second.lang = Some("en".into());
        storage.store_tweets(&[excluded, first, second])?;
        storage.store_likes(&[Like {
            tweet_id: "b-first".into(),
            full_text: Some("needle liked copy".into()),
            expanded_url: None,
        }])?;
        let scope = TweetFilters {
            lang: vec!["en".into()],
            ..TweetFilters::default()
        }
        .resolve(&storage)?
        .unwrap();
        let ranked = scope.search_fts_ranked(&storage, "needle")?;
        assert_eq!(
            ranked.iter().map(|hit| hit.id.as_str()).collect::<Vec<_>>(),
            ["b-first", "c-second"]
        );
        assert_eq!(
            ranked
                .iter()
                .map(|hit| hit.score.to_bits())
                .collect::<Vec<_>>(),
            [1.0_f32.to_bits(), 0.5_f32.to_bits()]
        );
        let page = scope.search_fts(&storage, "needle", 1)?;
        assert_eq!(page.len(), 1);
        assert_eq!(page[0].id, "b-first");
        assert_eq!(page[0].result_type, SearchResultType::Tweet);
        assert!((page[0].score - 1.0).abs() < f32::EPSILON);
        assert!(scope.search_fts(&storage, "needle", 0)?.is_empty());
        let empty = TweetFilters {
            lang: vec!["und".into()],
            ..TweetFilters::default()
        }
        .resolve(&storage)?
        .unwrap();
        assert!(empty.ids.is_empty());
        assert!(empty.search_fts(&storage, "needle", 10)?.is_empty());
        assert!(empty.search_fts_ranked(&storage, "unknown:needle").is_err());
        Ok(())
    }

    #[test]
    fn scopes_and_fallback_hydration_do_not_bind_one_sql_parameter_per_tweet() -> Result<()> {
        let mut storage = Storage::open_memory()?;
        // Exceed SQLite's traditional 999-parameter limit without building an IN list.
        let records = (0..1_100)
            .map(|id| {
                let mut record = tweet(&format!("tweet-{id:04}"));
                record.lang = Some("en".into());
                record
            })
            .collect::<Vec<_>>();
        storage.store_tweets(&records)?;
        let scope = TweetFilters {
            lang: vec!["en".into()],
            ..TweetFilters::default()
        }
        .resolve(&storage)?
        .unwrap();
        assert_eq!(scope.ids.len(), records.len());
        let page = scope.search_fts(&storage, "needle", records.len())?;
        assert_eq!(page.len(), records.len());
        assert!(
            page.iter()
                .all(|row| row.result_type == SearchResultType::Tweet)
        );
        Ok(())
    }
}
