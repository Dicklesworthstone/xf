//! Twitter's original downloadable archive (the Grailbird viewer) stores raw
//! statuses in monthly files and identifies the account in user_details.js.

use super::ArchiveParser;
use crate::model::{Account, ArchiveInfo, Profile};
use anyhow::{Context, Result, ensure};
use chrono::{DateTime, Utc};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub(super) struct Grailbird {
    pub(super) account: Account,
    pub(super) profile: Profile,
    pub(super) info: ArchiveInfo,
    // The index can declare an expected raw status count for each month.
    pub(super) months: BTreeMap<PathBuf, Option<u64>>,
    pub(super) shortfall: Option<(u64, u64)>,
}

/// Recognize only the JS inputs used by the original Twitter archive viewer.
/// Paths are relative to the archive's data directory.
#[must_use]
pub fn is_grailbird_data_file(path: &Path) -> bool {
    let filename = path.file_name().and_then(|name| name.to_str());
    (path.parent() == Some(Path::new("js"))
        && matches!(filename, Some("user_details.js" | "payload_details.js" | "tweet_index.js")))
        || (path.parent() == Some(Path::new("js/tweets"))
            && filename.is_some_and(is_month_filename))
}

fn is_month_filename(name: &str) -> bool {
    let bytes = name.as_bytes();
    bytes.len() == 10
        && bytes[..4].iter().all(u8::is_ascii_digit)
        && bytes[4] == b'_'
        && matches!(&bytes[5..7], b"01" | b"02" | b"03" | b"04" | b"05" | b"06"
            | b"07" | b"08" | b"09" | b"10" | b"11" | b"12")
        && &bytes[7..] == b".js"
}

pub(super) fn parse_date(raw: &str) -> Option<DateTime<Utc>> {
    ArchiveParser::parse_x_date(raw).or_else(|| {
        DateTime::parse_from_str(raw, "%Y-%m-%d %H:%M:%S %z")
            .ok()
            .map(|date| date.with_timezone(&Utc))
    })
}

impl Grailbird {
    pub(super) fn read(parser: &ArchiveParser) -> Result<Option<Self>> {
        let data = parser.archive_path.join("data");
        if data.join("manifest.js").try_exists()?
            || !data.join("js/user_details.js").try_exists()?
        {
            return Ok(None);
        }
        let user = parser.read_required_data_file("js/user_details.js")
            .context("Reading Grailbird user_details.js")?;
        let account = Account {
            account_id: ArchiveParser::status_id(&user, "id_str", "id")
                .filter(|id| !id.trim().is_empty())
                .context("Missing account ID in user_details.js")?,
            username: user["screen_name"].as_str().filter(|name| !name.trim().is_empty())
                .context("Missing screen_name in user_details.js")?.to_owned(),
            display_name: user["full_name"].as_str().map(str::to_owned),
            email: None,
            created_via: None,
            created_at: user["created_at"].as_str().and_then(parse_date),
        };
        let profile = Profile {
            bio: user["bio"].as_str().map(str::to_owned),
            location: user["location"].as_str().map(str::to_owned),
            website: user["expanded_url"].as_str().filter(|url| !url.is_empty())
                .or_else(|| user["url"].as_str()).map(str::to_owned),
            avatar_url: user["profile_image_url_https"].as_str()
                .or_else(|| user["profile_image_url"].as_str()).map(str::to_owned),
            header_url: user["profile_banner_url"].as_str().map(str::to_owned),
        };
        let payload = parser.read_data_file("js/payload_details.js")
            .context("Reading Grailbird payload_details.js")?;
        let mut info = ArchiveInfo {
            account_id: account.account_id.clone(),
            username: account.username.clone(),
            display_name: account.display_name.clone(),
            archive_size_bytes: 0,
            generation_date: payload["created_at"].as_str().and_then(parse_date)
                .unwrap_or(DateTime::<Utc>::UNIX_EPOCH),
            is_partial: false,
        };
        let inventory = parser.read_required_data_file("js/tweet_index.js")
            .context("Reading Grailbird tweet_index.js")?;
        let mut months = BTreeMap::new();
        for entry in inventory.as_array().context("Expected a monthly array in tweet_index.js")? {
            let name = entry["file_name"].as_str()
                .and_then(|path| path.strip_prefix("data/js/tweets/"))
                .filter(|name| is_month_filename(name))
                .context("Expected data/js/tweets/YYYY_MM.js in tweet_index.js")?;
            let count = match entry.get("tweet_count") {
                None => None,
                Some(value) => Some(value.as_u64()
                    .context("Invalid tweet_count in tweet_index.js")?),
            };
            let path = data.join("js/tweets").join(name);
            match path.symlink_metadata() {
                Ok(metadata) => ensure!(metadata.is_file(), "Expected regular file for {name} in tweet_index.js"),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && count == Some(0) => continue,
                Err(e) => return Err(e).with_context(|| format!("Reading {name} declared in tweet_index.js")),
            }
            ensure!(months.insert(path, count).is_none(), "Duplicate month {name} in tweet_index.js");
        }
        // Some subsequently updated exports have a stale index. Include monthly
        // files actually present as well, in the same order for ZIPs and folders.
        match std::fs::read_dir(data.join("js/tweets")) {
            Ok(entries) => {
                for entry in entries {
                    let entry = entry?;
                    if entry.file_type()?.is_file()
                        && entry.file_name().to_str().is_some_and(is_month_filename)
                    {
                        months.entry(entry.path()).or_default();
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).context("Reading Grailbird monthly tweet files"),
        }
        ensure!(!months.is_empty() || payload["tweets"].as_u64().unwrap_or(0) == 0,
            "No monthly tweet files found for nonempty Grailbird archive");
        // payload_details can report more statuses than were included in the
        // original export. Keep the available posts and report partial coverage.
        // Monthly counts, unlike this historical account-wide total, describe
        // specific files and are verified when their records are parsed.
        let mut shortfall = None;
        if let Some(reported) = payload["tweets"].as_u64() {
            let mut available = months.values().flatten().copied().fold(0_u64, u64::saturating_add);
            for (path, _) in months.iter().filter(|(_, count)| count.is_none()) {
                if available >= reported {
                    break;
                }
                let file = std::fs::File::open(path)
                    .with_context(|| format!("Reading {}", path.display()))?;
                super::read_part_batches(&mut std::io::BufReader::new(file), |_, items| {
                    available = available.saturating_add(items.len() as u64);
                    Ok(())
                }).with_context(|| format!("Counting Grailbird statuses in {}", path.display()))?;
            }
            if available < reported {
                info.is_partial = true;
                shortfall = Some((reported, available));
            }
        }
        Ok(Some(Self { account, profile, info, months, shortfall }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;

    fn fixture() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let js = dir.path().join("data/js");
        fs::create_dir_all(js.join("tweets")).unwrap();
        fs::write(js.join("user_details.js"), format!("var user_details = {};", json!({
            "id":9007199254740993u64, "screen_name":"archivist", "full_name":"Archive owner",
            "created_at":"Thu Aug 27 14:04:12 +0000 2009", "bio":"old bio",
            "url":"https://t.co/site", "expanded_url":"https://example.org/site"
        }))).unwrap();
        fs::write(js.join("payload_details.js"),
            r#"var payload_details = {"tweets":2,"created_at":"2013-03-07 18:30:24 +0200"};"#).unwrap();
        fs::write(js.join("tweet_index.js"), format!("var tweet_index = {};", json!([
            {"file_name":"data/js/tweets/2013_02.js", "tweet_count":1},
            {"file_name":"data/js/tweets/2013_01.js", "tweet_count":1},
            {"file_name":"data/js/tweets/2012_12.js", "tweet_count":0}
        ]))).unwrap();
        fs::write(js.join("tweets/2013_01.js"), format!("Grailbird.data.tweets_2013_01 = {};", json!([{
            "id":9007199254740992u64, "id_str":"9007199254740993",
            "text":"February link https://t.co/abc", "created_at":"2013-01-29 16:02:26 +0000",
            "source":"<a href=\"https://example.org\">Mobile</a>",
            "in_reply_to_status_id":9007199254740995u64,
            "entities":{"urls":[{"url":"https://t.co/abc","expanded_url":"https://example.org/abc"}]}
        }]))).unwrap();
        fs::write(js.join("tweets/2013_02.js"), format!("Grailbird.data.tweets_2013_02 = {};", json!([{
            "id":9007199254740997u64, "text":"RT @other: archived status",
            "created_at":"Sun Feb 03 10:20:00 +0000 2013", "retweeted_status":{"id":123,"text":"original"}
        }]))).unwrap();
        dir
    }

    #[test]
    fn legacy_account_and_monthly_statuses_reach_the_normal_archive_model() {
        let dir = fixture();
        let parser = ArchiveParser::new(dir.path());
        let manifest = parser.parse_manifest().unwrap();
        assert_eq!(manifest.account_id, "9007199254740993");
        assert_eq!(manifest.username, "archivist");
        assert_eq!(manifest.generation_date.to_rfc3339(), "2013-03-07T16:30:24+00:00");
        let account = parser.parse_account().unwrap().unwrap();
        assert_eq!(account.created_at.unwrap().to_rfc3339(), "2009-08-27T14:04:12+00:00");
        assert_eq!(account.display_name.as_deref(), Some("Archive owner"));
        let profile = parser.parse_profile().unwrap().unwrap();
        assert_eq!(profile.bio.as_deref(), Some("old bio"));
        assert_eq!(profile.website.as_deref(), Some("https://example.org/site"));

        // Some archives have additional monthly files beyond the original inventory.
        fs::write(dir.path().join("data/js/tweets/2013_03.js"),
            r#"Grailbird.data.tweets_2013_03 = [{"id":9,"text":"extra","created_at":"2013-03-01 00:00:00 +0000"}];"#).unwrap();
        let parser = ArchiveParser::new(dir.path());
        assert_eq!(parser.list_data_files().unwrap(), [
            "js/payload_details.js", "js/tweet_index.js", "js/tweets/2013_01.js",
            "js/tweets/2013_02.js", "js/tweets/2013_03.js", "js/user_details.js"
        ]);
        let tweets = parser.parse_tweets().unwrap();
        assert_eq!(tweets.len(), 3);
        assert_eq!(tweets[0].id, "9007199254740993");
        assert_eq!(tweets[0].full_text, "February link https://t.co/abc");
        assert_eq!(tweets[0].in_reply_to_status_id.as_deref(), Some("9007199254740995"));
        assert_eq!(tweets[0].source.as_deref(), Some("Mobile"));
        assert_eq!(tweets[0].urls[0].expanded_url.as_deref(), Some("https://example.org/abc"));
        assert_eq!(tweets[1].id, "9007199254740997");
        assert_eq!(tweets[1].full_text, "RT @other: archived status");
        assert!(tweets[1].is_retweet);
        assert_eq!(tweets[1].referenced_tweets.len(), 1);
        assert_eq!(tweets[1].referenced_tweets[0].id, "123");
        assert_eq!(tweets[1].referenced_tweets[0].full_text.as_deref(), Some("original"));
        assert!(tweets[1].searchable_text().ends_with("\noriginal"));
        assert_eq!(tweets[2].id, "9");
        assert!(parser.parse_likes().unwrap().is_empty());
    }

    #[test]
    fn legacy_archive_cannot_lose_a_declared_month_or_status_silently() {
        let dir = fixture();
        let js = dir.path().join("data/js");
        fs::write(js.join("tweets/2013_01.js"), "Grailbird.data.tweets_2013_01 = [];").unwrap();
        let err = ArchiveParser::new(dir.path()).parse_tweets().unwrap_err().to_string();
        assert!(err.contains("2013_01.js contains 0 records, tweet_index.js declares 1"), "{err}");
        fs::remove_file(js.join("tweets/2013_01.js")).unwrap();
        let err = ArchiveParser::new(dir.path()).parse_manifest().unwrap_err().to_string();
        assert!(err.contains("2013_01.js declared in tweet_index.js"), "{err}");

        for invalid in ["../outside.js", "data/js/tweets/../../outside.js", "data/js/tweets/2013_13.js"] {
            fs::write(js.join("tweet_index.js"), format!("var tweet_index = [{}];",
                json!({"file_name":invalid}))).unwrap();
            let err = ArchiveParser::new(dir.path()).parse_manifest().unwrap_err().to_string();
            assert!(err.contains("Expected data/js/tweets/YYYY_MM.js"), "{err}");
        }
    }

    #[test]
    fn old_payload_totals_flag_partial_coverage_without_discarding_the_months() {
        let dir = fixture();
        let js = dir.path().join("data/js");
        fs::write(js.join("payload_details.js"), r#"var payload_details = {"tweets":3};"#).unwrap();
        let parser = ArchiveParser::new(dir.path());
        assert!(parser.parse_manifest().unwrap().is_partial);
        assert_eq!(parser.grailbird_tweet_shortfall().unwrap(), Some((3, 2)));
        assert_eq!(parser.parse_tweets().unwrap().len(), 2);

        // A subsequently added month can cover the apparent shortfall even
        // when its count never made it into the old viewer's index.
        fs::write(js.join("tweets/2013_03.js"),
            r#"Grailbird.data.tweets_2013_03 = [{"id":8,"text":"extra","created_at":"2013-03-01 00:00:00 +0000"}];"#).unwrap();
        let parser = ArchiveParser::new(dir.path());
        assert!(!parser.parse_manifest().unwrap().is_partial);
        assert_eq!(parser.grailbird_tweet_shortfall().unwrap(), None);
        assert_eq!(parser.parse_tweets().unwrap().len(), 3);
    }

    #[test]
    fn modern_manifest_owns_a_mixed_directory_and_a_broken_one_is_reported() {
        let dir = fixture();
        let data = dir.path().join("data");
        fs::write(data.join("manifest.js"), "invalid").unwrap();
        assert!(ArchiveParser::new(dir.path()).parse_manifest().is_err());
        fs::write(data.join("manifest.js"),
            r#"window.YTD.manifest = {"userInfo":{"accountId":"42","userName":"modern"}};"#).unwrap();
        let parser = ArchiveParser::new(dir.path());
        assert_eq!(parser.parse_manifest().unwrap().account_id, "42");
        assert!(parser.parse_tweets().unwrap().is_empty());
        assert!(parser.parse_account().unwrap().is_none());
    }
}
