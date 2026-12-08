//! Reconcile long-form records against current and retained status previews.

use super::{ArchiveRecord, SQLITE_BATCH_SIZE, parse_rfc3339_or_epoch};
use crate::model::{NoteTweet, Tweet, TweetArchive};
use crate::parser::ArchiveParser;
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::{Connection, params};
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub(super) struct Reconciliation {
    pub(super) incoming: HashMap<usize, (String, bool)>,
    pub(super) retained: Vec<Tweet>,
    pub(super) retained_notes: Vec<usize>,
    pub(super) sources: HashMap<String, String>,
}

/// Save distinct variants, including conflicts that arrive in later exports.
/// A conflicting identity can invalidate an earlier match in a different second.
fn store_variants(tx: &Connection, archive: &TweetArchive) -> Result<HashSet<i64>> {
    let mut insert = tx.prepare(
        "INSERT INTO archive_note_variants(note_id, created_at, second, body, url_aliases)
         VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT(note_id, created_at, body) DO UPDATE SET url_aliases = (
             SELECT json_group_array(json(pair)) FROM (
                 SELECT value AS pair FROM json_each(archive_note_variants.url_aliases)
                 UNION SELECT value FROM json_each(excluded.url_aliases)
             )
         ) WHERE excluded.url_aliases != '[]' AND excluded.url_aliases != archive_note_variants.url_aliases",
    )?;
    let mut seconds = tx.prepare("SELECT DISTINCT second FROM archive_note_variants WHERE note_id = ?")?;
    let paired: HashMap<_, _> = archive.confirmed_notes.iter().filter(|_| archive.matched_note_statuses.is_empty()).map(|&i| {
        let tweet = &archive.tweets[i];
        ((tweet.created_at.timestamp(), tweet.full_text.as_str()), i)
    }).collect();
    let mut revise = tx.prepare(
        "DELETE FROM archive_note_variants WHERE note_id = ?1 AND (body != ?3 OR created_at != ?4)
         AND EXISTS (
             SELECT 1 FROM tweets t JOIN archive_note_sources s ON s.tweet_id = t.id
             JOIN confirmed_note_tweets c ON c.tweet_id = t.id WHERE t.id = ?2
             AND (archive_note_variants.body = t.full_text OR (
                 ?5 != '' AND substr(s.preview, 1, length(?5)) = ?5
                 AND ?5 || archive_note_variants.body = t.full_text
             ))
         )",
    )?;
    let mut touched = HashSet::new();
    for (id, variants) in &archive.notes {
        // A complete status/Note pair may explicitly revise its previous body.
        // An orphan supplies no evidence that it supersedes a confirmed version.
        if let [note] = variants.as_slice()
            && let Some(&index) = archive.matched_note_statuses.get(id)
                .or_else(|| paired.get(&(note.created_at.timestamp(), note.text.as_str())))
        {
            for second in seconds.query_map([id], |row| row.get::<_, i64>(0))? {
                touched.insert(second?);
            }
            let status = &archive.tweets[index];
            let recipients = archive.original_previews.get(&index)
                .and_then(|preview| ArchiveParser::reply_recipients(status, preview))
                .unwrap_or("");
            revise.execute(params![id, status.id, note.text, note.created_at.to_rfc3339(), recipients])?;
        }
        for note in variants {
            insert.execute(params![
                id, note.created_at.to_rfc3339(), note.created_at.timestamp(), note.text,
                serde_json::to_string(&note.url_aliases)?,
            ])?;
        }
        for second in seconds.query_map([id], |row| row.get::<_, i64>(0))? {
            touched.insert(second?);
        }
    }
    Ok(touched)
}

fn affected_seconds(tx: &Connection, archive: &TweetArchive) -> Result<HashSet<i64>> {
    let mut touched = store_variants(tx, archive)?;
    if archive.tweets.is_empty() {
        return Ok(touched);
    }
    let known: HashSet<i64> = tx.prepare("SELECT DISTINCT second FROM archive_note_variants")?
        .query_map([], |row| row.get(0))?.collect::<rusqlite::Result<_>>()?;
    if known.is_empty() {
        return Ok(touched);
    }
    for tweet in &archive.tweets {
        if known.contains(&tweet.created_at.timestamp()) {
            touched.insert(tweet.created_at.timestamp());
        }
    }
    // Replacing a status with a different timestamp can free up its former match.
    for chunk in archive.tweets.chunks(SQLITE_BATCH_SIZE) {
        let placeholders = vec!["?"; chunk.len()].join(",");
        let mut stmt = tx.prepare_cached(&format!(
            "SELECT created_at FROM tweets WHERE id IN ({placeholders})"
        ))?;
        let rows = stmt.query_map(rusqlite::params_from_iter(chunk.iter().map(|t| &t.id)), |r| {
            Ok(parse_rfc3339_or_epoch(r.get(0)?).timestamp())
        })?;
        for row in rows {
            let second = row?;
            if known.contains(&second) {
                touched.insert(second);
            }
        }
    }
    Ok(touched)
}

pub(super) fn reconcile(tx: &Connection, archive: &TweetArchive) -> Result<Reconciliation> {
    let seconds = affected_seconds(tx, archive)?;
    let mut plan = Reconciliation::default();
    if seconds.is_empty() {
        return Ok(plan);
    }
    let incoming_ids: HashSet<&str> = archive.tweets.iter().map(|t| t.id.as_str()).collect();
    let mut candidates = TweetArchive::default();
    let mut origins = Vec::new();
    for (i, tweet) in archive.tweets.iter().enumerate() {
        if !seconds.contains(&tweet.created_at.timestamp()) {
            continue;
        }
        let mut original = tweet.clone();
        if let Some(preview) = archive.original_previews.get(&i) {
            original.full_text.clone_from(preview);
        }
        if ArchiveParser::status_note_preview(&original).is_some() {
            origins.push(Origin::Incoming(i));
            candidates.tweets.push(original);
        }
    }
    let mut notes: HashMap<String, Vec<NoteTweet>> = HashMap::new();
    let mut blocked = HashSet::new();
    let mut retained = tx.prepare(
        "SELECT t.id, t.created_at, t.full_text, t.source, t.favorite_count, t.retweet_count,
                t.lang, t.in_reply_to_status_id, t.in_reply_to_user_id, t.in_reply_to_screen_name,
                t.is_retweet, t.hashtags_json, t.mentions_json, t.urls_json, t.media_json,
                s.preview, c.tweet_id IS NOT NULL
         FROM tweets t LEFT JOIN archive_note_sources s ON s.tweet_id = t.id
         LEFT JOIN confirmed_note_tweets c ON c.tweet_id = t.id
         WHERE t.created_at >= ?1 AND t.created_at < ?2 AND t.is_retweet = 0
         ORDER BY t.id",
    )?;
    let mut variants = tx.prepare(
        "SELECT v.note_id, v.created_at, v.body, v.url_aliases,
                (SELECT count(*) FROM archive_note_variants n WHERE v.note_id = n.note_id) > 1
         FROM archive_note_variants v WHERE v.second = ?",
    )?;
    let mut seconds: Vec<_> = seconds.into_iter().collect();
    seconds.sort_unstable();
    for second in seconds {
        let start = DateTime::<Utc>::from_timestamp(second, 0).context("Invalid Note timestamp")?;
        let end = start.checked_add_signed(chrono::TimeDelta::seconds(1)).context("Invalid Note timestamp range")?;
        let rows = retained.query_map(params![start.to_rfc3339(), end.to_rfc3339()], |r| {
            Ok((Tweet::read(r)?, r.get::<_, Option<String>>(15)?, r.get::<_, bool>(16)?))
        })?;
        let mut legacy_bodies = HashSet::new();
        for row in rows {
            let (mut tweet, preview, confirmed) = row?;
            if incoming_ids.contains(tweet.id.as_str()) {
                continue;
            }
            // Pre-v12 confirmations have no recoverable original preview. An
            // identical Note at this time is already occupied by that status.
            if confirmed && preview.is_none() {
                legacy_bodies.insert(tweet.full_text);
                continue;
            }
            let stored = preview.map(|raw| std::mem::replace(&mut tweet.full_text, raw));
            if ArchiveParser::status_note_preview(&tweet).is_some() {
                origins.push(Origin::Retained { stored, confirmed });
                candidates.tweets.push(tweet);
            }
        }
        let mut rows = variants.query([second])?;
        while let Some(row) = rows.next()? {
            let note = NoteTweet {
                id: row.get(0)?,
                created_at: DateTime::parse_from_rfc3339(&row.get::<_, String>(1)?)?.with_timezone(&Utc),
                text: row.get(2)?,
                url_aliases: serde_json::from_str(&row.get::<_, String>(3)?)?,
            };
            if row.get::<_, bool>(4)? || legacy_bodies.contains(&note.text) {
                blocked.insert(note.id.clone());
            }
            notes.entry(note.id.clone()).or_default().push(note);
        }
    }
    ArchiveParser::match_note_bodies(&mut candidates, &notes, &blocked);
    let unmatched: HashSet<_> = candidates.unresolved_previews.into_iter().collect();
    for (i, (tweet, origin)) in candidates.tweets.into_iter().zip(origins).enumerate() {
        if unmatched.contains(&i) {
            continue;
        }
        let original = candidates.original_previews.remove(&i);
        let confirmed = original.is_some();
        if let Some(raw) = original {
            plan.sources.insert(tweet.id.clone(), raw);
        }
        match origin {
            Origin::Incoming(index) => {
                plan.incoming.insert(index, (tweet.full_text, confirmed));
            }
            Origin::Retained { stored, confirmed: was_note } => {
                // Without a saved source, the stored row is the unmodified preview.
                if confirmed == was_note && stored.is_none_or(|body| body == tweet.full_text) {
                    continue;
                }
                if confirmed {
                    plan.retained_notes.push(plan.retained.len());
                }
                plan.retained.push(tweet);
            }
        }
    }
    Ok(plan)
}

enum Origin {
    Incoming(usize),
    Retained { stored: Option<String>, confirmed: bool },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::Storage;
    use std::fs;

    #[test]
    fn migrated_note_aliases_recover_the_body_and_later_conflicts_restore_the_preview() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let data = dir.path().join("data");
        fs::create_dir(&data)?;
        let source = ArchiveParser::new(dir.path());
        let path = dir.path().join("notes.db");
        let note_file = data.join("note-tweet.js");
        let status_file = data.join("tweets.js");
        let preview = "Field guide https://t.co/T at the coast…";
        let body = "Field guide https://t.co/N at the coast includes an oystercatcher";
        let destination = "https://example.org/field-guide";
        let write_note = |urls: serde_json::Value| -> Result<()> {
            let data = serde_json::json!([{"noteTweet":{
                "noteTweetId":"n", "createdAt":"2026-01-09T15:12:21.500Z", "core":{"text":body,"urls":urls}
            }}]);
            fs::write(&note_file, format!("window.YTD.note_tweet.part0 = {data}"))?;
            Ok(())
        };
        write_note(serde_json::json!([]))?;
        {
            let mut storage = Storage::open(&path)?;
            storage.store_tweet_archive(&mut source.parse_tweet_archive()?)?;
            storage.conn.execute_batch("ALTER TABLE archive_note_variants DROP COLUMN url_aliases")?;
            storage.set_schema_version(13)?;
        }

        let mut storage = Storage::open(&path)?;
        let old_body: String = storage.conn.query_row("SELECT body FROM archive_note_variants", [], |r| r.get(0))?;
        assert_eq!(old_body, body);
        fs::remove_file(&note_file)?;
        let post = serde_json::json!([{"tweet":{
            "id_str":"status", "full_text":preview, "created_at":"Fri Jan 09 15:12:21 +0000 2026",
            "entities":{"urls":[{"url":"https://t.co/T","expanded_url":destination}]}
        }}]);
        fs::write(&status_file, format!("window.YTD.tweets.part0 = {post}"))?;
        storage.store_tweet_archive(&mut source.parse_tweet_archive()?)?;
        assert_eq!(storage.get_tweet("status")?.unwrap().full_text, preview);
        fs::remove_file(&status_file)?;

        let alias = |url: &str| serde_json::json!([{"shortUrl":"https://t.co/N","expandedUrl":url}]);
        write_note(alias(destination))?;
        storage.store_tweet_archive(&mut source.parse_tweet_archive()?)?;
        assert_eq!(storage.get_tweet("status")?.unwrap().full_text, body);
        assert_eq!(storage.search_fts("oystercatcher", None, 10)?.len(), 1);
        drop(storage);

        let mut storage = Storage::open(&path)?;
        write_note(serde_json::json!([]))?;
        storage.store_tweet_archive(&mut source.parse_tweet_archive()?)?;
        assert_eq!(storage.get_tweet("status")?.unwrap().full_text, body);
        write_note(alias("https://example.org/different"))?;
        storage.store_tweet_archive(&mut source.parse_tweet_archive()?)?;
        assert_eq!(storage.get_tweet("status")?.unwrap().full_text, preview);
        assert!(storage.search_fts("oystercatcher", None, 10)?.is_empty());
        Ok(())
    }
    #[test]
    fn retained_reply_keeps_its_recipients_through_note_only_import_and_explicit_revision() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let data = dir.path().join("data");
        fs::create_dir(&data)?;
        let parser = ArchiveParser::new(dir.path());
        let db = dir.path().join("archive.db");
        let post = serde_json::json!([{"tweet":{
            "id_str":"reply","created_at":"Fri Jan 09 15:12:21 +0000 2026",
            "full_text":"@recipient A coastal walk…", "in_reply_to_status_id_str":"parent",
            "in_reply_to_user_id_str":"7","entities":{"user_mentions":[
                {"id_str":"7","screen_name":"recipient","indices":["0","10"]}
            ]}
        }}]);
        let status = format!("window.YTD.tweets.part0 = {post}");
        fs::write(data.join("tweets.js"), &status)?;
        let mut storage = Storage::open(&db)?;
        storage.store_tweet_archive(&mut parser.parse_tweet_archive()?)?;
        drop(storage);
        fs::remove_file(data.join("tweets.js"))?;
        let mut storage = Storage::open(&db)?;
        for (index, animal) in ["oystercatcher","sandpiper"].into_iter().enumerate() {
            let core = format!("A coastal walk with a {animal}");
            let note = serde_json::json!([{"noteTweet":{
                "noteTweetId":"n","createdAt":"2026-01-09T15:12:21.500Z","core":{"text":core}
            }}]);
            fs::write(data.join("note-tweet.js"), format!("window.YTD.note_tweet.part0 = {note}"))?;
            if index == 1 {
                // A complete, unambiguous pair can explicitly revise its earlier Note.
                fs::write(data.join("tweets.js"), &status)?;
            }
            storage.store_tweet_archive(&mut parser.parse_tweet_archive()?)?;
            let stored = storage.get_tweet("reply")?.unwrap();
            assert_eq!(stored.full_text, format!("@recipient {core}"));
            assert_eq!(stored.user_mentions[0].indices, Some([0,10]));
            assert_eq!(storage.search_fts(animal, None, 10)?.len(), 1);
        }
        assert!(storage.search_fts("oystercatcher", None, 10)?.is_empty());
        Ok(())
    }

}
