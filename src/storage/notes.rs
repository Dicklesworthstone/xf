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
        "INSERT OR IGNORE INTO archive_note_variants(note_id, created_at, second, body)
         VALUES (?1, ?2, ?3, ?4)",
    )?;
    let mut seconds = tx.prepare("SELECT DISTINCT second FROM archive_note_variants WHERE note_id = ?")?;
    let paired: HashMap<_, _> = archive.confirmed_notes.iter().map(|&i| {
        let tweet = &archive.tweets[i];
        ((tweet.created_at.timestamp(), tweet.full_text.as_str()), tweet.id.as_str())
    }).collect();
    let mut revise = tx.prepare(
        "DELETE FROM archive_note_variants WHERE note_id = ?1 AND body = (
             SELECT t.full_text FROM tweets t JOIN archive_note_sources s ON s.tweet_id = t.id
             JOIN confirmed_note_tweets c ON c.tweet_id = t.id WHERE t.id = ?2
         )",
    )?;
    let mut touched = HashSet::new();
    for (id, variants) in &archive.notes {
        // A complete status/Note pair may explicitly revise its previous body.
        // An orphan supplies no evidence that it supersedes a confirmed version.
        if let [note] = variants.as_slice()
            && let Some(status) = paired.get(&(note.created_at.timestamp(), note.text.as_str()))
        {
            for second in seconds.query_map([id], |row| row.get::<_, i64>(0))? {
                touched.insert(second?);
            }
            revise.execute(params![id, status])?;
        }
        for note in variants {
            insert.execute(params![id, note.created_at.to_rfc3339(), note.created_at.timestamp(), note.text])?;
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
        "SELECT v.note_id, v.created_at, v.body,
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
            };
            if row.get::<_, bool>(3)? || legacy_bodies.contains(&note.text) {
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
