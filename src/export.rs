//! Export indexed records from one SQLite snapshot.
mod report;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::Serialize;
use serde_json::{Map, Value};
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use xf::storage::ArchiveRecord;
use xf::{
    Block, Bookmark, DirectMessage, DmConversationSummary, ExportFormat, ExportTarget, Follower,
    Following, GrokMessage, Like, Mute, Storage, Tweet,
};

/// Section names in combined JSON and record types in combined JSONL.
const SECTIONS: &[(ExportTarget, &str, &str)] = &[
    (ExportTarget::Tweets, "tweets", "tweet"),
    (ExportTarget::Likes, "likes", "like"),
    (ExportTarget::Dms, "dms", "dm"),
    (ExportTarget::Bookmarks, "bookmarks", "bookmark"),
    (ExportTarget::Grok, "grok", "grok"),
    (ExportTarget::Followers, "followers", "follower"),
    (ExportTarget::Following, "following", "following"),
    (ExportTarget::Blocks, "blocks", "block"),
    (ExportTarget::Mutes, "mutes", "mute"),
    (ExportTarget::Conversations, "conversations", "conversation"),
];

fn visit<R: ArchiveRecord + Serialize>(
    storage: &Storage,
    limit: Option<usize>,
    mut consume: impl FnMut(Value) -> Result<()>,
) -> Result<()> {
    storage.visit_records::<R>(limit, |record| consume(serde_json::to_value(record)?))
}

fn write_csv_field(out: &mut impl Write, value: &Value) -> Result<()> {
    if value.is_null() {
        return Ok(());
    }
    let text;
    let field = if let Value::String(s) = value {
        s.as_str()
    } else {
        text = value.to_string();
        &text
    };
    if field.contains([',', '"', '\r', '\n']) {
        write!(out, "\"{}\"", field.replace('"', "\"\""))?;
    } else {
        out.write_all(field.as_bytes())?;
    }
    Ok(())
}

pub(super) struct Export<'a> {
    storage: &'a Storage,
    target: &'a ExportTarget,
    limit: Option<usize>,
    conversation: Option<&'a str>,
    since: Option<DateTime<Utc>>,
    until: Option<DateTime<Utc>>,
}

impl<'a> Export<'a> {
    pub(super) fn new(
        storage: &'a Storage,
        target: &'a ExportTarget,
        limit: Option<usize>,
        conversation: Option<&'a str>,
    ) -> Result<Self> {
        anyhow::ensure!(
            conversation.is_none() || matches!(target, ExportTarget::Dms | ExportTarget::Grok),
            "--conversation can only be used with 'export dms' or 'export grok'"
        );
        Ok(Self {
            storage,
            target,
            limit,
            conversation,
            since: None,
            until: None,
        })
    }

    pub(super) fn with_dates(
        mut self,
        since: Option<DateTime<Utc>>,
        until: Option<DateTime<Utc>>,
    ) -> Result<Self> {
        anyhow::ensure!(
            since.zip(until).is_none_or(|(start, end)| start <= end),
            "The --since date must not be later than --until"
        );
        anyhow::ensure!(
            (since.is_none() && until.is_none())
                || Self::supports_dates(self.target)
                || self.target == &ExportTarget::All,
            "Date filters support export tweets, dms, grok, or all; other collections have no individual record timestamp"
        );
        self.since = since;
        self.until = until;
        Ok(self)
    }

    fn has_date_filter(&self) -> bool {
        self.since.is_some() || self.until.is_some()
    }

    fn supports_dates(target: &ExportTarget) -> bool {
        matches!(
            target,
            ExportTarget::Tweets | ExportTarget::Dms | ExportTarget::Grok
        )
    }

    fn dated_rows<R: ArchiveRecord + Serialize>(
        &self,
        mut consume: impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        self.storage.visit_records_in_range::<R>(
            self.limit,
            self.conversation,
            self.since,
            self.until,
            |record| consume(serde_json::to_value(record)?),
        )
    }

    fn rows(
        &self,
        target: &ExportTarget,
        mut consume: impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        if self.has_date_filter() {
            return match target {
                ExportTarget::Tweets => self.dated_rows::<Tweet>(consume),
                ExportTarget::Dms => self.dated_rows::<DirectMessage>(consume),
                ExportTarget::Grok => self.dated_rows::<GrokMessage>(consume),
                // Combined exports retain their shape without attributing a date
                // to undated records or exporting whole-conversation summaries.
                _ => Ok(()),
            };
        }
        match target {
            ExportTarget::Tweets => visit::<Tweet>(self.storage, self.limit, consume),
            ExportTarget::Likes => visit::<Like>(self.storage, self.limit, consume),
            ExportTarget::Conversations => {
                visit::<DmConversationSummary>(self.storage, self.limit, consume)
            }
            ExportTarget::Dms => match self.conversation {
                Some(id) => self
                    .storage
                    .visit_conversation_messages(id, self.limit, |record| {
                        consume(serde_json::to_value(record)?)
                    }),
                None => visit::<DirectMessage>(self.storage, self.limit, consume),
            },
            ExportTarget::Bookmarks => visit::<Bookmark>(self.storage, self.limit, consume),
            ExportTarget::Grok => match self.conversation {
                Some(id) => self
                    .storage
                    .visit_grok_conversation_messages(id, self.limit, |record| {
                        consume(serde_json::to_value(record)?)
                    }),
                None => visit::<GrokMessage>(self.storage, self.limit, consume),
            },
            ExportTarget::Followers => visit::<Follower>(self.storage, self.limit, consume),
            ExportTarget::Following => visit::<Following>(self.storage, self.limit, consume),
            ExportTarget::Blocks => visit::<Block>(self.storage, self.limit, consume),
            ExportTarget::Mutes => visit::<Mute>(self.storage, self.limit, consume),
            ExportTarget::All => unreachable!("combined exports iterate individual sections"),
        }
    }

    fn json_array(&self, out: &mut impl Write, target: &ExportTarget, indent: &str) -> Result<()> {
        out.write_all(b"[")?;
        let mut first = true;
        self.rows(target, |value| {
            if !first {
                out.write_all(b",")?;
            }
            first = false;
            for line in serde_json::to_string_pretty(&value)?.lines() {
                write!(out, "\n{indent}  {line}")?;
            }
            Ok(())
        })?;
        if !first {
            write!(out, "\n{indent}")?;
        }
        out.write_all(b"]")?;
        Ok(())
    }

    fn toon_rows(&self, target: &ExportTarget) -> Result<Value> {
        let mut values = Vec::new();
        self.rows(target, |value| {
            values.push(value);
            Ok(())
        })?;
        Ok(Value::Array(values))
    }

    fn write_data(&self, out: &mut impl Write, format: &ExportFormat) -> Result<()> {
        let target = self.target;
        let all = matches!(target, ExportTarget::All);
        // A combined export must observe the same archive across all collections.
        let snapshot = self.storage.connection().unchecked_transaction()?;
        match format {
            ExportFormat::Json if all => {
                out.write_all(b"{")?;
                for (i, (section, name, _)) in SECTIONS.iter().enumerate() {
                    if i > 0 {
                        out.write_all(b",")?;
                    }
                    write!(out, "\n  \"{name}\": ")?;
                    self.json_array(out, section, "  ")?;
                }
                out.write_all(b"\n}\n")?;
            }
            ExportFormat::Json => {
                self.json_array(out, target, "")?;
                out.write_all(b"\n")?;
            }
            ExportFormat::Jsonl if all => {
                for (section, _, kind) in SECTIONS {
                    self.rows(section, |data| {
                        write!(out, "{{\"type\":\"{kind}\",\"data\":")?;
                        serde_json::to_writer(&mut *out, &data)?;
                        out.write_all(b"}\n")?;
                        Ok(())
                    })?;
                }
            }
            ExportFormat::Jsonl => self.rows(target, |value| {
                serde_json::to_writer(&mut *out, &value)?;
                out.write_all(b"\n")?;
                Ok(())
            })?,
            ExportFormat::Csv => {
                anyhow::ensure!(
                    !all,
                    "CSV export not supported for 'all' target. Export individual types instead."
                );
                let mut header = None;
                self.rows(target, |value| {
                    let row = value
                        .as_object()
                        .context("Expected a record for CSV export")?;
                    if header.is_none() {
                        let mut keys: Vec<_> = row.keys().cloned().collect();
                        keys.sort_unstable();
                        writeln!(out, "{}", keys.join(","))?;
                        header = Some(keys);
                    }
                    for (i, key) in header.as_ref().unwrap().iter().enumerate() {
                        if i > 0 {
                            out.write_all(b",")?;
                        }
                        if let Some(field) = row.get(key) {
                            write_csv_field(out, field)?;
                        }
                    }
                    out.write_all(b"\n")?;
                    Ok(())
                })?;
            }
            ExportFormat::Report(format) => report::write(self, out, *format)?,
            ExportFormat::Toon => {
                // The TOON codec selects a tabular layout using the collection as a whole.
                let value = if all {
                    let mut obj = Map::new();
                    for (section, name, _) in SECTIONS {
                        obj.insert((*name).into(), self.toon_rows(section)?);
                    }
                    Value::Object(obj)
                } else {
                    self.toon_rows(target)?
                };
                writeln!(out, "{}", toon_rust::encode(value, None))?;
            }
        }
        snapshot.commit()?;
        out.flush()?;
        Ok(())
    }

    pub(super) fn to_stdout(&self, format: &ExportFormat) -> Result<()> {
        let mut out = BufWriter::new(io::stdout().lock());
        match self.write_data(&mut out, format) {
            Err(error)
                if error.chain().any(|cause| {
                    cause
                        .downcast_ref::<io::Error>()
                        .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
                        || cause
                            .downcast_ref::<serde_json::Error>()
                            .is_some_and(|e| e.io_error_kind() == Some(io::ErrorKind::BrokenPipe))
                }) =>
            {
                Ok(())
            }
            result => result,
        }
    }

    pub(super) fn to_file(&self, path: &Path, db: &Path, format: &ExportFormat) -> Result<()> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let name = path.file_name().context("Expected an export filename")?;
        let dest = if path.exists() {
            path.canonicalize()?
        } else {
            parent.canonicalize()?.join(name)
        };
        let database = db.canonicalize()?;
        for suffix in ["", "-wal", "-shm", "-journal"] {
            let mut protected = database.as_os_str().to_owned();
            protected.push(suffix);
            anyhow::ensure!(
                dest != PathBuf::from(protected),
                "Export destination would overwrite the archive database: {}",
                path.display()
            );
        }
        let meta = match fs::metadata(&dest) {
            Ok(meta) => Some(meta),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        if meta.as_ref().is_some_and(|m| !m.is_file()) {
            let output = fs::OpenOptions::new().write(true).open(&dest)?;
            return self.write_data(&mut BufWriter::new(output), format);
        }
        if meta.is_some() {
            // Preserve the write permission check that opening an existing export requires.
            fs::OpenOptions::new().write(true).open(&dest)?;
        }
        let mut file = tempfile::NamedTempFile::new_in(
            dest.parent().context("Expected an export directory")?,
        )?;
        self.write_data(&mut BufWriter::new(file.as_file_mut()), format)?;
        if let Some(meta) = meta {
            file.as_file().set_permissions(meta.permissions())?;
        }
        file.persist(&dest)
            .with_context(|| format!("Publishing export to {}", dest.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_export_uses_one_snapshot_across_collections() -> Result<()> {
        struct ConcurrentWriter {
            peer: Storage,
            bytes: Vec<u8>,
        }
        impl Write for ConcurrentWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.bytes.is_empty() && !buf.is_empty() {
                    self.peer.connection().execute(
                        "INSERT INTO bookmarks(tweet_id,full_text) VALUES ('later','new bookmark')", [],
                    ).map_err(io::Error::other)?;
                }
                self.bytes.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let temp = tempfile::tempdir()?;
        let db = temp.path().join("archive.db");
        let store = Storage::open(&db)?;
        store.connection().execute(
            "INSERT INTO likes(tweet_id,full_text) VALUES ('1','initial')",
            [],
        )?;
        let mut sink = ConcurrentWriter {
            peer: Storage::open(&db)?,
            bytes: Vec::new(),
        };
        Export::new(&store, &ExportTarget::All, None, None)?
            .write_data(&mut sink, &ExportFormat::Jsonl)?;
        let first: Value = serde_json::from_slice(&sink.bytes)?;
        assert_eq!(first["type"], "like");
        let mut next = Vec::new();
        Export::new(&store, &ExportTarget::All, Some(1), None)?
            .write_data(&mut next, &ExportFormat::Json)?;
        let next: Value = serde_json::from_slice(&next)?;
        assert_eq!(next["bookmarks"][0]["tweet_id"], "later");
        assert_eq!(next["conversations"], serde_json::json!([]));
        assert_eq!(next.as_object().unwrap().len(), SECTIONS.len());
        Ok(())
    }

    #[test]
    fn failed_export_retains_previous_file_and_protects_database() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let db = temp.path().join("archive.db");
        let dest = temp.path().join("likes.jsonl");
        let store = Storage::open(&db)?;
        store.connection().execute_batch(
            "INSERT INTO likes(tweet_id,full_text) VALUES ('ok','first'), ('bad',x'ff')",
        )?;
        fs::write(&dest, b"previous export")?;
        assert!(
            Export::new(&store, &ExportTarget::Likes, None, None)?
                .to_file(&dest, &db, &ExportFormat::Jsonl)
                .is_err()
        );
        assert_eq!(fs::read(&dest)?, b"previous export");
        for path in [&db, &temp.path().join("archive.db-wal")] {
            assert!(
                Export::new(&store, &ExportTarget::Likes, Some(0), None)?
                    .to_file(path, &db, &ExportFormat::Json)
                    .is_err()
            );
        }
        let count: u32 = store
            .connection()
            .query_row("SELECT count(*) FROM likes", [], |r| r.get(0))?;
        assert_eq!(count, 2);
        Ok(())
    }

    #[test]
    fn event_only_groups_survive_individual_and_combined_exports() -> Result<()> {
        use xf::model::{DmArchive, DmConversation, DmGroupDetails};

        let temp = tempfile::tempdir()?;
        let mut store = Storage::open(temp.path().join("archive.db"))?;
        let group = DmGroupDetails {
            latest_name: Some(("2025-01-02T03:04:05Z".parse()?, "Book club".into())),
            participant_ids: ["42".into(), "73".into()].into(),
        };
        store.store_dm_archive(&DmArchive {
            conversations: vec![DmConversation {
                conversation_id: "room".into(),
                messages: vec![],
            }],
            groups: [("room".into(), group)].into(),
        })?;

        let mut single = Vec::new();
        Export::new(&store, &ExportTarget::Conversations, Some(1), None)?
            .write_data(&mut single, &ExportFormat::Json)?;
        let rows: Vec<Value> = serde_json::from_slice(&single)?;
        let expected = serde_json::json!({
            "conversation_id": "room", "name": "Book club", "participant_ids": ["42", "73"],
            "message_count": 0, "first_message_at": null, "last_message_at": null
        });
        assert_eq!(rows.as_slice(), std::slice::from_ref(&expected));
        let mut combined = Vec::new();
        Export::new(&store, &ExportTarget::All, None, None)?
            .write_data(&mut combined, &ExportFormat::Jsonl)?;
        let record: Value = serde_json::from_slice(&combined)?;
        assert_eq!(
            record,
            serde_json::json!({"type": "conversation", "data": expected})
        );
        Ok(())
    }

    #[test]
    fn transcript_selects_one_exact_conversation_in_chronological_order() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let store = Storage::open(temp.path().join("archive.db"))?;
        store.connection().execute_batch(r#"
            INSERT INTO dm_conversations(conversation_id, participant_ids, message_count)
                VALUES ('room_1', 'a,group', 3), ('roomA1', 'x,y', 1);
            INSERT INTO direct_messages
                (id, conversation_id, sender_id, recipient_id, text, created_at, urls_json, media_urls_json)
                VALUES ('3','room_1','a','group','last','2024-01-02T00:00:00Z','[]','[]'),
                       ('x','roomA1','x','y','separate','2024-01-01T00:00:00Z','[]','[]'),
                       ('2','room_1','a','group','second','2024-01-01T00:00:00Z','[]','[]'),
                       ('1','room_1','a','group','first','2024-01-01T00:00:00Z','[]','[]');
        "#)?;
        let transcript = Export::new(&store, &ExportTarget::Dms, Some(2), Some("room_1"))?;
        let mut bytes = Vec::new();
        transcript.write_data(&mut bytes, &ExportFormat::Jsonl)?;
        let messages = serde_json::Deserializer::from_slice(&bytes)
            .into_iter::<DirectMessage>()
            .collect::<serde_json::Result<Vec<_>>>()?;
        assert_eq!(
            messages.iter().map(|dm| dm.id.as_str()).collect::<Vec<_>>(),
            ["1", "2"]
        );
        assert!(messages.iter().all(|dm| dm.conversation_id == "room_1"));

        assert!(Export::new(&store, &ExportTarget::All, None, Some("room_1")).is_err());
        Ok(())
    }

    #[test]
    fn reports_stream_only_the_selected_transcript_and_escape_archived_markup() -> Result<()> {
        use xf::ReportFormat;

        let temp = tempfile::tempdir()?;
        let store = Storage::open(temp.path().join("archive.db"))?;
        store.connection().execute_batch(
            "INSERT INTO dm_conversations(conversation_id, participant_ids, message_count)
             VALUES ('room<&', 'a,b', 2), ('other', 'a,c', 1);
             INSERT INTO direct_messages(id,conversation_id,sender_id,recipient_id,text,created_at,urls_json,media_urls_json)
             VALUES ('2','room<&','b','a','second','2025-01-02T00:00:00Z','[]','[]'),
                    ('1','room<&','a','b','<img src=x> [read](outside)','2025-01-01T00:00:00Z','[]','[]'),
                    ('3','other','a','c','unrelated conversation','2025-01-01T00:00:00Z','[]','[]');",
        )?;
        for format in [ReportFormat::Html, ReportFormat::Markdown] {
            let mut out = Vec::new();
            Export::new(&store, &ExportTarget::Dms, Some(1), Some("room<&"))?
                .write_data(&mut out, &ExportFormat::Report(format))?;
            let text = String::from_utf8(out)?;
            assert!(text.contains("Direct messages"));
            assert!(text.contains("sender id"));
            assert!(!text.contains("second") && !text.contains("unrelated conversation"));
            assert!(!text.contains("<img src=x>"));
            match format {
                ReportFormat::Html => {
                    assert!(text.contains("room&lt;&amp;"));
                    assert!(text.contains("&lt;img src=x&gt;"));
                    assert!(text.trim_end().ends_with("</html>"));
                }
                ReportFormat::Markdown => {
                    assert!(text.contains(r"\[read\]\(outside\)"));
                    assert!(text.contains(r"\<img src\=x\>"));
                }
            }
            let mut all = Vec::new();
            Export::new(&store, &ExportTarget::All, Some(0), None)?
                .write_data(&mut all, &ExportFormat::Report(format))?;
            let all = String::from_utf8(all)?;
            assert_eq!(all.matches("No records.").count(), SECTIONS.len());
            assert!(all.contains("Grok messages"));
        }
        Ok(())
    }

    fn grok_message(chat_id: &str, body: &str, sender: &str, nanos: u32) -> GrokMessage {
        GrokMessage {
            chat_id: chat_id.into(),
            message: body.into(),
            sender: sender.into(),
            created_at: chrono::DateTime::from_timestamp(1_700_000_000, nanos).unwrap(),
            grok_mode: Some("normal".into()),
        }
    }

    #[test]
    fn grok_transcript_exports_exact_chat_in_all_structured_formats() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let mut store = Storage::open(temp.path().join("archive.db"))?;
        let chat = "chat_%'雪";
        store.store_grok_messages(&[
            grok_message(chat, "lastbody", "user", 100_000_001),
            grok_message("chat_A'雪", "unrelatedbody", "user", 0),
            grok_message(chat, "secondbody", "assistant", 2),
            grok_message(chat, "firstbody", "user", 1),
        ])?;
        let transcript = Export::new(&store, &ExportTarget::Grok, Some(2), Some(chat))?;
        for format in [
            ExportFormat::Json,
            ExportFormat::Jsonl,
            ExportFormat::Csv,
            ExportFormat::Toon,
        ] {
            let mut bytes = Vec::new();
            transcript.write_data(&mut bytes, &format)?;
            let text = std::str::from_utf8(&bytes)?;
            assert!(text.contains("firstbody") && text.contains("secondbody"));
            assert!(!text.contains("lastbody") && !text.contains("unrelatedbody"));
            assert!(text.find("firstbody") < text.find("secondbody"));
            let rows: Vec<GrokMessage> = match format {
                ExportFormat::Json => serde_json::from_slice(&bytes)?,
                ExportFormat::Jsonl => serde_json::Deserializer::from_slice(&bytes)
                    .into_iter::<GrokMessage>()
                    .collect::<serde_json::Result<_>>()?,
                _ => continue,
            };
            assert_eq!(rows.len(), 2);
            assert!(
                rows.iter()
                    .all(|row| row.chat_id == chat && row.grok_mode.as_deref() == Some("normal"))
            );
            assert_eq!(rows[0].sender, "user");
            assert_eq!(rows[1].sender, "assistant");
            assert_eq!(rows[0].created_at.timestamp_subsec_nanos(), 1);
            assert_eq!(rows[1].created_at.timestamp_subsec_nanos(), 2);
        }
        for (id, limit) in [(chat, Some(0)), ("missing", None)] {
            let mut bytes = Vec::new();
            Export::new(&store, &ExportTarget::Grok, limit, Some(id))?
                .write_data(&mut bytes, &ExportFormat::Json)?;
            assert_eq!(
                serde_json::from_slice::<Value>(&bytes)?,
                serde_json::json!([])
            );
        }
        let mut all = Vec::new();
        Export::new(&store, &ExportTarget::Grok, None, None)?
            .write_data(&mut all, &ExportFormat::Json)?;
        assert_eq!(serde_json::from_slice::<Vec<GrokMessage>>(&all)?.len(), 4);
        assert!(Export::new(&store, &ExportTarget::Tweets, None, Some(chat)).is_err());
        assert!(Export::new(&store, &ExportTarget::All, None, Some(chat)).is_err());
        Ok(())
    }

    #[test]
    fn grok_transcript_reports_escape_body_and_chat_id() -> Result<()> {
        use xf::ReportFormat;

        let temp = tempfile::tempdir()?;
        let mut store = Storage::open(temp.path().join("archive.db"))?;
        store.store_grok_messages(&[
            grok_message("chat<&", "<img src=x> [read](outside)", "user", 0),
            grok_message("chat<&", "secondbody", "assistant", 1),
            grok_message("unrelated", "unrelatedbody", "user", 0),
        ])?;
        for format in [ReportFormat::Html, ReportFormat::Markdown] {
            let mut out = Vec::new();
            Export::new(&store, &ExportTarget::Grok, Some(1), Some("chat<&"))?
                .write_data(&mut out, &ExportFormat::Report(format))?;
            let text = String::from_utf8(out)?;
            assert!(text.contains("Grok messages") && text.contains("sender"));
            assert!(!text.contains("secondbody") && !text.contains("unrelatedbody"));
            assert!(!text.contains("<img src=x>"));
            match format {
                ReportFormat::Html => {
                    assert!(text.contains("chat&lt;&amp;"));
                    assert!(text.contains("&lt;img src=x&gt;"));
                    assert!(text.trim_end().ends_with("</html>"));
                }
                ReportFormat::Markdown => {
                    assert!(text.contains(r"chat\<\&"));
                    assert!(text.contains(r"\[read\]\(outside\)"));
                    assert!(text.contains(r"\<img src\=x\>"));
                }
            }
        }
        Ok(())
    }

    fn seed_dated_records(store: &Storage) -> Result<()> {
        store.connection().execute_batch(
            "INSERT INTO dm_conversations(conversation_id, participant_ids, message_count)
             VALUES ('room_1', 'a,b', 4), ('roomA1', 'a,c', 1);
             INSERT INTO likes(tweet_id, full_text) VALUES ('undated', 'undatedbody');
             INSERT INTO bookmarks(tweet_id, full_text) VALUES ('undated', 'undatedbody');
             INSERT INTO followers(account_id) VALUES ('undated');
             INSERT INTO following(account_id) VALUES ('undated');
             INSERT INTO blocks(account_id) VALUES ('undated');
             INSERT INTO mutes(account_id) VALUES ('undated');",
        )?;
        for (id, body, date) in [
            ("before", "outsidebefore", "2025-01-01T00:00:00.000000000Z"),
            ("first", "firstbody", "2025-01-02T12:00:00.000000001Z"),
            ("second", "secondbody", "2025-01-02T12:00:00.000000002Z"),
            ("after", "outsideafter", "2025-01-03T00:00:00.000000000Z"),
        ] {
            store.connection().execute(
                "INSERT INTO tweets(id, full_text, created_at) VALUES (?1, ?2, ?3)",
                [id, body, date],
            )?;
            store.connection().execute(
                "INSERT INTO direct_messages(id, conversation_id, sender_id, recipient_id, text, created_at)
                 VALUES (?1, 'room_1', 'a', 'b', ?2, ?3)", [id, body, date],
            )?;
            store.connection().execute(
                "INSERT INTO grok_messages(chat_id, message, sender, created_at)
                 VALUES ('room_1', ?1, 'user', ?2)",
                [body, date],
            )?;
        }
        store.connection().execute_batch(
            "INSERT INTO direct_messages(id, conversation_id, sender_id, recipient_id, text, created_at)
             VALUES ('unrelated', 'roomA1', 'a', 'c', 'unrelatedbody', '2025-01-02T11:00:00.000000000Z');
             INSERT INTO grok_messages(chat_id, message, sender, created_at)
             VALUES ('roomA1', 'unrelatedbody', 'user', '2025-01-02T11:00:00.000000000Z');",
        )?;
        Ok(())
    }

    #[test]
    fn date_bounded_exports_filter_before_limit_in_every_format() -> Result<()> {
        let store = Storage::open_memory()?;
        seed_dated_records(&store)?;
        let start = "2025-01-02T00:00:00Z".parse()?;
        let end = "2025-01-02T23:59:59.999999999Z".parse()?;
        for (target, conversation, included, omitted) in [
            (ExportTarget::Tweets, None, "secondbody", "firstbody"),
            (ExportTarget::Dms, Some("room_1"), "firstbody", "secondbody"),
            (
                ExportTarget::Grok,
                Some("room_1"),
                "firstbody",
                "secondbody",
            ),
        ] {
            let export = Export::new(&store, &target, Some(1), conversation)?
                .with_dates(Some(start), Some(end))?;
            for format in [
                ExportFormat::Json,
                ExportFormat::Jsonl,
                ExportFormat::Csv,
                ExportFormat::Toon,
                ExportFormat::Report(xf::ReportFormat::Html),
                ExportFormat::Report(xf::ReportFormat::Markdown),
            ] {
                let mut bytes = Vec::new();
                export.write_data(&mut bytes, &format)?;
                let text = std::str::from_utf8(&bytes)?;
                assert!(text.contains(included), "{target:?} {format:?}: {text}");
                for excluded in [omitted, "outsidebefore", "outsideafter", "unrelatedbody"] {
                    assert!(!text.contains(excluded), "{target:?} {format:?}: {text}");
                }
                if matches!(format, ExportFormat::Report(_)) {
                    assert!(text.contains("Inclusive UTC date range"));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn combined_date_bounded_exports_preserve_shape_without_undated_records() -> Result<()> {
        let store = Storage::open_memory()?;
        seed_dated_records(&store)?;
        let start = "2025-01-02T12:00:00.000000001Z".parse()?;
        let end = "2025-01-02T12:00:00.000000002Z".parse()?;
        let export = Export::new(&store, &ExportTarget::All, None, None)?
            .with_dates(Some(start), Some(end))?;
        let mut bytes = Vec::new();
        export.write_data(&mut bytes, &ExportFormat::Json)?;
        let value: Value = serde_json::from_slice(&bytes)?;
        assert_eq!(value.as_object().unwrap().len(), SECTIONS.len());
        for (target, key, _) in SECTIONS {
            assert_eq!(
                value[key].as_array().unwrap().len(),
                if Export::supports_dates(target) { 2 } else { 0 }
            );
        }
        for format in [
            ExportFormat::Jsonl,
            ExportFormat::Toon,
            ExportFormat::Report(xf::ReportFormat::Html),
            ExportFormat::Report(xf::ReportFormat::Markdown),
        ] {
            bytes.clear();
            export.write_data(&mut bytes, &format)?;
            let text = std::str::from_utf8(&bytes)?;
            assert!(text.contains("firstbody") && text.contains("secondbody"));
            for excluded in [
                "outsidebefore",
                "outsideafter",
                "unrelatedbody",
                "undatedbody",
            ] {
                assert!(!text.contains(excluded));
            }
            if matches!(format, ExportFormat::Jsonl) {
                let rows: Vec<Value> = serde_json::Deserializer::from_slice(&bytes)
                    .into_iter()
                    .collect::<serde_json::Result<_>>()?;
                assert_eq!(rows.len(), 6);
                assert!(
                    rows.iter()
                        .all(|row| matches!(row["type"].as_str(), Some("tweet" | "dm" | "grok")))
                );
            }
            if matches!(format, ExportFormat::Report(_)) {
                assert_eq!(
                    text.matches("Omitted: date filters").count(),
                    SECTIONS.len() - 3
                );
                assert!(!text.contains("message count"));
            }
        }
        Ok(())
    }

    #[test]
    fn date_bounded_exports_include_exact_instants_and_validate_bounds() -> Result<()> {
        let store = Storage::open_memory()?;
        seed_dated_records(&store)?;
        let instant = "2025-01-02T13:00:00.000000001+01:00".parse()?;
        for target in [ExportTarget::Tweets, ExportTarget::Dms, ExportTarget::Grok] {
            let mut bytes = Vec::new();
            Export::new(&store, &target, None, None)?
                .with_dates(Some(instant), Some(instant))?
                .write_data(&mut bytes, &ExportFormat::Json)?;
            let rows: Vec<Value> = serde_json::from_slice(&bytes)?;
            assert_eq!(rows.len(), 1);
            assert!(std::str::from_utf8(&bytes)?.contains("firstbody"));
            bytes.clear();
            Export::new(&store, &target, Some(0), None)?
                .with_dates(Some(instant), None)?
                .write_data(&mut bytes, &ExportFormat::Json)?;
            assert_eq!(
                serde_json::from_slice::<Value>(&bytes)?,
                serde_json::json!([])
            );
        }
        for (target, _, _) in SECTIONS
            .iter()
            .filter(|(target, _, _)| !Export::supports_dates(target))
        {
            assert!(
                Export::new(&store, target, None, None)?
                    .with_dates(Some(instant), None)
                    .is_err()
            );
        }
        assert!(
            Export::new(&store, &ExportTarget::Tweets, None, None)?
                .with_dates(
                    Some(instant),
                    Some(instant - chrono::Duration::nanoseconds(1))
                )
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn date_bounded_export_keeps_snapshot_across_collections() -> Result<()> {
        struct ConcurrentWriter {
            peer: Storage,
            bytes: Vec<u8>,
        }
        impl Write for ConcurrentWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.bytes.is_empty() && !buf.is_empty() {
                    self.peer
                        .connection()
                        .execute(
                            "INSERT INTO grok_messages(chat_id, message, sender, created_at)
                         VALUES ('room_1', 'newarrival', 'assistant', '2025-01-02T12:00:00.000000001Z')",
                            [],
                        )
                        .map_err(io::Error::other)?;
                }
                self.bytes.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let temp = tempfile::tempdir()?;
        let db = temp.path().join("archive.db");
        let store = Storage::open(&db)?;
        seed_dated_records(&store)?;
        let instant = "2025-01-02T12:00:00.000000001Z".parse()?;
        let export = Export::new(&store, &ExportTarget::All, None, None)?
            .with_dates(Some(instant), Some(instant))?;
        let mut sink = ConcurrentWriter {
            peer: Storage::open(&db)?,
            bytes: Vec::new(),
        };
        export.write_data(&mut sink, &ExportFormat::Jsonl)?;
        assert!(!std::str::from_utf8(&sink.bytes)?.contains("newarrival"));
        let mut next = Vec::new();
        export.write_data(&mut next, &ExportFormat::Json)?;
        let next: Value = serde_json::from_slice(&next)?;
        assert_eq!(next["grok"].as_array().unwrap().len(), 2);
        assert!(
            next["grok"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["message"] == "newarrival")
        );
        Ok(())
    }

    #[test]
    fn failed_date_bounded_export_preserves_existing_destination() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let db = temp.path().join("archive.db");
        let dest = temp.path().join("tweets.jsonl");
        let store = Storage::open(&db)?;
        seed_dated_records(&store)?;
        store
            .connection()
            .execute("UPDATE tweets SET full_text = x'ff' WHERE id = 'first'", [])?;
        let start = "2025-01-02T00:00:00Z".parse()?;
        let end = "2025-01-02T23:59:59.999999999Z".parse()?;
        fs::write(&dest, b"previous export")?;
        assert!(
            Export::new(&store, &ExportTarget::Tweets, None, None)?
                .with_dates(Some(start), Some(end))?
                .to_file(&dest, &db, &ExportFormat::Jsonl)
                .is_err()
        );
        assert_eq!(fs::read(&dest)?, b"previous export");
        Ok(())
    }

    #[test]
    fn csv_round_trips_embedded_quotes_and_line_breaks() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let store = Storage::open(temp.path().join("archive.db"))?;
        store.connection().execute(
            "INSERT INTO likes(tweet_id,full_text) VALUES ('1', ?)",
            ["line 1,\r\n\"line 2\""],
        )?;
        let mut bytes = Vec::new();
        Export::new(&store, &ExportTarget::Likes, None, None)?
            .write_data(&mut bytes, &ExportFormat::Csv)?;
        assert_eq!(
            String::from_utf8(bytes)?,
            "expanded_url,full_text,tweet_id\n,\"line 1,\r\n\"\"line 2\"\"\",1\n"
        );
        Ok(())
    }
}
