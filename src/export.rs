//! Export indexed records from one SQLite snapshot.
use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::{Map, Value};
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use xf::storage::ArchiveRecord;
use xf::{
    Block, Bookmark, DirectMessage, ExportFormat, ExportTarget, Follower, Following, GrokMessage,
    Like, Mute, Storage, Tweet,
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

fn rows(
    storage: &Storage,
    target: &ExportTarget,
    limit: Option<usize>,
    consume: impl FnMut(Value) -> Result<()>,
) -> Result<()> {
    match target {
        ExportTarget::Tweets => visit::<Tweet>(storage, limit, consume),
        ExportTarget::Likes => visit::<Like>(storage, limit, consume),
        ExportTarget::Dms => visit::<DirectMessage>(storage, limit, consume),
        ExportTarget::Bookmarks => visit::<Bookmark>(storage, limit, consume),
        ExportTarget::Grok => visit::<GrokMessage>(storage, limit, consume),
        ExportTarget::Followers => visit::<Follower>(storage, limit, consume),
        ExportTarget::Following => visit::<Following>(storage, limit, consume),
        ExportTarget::Blocks => visit::<Block>(storage, limit, consume),
        ExportTarget::Mutes => visit::<Mute>(storage, limit, consume),
        ExportTarget::Conversations => {
            visit::<xf::model::DmConversationSummary>(storage, limit, consume)
        }
        ExportTarget::All => unreachable!("combined exports iterate individual sections"),
    }
}

fn json_array(
    out: &mut impl Write,
    storage: &Storage,
    target: &ExportTarget,
    limit: Option<usize>,
    indent: &str,
) -> Result<()> {
    out.write_all(b"[")?;
    let mut first = true;
    rows(storage, target, limit, |value| {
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

fn toon_rows(storage: &Storage, target: &ExportTarget, limit: Option<usize>) -> Result<Value> {
    let mut values = Vec::new();
    rows(storage, target, limit, |value| {
        values.push(value);
        Ok(())
    })?;
    Ok(Value::Array(values))
}

fn write_data(
    out: &mut impl Write,
    storage: &Storage,
    target: &ExportTarget,
    format: &ExportFormat,
    limit: Option<usize>,
) -> Result<()> {
    let all = matches!(target, ExportTarget::All);
    // A combined export must observe the same archive across all collection cursors.
    let snapshot = storage.connection().unchecked_transaction()?;
    match format {
        ExportFormat::Json if all => {
            out.write_all(b"{")?;
            for (i, (section, name, _)) in SECTIONS.iter().enumerate() {
                if i > 0 {
                    out.write_all(b",")?;
                }
                write!(out, "\n  \"{name}\": ")?;
                json_array(out, storage, section, limit, "  ")?;
            }
            out.write_all(b"\n}\n")?;
        }
        ExportFormat::Json => {
            json_array(out, storage, target, limit, "")?;
            out.write_all(b"\n")?;
        }
        ExportFormat::Jsonl if all => {
            for (section, _, kind) in SECTIONS {
                rows(storage, section, limit, |data| {
                    write!(out, "{{\"type\":\"{kind}\",\"data\":")?;
                    serde_json::to_writer(&mut *out, &data)?;
                    out.write_all(b"}\n")?;
                    Ok(())
                })?;
            }
        }
        ExportFormat::Jsonl => rows(storage, target, limit, |value| {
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
            rows(storage, target, limit, |value| {
                let row = value
                    .as_object()
                    .context("Expected a record for CSV export")?;
                if header.is_none() {
                    let keys: Vec<_> = row.keys().cloned().collect();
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
        ExportFormat::Toon => {
            // The TOON codec selects a tabular layout using the collection as a whole.
            let value = if all {
                let mut obj = Map::new();
                for (section, name, _) in SECTIONS {
                    obj.insert((*name).into(), toon_rows(storage, section, limit)?);
                }
                Value::Object(obj)
            } else {
                toon_rows(storage, target, limit)?
            };
            writeln!(out, "{}", toon_rust::encode(value, None))?;
        }
    }
    snapshot.commit()?;
    out.flush()?;
    Ok(())
}

pub(super) fn to_stdout(
    storage: &Storage,
    target: &ExportTarget,
    format: &ExportFormat,
    limit: Option<usize>,
) -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    match write_data(&mut out, storage, target, format, limit) {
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

pub(super) fn to_file(
    path: &Path,
    db: &Path,
    storage: &Storage,
    target: &ExportTarget,
    format: &ExportFormat,
    limit: Option<usize>,
) -> Result<()> {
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
        return write_data(&mut BufWriter::new(output), storage, target, format, limit);
    }
    if meta.is_some() {
        // Preserve the write permission check that opening an existing export requires.
        fs::OpenOptions::new().write(true).open(&dest)?;
    }
    let mut file =
        tempfile::NamedTempFile::new_in(dest.parent().context("Expected an export directory")?)?;
    write_data(
        &mut BufWriter::new(file.as_file_mut()),
        storage,
        target,
        format,
        limit,
    )?;
    if let Some(meta) = meta {
        file.as_file().set_permissions(meta.permissions())?;
    }
    file.persist(&dest)
        .with_context(|| format!("Publishing export to {}", dest.display()))?;
    Ok(())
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
        write_data(
            &mut sink,
            &store,
            &ExportTarget::All,
            &ExportFormat::Jsonl,
            None,
        )?;
        let first: Value = serde_json::from_slice(&sink.bytes)?;
        assert_eq!(first["type"], "like");
        let mut next = Vec::new();
        write_data(
            &mut next,
            &store,
            &ExportTarget::All,
            &ExportFormat::Json,
            Some(1),
        )?;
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
            to_file(
                &dest,
                &db,
                &store,
                &ExportTarget::Likes,
                &ExportFormat::Jsonl,
                None
            )
            .is_err()
        );
        assert_eq!(fs::read(&dest)?, b"previous export");
        for path in [&db, &temp.path().join("archive.db-wal")] {
            assert!(
                to_file(
                    path,
                    &db,
                    &store,
                    &ExportTarget::Likes,
                    &ExportFormat::Json,
                    Some(0)
                )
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
        write_data(
            &mut single,
            &store,
            &ExportTarget::Conversations,
            &ExportFormat::Json,
            Some(1),
        )?;
        let rows: Vec<Value> = serde_json::from_slice(&single)?;
        let expected = serde_json::json!({
            "conversation_id": "room", "name": "Book club", "participant_ids": ["42", "73"],
            "message_count": 0, "first_message_at": null, "last_message_at": null
        });
        assert_eq!(rows.as_slice(), std::slice::from_ref(&expected));
        let mut combined = Vec::new();
        write_data(
            &mut combined,
            &store,
            &ExportTarget::All,
            &ExportFormat::Jsonl,
            None,
        )?;
        let record: Value = serde_json::from_slice(&combined)?;
        assert_eq!(
            record,
            serde_json::json!({"type": "conversation", "data": expected})
        );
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
        write_data(
            &mut bytes,
            &store,
            &ExportTarget::Likes,
            &ExportFormat::Csv,
            None,
        )?;
        assert_eq!(
            String::from_utf8(bytes)?,
            "expanded_url,full_text,tweet_id\n,\"line 1,\r\n\"\"line 2\"\"\",1\n"
        );
        Ok(())
    }
}
