//! Portable archive reports. All archived strings are rendered as literal text.

use super::{Export, SECTIONS};
use anyhow::{Context, Result};
use serde_json::Value;
use std::io::Write;
use xf::{ExportTarget, ReportFormat};

const HTML_START: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>X archive report</title>
<style>body{max-width:56rem;margin:2rem auto;padding:0 1rem;font:1rem/1.5 system-ui,sans-serif;color:#20242b}article{border-top:1px solid #bbb;padding:1rem 0}h3{margin:0}p,dd,h3{white-space:pre-wrap;overflow-wrap:anywhere}dl{display:grid;grid-template-columns:minmax(7rem,auto) 1fr;gap:.2rem 1rem}dt{font-weight:600}dd{margin:0}@media print{details{display:block}body{max-width:none}}</style>
</head><body><main><h1>X archive report</h1>"#;

fn html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn markdown(text: &str) -> String {
    // Escape markup, links and HTML, including tokens starting new lines.
    let mut result = String::new();
    for ch in text.chars() {
        if ch.is_ascii_punctuation() {
            result.push('\\');
        }
        result.push(ch);
    }
    result
}

fn section_title(target: &ExportTarget) -> &'static str {
    match target {
        ExportTarget::Tweets => "Tweets",
        ExportTarget::Likes => "Likes",
        ExportTarget::Dms => "Direct messages",
        ExportTarget::Conversations => "Conversations",
        ExportTarget::Grok => "Grok messages",
        ExportTarget::Bookmarks => "Bookmarks",
        ExportTarget::Followers => "Followers",
        ExportTarget::Following => "Following",
        ExportTarget::Blocks => "Blocked accounts",
        ExportTarget::Mutes => "Muted accounts",
        ExportTarget::All => unreachable!("combined reports visit each collection"),
    }
}

fn record(out: &mut impl Write, format: ReportFormat, row: &Value) -> Result<()> {
    write_record(out, format, row, false)
}

fn write_record(
    out: &mut impl Write,
    format: ReportFormat,
    row: &Value,
    reference: bool,
) -> Result<()> {
    let fields = row.as_object().context("Expected an archive record")?;
    let id_key = ["id", "tweet_id", "chat_id", "account_id", "conversation_id"]
        .into_iter()
        .find(|k| fields.get(*k).is_some_and(Value::is_string));
    let id = id_key.and_then(|k| fields[k].as_str()).unwrap_or("Record");
    let body_key = ["full_text", "text", "message"]
        .into_iter()
        .find(|k| fields.get(*k).is_some_and(Value::is_string));
    let (element, level, title) = if reference {
        let label = match fields.get("kind").and_then(Value::as_str) {
            Some("quote") => "Quoted post",
            Some("retweet") => "Retweeted post",
            _ => "Referenced post",
        };
        ("aside", 4, format!("{label} {id}"))
    } else {
        ("article", 3, id.to_owned())
    };
    match format {
        ReportFormat::Html => writeln!(out, "<{element}><h{level}>{}</h{level}>", html(&title))?,
        ReportFormat::Markdown => writeln!(out, "{} {}\n", "#".repeat(level), markdown(&title))?,
    }
    if let Some(body) = body_key.and_then(|k| fields[k].as_str()) {
        match format {
            ReportFormat::Html => writeln!(out, "<p>{}</p>", html(body))?,
            ReportFormat::Markdown => writeln!(out, "{}\n", markdown(body))?,
        }
    }
    if format == ReportFormat::Html {
        writeln!(out, "<dl>")?;
    }
    for (key, val) in fields {
        if Some(key.as_str()) == id_key || Some(key.as_str()) == body_key || val.is_null() {
            continue;
        }
        if !reference && key == "referenced_tweets" && val.is_array() {
            continue;
        }
        if key == "media_paths" && fields.get("media_urls").is_some_and(Value::is_array) {
            continue;
        }
        if key == "media_urls"
            && let Some(urls) = val.as_array()
        {
            for url in urls.iter().filter_map(Value::as_str) {
                let location = fields
                    .get("media_paths")
                    .and_then(|paths| paths.get(url))
                    .and_then(Value::as_str)
                    .unwrap_or(url);
                match format {
                    ReportFormat::Html => {
                        writeln!(out, "<dt>Attachment</dt><dd>{}</dd>", html(location))?;
                    }
                    ReportFormat::Markdown => {
                        writeln!(out, "- **Attachment** {}", markdown(location))?;
                    }
                }
            }
            continue;
        }
        let label = key.replace('_', " ");
        let text = match val {
            Value::String(s) => s.clone(),
            Value::Array(a) if a.is_empty() => continue,
            v => v.to_string(),
        };
        match format {
            ReportFormat::Html => {
                writeln!(out, "<dt>{}</dt><dd>{}</dd>", html(&label), html(&text))?;
            }
            ReportFormat::Markdown => {
                writeln!(out, "- **{}** {}", markdown(&label), markdown(&text))?;
            }
        }
    }
    if format == ReportFormat::Html {
        writeln!(out, "</dl>")?;
    }
    if !reference
        && let Some(references) = fields.get("referenced_tweets").and_then(Value::as_array)
    {
        for nested in references {
            write_record(out, format, nested, true)?;
        }
    }
    match format {
        ReportFormat::Html => writeln!(out, "</{element}>")?,
        ReportFormat::Markdown => writeln!(out)?,
    }
    Ok(())
}

pub(super) fn write(export: &Export<'_>, out: &mut impl Write, format: ReportFormat) -> Result<()> {
    match format {
        ReportFormat::Html => writeln!(out, "{HTML_START}")?,
        ReportFormat::Markdown => writeln!(out, "# X archive report\n")?,
    }
    if let Some(id) = export.conversation {
        match format {
            ReportFormat::Html => writeln!(out, "<p>Conversation {}</p>", html(id))?,
            ReportFormat::Markdown => writeln!(out, "Conversation {}\n", markdown(id))?,
        }
    }
    if export.has_date_filter() {
        let boundary = |date: Option<chrono::DateTime<chrono::Utc>>| {
            date.map_or_else(
                || "unbounded".to_string(),
                |date| date.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true),
            )
        };
        let range = format!(
            "Inclusive UTC date range: {} through {}",
            boundary(export.since),
            boundary(export.until)
        );
        match format {
            ReportFormat::Html => writeln!(out, "<p>{}</p>", html(&range))?,
            ReportFormat::Markdown => writeln!(out, "{}\n", markdown(&range))?,
        }
    }
    for (target, _, _) in SECTIONS {
        if export.target != &ExportTarget::All && export.target != target {
            continue;
        }
        let title = section_title(target);
        match format {
            ReportFormat::Html => writeln!(out, "<section><h2>{title}</h2>")?,
            ReportFormat::Markdown => writeln!(out, "## {title}\n")?,
        }
        let mut empty = true;
        export.rows(target, |row| {
            empty = false;
            record(out, format, &row)
        })?;
        if empty {
            let message = if export.has_date_filter() && !Export::supports_dates(target) {
                "Omitted: date filters apply only to tweets and individual messages."
            } else {
                "No records."
            };
            match format {
                ReportFormat::Html => writeln!(out, "<p>{message}</p>")?,
                ReportFormat::Markdown => writeln!(out, "{message}\n")?,
            }
        }
        if format == ReportFormat::Html {
            writeln!(out, "</section>")?;
        }
    }
    if format == ReportFormat::Html {
        writeln!(out, "</main></body></html>")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dm_attachments_prefer_literal_archive_paths_with_remote_fallback() -> Result<()> {
        let row = serde_json::json!({
            "id": "message", "conversation_id": "room", "text": "Archived photo",
            "media_urls": ["https://media.example/photo.jpg", "https://media.example/missing.mp4"],
            "media_paths": {"https://media.example/photo.jpg": "data/direct_messages_media/42-<photo>[1].jpg"}
        });
        for format in [ReportFormat::Html, ReportFormat::Markdown] {
            let mut bytes = Vec::new();
            record(&mut bytes, format, &row)?;
            let rendered = String::from_utf8(bytes)?;
            assert!(!rendered.contains("https://media.example/photo.jpg"));
            assert!(!rendered.contains("media paths"));
            assert!(!rendered.contains("<photo>"));
            match format {
                ReportFormat::Html => {
                    assert!(rendered.contains("<dt>Attachment</dt><dd>data/direct_messages_media/42-&lt;photo&gt;[1].jpg</dd>"));
                    assert!(
                        rendered.contains(
                            "<dt>Attachment</dt><dd>https://media.example/missing.mp4</dd>"
                        )
                    );
                }
                ReportFormat::Markdown => {
                    assert!(rendered.contains(
                        r"- **Attachment** data\/direct\_messages\_media\/42\-\<photo\>\[1\]\.jpg"
                    ));
                    assert!(
                        rendered
                            .contains(r"- **Attachment** https\:\/\/media\.example\/missing\.mp4")
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn referenced_posts_have_literal_bodies_and_distinct_headings() -> Result<()> {
        let row = serde_json::json!({
            "id": "outer",
            "full_text": "My own commentary",
            "referenced_tweets": [
                {"kind": "quote", "id": "quote<&", "full_text": "[a link](remote)\n<script>body</script>",
                 "author": {"screen_name": "researcher"}},
                {"kind": "retweet", "id": "retweet", "full_text": "Complete original tail"}
            ]
        });
        for format in [ReportFormat::Html, ReportFormat::Markdown] {
            let mut bytes = Vec::new();
            record(&mut bytes, format, &row)?;
            let rendered = String::from_utf8(bytes)?;
            assert!(rendered.contains("My own commentary"));
            assert!(rendered.contains("Quoted post") && rendered.contains("Retweeted post"));
            assert!(rendered.contains("researcher") && rendered.contains("Complete original tail"));
            assert!(!rendered.contains("<script>"));
            assert!(!rendered.contains("referenced tweets"));
            match format {
                ReportFormat::Html => {
                    assert!(rendered.contains("<aside><h4>Quoted post quote&lt;&amp;</h4>"));
                    assert!(rendered.contains("&lt;script&gt;body&lt;/script&gt;"));
                    assert_eq!(rendered.matches("<article>").count(), 1);
                }
                ReportFormat::Markdown => {
                    assert!(rendered.contains("#### Quoted post"));
                    assert!(rendered.contains(r"\[a link\]\(remote\)"));
                }
            }
        }
        Ok(())
    }
}
