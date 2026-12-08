//! The validated, private input snapshot for one archive import.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufReader, BufWriter, Seek};
use xf::{ArchiveParser, DataType};

#[derive(Serialize, Deserialize)]
pub(super) enum Collection {
    Tweets(xf::TweetArchive),
    Likes(Vec<xf::Like>),
    Dms(xf::DmArchive),
    Grok(Vec<xf::GrokMessage>),
    Bookmarks(Vec<xf::Bookmark>),
    Followers(Vec<xf::Follower>),
    Following(Vec<xf::Following>),
    Blocks(Vec<xf::Block>),
    Mutes(Vec<xf::Mute>),
}

impl Collection {
    fn parse(parser: &ArchiveParser, kind: &DataType) -> Result<Self> {
        Ok(match kind {
            DataType::Tweet => Self::Tweets(parser.parse_tweet_archive()?),
            DataType::Like => Self::Likes(parser.parse_likes()?),
            DataType::Dm => Self::Dms(parser.parse_dm_archive()?),
            DataType::Grok => Self::Grok(parser.parse_grok_messages()?),
            DataType::Bookmark => Self::Bookmarks(parser.parse_bookmarks(&HashMap::new())?),
            DataType::Follower => Self::Followers(parser.parse_followers()?),
            DataType::Following => Self::Following(parser.parse_following()?),
            DataType::Block => Self::Blocks(parser.parse_blocks()?),
            DataType::Mute => Self::Mutes(parser.parse_mutes()?),
            DataType::All => unreachable!("all is expanded before indexing"),
        })
    }
}

/// Check the supported record files before overwriting an existing extraction.
/// Each collection is dropped before reading the next. This opens no database
/// or index and does not generate embeddings.
pub(super) fn validate_extraction(parser: &ArchiveParser) -> Result<()> {
    parser.parse_profile().context("Reading archive profile")?;
    for kind in DataType::all() {
        Collection::parse(parser, &kind)
            .with_context(|| format!("Reading {kind:?} records"))?;
    }
    Ok(())
}

/// Finish reading every selected input before opening either destination. The
/// importer can then use precisely the records that passed validation, even
/// when the source directory is modified while waiting for a writer lock.
pub(super) fn prepare(
    parser: &ArchiveParser,
    selected: &[DataType],
) -> Result<Box<dyn Iterator<Item = Result<Collection>>>> {
    if let [only] = selected {
        let collection = Collection::parse(parser, only)?;
        return Ok(Box::new(std::iter::once(Ok(collection))));
    }

    // Keep at most one decoded collection in memory at a time. Small snapshots
    // stay in RAM; large ones spill to an anonymous temporary file.
    let mut writer = BufWriter::new(tempfile::spooled_tempfile(8 * 1024 * 1024));
    for kind in selected {
        rmp_serde::encode::write(&mut writer, &Collection::parse(parser, kind)?)
            .context("Could not stage parsed archive records")?;
    }
    let mut spool = writer
        .into_inner()
        .map_err(std::io::IntoInnerError::into_error)?;
    spool.rewind()?;
    let mut reader = BufReader::new(spool);
    Ok(Box::new((0..selected.len()).map(move |_| {
        rmp_serde::from_read(&mut reader).context("Could not read staged archive records")
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn ingestion_uses_the_validated_records_after_source_files_change() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let data = dir.path().join("data");
        fs::create_dir(&data)?;
        let source = data.join("like.js");
        fs::write(
            &source,
            r#"window.YTD.like.part0 = [{"like":{"tweetId":"42","fullText":"before preflight 🐦"}}]"#,
        )?;
        let parser = ArchiveParser::new(dir.path());
        let mut single = prepare(&parser, &[DataType::Like])?;
        let mut multiple = prepare(&parser, &[DataType::Like, DataType::Bookmark])?;
        fs::write(&source, "window.YTD.like.part0 = [broken")?;
        assert!(prepare(&parser, &[DataType::Bookmark, DataType::Like]).is_err());

        for snapshot in [&mut single, &mut multiple] {
            let Some(Collection::Likes(likes)) = snapshot.next().transpose()? else {
                panic!("expected a collection of likes");
            };
            assert_eq!(likes[0].tweet_id, "42");
            assert_eq!(likes[0].full_text.as_deref(), Some("before preflight 🐦"));
        }
        assert!(single.next().is_none());
        assert!(matches!(
            multiple.next().transpose()?,
            Some(Collection::Bookmarks(bookmarks)) if bookmarks.is_empty()
        ));
        assert!(multiple.next().is_none());
        Ok(())
    }
}
