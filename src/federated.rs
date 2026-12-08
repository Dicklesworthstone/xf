//! Search independently indexed accounts and merge one globally paginated result set.

use super::{
    Cli, Config, ConversationContext, Output, OutputFormat, SearchDates, SearchGenerations,
    SearchResult, SearchTarget, SortOrder, Storage, build_context, collect_search_page,
    engagement_score, filter_results_fields, print_context_text, print_result, search_limit,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::Arc,
};
use xf::cli::{SearchAllArgs, SearchArgs};
use xf::embedder_resolution::QueryVectorCache;
use xf::quality_deadline::QualityRefiner;

#[derive(Serialize)]
struct Archive {
    database: String,
    account_id: Option<String>,
    username: Option<String>,
}

impl Archive {
    fn label(&self) -> String {
        self.username.as_ref().map_or_else(
            || self.database.clone(),
            |username| format!("@{username} ({})", self.database),
        )
    }
}

struct Source {
    archive: Archive,
    storage: Storage,
    generations: SearchGenerations,
}

struct Hit {
    source: usize,
    rank: usize,
    result: SearchResult,
}

// BM25, semantic-model and reranker scores come from independent collections.
// Respect each source's ranking when interleaving equally positioned hits.
fn order(a: &Hit, b: &Hit, sort: &SortOrder) -> Ordering {
    let primary = match sort {
        SortOrder::Relevance => Ordering::Equal,
        SortOrder::Date => a.result.created_at.cmp(&b.result.created_at),
        SortOrder::DateDesc => b.result.created_at.cmp(&a.result.created_at),
        SortOrder::Engagement => engagement_score(&b.result)
            .cmp(&engagement_score(&a.result))
            .then_with(|| b.result.created_at.cmp(&a.result.created_at)),
    };
    primary
        .then_with(|| a.rank.cmp(&b.rank))
        .then_with(|| a.source.cmp(&b.source))
}

/// Probe only the requested collections. A source without eligible records can
/// contribute an empty page even when it has no local vector or lexical index.
pub(super) fn has_selected_documents(
    storage: &Storage,
    types: Option<&[xf::search::DocType]>,
) -> Result<bool> {
    use xf::search::DocType;

    for (kind, query) in [
        (DocType::Tweet, "SELECT EXISTS(SELECT 1 FROM tweets)"),
        (DocType::Like, "SELECT EXISTS(SELECT 1 FROM likes WHERE full_text != '')"),
        (DocType::DirectMessage, "SELECT EXISTS(SELECT 1 FROM direct_messages)"),
        (DocType::GrokMessage, "SELECT EXISTS(SELECT 1 FROM grok_messages)"),
        (DocType::Bookmark, "SELECT EXISTS(SELECT 1 FROM bookmarks WHERE full_text != '')"),
    ] {
        if types.is_none_or(|selected| selected.contains(&kind))
            && storage.connection().query_row(query, [], |row| row.get::<_, bool>(0))?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Resolve source paths once at startup. HTTP clients can only search these archives.
pub(super) struct Archives(Vec<(PathBuf, PathBuf)>);

impl Archives {
    pub(super) fn open(paths: &[PathBuf]) -> Result<Self> {
        ensure!(
            !paths.is_empty() && paths.len().is_multiple_of(2),
            "Provide --source DATABASE INDEX for each archive"
        );
        let mut seen = HashSet::new();
        let mut pairs = Vec::new();
        for pair in paths.chunks_exact(2) {
            let database = pair[0]
                .canonicalize()
                .with_context(|| format!("Cannot open archive database {}", pair[0].display()))?;
            ensure!(
                database.is_file(),
                "Expected an archive database file: {}",
                database.display()
            );
            ensure!(
                seen.insert(database.clone()),
                "Duplicate archive database: {}",
                database.display()
            );
            pairs.push((database, pair[1].clone()));
        }
        Ok(Self(pairs))
    }
}

struct Page {
    archives: Vec<Archive>,
    rows: Rows,
}

enum Rows {
    Hits(Vec<Hit>),
    Contexts(Vec<(usize, ConversationContext)>),
}

#[derive(Serialize)]
struct Transcript<'a> {
    source: &'a Archive,
    #[serde(flatten)]
    room: &'a ConversationContext,
}

fn collect(
    archives: &Archives,
    cli: &Cli,
    query: &SearchArgs,
    output: &Output,
    config: &Config,
    limit: usize,
    quality_refiner: &QualityRefiner,
) -> Result<Page> {
    let window = query
        .offset
        .checked_add(limit)
        .context("Search offset plus limit is too large")?;
    let dates = SearchDates::resolve(query, cli.verbose > 0)?;
    let query_vectors = Arc::new(QueryVectorCache::default());
    let mut sources = Vec::new();
    let mut hits = Vec::new();
    for (i, (database, index)) in archives.0.iter().enumerate() {
        let target = SearchTarget {
            db_path: database.clone(),
            index_path: index.clone(),
            offset: 0,
            limit: window,
            single_archive: false,
            dates: Some(dates),
            query_vectors: Some(Arc::clone(&query_vectors)),
        };
        let page = collect_search_page(cli, query, output, target, config.clone(), quality_refiner)
            .with_context(|| format!("Search failed for archive {}", database.display()))?;
        let identity = if let Some(manifest) = page.storage.get_archive_info()? {
            Some((manifest.account_id, manifest.username))
        } else {
            page.storage.get_account()?.map(|account| (account.account_id, account.username))
        };
        let (account_id, username) = identity.unzip();
        sources.push(Source {
            archive: Archive {
                database: database.display().to_string(),
                account_id,
                username,
            },
            storage: page.storage,
            generations: page.generations,
        });
        hits.extend(
            page.results
                .into_iter()
                .enumerate()
                .map(|(rank, result)| Hit {
                    source: i,
                    rank,
                    result,
                }),
        );
        hits.sort_by(|a, b| order(a, b, &query.sort));
        hits.truncate(window);
    }
    let selected: Vec<_> = hits.into_iter().skip(query.offset).take(limit).collect();
    let rows = if query.context {
        Rows::Contexts(contexts(&sources, selected)?)
    } else {
        Rows::Hits(selected)
    };
    verify_sources(&sources)?;
    Ok(Page {
        archives: sources.into_iter().map(|s| s.archive).collect(),
        rows,
    })
}

impl Page {
    fn result_rows(
        &self,
        hits: &[Hit],
        fields: Option<&[String]>,
    ) -> Result<Vec<serde_json::Value>> {
        hits.iter()
            .map(|hit| {
                let mut row = if let Some(fields) = fields {
                    filter_results_fields(std::slice::from_ref(&hit.result), fields)?.remove(0)
                } else {
                    serde_json::to_value(&hit.result)?
                };
                row["source"] = serde_json::to_value(&self.archives[hit.source])?;
                Ok(row)
            })
            .collect()
    }

    fn transcripts<'a>(&'a self, rooms: &'a [(usize, ConversationContext)]) -> Vec<Transcript<'a>> {
        rooms
            .iter()
            .map(|(i, room)| Transcript {
                source: &self.archives[*i],
                room,
            })
            .collect()
    }
}

pub(super) fn search_json(
    archives: &Archives,
    cli: &Cli,
    query: &SearchArgs,
    output: &Output,
    config: &Config,
    quality_refiner: &QualityRefiner,
) -> Result<Vec<u8>> {
    let page = collect(
        archives,
        cli,
        query,
        output,
        config,
        query.limit,
        quality_refiner,
    )?;
    Ok(match &page.rows {
        Rows::Hits(hits) => serde_json::to_vec(&page.result_rows(hits, query.fields.as_deref())?)?,
        Rows::Contexts(rooms) => serde_json::to_vec(&page.transcripts(rooms))?,
    })
}

pub(super) fn run(cli: &Cli, args: &SearchAllArgs, output: &Output) -> Result<()> {
    let archives = Archives::open(&args.sources)?;
    let query = &args.search;
    let config = Config::load();
    let page = collect(
        &archives,
        cli,
        query,
        output,
        &config,
        search_limit(query, &config),
        &QualityRefiner::default(),
    )?;
    let selected = match &page.rows {
        Rows::Hits(hits) => hits,
        Rows::Contexts(rooms) => {
            let transcripts = page.transcripts(rooms);
            if cli.format == OutputFormat::Text {
                for transcript in transcripts {
                    output.print(&transcript.source.label());
                    print_context_text(
                        std::slice::from_ref(transcript.room),
                        config.search.highlight,
                        output,
                    );
                }
                return Ok(());
            }
            return write_rows(cli, &transcripts, output);
        }
    };
    if !matches!(
        cli.format,
        OutputFormat::Text | OutputFormat::Compact | OutputFormat::Csv
    ) {
        return write_rows(
            cli,
            &page.result_rows(selected, query.fields.as_deref())?,
            output,
        );
    }
    let terms = if config.search.highlight {
        xf::search_results::extract_terms(&query.query)
    } else {
        Vec::new()
    };
    if cli.format == OutputFormat::Csv {
        output.print_data("database,account_id,username,type,id,created_at,score,text");
    }
    for (i, hit) in selected.iter().enumerate() {
        let archive = &page.archives[hit.source];
        let r = &hit.result;
        match cli.format {
            OutputFormat::Text => {
                output.print(&archive.label());
                print_result(i + 1, r, &terms, output);
            }
            OutputFormat::Compact => output.print(&format!(
                "{} [{}] {} | {}",
                archive.label(),
                r.result_type,
                r.id,
                super::truncate(&r.text, 100)
            )),
            OutputFormat::Csv => {
                let cells = [
                    archive.database.clone(),
                    archive.account_id.clone().unwrap_or_default(),
                    archive.username.clone().unwrap_or_default(),
                    r.result_type.to_string(),
                    r.id.clone(),
                    r.created_at.to_rfc3339(),
                    r.score.to_string(),
                    r.text.clone(),
                ];
                output.print_data(
                    &cells
                        .iter()
                        .map(|s| format!("\"{}\"", xf::csv_escape_text(s)))
                        .collect::<Vec<_>>()
                        .join(","),
                );
            }
            _ => unreachable!("structured formats were handled above"),
        }
    }
    if cli.format == OutputFormat::Text && selected.is_empty() {
        output.print("No matching results in the selected archives.");
    }
    Ok(())
}

// Hydrate only rooms selected by the global page. The same conversation/message
// ID can legitimately appear in both accounts, with different private histories.
fn contexts(sources: &[Source], hits: Vec<Hit>) -> Result<Vec<(usize, ConversationContext)>> {
    let mut groups: Vec<Vec<(usize, SearchResult)>> =
        (0..sources.len()).map(|_| Vec::new()).collect();
    for (rank, hit) in hits.into_iter().enumerate() {
        groups[hit.source].push((rank, hit.result));
    }
    let mut rooms = Vec::new();
    for (source, group) in groups
        .into_iter()
        .enumerate()
        .filter(|(_, group)| !group.is_empty())
    {
        let (positions, hits): (Vec<_>, Vec<_>) = group.into_iter().unzip();
        let ranks: HashMap<_, _> = hits.iter().map(|r| r.id.as_str()).zip(positions).collect();
        for room in build_context(&hits, &sources[source].storage)? {
            // Thread membership can require following archived parent links. Use
            // the hydrated matches to order rooms by their first global result.
            let rank = room
                .messages
                .iter()
                .filter(|m| m.is_match)
                .filter_map(|m| ranks.get(m.id.as_str()))
                .min()
                .copied()
                .context("Selected conversation contains no matching result")?;
            rooms.push((rank, source, room));
        }
    }
    rooms.sort_by_key(|(rank, source, _)| (*rank, *source));
    Ok(rooms
        .into_iter()
        .map(|(_, source, room)| (source, room))
        .collect())
}

// Check every source after the last ranking or transcript read, before writing
// any output. A source with no surviving hits may still change the global page.
fn verify_sources(sources: &[Source]) -> Result<()> {
    for source in sources {
        source.generations.verify(&source.storage)
            .with_context(|| format!("Cannot publish search results for {}", source.archive.database))?;
    }
    Ok(())
}

fn write_rows(cli: &Cli, rows: &[impl Serialize], output: &Output) -> Result<()> {
    match cli.format {
        OutputFormat::Json => output.print_data(&serde_json::to_string(rows)?),
        OutputFormat::JsonPretty => output.print_data(&serde_json::to_string_pretty(rows)?),
        OutputFormat::Jsonl => {
            for row in rows {
                output.print_data(&serde_json::to_string(row)?);
            }
        }
        OutputFormat::Toon => {
            output.print_data(&toon_rust::encode(serde_json::to_value(rows)?, None))
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publication_rechecks_early_sources_and_only_the_used_vector_slots() -> Result<()> {
        let source = |database: &str| -> Result<Source> {
            let storage = Storage::open_memory()?;
            let lexical = Some(storage.ensure_lexical_generation()?);
            storage.set_meta("embedding_generation.fast", "first")?;
            Ok(Source {
                storage,
                archive: Archive { database: database.into(), account_id: None, username: None },
                generations: SearchGenerations {
                    lexical, primary: None, slots: vec![("fast".into(), Some("first".into()))],
                },
            })
        };
        let sources = [source("early")?, source("late")?];
        sources[0].storage.set_meta("embedding_generation.quality", "unrelated")?;
        verify_sources(&sources)?;
        sources[0].storage.set_meta("embedding_generation.fast", "replacement")?;
        let error = format!("{:#}", verify_sources(&sources).unwrap_err());
        assert!(error.contains("early") && error.contains("fast"), "{error}");
        sources[0].storage.set_meta("embedding_generation.fast", "first")?;
        sources[0].storage.set_meta("lexical_generation", "new-archive")?;
        let error = format!("{:#}", verify_sources(&sources).unwrap_err());
        assert!(error.contains("early") && error.contains("Archive changed"), "{error}");
        Ok(())
    }
}
