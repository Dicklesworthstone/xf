//! Authenticated loopback access to the same search pages as the CLI.

use anyhow::{Context, Result};
use serde::Deserialize;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use super::{
    Cli, Commands, Config, OutFmt, Output, QualityRefiner, SearchDates, SearchTarget, Verbosity,
    collect_search_page, get_db_path, get_index_path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    q: String,
    types: Option<String>,
    since: Option<String>,
    until: Option<String>,
    mode: Option<String>,
    sort: Option<String>,
    limit: Option<usize>,
    offset: Option<usize>,
    conversation: Option<String>,
    sender: Option<String>,
    participant: Option<String>,
    fields: Option<String>,
    blend_factor: Option<String>,
    #[serde(default)]
    context: bool,
    #[serde(default)]
    replies_only: bool,
    #[serde(default)]
    no_replies: bool,
    #[serde(default)]
    rerank: bool,
    #[serde(default)]
    fast_only: bool,
    #[serde(default)]
    quality_only: bool,
}

impl Query {
    fn cli(self) -> Result<Cli> {
        anyhow::ensure!(!self.q.trim().is_empty(), "q must contain search text");
        let limit = self.limit.unwrap_or(20);
        let offset = self.offset.unwrap_or(0);
        anyhow::ensure!(limit <= 1000, "limit must be at most 1000");
        anyhow::ensure!(offset <= 100_000, "offset must be at most 100000");
        let mut args = vec![
            "xf".to_owned(), "--format=json".into(), "--quiet".into(), "search".into(),
            format!("--limit={limit}"), format!("--offset={offset}"),
        ];
        for (name, value) in [
            ("types", self.types), ("since", self.since), ("until", self.until),
            ("mode", self.mode), ("sort", self.sort), ("conversation", self.conversation),
            ("sender", self.sender), ("participant", self.participant),
            ("fields", self.fields), ("blend-factor", self.blend_factor),
        ] {
            if let Some(value) = value {
                args.push(format!("--{name}={value}"));
            }
        }
        for (name, enabled) in [
            ("context", self.context), ("replies-only", self.replies_only),
            ("no-replies", self.no_replies), ("rerank", self.rerank),
            ("fast-only", self.fast_only), ("quality-only", self.quality_only),
        ] {
            if enabled {
                args.push(format!("--{name}"));
            }
        }
        args.extend(["--".into(), self.q]);
        Ok(Cli::try_from_args(args)?)
    }
}

struct Reply {
    status: u16,
    body: Vec<u8>,
}

impl Reply {
    fn error(status: u16, message: &str) -> Self {
        Self {
            status,
            body: serde_json::json!({ "error": message }).to_string().into_bytes(),
        }
    }
}

fn route(request: &Request, token: &str, search: &impl Fn(Cli) -> Result<Vec<u8>>) -> Reply {
    let mut credentials = request.headers().iter()
        .filter(|header| header.field.equiv("Authorization"));
    if !credentials.next().is_some_and(|header| header.value.as_str().split_once(' ').is_some_and(|(scheme, value)| scheme.eq_ignore_ascii_case("Bearer") && value == token))
        || credentials.next().is_some()
    {
        return Reply::error(401, "Bearer token required");
    }
    let (path, query) = request.url().split_once('?').unwrap_or((request.url(), ""));
    if path != "/v1/search" {
        return Reply::error(404, "Unknown endpoint");
    }
    if request.method() != &Method::Get {
        return Reply::error(405, "Search requires GET");
    }
    let cli = match serde_urlencoded::from_str::<Query>(query)
        .map_err(anyhow::Error::from).and_then(Query::cli) {
        Ok(cli) => cli,
        Err(error) => return Reply::error(400, &error.to_string()),
    };
    match search(cli) {
        Ok(body) => Reply { status: 200, body },
        Err(error) => Reply::error(422, &format!("{error:#}")),
    }
}

fn respond(request: Request, reply: Reply) -> std::io::Result<()> {
    let mut response = Response::from_data(reply.body)
        .with_status_code(StatusCode(reply.status))
        .with_header(Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap())
        .with_header(Header::from_bytes("Cache-Control", "no-store").unwrap());
    if reply.status == 401 {
        response.add_header(Header::from_bytes("WWW-Authenticate", "Bearer").unwrap());
    } else if reply.status == 405 {
        response.add_header(Header::from_bytes("Allow", "GET").unwrap());
    }
    request.respond(response)
}

pub(super) fn run(cli: &Cli, port: u16, sources: &[std::path::PathBuf]) -> Result<()> {
    let token = std::env::var("XF_SERVE_TOKEN").context("Set XF_SERVE_TOKEN to a secret bearer token")?;
    anyhow::ensure!(!token.is_empty() && token.bytes().all(|b| b.is_ascii_graphic()),
        "XF_SERVE_TOKEN must contain printable ASCII without whitespace");
    let db_path = get_db_path(cli);
    let index_path = get_index_path(cli);
    let archives = if sources.is_empty() {
        anyhow::ensure!(
            db_path.is_file(),
            "Archive database does not exist: {}",
            db_path.display()
        );
        None
    } else {
        Some(super::federated::Archives::open(sources)?)
    };
    let server = Server::http((std::net::Ipv4Addr::LOCALHOST, port))
        .map_err(anyhow::Error::from_boxed).context("Bind archive search API")?;
    eprintln!("Listening on http://{}", server.server_addr());
    let config = Config::load();
    let output = Output::new(OutFmt::Json).with_verbosity(Verbosity::Quiet);
    let refiner = QualityRefiner::default();
    let search = |cli: Cli| -> Result<Vec<u8>> {
        let Some(Commands::Search(args)) = &cli.command else { unreachable!() };
        if let Some(archives) = &archives {
            return super::federated::search_json(archives, &cli, args, &output, &config, &refiner);
        }
        let target = SearchTarget {
            db_path: db_path.clone(),
            index_path: index_path.clone(),
            offset: args.offset,
            limit: args.limit,
            single_archive: true,
            dates: Some(SearchDates::resolve(args, false)?),
            query_vectors: None,
        };
        let page = collect_search_page(&cli, args, &output, target, config.clone(), &refiner)?;
        Ok(match page.contexts {
            Some(contexts) => serde_json::to_vec(&contexts)?,
            None => match args.fields.as_deref() {
                Some(fields) => serde_json::to_vec(&super::filter_results_fields(&page.results, fields)?)?,
                None => serde_json::to_vec(&page.results)?,
            },
        })
    };
    loop {
        let request = server.recv().context("Receive archive search request")?;
        let reply = route(&request, &token, &search);
        // A disconnected client must not terminate the archive service.
        if let Err(error) = respond(request, reply) {
            tracing::debug!(%error, "Client disconnected from archive search");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_quality_controls_use_the_same_validation_and_search_arguments_as_the_cli() -> Result<()> {
        let parse = |query| serde_urlencoded::from_str::<Query>(query)?.cli();
        let cli = parse("q=needle&blend_factor=0.25&rerank=true&replies_only=true&fields=id,text")?;
        let Some(Commands::Search(args)) = cli.command else { unreachable!() };
        assert_eq!(args.blend_factor, Some(0.25));
        assert!(args.rerank && args.replies_only);
        assert_eq!(args.fields.unwrap(), ["id", "text"]);
        assert!(parse("q=needle&fast_only=true&quality_only=true").is_err());
        assert!(parse("q=needle&quality_only=true&blend_factor=0.7").is_err());
        assert!(parse("q=needle&blend_factor=2").is_err());
        Ok(())
    }
}
