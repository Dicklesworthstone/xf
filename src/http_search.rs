//! Authenticated loopback access to the same search pages as the CLI.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::HashSet;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};
use url::Url;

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
    cors_origin: Option<String>,
}

impl Reply {
    fn error(status: u16, message: &str) -> Self {
        Self {
            status,
            body: serde_json::json!({ "error": message }).to_string().into_bytes(),
            cors_origin: None,
        }
    }
}

fn canonical_origin(value: &str) -> Result<String> {
    // Validate the supplied shape before URL parsing can normalize away paths,
    // credentials or whitespace. An origin contains only scheme and authority.
    let authority = value.split_once("://").map(|(_, authority)| authority);
    anyhow::ensure!(
        authority.is_some_and(|authority| !authority.is_empty()
            && !authority.contains(['/', '\\', '?', '#', '@', '*']))
            && !value.chars().any(|c| c.is_whitespace() || c.is_control()),
        "--allow-origin requires an exact HTTP(S) origin without credentials, path, query, fragment or wildcard: {value}"
    );
    let url = Url::parse(value).with_context(|| format!("Invalid --allow-origin: {value}"))?;
    anyhow::ensure!(
        matches!(url.scheme(), "http" | "https") && url.has_host(),
        "--allow-origin requires an HTTP(S) origin: {value}"
    );
    let origin = url.origin().ascii_serialization();
    anyhow::ensure!(
        !origin.contains('*'),
        "--allow-origin does not accept wildcards"
    );
    Ok(origin)
}

fn single_header<'a>(
    request: &'a Request,
    name: &'static str,
) -> std::result::Result<Option<&'a str>, Reply> {
    let mut headers = request
        .headers()
        .iter()
        .filter(|header| header.field.equiv(name));
    let value = headers.next().map(|header| header.value.as_str());
    if headers.next().is_some() {
        return Err(Reply::error(
            400,
            &format!("Only one {name} header is allowed"),
        ));
    }
    Ok(value)
}

fn preflight(request: &Request, origin: Option<&str>) -> Reply {
    let path = request.url().split('?').next().unwrap_or_default();
    if path != "/v1/search" {
        return Reply::error(404, "Unknown endpoint");
    }
    if origin.is_none() {
        return Reply::error(400, "Preflight requires an allowed Origin");
    }
    match single_header(request, "Access-Control-Request-Method") {
        Ok(Some("GET")) => {}
        Ok(Some(_)) => return Reply::error(403, "Only GET is allowed for browser searches"),
        Ok(None) => return Reply::error(400, "Access-Control-Request-Method is required"),
        Err(reply) => return reply,
    }
    let mut has_header_list = false;
    let mut has_header_name = false;
    for header in request
        .headers()
        .iter()
        .filter(|header| header.field.equiv("Access-Control-Request-Headers"))
    {
        has_header_list = true;
        // This is a list field: repeated lines combine, and empty list members
        // are ignored as required by RFC 9110 section 5.6.1.
        for name in header
            .value
            .as_str()
            .split(',')
            .map(|name| name.trim_matches([' ', '\t']))
        {
            if name.is_empty() {
                continue;
            }
            has_header_name = true;
            if !name.eq_ignore_ascii_case("Authorization")
                && !name.eq_ignore_ascii_case("Content-Type")
            {
                return Reply::error(
                    403,
                    "Only Authorization and Content-Type request headers are allowed",
                );
            }
        }
    }
    if has_header_list && !has_header_name {
        return Reply::error(400, "Access-Control-Request-Headers must name a header");
    }
    Reply {
        status: 204,
        body: Vec::new(),
        cors_origin: None,
    }
}

fn route(
    request: &Request,
    token: &str,
    allowed_origins: &HashSet<String>,
    search: &impl Fn(Cli) -> Result<Vec<u8>>,
) -> Reply {
    let origin = match single_header(request, "Origin") {
        Ok(Some(origin)) if allowed_origins.contains(origin) => Some(origin),
        Ok(Some(_)) => return Reply::error(403, "Origin is not allowed"),
        Ok(None) => None,
        Err(reply) => return reply,
    };
    // Browsers do not send bearer credentials on the preflight. The actual
    // search still passes through the same authentication as native clients.
    let mut reply = if request.method() == &Method::Options {
        preflight(request, origin)
    } else {
        authenticated_search(request, token, search)
    };
    reply.cors_origin = origin.map(str::to_owned);
    reply
}

fn authenticated_search(
    request: &Request,
    token: &str,
    search: &impl Fn(Cli) -> Result<Vec<u8>>,
) -> Reply {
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
        Ok(body) => Reply { status: 200, body, cors_origin: None },
        Err(error) => Reply::error(422, &format!("{error:#}")),
    }
}

fn respond(request: Request, reply: Reply) -> std::io::Result<()> {
    let vary = if request.method() == &Method::Options {
        "Origin, Access-Control-Request-Method, Access-Control-Request-Headers"
    } else {
        "Origin"
    };
    let mut response = Response::from_data(reply.body)
        .with_status_code(StatusCode(reply.status))
        .with_header(Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap())
        .with_header(Header::from_bytes("Cache-Control", "no-store").unwrap())
        .with_header(Header::from_bytes("Vary", vary).unwrap());
    if let Some(origin) = reply.cors_origin {
        response.add_header(Header::from_bytes("Access-Control-Allow-Origin", origin).unwrap());
    }
    if reply.status == 204 {
        response.add_header(Header::from_bytes("Access-Control-Allow-Methods", "GET").unwrap());
        response.add_header(
            Header::from_bytes(
                "Access-Control-Allow-Headers",
                "Authorization, Content-Type",
            )
            .unwrap(),
        );
    }
    if reply.status == 401 {
        response.add_header(Header::from_bytes("WWW-Authenticate", "Bearer").unwrap());
    } else if reply.status == 405 {
        response.add_header(Header::from_bytes("Allow", "GET, OPTIONS").unwrap());
    }
    request.respond(response)
}

pub(super) fn run(
    cli: &Cli,
    port: u16,
    sources: &[std::path::PathBuf],
    allow_origins: &[String],
) -> Result<()> {
    let token = std::env::var("XF_SERVE_TOKEN").context("Set XF_SERVE_TOKEN to a secret bearer token")?;
    anyhow::ensure!(!token.is_empty() && token.bytes().all(|b| b.is_ascii_graphic()),
        "XF_SERVE_TOKEN must contain printable ASCII without whitespace");
    let allowed_origins = allow_origins
        .iter()
        .map(|origin| canonical_origin(origin))
        .collect::<Result<HashSet<_>>>()?;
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
        let reply = route(&request, &token, &allowed_origins, &search);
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

    #[test]
    fn browser_origin_configuration_uses_url_origin_serialization() {
        for (value, expected) in [
            ("HTTP://LOCALHOST:80", "http://localhost"),
            ("https://EXAMPLE.test:443", "https://example.test"),
            ("http://localhost:5173", "http://localhost:5173"),
            ("http://[0:0:0:0:0:0:0:1]:5173", "http://[::1]:5173"),
            ("https://bücher.example", "https://xn--bcher-kva.example"),
        ] {
            assert_eq!(canonical_origin(value).unwrap(), expected);
        }
    }

    #[test]
    fn browser_origin_configuration_rejects_non_origin_urls() {
        for value in [
            "*",
            "null",
            "file://localhost",
            "https://*.example",
            "https://%2a.example",
            "https://user:password@example.test",
            "https://@example.test",
            "https://example.test/",
            "https://example.test/path/..",
            "https://example.test?x=1",
            "https://example.test#fragment",
            "https://example.test\\path",
            " https://example.test",
            "https://example.test\n",
            "https://example.test:99999",
            "https://example.test https://other.test",
        ] {
            assert!(canonical_origin(value).is_err(), "accepted {value:?}");
        }
    }
}
