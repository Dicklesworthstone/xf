//! Authenticated loopback access to the same search pages as the CLI.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::HashSet;
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};
use url::Url;
use xf::embedder_resolution::QueryInferenceCache;

use super::{
    Cli, Commands, Config, OutFmt, Output, QualityRefiner, SearchDates, SearchResources, SearchTarget,
    Verbosity,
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
    lang: Option<String>,
    hashtag: Option<String>,
    reply_to: Option<String>,
    mention: Option<String>,
    media: Option<String>,
    fields: Option<String>,
    blend_factor: Option<String>,
    #[serde(default)]
    context: bool,
    #[serde(default)]
    replies_only: bool,
    #[serde(default)]
    no_replies: bool,
    #[serde(default)]
    retweets_only: bool,
    #[serde(default)]
    no_retweets: bool,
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
            ("types", self.types),
            ("since", self.since),
            ("until", self.until),
            ("mode", self.mode),
            ("sort", self.sort),
            ("conversation", self.conversation),
            ("sender", self.sender),
            ("participant", self.participant),
            ("lang", self.lang),
            ("hashtag", self.hashtag),
            ("reply-to", self.reply_to),
            ("mention", self.mention),
            ("media", self.media),
            ("fields", self.fields),
            ("blend-factor", self.blend_factor),
        ] {
            if let Some(value) = value {
                args.push(format!("--{name}={value}"));
            }
        }
        for (name, enabled) in [
            ("context", self.context),
            ("replies-only", self.replies_only),
            ("no-replies", self.no_replies),
            ("rerank", self.rerank),
            ("retweets-only", self.retweets_only),
            ("no-retweets", self.no_retweets),
            ("fast-only", self.fast_only),
            ("quality-only", self.quality_only),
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

enum Route {
    Reply(Reply),
    Search {
        cli: Box<Cli>,
        cors_origin: Option<String>,
    },
}

struct SearchJob {
    request: Request,
    cli: Box<Cli>,
    cors_origin: Option<String>,
}

/// A bounded queue and a fixed set of workers. Authentication and preflights
/// never enter this queue, so slow inference cannot block those responses.
struct SearchPool {
    sender: Option<mpsc::SyncSender<SearchJob>>,
    workers: Vec<JoinHandle<()>>,
}

impl SearchPool {
    fn new<F, S>(workers: usize, make_search: F) -> Result<Self>
    where
        F: Fn() -> S + Send + Sync + 'static,
        S: Fn(Cli) -> Result<Vec<u8>> + 'static,
    {
        anyhow::ensure!(
            (1..=16).contains(&workers),
            "Search workers must be between 1 and 16"
        );
        let (sender, receiver) = mpsc::sync_channel::<SearchJob>(workers);
        let receiver = Arc::new(Mutex::new(receiver));
        let make_search = Arc::new(make_search);
        let mut pool = Self {
            sender: Some(sender),
            workers: Vec::with_capacity(workers),
        };
        for number in 0..workers {
            let receiver = Arc::clone(&receiver);
            let make_search = Arc::clone(&make_search);
            let worker = std::thread::Builder::new()
                .name(format!("xf-http-search-{number}"))
                .spawn(move || {
                    let search = make_search();
                    loop {
                        // Only taking the next request holds the receiver lock.
                        // Search and response writes run independently per worker.
                        let job = receiver
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .recv();
                        let Ok(SearchJob {
                            request,
                            cli,
                            cors_origin,
                        }) = job
                        else {
                            break;
                        };
                        let mut reply = match search(*cli) {
                            Ok(body) => Reply {
                                status: 200,
                                body,
                                cors_origin: None,
                            },
                            Err(error) => Reply::error(422, &format!("{error:#}")),
                        };
                        reply.cors_origin = cors_origin;
                        if let Err(error) = respond(request, reply) {
                            tracing::debug!(%error, "Client disconnected from archive search");
                        }
                    }
                })
                .context("Start archive search worker")?;
            pool.workers.push(worker);
        }
        Ok(pool)
    }

    fn submit(&self, job: SearchJob) -> std::io::Result<()> {
        let (job, message) = match self
            .sender
            .as_ref()
            .expect("running search pool")
            .try_send(job)
        {
            Ok(()) => return Ok(()),
            Err(mpsc::TrySendError::Full(job)) => (job, "Search capacity is full; retry shortly"),
            Err(mpsc::TrySendError::Disconnected(job)) => {
                (job, "Search workers are unavailable; retry shortly")
            }
        };
        let mut reply = Reply::error(503, message);
        reply.cors_origin = job.cors_origin;
        respond(job.request, reply)
    }
}

impl Drop for SearchPool {
    fn drop(&mut self) {
        // Close the queue before joining: workers finish accepted requests and
        // then wake from recv without leaving detached search threads behind.
        self.sender.take();
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                tracing::error!("Archive search worker exited unexpectedly");
            }
        }
    }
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

fn route(request: &Request, token: &str, allowed_origins: &HashSet<String>) -> Route {
    let origin = match single_header(request, "Origin") {
        Ok(Some(origin)) if allowed_origins.contains(origin) => Some(origin),
        Ok(Some(_)) => return Route::Reply(Reply::error(403, "Origin is not allowed")),
        Ok(None) => None,
        Err(reply) => return Route::Reply(reply),
    };
    // Browsers do not send bearer credentials on the preflight. The actual
    // search still passes through the same authentication as native clients.
    let mut reply = if request.method() == &Method::Options {
        preflight(request, origin)
    } else {
        match authenticated_query(request, token) {
            Ok(cli) => return Route::Search { cli: Box::new(cli), cors_origin: origin.map(str::to_owned) },
            Err(reply) => reply,
        }
    };
    reply.cors_origin = origin.map(str::to_owned);
    Route::Reply(reply)
}

fn authenticated_query(request: &Request, token: &str) -> std::result::Result<Cli, Reply> {
    let mut credentials = request.headers().iter()
        .filter(|header| header.field.equiv("Authorization"));
    if !credentials.next().is_some_and(|header| header.value.as_str().split_once(' ').is_some_and(|(scheme, value)| scheme.eq_ignore_ascii_case("Bearer") && value == token))
        || credentials.next().is_some()
    {
        return Err(Reply::error(401, "Bearer token required"));
    }
    let (path, query) = request.url().split_once('?').unwrap_or((request.url(), ""));
    if path != "/v1/search" {
        return Err(Reply::error(404, "Unknown endpoint"));
    }
    if request.method() != &Method::Get {
        return Err(Reply::error(405, "Search requires GET"));
    }
    serde_urlencoded::from_str::<Query>(query)
        .map_err(anyhow::Error::from)
        .and_then(Query::cli)
        .map_err(|error| Reply::error(400, &error.to_string()))
}

fn dispatch(
    request: Request,
    token: &str,
    allowed_origins: &HashSet<String>,
    pool: &SearchPool,
) -> std::io::Result<()> {
    match route(&request, token, allowed_origins) {
        Route::Reply(reply) => respond(request, reply),
        Route::Search { cli, cors_origin } => pool.submit(SearchJob {
            request,
            cli,
            cors_origin,
        }),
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
        if reply.status == 503 {
            response.add_header(
                Header::from_bytes("Access-Control-Expose-Headers", "Retry-After").unwrap(),
            );
        }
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
    } else if reply.status == 503 {
        response.add_header(Header::from_bytes("Retry-After", "1").unwrap());
    }
    request.respond(response)
}

pub(super) fn run(
    cli: &Cli,
    port: u16,
    sources: &[std::path::PathBuf],
    allow_origins: &[String],
    workers: usize,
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
    let config = Config::load();
    let archives = Arc::new(archives);
    // Share bounded local models and immutable vector snapshots across workers.
    // Source data and generation identities are still read for every request.
    let query_models = Arc::new(QueryInferenceCache::default());
    let rerankers = Arc::new(xf::rerank_step::QueryRerankerCache::default());
    let vector_snapshots = Arc::new(xf::vector::VectorSnapshotCache::default());
    let pool = SearchPool::new(workers, move || {
        let db_path = db_path.clone();
        let index_path = index_path.clone();
        let archives = Arc::clone(&archives);
        let config = config.clone();
        let output = Output::new(OutFmt::Json).with_verbosity(Verbosity::Quiet);
        // One refiner per worker bounds unfinished optional quality work even
        // when repeated requests time out while models are still loading.
        let resources = SearchResources {
            quality_refiner: QualityRefiner::default(),
            query_models: Arc::clone(&query_models),
            rerankers: Arc::clone(&rerankers),
            vector_snapshots: Arc::clone(&vector_snapshots),
        };
        move |cli: Cli| -> Result<Vec<u8>> {
            let Some(Commands::Search(args)) = &cli.command else {
                unreachable!()
            };
            if let Some(archives) = archives.as_ref() {
                return super::federated::search_json(
                    archives, &cli, args, &output, &config, &resources,
                );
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
            let page = collect_search_page(&cli, args, &output, target, config.clone(), &resources)?;
            Ok(match page.contexts {
                Some(contexts) => serde_json::to_vec(&contexts)?,
                None => match args.fields.as_deref() {
                    Some(fields) => {
                        serde_json::to_vec(&super::filter_results_fields(&page.results, fields)?)?
                    }
                    None => serde_json::to_vec(&page.results)?,
                },
            })
        }
    })?;
    eprintln!("Listening on http://{}", server.server_addr());
    loop {
        let request = server.recv().context("Receive archive search request")?;
        // A disconnected client must not terminate the archive service.
        if let Err(error) = dispatch(request, &token, &allowed_origins, &pool) {
            tracing::debug!(%error, "Client disconnected from archive search");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::Condvar;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[derive(Default)]
    struct SearchGate {
        released: Mutex<bool>,
        changed: Condvar,
    }

    impl SearchGate {
        fn wait(&self) -> Result<()> {
            let (released, _) = self
                .changed
                .wait_timeout_while(
                    self.released.lock().unwrap(),
                    Duration::from_secs(10),
                    |released| !*released,
                )
                .unwrap();
            anyhow::ensure!(*released, "Test search was not released");
            Ok(())
        }

        fn release(&self) {
            *self.released.lock().unwrap() = true;
            self.changed.notify_all();
        }
    }

    struct ReleaseSearchOnDrop(Arc<SearchGate>);

    impl Drop for ReleaseSearchOnDrop {
        fn drop(&mut self) {
            self.0.release();
        }
    }

    struct SocketReply {
        status: u16,
        headers: HashMap<String, String>,
        body: serde_json::Value,
    }

    impl SocketReply {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers.get(name).map(String::as_str)
        }
    }

    fn send_socket_request(
        server: &Server,
        pool: &SearchPool,
        origins: &HashSet<String>,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
    ) -> Result<TcpStream> {
        let address = server.server_addr().to_string();
        let mut stream = TcpStream::connect(&address)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        write!(stream, "{method} {path} HTTP/1.0\r\nHost: {address}\r\n")?;
        for (name, value) in headers {
            write!(stream, "{name}: {value}\r\n")?;
        }
        write!(stream, "\r\n")?;
        let request = server
            .recv_timeout(Duration::from_secs(5))?
            .context("HTTP request missing")?;
        dispatch(request, "test-token", origins, pool)?;
        Ok(stream)
    }

    fn read_socket_reply(mut stream: TcpStream) -> Result<SocketReply> {
        let mut response = String::new();
        stream.read_to_string(&mut response)?;
        let (head, body) = response
            .split_once("\r\n\r\n")
            .context("HTTP response missing headers")?;
        let status = head
            .split_whitespace()
            .nth(1)
            .context("HTTP response missing status")?
            .parse()?;
        let headers = head
            .lines()
            .skip(1)
            .filter_map(|line| {
                line.split_once(':')
                    .map(|(name, value)| (name.to_ascii_lowercase(), value.trim().to_owned()))
            })
            .collect();
        let body = if body.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::from_str(body)?
        };
        Ok(SocketReply {
            status,
            headers,
            body,
        })
    }

    #[test]
    fn blocked_http_search_does_not_block_another_worker() -> Result<()> {
        let server =
            Server::http((std::net::Ipv4Addr::LOCALHOST, 0)).map_err(anyhow::Error::from_boxed)?;
        let origins = HashSet::new();
        let gate = Arc::new(SearchGate::default());
        let initialized = Arc::new(AtomicUsize::new(0));
        let (started, entered) = mpsc::channel();
        let pool = SearchPool::new(2, {
            let gate = Arc::clone(&gate);
            let initialized = Arc::clone(&initialized);
            move || {
                initialized.fetch_add(1, Ordering::SeqCst);
                let gate = Arc::clone(&gate);
                let started = started.clone();
                move |cli: Cli| {
                    let Some(Commands::Search(args)) = cli.command else {
                        unreachable!()
                    };
                    if args.query == "blocked" {
                        started.send(())?;
                        gate.wait()?;
                    }
                    Ok(serde_json::json!({"query": args.query})
                        .to_string()
                        .into_bytes())
                }
            }
        })?;
        // Release a gated worker even when an assertion unwinds before pool drop.
        let _release = ReleaseSearchOnDrop(Arc::clone(&gate));
        let auth = [("Authorization", "Bearer test-token")];
        let blocked = send_socket_request(
            &server,
            &pool,
            &origins,
            "GET",
            "/v1/search?q=blocked",
            &auth,
        )?;
        entered.recv_timeout(Duration::from_secs(5))?;
        let fast = read_socket_reply(send_socket_request(
            &server,
            &pool,
            &origins,
            "GET",
            "/v1/search?q=fast",
            &auth,
        )?)?;
        assert_eq!(fast.status, 200);
        assert_eq!(fast.body["query"], "fast");
        assert!(
            !*gate.released.lock().unwrap(),
            "slow search must still be blocked"
        );
        assert_eq!(initialized.load(Ordering::SeqCst), 2);
        gate.release();
        let blocked = read_socket_reply(blocked)?;
        assert_eq!(blocked.status, 200);
        assert_eq!(blocked.body["query"], "blocked");
        Ok(())
    }

    #[test]
    fn saturated_http_search_keeps_controls_responsive_and_rejects_excess_work() -> Result<()> {
        let server =
            Server::http((std::net::Ipv4Addr::LOCALHOST, 0)).map_err(anyhow::Error::from_boxed)?;
        let origin = "http://localhost:5173";
        let origins = HashSet::from([origin.to_owned()]);
        let gate = Arc::new(SearchGate::default());
        let executed = Arc::new(Mutex::new(Vec::<String>::new()));
        let (started, entered) = mpsc::channel();
        let pool = SearchPool::new(1, {
            let gate = Arc::clone(&gate);
            let executed = Arc::clone(&executed);
            move || {
                let gate = Arc::clone(&gate);
                let executed = Arc::clone(&executed);
                let started = started.clone();
                move |cli: Cli| {
                    let Some(Commands::Search(args)) = cli.command else {
                        unreachable!()
                    };
                    executed.lock().unwrap().push(args.query.clone());
                    if args.query == "blocked" {
                        started.send(())?;
                        gate.wait()?;
                    }
                    Ok(serde_json::json!({"query": args.query})
                        .to_string()
                        .into_bytes())
                }
            }
        })?;
        let _release = ReleaseSearchOnDrop(Arc::clone(&gate));
        let auth = [("Authorization", "Bearer test-token")];
        let blocked = send_socket_request(
            &server,
            &pool,
            &origins,
            "GET",
            "/v1/search?q=blocked",
            &auth,
        )?;
        entered.recv_timeout(Duration::from_secs(5))?;
        let queued = send_socket_request(
            &server,
            &pool,
            &origins,
            "GET",
            "/v1/search?q=queued",
            &auth,
        )?;
        let excess = read_socket_reply(send_socket_request(
            &server,
            &pool,
            &origins,
            "GET",
            "/v1/search?q=excess",
            &[("Authorization", "Bearer test-token"), ("Origin", origin)],
        )?)?;
        assert_eq!(excess.status, 503);
        assert_eq!(excess.header("retry-after"), Some("1"));
        assert_eq!(excess.header("access-control-allow-origin"), Some(origin));
        assert_eq!(
            excess.header("access-control-expose-headers"),
            Some("Retry-After")
        );
        assert_eq!(excess.header("vary"), Some("Origin"));
        assert!(excess.body["error"].as_str().unwrap().contains("capacity"));

        let preflight = read_socket_reply(send_socket_request(
            &server,
            &pool,
            &origins,
            "OPTIONS",
            "/v1/search",
            &[
                ("Origin", origin),
                ("Access-Control-Request-Method", "GET"),
                ("Access-Control-Request-Headers", "Authorization"),
            ],
        )?)?;
        assert_eq!(preflight.status, 204);
        assert_eq!(
            preflight.header("access-control-allow-origin"),
            Some(origin)
        );
        for (path, headers, expected) in [
            (
                "/v1/search?q=unauthenticated",
                vec![("Origin", origin)],
                401,
            ),
            (
                "/v1/search?q=invalid&limit=1001",
                vec![("Authorization", "Bearer test-token"), ("Origin", origin)],
                400,
            ),
            (
                "/v1/search?q=denied",
                vec![
                    ("Authorization", "Bearer test-token"),
                    ("Origin", "http://unapproved.test"),
                ],
                403,
            ),
        ] {
            let reply = read_socket_reply(send_socket_request(
                &server, &pool, &origins, "GET", path, &headers,
            )?)?;
            assert_eq!(reply.status, expected, "{}", reply.body);
            assert_eq!(reply.header("access-control-expose-headers"), None);
            assert_eq!(
                reply.header("access-control-allow-origin"),
                if expected == 403 { None } else { Some(origin) }
            );
        }
        assert_eq!(*executed.lock().unwrap(), ["blocked"]);
        gate.release();
        assert_eq!(read_socket_reply(blocked)?.status, 200);
        assert_eq!(read_socket_reply(queued)?.body["query"], "queued");
        let recovered = read_socket_reply(send_socket_request(
            &server,
            &pool,
            &origins,
            "GET",
            "/v1/search?q=recovered",
            &auth,
        )?)?;
        assert_eq!(recovered.status, 200);
        assert_eq!(
            *executed.lock().unwrap(),
            ["blocked", "queued", "recovered"]
        );
        Ok(())
    }

    #[test]
    fn http_worker_count_is_bounded_before_startup() -> Result<()> {
        for workers in ["1", "2", "16"] {
            let cli = Cli::try_from_args(["xf", "serve", "--workers", workers])?;
            let Some(Commands::Serve {
                workers: parsed, ..
            }) = cli.command
            else {
                unreachable!()
            };
            assert_eq!(parsed.to_string(), workers);
        }
        for workers in ["0", "17", "-1"] {
            assert!(Cli::try_from_args(["xf", "serve", "--workers", workers]).is_err());
        }
        Ok(())
    }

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
    fn http_tweet_filters_forward_values_and_reject_invalid_arguments() -> Result<()> {
        let parse = |query| serde_urlencoded::from_str::<Query>(query)?.cli();
        let cli = parse(
            "q=needle&lang=en,es&hashtag=rust,cli&media=video&no_retweets=true&reply_to=%40Alice,id:9007199254740993&mention=BOB,id:000123",
        )?;
        let Some(Commands::Search(args)) = cli.command else {
            unreachable!()
        };
        assert_eq!(args.tweet_filters.lang, ["en", "es"]);
        assert_eq!(args.tweet_filters.hashtag, ["rust", "cli"]);
        assert_eq!(
            args.tweet_filters.reply_to,
            ["alice", "id:9007199254740993"]
        );
        assert_eq!(args.tweet_filters.mention, ["bob", "id:000123"]);
        assert_eq!(
            args.tweet_filters.media,
            Some(xf::tweet_filters::TweetMediaFilter::Video)
        );
        assert!(args.tweet_filters.no_retweets);
        assert!(!args.tweet_filters.retweets_only);

        let cli = parse("q=needle&retweets_only=true")?;
        let Some(Commands::Search(args)) = cli.command else {
            unreachable!()
        };
        assert!(args.tweet_filters.retweets_only);
        assert!(!args.tweet_filters.no_retweets);
        for query in [
            "q=needle&media=audio",
            "q=needle&retweets_only=true&no_retweets=true",
            "q=needle&retweets_only=perhaps",
            "q=needle&lang=",
            "q=needle&hashtag=%23",
            "q=needle&reply_to=%40",
            "q=needle&mention=id:1.5",
            "q=needle&reply_to=",
        ] {
            assert!(parse(query).is_err(), "accepted {query}");
        }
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
