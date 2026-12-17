use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::json_escape;

pub(super) const MAX_HEADER_BYTES: usize = 64 * 1024;
pub(super) const MAX_BODY_BYTES: usize = 1024 * 1024;

pub(super) struct HttpRequest {
    pub(super) method: String,
    pub(super) path: String,
    pub(super) query: String,
    pub(super) origin: Option<String>,
    pub(super) host: Option<String>,
    pub(super) sec_fetch_site: Option<String>,
    pub(super) sec_fetch_mode: Option<String>,
    pub(super) token: Option<String>,
    pub(super) body: Vec<u8>,
}

pub(super) fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, (u16, String)> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(180)));

    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0_u8; 4096];
    let header_end;
    loop {
        if buf.len() > MAX_HEADER_BYTES {
            return Err((431, "request headers too large".to_string()));
        }
        let n = stream
            .read(&mut tmp)
            .map_err(|e| (400, format!("read error: {e}")))?;
        if n == 0 {
            return Err((400, "empty request".to_string()));
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
    }

    let head_str = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| (400, "invalid UTF-8 in HTTP headers".to_string()))?;
    let mut lines = head_str.split("\r\n");
    let req_line = lines
        .next()
        .ok_or_else(|| (400, "missing request line".to_string()))?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| (400, "missing HTTP method".to_string()))?
        .to_string();
    let raw_path = parts
        .next()
        .ok_or_else(|| (400, "missing HTTP path".to_string()))?;
    let (path_part, query_part) = raw_path.split_once('?').unwrap_or((raw_path, ""));
    let path = path_part.to_string();
    let query = query_part.to_string();

    let mut content_length = 0_usize;
    let mut origin = None;
    let mut host = None;
    let mut sec_fetch_site = None;
    let mut sec_fetch_mode = None;
    let mut token = None;
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "content-length" {
                content_length = val
                    .parse::<usize>()
                    .map_err(|_| (400, "invalid Content-Length".to_string()))?;
            } else if kl == "origin" {
                origin = Some(val.to_string());
            } else if kl == "host" {
                host = Some(val.to_string());
            } else if kl == "sec-fetch-site" {
                sec_fetch_site = Some(val.to_ascii_lowercase());
            } else if kl == "sec-fetch-mode" {
                sec_fetch_mode = Some(val.to_ascii_lowercase());
            } else if kl == UI_TOKEN_HEADER {
                token = Some(val.to_string());
            }
        }
    }

    if content_length > MAX_BODY_BYTES {
        return Err((413, "request body exceeds 1 MiB limit".to_string()));
    }

    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let remaining = content_length - body.len();
        let to_read = remaining.min(tmp.len());
        let n = stream
            .read(&mut tmp[..to_read])
            .map_err(|e| (400, format!("body read error: {e}")))?;
        if n == 0 {
            return Err((400, "truncated request body".to_string()));
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_length);

    Ok(HttpRequest {
        method,
        path,
        query,
        origin,
        host,
        sec_fetch_site,
        sec_fetch_mode,
        token,
        body,
    })
}

/// Lower-cased name of the request header that carries the per-launch UI token.
pub(super) const UI_TOKEN_HEADER: &str = "x-minibrain-token";

/// Strips an optional `:port` from a `Host`-style authority and lower-cases the name.
/// `[::1]:8787` -> `[::1]`, `127.0.0.1:8787` -> `127.0.0.1`, `localhost` -> `localhost`.
fn authority_hostname(authority: &str) -> String {
    let a = authority.trim();
    let name = if a.starts_with('[') {
        match a.find(']') {
            Some(end) => &a[..=end],
            None => a,
        }
    } else {
        match a.rsplit_once(':') {
            Some((h, port)) if !h.contains(':') && port.bytes().all(|b| b.is_ascii_digit()) => h,
            _ => a,
        }
    };
    name.to_ascii_lowercase()
}

fn is_loopback_name(name: &str) -> bool {
    matches!(name, "127.0.0.1" | "localhost" | "[::1]" | "::1")
}

fn is_ip_literal(name: &str) -> bool {
    let bare = name.trim_start_matches('[').trim_end_matches(']');
    bare.parse::<std::net::IpAddr>().is_ok()
}

/// DNS-rebinding guard: the `Host` header must name the server itself, never an
/// attacker-controlled domain that merely resolves to 127.0.0.1.
///
/// Loopback names are always accepted. With `--allow-remote`, IP literals and the
/// configured bind host are accepted too (rebinding needs a DNS name, so IP literals
/// are safe). A missing `Host` (HTTP/1.0 tools) cannot come from a browser and is allowed.
pub(super) fn host_is_allowed(host: Option<&str>, bind_host: &str, allow_remote: bool) -> bool {
    let Some(host) = host else {
        return true;
    };
    let name = authority_hostname(host);
    if name.is_empty() {
        return false;
    }
    if is_loopback_name(&name) {
        return true;
    }
    allow_remote && (is_ip_literal(&name) || name == authority_hostname(bind_host))
}

/// The only browser origin allowed to talk to this server is the server's own origin,
/// i.e. exactly `http://<Host header>`. Prefix tricks such as
/// `http://localhost.evil.example` or other local ports never match.
pub(super) fn origin_is_allowed(origin: &str, host: Option<&str>) -> bool {
    let Some(host) = host else {
        return false;
    };
    let expected = format!("http://{}", host.trim());
    origin.trim().eq_ignore_ascii_case(&expected)
}

/// Constant-time token comparison so the per-launch token cannot be guessed byte by byte.
pub(super) fn token_matches(given: &str, expected: &str) -> bool {
    let (a, b) = (given.as_bytes(), expected.as_bytes());
    if a.len() != b.len() || b.is_empty() {
        return false;
    }
    a.iter().zip(b).fold(0_u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Reads `token=<value>` from a query string (used by `navigator.sendBeacon`, which
/// cannot set request headers).
pub(super) fn query_token(query: &str) -> Option<&str> {
    query
        .split('&')
        .find_map(|pair| pair.strip_prefix("token="))
        .filter(|t| !t.is_empty())
}

/// Generates a 128-bit random hex token for this server launch. Uses the OS RNG
/// (`/dev/urandom`) when available and falls back to std's OS-seeded SipHash keys.
pub(super) fn generate_ui_token() -> String {
    let mut bytes = [0_u8; 16];
    let from_os = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .is_ok();
    if !from_os {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for (i, chunk) in bytes.chunks_mut(8).enumerate() {
            let mut h = RandomState::new().build_hasher();
            h.write_usize(i);
            h.write_u128(nanos);
            h.write_u32(std::process::id());
            chunk.copy_from_slice(&h.finish().to_le_bytes()[..chunk.len()]);
        }
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// CORS headers are only ever echoed back for the server's own origin; any other
/// origin (other sites, other local ports, `null`) gets none, so browsers refuse to
/// expose responses (vault search hits, peers, board, distill status) to it.
pub(super) fn cors_header(origin: Option<&str>, host: Option<&str>) -> String {
    if let Some(o) = origin {
        if origin_is_allowed(o, host) {
            return format!(
                "Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-MiniBrain-Token\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            );
        }
    }
    String::new()
}

/// Why a request was refused by [`check_request_guard`].
#[derive(Debug, PartialEq, Eq)]
pub(super) enum GuardReject {
    BadHost,
    ForeignOrigin,
    CrossSite,
    MissingToken,
}

impl GuardReject {
    pub(super) fn message(&self) -> &'static str {
        match self {
            GuardReject::BadHost => "host not allowed (possible DNS rebinding)",
            GuardReject::ForeignOrigin => "cross-origin requests are not allowed",
            GuardReject::CrossSite => "cross-site requests are not allowed",
            GuardReject::MissingToken => "missing or invalid MiniBrain UI token",
        }
    }
}

/// Browser-facing request guard applied before any route runs.
///
/// 1. `Host` must name this server (blocks DNS rebinding).
/// 2. If an `Origin` is sent it must be exactly the server's own origin (blocks
///    cross-site `fetch`/form POSTs that would otherwise run agents via
///    `/v1/handoff`, `/v1/orchestrate`, `/v1/distill/grow`, ...).
/// 3. `Sec-Fetch-Site: cross-site|same-site` is refused except for a top-level
///    navigation to the chat page itself.
/// 4. Any request that comes from a browser (has `Origin` or `Sec-Fetch-Site`)
///    must carry the per-launch token embedded in the served chat page, except
///    loading the page itself. Non-browser clients (curl, A2A peers, scripts) send
///    neither header and are unaffected; web pages cannot strip these headers.
pub(super) fn check_request_guard(
    req: &HttpRequest,
    bind_host: &str,
    allow_remote: bool,
    ui_token: &str,
) -> Result<(), GuardReject> {
    if !host_is_allowed(req.host.as_deref(), bind_host, allow_remote) {
        return Err(GuardReject::BadHost);
    }
    if let Some(o) = req.origin.as_deref() {
        if !origin_is_allowed(o, req.host.as_deref()) {
            return Err(GuardReject::ForeignOrigin);
        }
    }
    let is_page_load = req.method == "GET" && req.path == "/";
    let site = req.sec_fetch_site.as_deref();
    if matches!(site, Some("cross-site") | Some("same-site")) {
        let navigating = req.sec_fetch_mode.as_deref() == Some("navigate");
        if !(is_page_load && navigating) {
            return Err(GuardReject::CrossSite);
        }
    }
    let from_browser = req.origin.is_some() || site.is_some();
    if from_browser && !is_page_load && req.method != "OPTIONS" {
        let given = req
            .token
            .as_deref()
            .or_else(|| query_token(&req.query))
            .unwrap_or("");
        if !token_matches(given, ui_token) {
            return Err(GuardReject::MissingToken);
        }
    }
    Ok(())
}

pub(super) fn write_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    cors: &str,
    body: &[u8],
) {
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{cors}Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

pub(super) fn write_json_error(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    cors: &str,
    msg: &str,
) {
    let body = format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(msg));
    write_response(
        stream,
        status,
        reason,
        "application/json; charset=utf-8",
        cors,
        body.as_bytes(),
    );
}

pub(super) fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(method: &str, path: &str, headers: &[(&str, &str)]) -> HttpRequest {
        let get = |k: &str| {
            headers
                .iter()
                .find(|(n, _)| n.eq_ignore_ascii_case(k))
                .map(|(_, v)| v.to_string())
        };
        let (path, query) = path.split_once('?').unwrap_or((path, ""));
        HttpRequest {
            method: method.to_string(),
            path: path.to_string(),
            query: query.to_string(),
            origin: get("origin"),
            host: get("host"),
            sec_fetch_site: get("sec-fetch-site"),
            sec_fetch_mode: get("sec-fetch-mode"),
            token: get(UI_TOKEN_HEADER),
            body: Vec::new(),
        }
    }

    const TOKEN: &str = "0123456789abcdef0123456789abcdef";

    #[test]
    fn host_check_blocks_dns_rebinding() {
        for ok in [
            "127.0.0.1",
            "127.0.0.1:8787",
            "localhost:8787",
            "LOCALHOST",
            "[::1]:8787",
        ] {
            assert!(host_is_allowed(Some(ok), "127.0.0.1", false), "{ok}");
        }
        assert!(host_is_allowed(None, "127.0.0.1", false));
        for bad in [
            "evil.example:8787",
            "localhost.evil.example",
            "127.0.0.1.nip.io",
            "",
            "192.168.0.5:8787",
        ] {
            assert!(!host_is_allowed(Some(bad), "127.0.0.1", false), "{bad}");
        }
        // --allow-remote: IP literals and the bind host are fine, DNS names are not.
        assert!(host_is_allowed(Some("192.168.0.5:8787"), "0.0.0.0", true));
        assert!(host_is_allowed(Some("mybox.lan:8787"), "mybox.lan", true));
        assert!(!host_is_allowed(Some("evil.example:8787"), "0.0.0.0", true));
    }

    #[test]
    fn origin_must_be_exactly_own_origin() {
        let host = Some("127.0.0.1:8787");
        assert!(origin_is_allowed("http://127.0.0.1:8787", host));
        for bad in [
            "http://localhost.evil.example",
            "http://127.0.0.1.evil.example",
            "http://127.0.0.1:8787.evil.example",
            "http://127.0.0.1:3000",
            "https://127.0.0.1:8787",
            "null",
            "",
        ] {
            assert!(!origin_is_allowed(bad, host), "{bad}");
            assert_eq!(cors_header(Some(bad), host), "", "{bad}");
        }
        assert!(!origin_is_allowed("http://127.0.0.1:8787", None));
        assert!(cors_header(Some("http://127.0.0.1:8787"), host)
            .starts_with("Access-Control-Allow-Origin: http://127.0.0.1:8787\r\n"));
    }

    #[test]
    fn guard_allows_cli_clients_and_tokened_ui_only() {
        let g = |r: &HttpRequest| check_request_guard(r, "127.0.0.1", false, TOKEN);
        // Non-browser client: no Origin / Sec-Fetch headers, no token needed.
        assert_eq!(
            g(&req("POST", "/v1/handoff", &[("host", "127.0.0.1:8787")])),
            Ok(())
        );
        // Foreign page.
        assert_eq!(
            g(&req(
                "POST",
                "/v1/handoff",
                &[
                    ("host", "127.0.0.1:8787"),
                    ("origin", "http://evil.example")
                ]
            )),
            Err(GuardReject::ForeignOrigin)
        );
        // Cross-site without Origin (e.g. no-cors subresource).
        assert_eq!(
            g(&req(
                "GET",
                "/v1/peers",
                &[
                    ("host", "127.0.0.1:8787"),
                    ("sec-fetch-site", "cross-site"),
                    ("sec-fetch-mode", "no-cors")
                ]
            )),
            Err(GuardReject::CrossSite)
        );
        // Rebinding.
        assert_eq!(
            g(&req("GET", "/", &[("host", "evil.example:8787")])),
            Err(GuardReject::BadHost)
        );
        // Same-origin UI call without / with token.
        let own = [
            ("host", "127.0.0.1:8787"),
            ("origin", "http://127.0.0.1:8787"),
        ];
        assert_eq!(
            g(&req("POST", "/v1/vault/search", &own)),
            Err(GuardReject::MissingToken)
        );
        let mut with_token = own.to_vec();
        with_token.push((UI_TOKEN_HEADER, TOKEN));
        assert_eq!(g(&req("POST", "/v1/vault/search", &with_token)), Ok(()));
        assert_eq!(
            g(&req(
                "POST",
                &format!("/v1/shutdown?grace=0&token={TOKEN}"),
                &own
            )),
            Ok(())
        );
        // Opening the page itself needs no token, even from a link on another site.
        assert_eq!(
            g(&req(
                "GET",
                "/",
                &[
                    ("host", "127.0.0.1:8787"),
                    ("sec-fetch-site", "cross-site"),
                    ("sec-fetch-mode", "navigate")
                ]
            )),
            Ok(())
        );
    }

    #[test]
    fn tokens_are_random_hex_and_compared_exactly() {
        let a = generate_ui_token();
        let b = generate_ui_token();
        assert_eq!(a.len(), 32);
        assert!(a.bytes().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
        assert!(token_matches(&a, &a));
        assert!(!token_matches(&b, &a));
        assert!(!token_matches("", ""));
        assert!(!token_matches(&a[..31], &a));
        assert_eq!(query_token("grace=0&token=abc"), Some("abc"));
        assert_eq!(query_token("grace=0&token="), None);
        assert_eq!(query_token("grace=0"), None);
    }
}
