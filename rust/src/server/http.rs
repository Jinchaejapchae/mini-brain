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
        body,
    })
}

pub(super) fn cors_header(origin: Option<&str>) -> String {
    if let Some(o) = origin {
        if o.starts_with("http://127.0.0.1") || o.starts_with("http://localhost") {
            return format!(
                "Access-Control-Allow-Origin: {o}\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            );
        }
    }
    String::new()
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
