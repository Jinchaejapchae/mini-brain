use std::fs;
use std::net::TcpStream;
use std::path::{Path, PathBuf};

use super::{
    json_escape, parse_json, write_json_error, write_response, JsonVal, ServeConfig, SharedRuntime,
};

fn line_looks_secret(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    line.contains("sk-")
        || line.contains("ghp_")
        || line.contains("gho_")
        || line.contains("AIza")
        || line.contains("AKIA")
        || line.contains("BEGIN PRIVATE KEY")
        || line.contains("BEGIN RSA PRIVATE KEY")
        || lower.contains("api_key=")
        || lower.contains("password=")
}

fn collect_md_files(dir: &Path, out: &mut Vec<PathBuf>, limit: usize) {
    if out.len() >= limit {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();
    for p in paths {
        if out.len() >= limit {
            break;
        }
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            collect_md_files(&p, out, limit);
        } else if p.extension().and_then(|e| e.to_str()) == Some("md") {
            out.push(p);
        }
    }
}

/// Secret-safe recursive Markdown search under `root`, returning `(relative_path, snippet)` pairs.
pub fn search_vault_markdown(root: &Path, query: &str, max_hits: usize) -> Vec<(String, String)> {
    let tokens: Vec<String> = query
        .split_whitespace()
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() || !root.is_dir() {
        return Vec::new();
    }
    let mut files = Vec::new();
    collect_md_files(root, &mut files, 200);

    let mut scored: Vec<(usize, String, String)> = Vec::new();
    for path in files {
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.len() > 256 * 1024 {
            continue;
        }
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let rel_lower = rel.to_ascii_lowercase();
        let mut best_score = 0_usize;
        let mut matched_lines: Vec<String> = Vec::new();

        for tok in &tokens {
            if rel_lower.contains(tok) {
                best_score += 3;
            }
        }
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || line_looks_secret(trimmed) {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            let hits = tokens.iter().filter(|t| lower.contains(t.as_str())).count();
            if hits > 0 {
                best_score += hits;
                if matched_lines.len() < 4 {
                    matched_lines.push(trimmed.chars().take(180).collect());
                }
            }
        }
        if best_score > 0 {
            let snippet = if matched_lines.is_empty() {
                content
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && !line_looks_secret(l))
                    .take(3)
                    .collect::<Vec<_>>()
                    .join(" / ")
            } else {
                matched_lines.join(" | ")
            };
            scored.push((best_score, rel, snippet));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored
        .into_iter()
        .take(max_hits.clamp(1, 8))
        .map(|(_, rel, snip)| (rel, snip))
        .collect()
}

pub(super) fn handle_peers_toggle(
    stream: &mut TcpStream,
    cors: &str,
    body: &[u8],
    rt: &SharedRuntime,
) {
    let Ok(body_str) = std::str::from_utf8(body) else {
        write_json_error(stream, 400, "Bad Request", cors, "body must be valid UTF-8");
        return;
    };
    let Ok(root) = parse_json(body_str) else {
        write_json_error(stream, 400, "Bad Request", cors, "invalid JSON");
        return;
    };
    let Some(obj) = root.as_obj() else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "JSON root must be an object",
        );
        return;
    };
    let Some(name) = obj.get("name").and_then(JsonVal::as_str) else {
        write_json_error(stream, 400, "Bad Request", cors, "'name' must be a string");
        return;
    };
    let Some(enabled) = obj.get("enabled").and_then(JsonVal::as_bool) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "'enabled' must be a boolean",
        );
        return;
    };
    let out = {
        let mut cfg = rt.cfg.write().unwrap_or_else(|e| e.into_inner());
        let mut found = false;
        for p in &mut cfg.peers.peers {
            if p.name.eq_ignore_ascii_case(name.trim()) {
                p.enabled = enabled;
                found = true;
                break;
            }
        }
        if !found {
            None
        } else {
            Some(cfg.peers.to_summary_json())
        }
    };
    let Some(out) = out else {
        write_json_error(stream, 404, "Not Found", cors, "peer not found");
        return;
    };
    write_response(
        stream,
        200,
        "OK",
        "application/json; charset=utf-8",
        cors,
        out.as_bytes(),
    );
}

pub(super) fn handle_vault_search(
    stream: &mut TcpStream,
    cors: &str,
    body: &[u8],
    cfg: &ServeConfig,
) {
    let Ok(body_str) = std::str::from_utf8(body) else {
        write_json_error(stream, 400, "Bad Request", cors, "body must be valid UTF-8");
        return;
    };
    let Ok(root) = parse_json(body_str) else {
        write_json_error(stream, 400, "Bad Request", cors, "invalid JSON");
        return;
    };
    let Some(obj) = root.as_obj() else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "JSON root must be an object",
        );
        return;
    };
    let query = obj
        .get("query")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .trim();
    let max_hits = obj
        .get("max_hits")
        .and_then(JsonVal::as_f64)
        .map(|v| (v.max(1.0) as usize).min(8))
        .unwrap_or(3);
    let Some(ref vdir) = cfg.vault_dir else {
        let out = r#"{"vault_enabled":false,"hits":[]}"#;
        write_response(
            stream,
            200,
            "OK",
            "application/json; charset=utf-8",
            cors,
            out.as_bytes(),
        );
        return;
    };
    let hits = search_vault_markdown(vdir, query, max_hits);
    let items: Vec<String> = hits
        .iter()
        .map(|(p, s)| {
            format!(
                "{{\"path\":\"{}\",\"snippet\":\"{}\"}}",
                json_escape(p),
                json_escape(s)
            )
        })
        .collect();
    let out = format!("{{\"vault_enabled\":true,\"hits\":[{}]}}", items.join(","));
    write_response(
        stream,
        200,
        "OK",
        "application/json; charset=utf-8",
        cors,
        out.as_bytes(),
    );
}
