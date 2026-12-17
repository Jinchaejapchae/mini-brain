use std::collections::HashMap;
use std::net::TcpStream;

use crate::board::{
    counts_to_json, task_to_json, validate_plan, AgentSpec, CompleteOptions, FailOutcome, NewTask,
    PlanNode, TaskBoard, TaskStatus, DEFAULT_LEASE_MS, DEFAULT_MAX_ATTEMPTS,
};
use crate::hub::infer_capability;
use crate::orchestrator::new_group_id;

use super::{json_escape, parse_json, write_json_error, write_response, JsonVal, ServeConfig};

pub(super) fn write_json_ok(stream: &mut TcpStream, cors: &str, body: &str) {
    write_response(
        stream,
        200,
        "OK",
        "application/json; charset=utf-8",
        cors,
        body.as_bytes(),
    );
}

fn write_board_error(stream: &mut TcpStream, cors: &str, err: &str) {
    let (status, reason) = if err.contains("no task #") {
        (404, "Not Found")
    } else if err.contains("lease lost") {
        (409, "Conflict")
    } else if err.contains("cannot ")
        || err.contains("failed to ")
        || err.contains("lock")
        || err.contains("timed out")
    {
        (500, "Internal Server Error")
    } else {
        (400, "Bad Request")
    };
    write_json_error(stream, status, reason, cors, err);
}

fn parse_json_obj_body(body: &[u8], allow_empty: bool) -> Result<HashMap<String, JsonVal>, String> {
    let s = std::str::from_utf8(body).map_err(|_| "body must be valid UTF-8".to_string())?;
    if allow_empty && s.trim().is_empty() {
        return Ok(HashMap::new());
    }
    let root = parse_json(s).map_err(|e| format!("invalid JSON: {e}"))?;
    match root {
        JsonVal::Obj(m) => Ok(m),
        _ => Err("JSON root must be an object".to_string()),
    }
}

pub(super) fn obj_str<'a>(obj: &'a HashMap<String, JsonVal>, key: &str) -> Option<&'a str> {
    obj.get(key)
        .and_then(JsonVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn obj_u64(obj: &HashMap<String, JsonVal>, key: &str) -> Option<u64> {
    obj.get(key)
        .and_then(JsonVal::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0 && v.fract() == 0.0)
        .map(|v| v as u64)
}

fn obj_cost_usd(obj: &HashMap<String, JsonVal>) -> Option<f64> {
    obj.get("cost_usd")
        .and_then(JsonVal::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
}

fn obj_str_list(obj: &HashMap<String, JsonVal>, key: &str) -> Vec<String> {
    match obj.get(key) {
        Some(JsonVal::Arr(items)) => items
            .iter()
            .filter_map(JsonVal::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        Some(JsonVal::Str(s)) => s
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        if k == key {
            let decoded = percent_decode(v);
            let trimmed = decoded.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn parse_plan_nodes_array(
    items: &[JsonVal],
    default_review: bool,
) -> Result<Vec<PlanNode>, String> {
    if items.is_empty() {
        return Err("plan must contain at least one task".to_string());
    }
    if items.len() > 64 {
        return Err(format!("plan contains {} tasks (max 64)", items.len()));
    }
    let mut nodes = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let Some(obj) = item.as_obj() else {
            return Err(format!("plan task {idx} must be a JSON object"));
        };
        let prompt = obj_str(obj, "prompt")
            .ok_or_else(|| format!("plan task {idx} requires non-empty string 'prompt'"))?
            .to_string();
        let title = obj_str(obj, "title")
            .map(str::to_string)
            .unwrap_or_default();
        let capability = obj_str(obj, "capability")
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| infer_capability(&prompt).to_string());
        let preferred_agent = match obj.get("preferred_agent") {
            None | Some(JsonVal::Null) => None,
            Some(JsonVal::Str(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
            Some(JsonVal::Str(_)) => None,
            Some(_) => {
                return Err(format!(
                    "plan task {idx} 'preferred_agent' must be a string or null"
                ));
            }
        };
        let mut deps = Vec::new();
        if let Some(dv) = obj.get("deps") {
            let Some(arr) = dv.as_arr() else {
                return Err(format!("plan task {idx} 'deps' must be an array"));
            };
            for elem in arr {
                let Some(num) = elem.as_f64() else {
                    return Err(format!("plan task {idx} dependency must be an integer"));
                };
                if !num.is_finite() || num < 0.0 || num.fract() != 0.0 {
                    return Err(format!(
                        "plan task {idx} dependency must be a non-negative integer"
                    ));
                }
                let dep_idx = num as usize;
                if !deps.contains(&dep_idx) {
                    deps.push(dep_idx);
                }
            }
        }
        let needs_review = match obj.get("needs_review") {
            None | Some(JsonVal::Null) => {
                default_review && !capability.eq_ignore_ascii_case("review")
            }
            Some(JsonVal::Bool(b)) => *b,
            Some(_) => {
                return Err(format!("plan task {idx} 'needs_review' must be a boolean"));
            }
        };
        nodes.push(PlanNode {
            title,
            prompt,
            capability,
            preferred_agent,
            deps,
            needs_review,
        });
    }
    validate_plan(&nodes)?;
    Ok(nodes)
}

pub(super) fn handle_board_request(
    stream: &mut TcpStream,
    cors: &str,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    cfg: &ServeConfig,
) {
    let Some(board_path) = cfg.board_path.as_deref() else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "task board is disabled (--board not set)",
        );
        return;
    };
    let board = match TaskBoard::open(board_path) {
        Ok(b) => b,
        Err(e) => {
            write_board_error(stream, cors, &e);
            return;
        }
    };

    match (method, path) {
        ("GET", "/v1/board") => match board.to_json() {
            Ok(json) => write_json_ok(stream, cors, &json),
            Err(e) => write_board_error(stream, cors, &e),
        },
        ("GET", "/v1/board/scorecard") => match board.scorecard() {
            Ok(sc) => write_json_ok(stream, cors, &sc.to_json()),
            Err(e) => write_board_error(stream, cors, &e),
        },
        ("GET", "/v1/board/tasks") => {
            let status = match query_param(query, "status") {
                Some(s) => match TaskStatus::parse(&s) {
                    Ok(st) => Some(st),
                    Err(e) => {
                        write_json_error(stream, 400, "Bad Request", cors, &e);
                        return;
                    }
                },
                None => None,
            };
            let group = query_param(query, "group");
            let res = (|| -> Result<String, String> {
                let items: Vec<String> = board
                    .list()?
                    .iter()
                    .filter(|t| status.is_none_or(|s| t.status == s))
                    .filter(|t| group.as_deref().is_none_or(|g| t.group == g))
                    .map(task_to_json)
                    .collect();
                Ok(format!(
                    "{{\"counts\":{},\"tasks\":[{}]}}",
                    counts_to_json(&board.counts()?),
                    items.join(",")
                ))
            })();
            match res {
                Ok(json) => write_json_ok(stream, cors, &json),
                Err(e) => write_board_error(stream, cors, &e),
            }
        }
        ("POST", "/v1/board/tasks") => {
            let res = (|| -> Result<String, String> {
                let obj = parse_json_obj_body(body, false)?;
                let prompt = obj_str(&obj, "prompt")
                    .ok_or_else(|| "'prompt' must be a non-empty string".to_string())?;
                let deps = match obj.get("deps") {
                    None | Some(JsonVal::Null) => Vec::new(),
                    Some(JsonVal::Arr(items)) => items
                        .iter()
                        .map(|d| match d {
                            JsonVal::Num(n) if n.is_finite() && *n >= 1.0 && n.fract() == 0.0 => {
                                Ok(*n as u64)
                            }
                            _ => Err("'deps' must be an array of positive integers".to_string()),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                    Some(_) => return Err("'deps' must be an array".to_string()),
                };
                let id = board.add_task(NewTask {
                    group: obj_str(&obj, "group").unwrap_or("").to_string(),
                    title: obj_str(&obj, "title").unwrap_or("").to_string(),
                    prompt: prompt.to_string(),
                    capability: obj_str(&obj, "capability").unwrap_or("general").to_string(),
                    preferred_agent: obj_str(&obj, "preferred_agent").map(str::to_string),
                    deps,
                    max_attempts: obj_u64(&obj, "max_attempts")
                        .map(|v| v.clamp(1, 100) as u32)
                        .unwrap_or(DEFAULT_MAX_ATTEMPTS),
                    needs_review: obj
                        .get("needs_review")
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false),
                })?;
                Ok(format!("{{\"id\":{id}}}"))
            })();
            match res {
                Ok(json) => write_json_ok(stream, cors, &json),
                Err(e) => write_board_error(stream, cors, &e),
            }
        }
        ("POST", "/v1/board/plan") => {
            let res = (|| -> Result<String, String> {
                let obj = parse_json_obj_body(body, false)?;
                let items = obj
                    .get("nodes")
                    .or_else(|| obj.get("tasks"))
                    .and_then(JsonVal::as_arr)
                    .ok_or_else(|| "'nodes' (or 'tasks') must be a JSON array".to_string())?;
                let default_review = obj
                    .get("needs_review")
                    .or_else(|| obj.get("review"))
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false);
                let nodes = parse_plan_nodes_array(items, default_review)?;
                let group = obj_str(&obj, "group")
                    .map(str::to_string)
                    .unwrap_or_else(new_group_id);
                let max_attempts = obj_u64(&obj, "max_attempts")
                    .map(|v| v.clamp(1, 100) as u32)
                    .unwrap_or(DEFAULT_MAX_ATTEMPTS);
                let ids = board.add_plan(&group, &nodes, max_attempts)?;
                let id_s: Vec<String> = ids.iter().map(u64::to_string).collect();
                Ok(format!(
                    "{{\"group\":\"{}\",\"task_ids\":[{}]}}",
                    json_escape(&group),
                    id_s.join(",")
                ))
            })();
            match res {
                Ok(json) => write_json_ok(stream, cors, &json),
                Err(e) => write_board_error(stream, cors, &e),
            }
        }
        ("POST", "/v1/board/claim") => {
            let res = (|| -> Result<String, String> {
                let obj = parse_json_obj_body(body, false)?;
                let agent = obj_str(&obj, "agent")
                    .ok_or_else(|| "'agent' must be a non-empty string".to_string())?;
                let lease_ms = obj_u64(&obj, "lease_sec")
                    .map(|s| s.max(1).saturating_mul(1000))
                    .unwrap_or(DEFAULT_LEASE_MS);
                let me = AgentSpec {
                    name: agent.to_string(),
                    capabilities: obj_str_list(&obj, "capabilities"),
                };
                let claimed = match obj_str(&obj, "group") {
                    Some(g) => board.claim_in_group(&me, g, lease_ms)?,
                    None => board.claim(&me, lease_ms)?,
                };
                match claimed {
                    Some(t) => {
                        let run_prompt = board.prompt_with_dependency_results(&t)?;
                        Ok(format!(
                            "{{\"task\":{},\"run_prompt\":\"{}\"}}",
                            task_to_json(&t),
                            json_escape(&run_prompt)
                        ))
                    }
                    None => Ok("{\"task\":null}".to_string()),
                }
            })();
            match res {
                Ok(json) => write_json_ok(stream, cors, &json),
                Err(e) => write_board_error(stream, cors, &e),
            }
        }
        _ => {
            let Some(rest) = path.strip_prefix("/v1/board/tasks/") else {
                write_json_error(stream, 404, "Not Found", cors, "endpoint not found");
                return;
            };
            if !rest.contains('/') {
                let Ok(id) = rest.parse::<u64>() else {
                    write_json_error(stream, 400, "Bad Request", cors, "invalid task id");
                    return;
                };
                if method != "GET" {
                    write_json_error(stream, 405, "Method Not Allowed", cors, "expected GET");
                    return;
                }
                match board.get(id) {
                    Ok(Some(t)) => write_json_ok(stream, cors, &task_to_json(&t)),
                    Ok(None) => write_json_error(
                        stream,
                        404,
                        "Not Found",
                        cors,
                        &format!("no task #{id} on the board"),
                    ),
                    Err(e) => write_board_error(stream, cors, &e),
                }
                return;
            }
            let Some((id_str, action)) = rest.split_once('/') else {
                write_json_error(stream, 404, "Not Found", cors, "endpoint not found");
                return;
            };
            if action.contains('/') {
                write_json_error(stream, 404, "Not Found", cors, "endpoint not found");
                return;
            }
            let Ok(id) = id_str.parse::<u64>() else {
                write_json_error(stream, 400, "Bad Request", cors, "invalid task id");
                return;
            };
            if method != "POST" {
                write_json_error(stream, 405, "Method Not Allowed", cors, "expected POST");
                return;
            }
            let res = (|| -> Result<String, String> {
                let obj = parse_json_obj_body(body, action == "requeue")?;
                let need_agent = || {
                    obj_str(&obj, "agent")
                        .ok_or_else(|| "'agent' must be a non-empty string".to_string())
                };
                let opts = CompleteOptions {
                    executed_by: obj_str(&obj, "executed_by"),
                    cost_usd: obj_cost_usd(&obj),
                };
                match action {
                    "heartbeat" => {
                        let lease_ms = obj_u64(&obj, "lease_sec")
                            .map(|s| s.max(1).saturating_mul(1000))
                            .unwrap_or(DEFAULT_LEASE_MS);
                        let until = board.heartbeat(id, need_agent()?, lease_ms)?;
                        Ok(format!("{{\"lease_until_ms\":{until}}}"))
                    }
                    "release" => {
                        board.release(id, need_agent()?)?;
                        Ok("{\"status\":\"pending\"}".to_string())
                    }
                    "complete" => {
                        let result = obj
                            .get("result")
                            .and_then(JsonVal::as_str)
                            .ok_or_else(|| "'result' must be a string".to_string())?;
                        let out = board.complete_with(id, need_agent()?, result, opts)?;
                        let rid = out
                            .review_task_id
                            .map(|r| r.to_string())
                            .unwrap_or_else(|| "null".to_string());
                        Ok(format!("{{\"status\":\"done\",\"review_task_id\":{rid}}}"))
                    }
                    "fail" => {
                        let error = obj_str(&obj, "error").unwrap_or("failed without details");
                        Ok(match board.fail_with(id, need_agent()?, error, opts)? {
                            FailOutcome::Retrying {
                                attempts,
                                max_attempts,
                            } => format!(
                                "{{\"status\":\"pending\",\"attempts\":{attempts},\"max_attempts\":{max_attempts}}}"
                            ),
                            FailOutcome::Failed { cascaded } => {
                                let ids: Vec<String> = cascaded.iter().map(u64::to_string).collect();
                                format!(
                                    "{{\"status\":\"failed\",\"cascaded\":[{}]}}",
                                    ids.join(",")
                                )
                            }
                        })
                    }
                    "requeue" => {
                        let ids: Vec<String> = board
                            .requeue_with_feedback(id, obj_str(&obj, "feedback"))?
                            .iter()
                            .map(u64::to_string)
                            .collect();
                        Ok(format!("{{\"requeued\":[{}]}}", ids.join(",")))
                    }
                    "review" => {
                        let approved = obj
                            .get("approved")
                            .and_then(JsonVal::as_bool)
                            .ok_or_else(|| "'approved' must be a boolean".to_string())?;
                        let agent = need_agent()?;
                        let auto_claim = obj
                            .get("auto_claim")
                            .and_then(JsonVal::as_bool)
                            .unwrap_or(false);
                        let was_owned = auto_claim
                            && matches!(
                                board.get(id)?,
                                Some(ref t)
                                    if t.status == TaskStatus::Running
                                        && t.assignee.as_deref() == Some(agent)
                            );
                        if auto_claim {
                            board.claim_by_id(id, agent, DEFAULT_LEASE_MS)?;
                        }
                        let out = match board.submit_review(
                            id,
                            agent,
                            approved,
                            obj_str(&obj, "feedback"),
                            opts,
                        ) {
                            Ok(out) => out,
                            Err(e) => {
                                if auto_claim && !was_owned {
                                    let _ = board.release(id, agent);
                                }
                                return Err(e);
                            }
                        };
                        let req: Vec<String> = out.requeued.iter().map(u64::to_string).collect();
                        Ok(format!(
                            "{{\"review_task_id\":{},\"target_task_id\":{},\"approved\":{},\"requeued\":[{}]}}",
                            out.review_task_id,
                            out.target_task_id,
                            out.approved,
                            req.join(",")
                        ))
                    }
                    _ => Err("__NOT_FOUND__".to_string()),
                }
            })();
            match res {
                Ok(json) => write_json_ok(stream, cors, &json),
                Err(e) if e == "__NOT_FOUND__" => {
                    write_json_error(stream, 404, "Not Found", cors, "endpoint not found");
                }
                Err(e) => write_board_error(stream, cors, &e),
            }
        }
    }
}
