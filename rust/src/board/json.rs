use std::collections::HashMap;

use crate::cost::AgentScorecard;
use crate::server::{json_escape, parse_json, JsonVal};

use super::{
    normalize_capability, BoardCounts, BoardState, BoardTask, TaskStatus, BOARD_FORMAT_VERSION,
};

// ----- JSON ---------------------------------------------------------------------------------

fn opt_str_json(v: &Option<String>) -> String {
    match v {
        Some(s) => format!("\"{}\"", json_escape(s)),
        None => "null".to_string(),
    }
}

fn opt_u64_json(v: Option<u64>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

fn opt_f64_json(v: Option<f64>) -> String {
    match v {
        Some(n) if n.is_finite() => format!("{n:.6}"),
        _ => "null".to_string(),
    }
}

/// Serialize one task as a JSON object.
pub fn task_to_json(t: &BoardTask) -> String {
    let deps: Vec<String> = t.deps.iter().map(u64::to_string).collect();
    format!(
        "{{\"id\":{},\"group\":\"{}\",\"title\":\"{}\",\"prompt\":\"{}\",\"capability\":\"{}\",\"preferred_agent\":{},\"deps\":[{}],\"status\":\"{}\",\"assignee\":{},\"lease_until_ms\":{},\"started_ms\":{},\"attempts\":{},\"max_attempts\":{},\"needs_review\":{},\"review_of\":{},\"feedback\":{},\"cost_usd\":{},\"result\":{},\"error\":{},\"created_ms\":{},\"updated_ms\":{}}}",
        t.id,
        json_escape(&t.group),
        json_escape(&t.title),
        json_escape(&t.prompt),
        json_escape(&t.capability),
        opt_str_json(&t.preferred_agent),
        deps.join(","),
        t.status.as_str(),
        opt_str_json(&t.assignee),
        t.lease_until_ms,
        t.started_ms,
        t.attempts,
        t.max_attempts,
        t.needs_review,
        opt_u64_json(t.review_of),
        opt_str_json(&t.feedback),
        opt_f64_json(t.cost_usd),
        opt_str_json(&t.result),
        opt_str_json(&t.error),
        t.created_ms,
        t.updated_ms
    )
}

pub(super) fn board_to_json(st: &BoardState) -> String {
    let mut out = format!(
        "{{\"version\":{BOARD_FORMAT_VERSION},\"next_id\":{},\"tasks\":[",
        st.next_id.max(1)
    );
    for (i, t) in st.tasks.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('\n');
        out.push_str(&task_to_json(t));
    }
    out.push_str("\n],\"scorecard\":");
    out.push_str(&st.scorecard.to_json());
    out.push_str("}\n");
    out
}

/// Serialize task counts as a JSON object.
pub fn counts_to_json(c: &BoardCounts) -> String {
    format!(
        "{{\"total\":{},\"pending\":{},\"ready\":{},\"running\":{},\"done\":{},\"failed\":{}}}",
        c.total(),
        c.pending,
        c.ready,
        c.running,
        c.done,
        c.failed
    )
}

fn get_u64(m: &HashMap<String, JsonVal>, key: &str) -> Result<u64, String> {
    match m.get(key) {
        Some(JsonVal::Num(n)) if *n >= 0.0 && n.fract() == 0.0 => Ok(*n as u64),
        Some(JsonVal::Null) | None => Ok(0),
        _ => Err(format!("field {key:?} must be a non-negative integer")),
    }
}

fn get_string(m: &HashMap<String, JsonVal>, key: &str) -> String {
    m.get(key)
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string()
}

fn get_opt_string(m: &HashMap<String, JsonVal>, key: &str) -> Option<String> {
    m.get(key).and_then(JsonVal::as_str).map(str::to_string)
}

/// Parse one task object (as produced by [`task_to_json`], tolerating missing v2 fields).
pub fn task_from_json(v: &JsonVal) -> Result<BoardTask, String> {
    let m = v.as_obj().ok_or("task must be a JSON object")?;
    let deps = match m.get("deps") {
        Some(JsonVal::Arr(items)) => items
            .iter()
            .map(|d| match d {
                JsonVal::Num(n) if *n >= 1.0 && n.fract() == 0.0 => Ok(*n as u64),
                _ => Err("deps must be positive integers".to_string()),
            })
            .collect::<Result<Vec<_>, _>>()?,
        None | Some(JsonVal::Null) => Vec::new(),
        _ => return Err("deps must be an array".to_string()),
    };
    let id = get_u64(m, "id")?;
    if id == 0 {
        return Err("task id must be >= 1".to_string());
    }
    let review_of = match m.get("review_of") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Num(n)) if *n >= 1.0 && n.fract() == 0.0 => Some(*n as u64),
        _ => return Err("field \"review_of\" must be a positive integer or null".to_string()),
    };
    let cost_usd = match m.get("cost_usd") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Num(n)) if n.is_finite() && *n >= 0.0 => Some(*n),
        _ => return Err("field \"cost_usd\" must be a non-negative number or null".to_string()),
    };
    Ok(BoardTask {
        id,
        group: get_string(m, "group"),
        title: get_string(m, "title"),
        prompt: get_string(m, "prompt"),
        capability: normalize_capability(&get_string(m, "capability")),
        preferred_agent: get_opt_string(m, "preferred_agent"),
        deps,
        status: TaskStatus::parse(m.get("status").and_then(JsonVal::as_str).unwrap_or(""))?,
        assignee: get_opt_string(m, "assignee"),
        lease_until_ms: get_u64(m, "lease_until_ms")?,
        started_ms: get_u64(m, "started_ms")?,
        attempts: get_u64(m, "attempts")? as u32,
        max_attempts: (get_u64(m, "max_attempts")? as u32).max(1),
        needs_review: m
            .get("needs_review")
            .and_then(JsonVal::as_bool)
            .unwrap_or(false),
        review_of,
        feedback: get_opt_string(m, "feedback"),
        cost_usd,
        result: get_opt_string(m, "result"),
        error: get_opt_string(m, "error"),
        created_ms: get_u64(m, "created_ms")?,
        updated_ms: get_u64(m, "updated_ms")?,
    })
}

pub(super) fn parse_board_json(text: &str) -> Result<BoardState, String> {
    let v = parse_json(text)?;
    let m = v.as_obj().ok_or("board must be a JSON object")?;
    let version = get_u64(m, "version")?;
    if version > u64::from(BOARD_FORMAT_VERSION) {
        return Err(format!(
            "board format version {version} is newer than supported {BOARD_FORMAT_VERSION}"
        ));
    }
    let mut tasks = match m.get("tasks") {
        Some(JsonVal::Arr(items)) => items
            .iter()
            .map(task_from_json)
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
        _ => return Err("tasks must be an array".to_string()),
    };
    let scorecard = match m.get("scorecard") {
        None | Some(JsonVal::Null) => AgentScorecard::default(),
        Some(sv) => AgentScorecard::from_json_val(sv)?,
    };
    tasks.sort_by_key(|t| t.id);
    tasks.dedup_by_key(|t| t.id);
    let max_id = tasks.iter().map(|t| t.id).max().unwrap_or(0);
    let next_id = get_u64(m, "next_id")?.max(max_id + 1);
    Ok(BoardState {
        next_id,
        tasks,
        scorecard,
    })
}
