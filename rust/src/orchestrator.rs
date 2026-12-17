//! Multi-agent task decomposition, parallel peer fan-out, and unified synthesis.
//!
//! Splits a complex user request into focused subtasks by capability (`code`,
//! `research`, `deep-reasoning`, `general`), dispatches them concurrently across
//! configured zero-API-key peers via [`PeerHub`] using `std::thread::scope`, fails
//! over seamlessly to the next capable peer or local MiniBrain on error, and
//! synthesizes the specialist replies into a single coherent response.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use crate::board::{
    now_ms, parse_review_verdict, AgentSpec, CompleteOptions, PlanNode, TaskBoard, TaskStatus,
    DEFAULT_LEASE_MS,
};
use crate::cost::estimate_agent_cost_usd;
use crate::hub::{infer_capability, HandoffAttempt, HandoffPacket, PeerHub};
use crate::planner::PlanMode;
use crate::server::json_escape;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubTask {
    pub id: usize,
    pub title: String,
    pub capability: String,
    pub prompt: String,
    pub preferred_peer: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SubTaskOutcome {
    pub id: usize,
    pub title: String,
    pub capability: String,
    pub handled_by: String,
    pub fallback_used: bool,
    pub elapsed_ms: f64,
    pub reply: String,
    pub attempts: Vec<HandoffAttempt>,
}

#[derive(Debug, Clone)]
pub struct OrchestrationResult {
    pub task: String,
    pub plan: Vec<SubTask>,
    pub outcomes: Vec<SubTaskOutcome>,
    pub final_reply: String,
    pub total_ms: f64,
}

#[derive(Debug, Clone)]
pub struct OrchestrateConfig {
    pub max_subtasks: usize,
    pub parallel: bool,
    pub source_agent: String,
}

impl Default for OrchestrateConfig {
    fn default() -> Self {
        Self {
            max_subtasks: 4,
            parallel: true,
            source_agent: "minibrain-orchestrator".to_string(),
        }
    }
}

/// Parse an optional `[capability]` or `@peer` prefix from a subtask clause.
fn parse_clause_directives(raw: &str) -> (Option<String>, Option<String>, String) {
    let mut s = raw.trim();
    let mut cap: Option<String> = None;
    let mut peer: Option<String> = None;

    // Strip leading list markers like "1. ", "2) ", "- ", "* "
    if let Some(rest) = s.strip_prefix("- ").or_else(|| s.strip_prefix("* ")) {
        s = rest.trim();
    } else if let Some(pos) = s.find(['.', ')']) {
        if pos > 0 && pos <= 2 && s[..pos].chars().all(|c| c.is_ascii_digit()) {
            let after = s[pos + 1..].trim();
            if !after.is_empty() {
                s = after;
            }
        }
    }

    // Optional `[cap]` tag
    if let Some(after_open) = s.strip_prefix('[') {
        if let Some(close) = after_open.find(']') {
            let tag = after_open[..close].trim().to_ascii_lowercase();
            let rest = after_open[close + 1..].trim();
            if !tag.is_empty() && !rest.is_empty() {
                cap = Some(tag);
                s = rest;
            }
        }
    }

    // Optional `@peer` tag
    if let Some(after_at) = s.strip_prefix('@') {
        let mut parts = after_at.splitn(2, char::is_whitespace);
        if let (Some(p), Some(rest)) = (parts.next(), parts.next()) {
            let p = p.trim();
            let rest = rest.trim();
            if !p.is_empty() && !rest.is_empty() && !p.eq_ignore_ascii_case("auto") {
                peer = Some(p.to_string());
                s = rest;
            }
        }
    }

    (cap, peer, s.to_string())
}

fn detect_capabilities_in_text(task: &str) -> Vec<&'static str> {
    let lower = task.to_ascii_lowercase();
    let mut caps = Vec::new();

    let has_research = lower.contains("search")
        || lower.contains("research")
        || lower.contains("latest")
        || lower.contains("compare")
        || task.contains("검색")
        || task.contains("조사")
        || task.contains("최신")
        || task.contains("비교");
    if has_research {
        caps.push("research");
    }

    let has_reasoning = lower.contains("design")
        || lower.contains("architect")
        || lower.contains("prove")
        || lower.contains("analy")
        || task.contains("설계")
        || task.contains("분석")
        || task.contains("추론")
        || task.contains("원인");
    if has_reasoning {
        caps.push("deep-reasoning");
    }

    let has_code = lower.contains("code")
        || lower.contains("rust")
        || lower.contains("python")
        || lower.contains("bug")
        || lower.contains("refactor")
        || lower.contains("implement")
        || task.contains("코드")
        || task.contains("버그")
        || task.contains("구현")
        || task.contains("리팩")
        || task.contains("수정");
    if has_code {
        caps.push("code");
    }

    let has_summary = lower.contains("summarize")
        || lower.contains("summary")
        || task.contains("요약")
        || task.contains("정리");
    if has_summary && !caps.is_empty() {
        caps.push("general");
    }

    caps
}

fn short_title(text: &str, max_chars: usize) -> String {
    let clean: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for (idx, ch) in clean.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

/// Deterministically decompose a user task into 1..=`max_subtasks` focused subtasks.
///
/// Supports:
/// 1. Explicit multi-part input separated by newlines (bullets / numbered steps) or `;`.
/// 2. Automatic multi-capability fan-out when a single sentence asks for multiple
///    distinct specialties (e.g. research + code, or analysis + code + summary).
pub fn decompose_task(task: &str, max_subtasks: usize) -> Vec<SubTask> {
    let limit = max_subtasks.clamp(1, 8);
    let trimmed = task.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    // 1. Try explicit splitting by newlines or semicolons
    let raw_parts: Vec<&str> = if trimmed.contains('\n') {
        trimmed
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect()
    } else if trimmed.contains(';') {
        trimmed
            .split(';')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .collect()
    } else {
        vec![trimmed]
    };

    if raw_parts.len() >= 2 {
        let mut out = Vec::new();
        for (idx, part) in raw_parts.into_iter().take(limit).enumerate() {
            let (explicit_cap, preferred_peer, body) = parse_clause_directives(part);
            if body.is_empty() {
                continue;
            }
            let cap = explicit_cap.unwrap_or_else(|| infer_capability(&body).to_string());
            out.push(SubTask {
                id: idx + 1,
                title: short_title(&body, 48),
                capability: cap,
                prompt: body,
                preferred_peer,
            });
        }
        if !out.is_empty() {
            return out;
        }
    }

    // 2. Single clause: check for explicit `[cap]` / `@peer` or multi-capability auto-split
    let (explicit_cap, preferred_peer, body) = parse_clause_directives(trimmed);
    if explicit_cap.is_some() || preferred_peer.is_some() {
        let cap = explicit_cap.unwrap_or_else(|| infer_capability(&body).to_string());
        return vec![SubTask {
            id: 1,
            title: short_title(&body, 48),
            capability: cap,
            prompt: body,
            preferred_peer,
        }];
    }

    let detected = detect_capabilities_in_text(&body);
    if detected.len() >= 2 && limit >= 2 {
        return detected
            .into_iter()
            .take(limit)
            .enumerate()
            .map(|(idx, cap)| {
                let focus = match cap {
                    "research" => format!("Research & gather facts for: {body}"),
                    "deep-reasoning" => {
                        format!("Analyze architecture, root cause, and trade-offs for: {body}")
                    }
                    "code" => format!("Propose concrete implementation or code fix for: {body}"),
                    _ => format!("Provide a concise actionable summary for: {body}"),
                };
                SubTask {
                    id: idx + 1,
                    title: format!("{cap}: {}", short_title(&body, 36)),
                    capability: cap.to_string(),
                    prompt: focus,
                    preferred_peer: None,
                }
            })
            .collect();
    }

    let cap = infer_capability(&body).to_string();
    vec![SubTask {
        id: 1,
        title: short_title(&body, 48),
        capability: cap,
        prompt: body,
        preferred_peer: None,
    }]
}

/// Combine specialist subtask outcomes into a single coherent response with attribution.
pub fn synthesize_outcomes(outcomes: &[SubTaskOutcome]) -> String {
    if outcomes.is_empty() {
        return String::new();
    }
    if outcomes.len() == 1 {
        return outcomes[0].reply.clone();
    }
    let total = outcomes.len();
    let mut sections = Vec::with_capacity(total);
    for o in outcomes {
        let fb = if o.fallback_used { " (failover)" } else { "" };
        sections.push(format!(
            "### [{}/{}] {} ({}, {}{}, {:.0}ms)\n{}",
            o.id,
            total,
            o.title,
            o.capability,
            o.handled_by,
            fb,
            o.elapsed_ms,
            o.reply.trim()
        ));
    }
    sections.join("\n\n")
}

/// Decompose `task`, execute subtasks across `hub` (in parallel when `cfg.parallel` is true),
/// fall back to `local_fallback` (synchronized via `Mutex`) when peers are unavailable, and
/// return the unified [`OrchestrationResult`].
pub fn orchestrate<F>(
    hub: &PeerHub,
    task: &str,
    context_summary: &str,
    cfg: &OrchestrateConfig,
    local_fallback: F,
) -> Result<OrchestrationResult, String>
where
    F: FnMut(&str) -> Result<String, String> + Send,
{
    let t0 = Instant::now();
    let plan = decompose_task(task, cfg.max_subtasks);
    if plan.is_empty() {
        return Err("task must not be empty".to_string());
    }

    let local_lock = Mutex::new(local_fallback);
    let run_one = |st: &SubTask| -> Result<SubTaskOutcome, String> {
        let st_t0 = Instant::now();
        let packet = HandoffPacket {
            task: st.prompt.clone(),
            context_summary: context_summary.to_string(),
            requested_peer: st.preferred_peer.clone(),
            target_capability: Some(st.capability.clone()),
            source_agent: cfg.source_agent.clone(),
        };
        let res = hub.dispatch_with_fallback(&packet, |prompt| {
            let mut guard = local_lock
                .lock()
                .map_err(|_| "local fallback mutex poisoned".to_string())?;
            (*guard)(prompt)
        })?;
        Ok(SubTaskOutcome {
            id: st.id,
            title: st.title.clone(),
            capability: res.capability,
            handled_by: res.handled_by,
            fallback_used: res.fallback_used,
            elapsed_ms: st_t0.elapsed().as_secs_f64() * 1000.0,
            reply: res.reply,
            attempts: res.attempts,
        })
    };

    let outcomes = if cfg.parallel && plan.len() > 1 {
        thread::scope(|s| {
            let handles: Vec<_> = plan.iter().map(|st| s.spawn(|| run_one(st))).collect();
            let mut results = Vec::with_capacity(handles.len());
            for h in handles {
                let outcome = h
                    .join()
                    .map_err(|_| "orchestrator worker thread panicked".to_string())??;
                results.push(outcome);
            }
            Ok::<Vec<SubTaskOutcome>, String>(results)
        })?
    } else {
        let mut results = Vec::with_capacity(plan.len());
        for st in &plan {
            results.push(run_one(st)?);
        }
        results
    };

    let final_reply = synthesize_outcomes(&outcomes);
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(OrchestrationResult {
        task: task.to_string(),
        plan,
        outcomes,
        final_reply,
        total_ms,
    })
}

/// Settings for running an orchestration through a shared [`TaskBoard`].
#[derive(Debug, Clone)]
pub struct BoardOrchestrateConfig {
    /// `max_subtasks`, `parallel` (false = one worker), and `source_agent` (worker name prefix).
    pub base: OrchestrateConfig,
    /// Worker threads pulling from the board; 0 = one per task, capped at 4.
    pub workers: usize,
    /// Claim lease per attempt.
    pub lease_ms: u64,
    /// Attempts per task before it is marked failed (peer + local fallback both erroring).
    pub max_attempts: u32,
    /// How long an idle worker sleeps before polling the board again.
    pub poll_ms: u64,
    /// Give up after this long (0 = no limit). Tasks stay on the board for other workers.
    pub timeout_ms: u64,
    /// Board group for this run; `None` generates a unique one.
    pub group: Option<String>,
    /// Automatically request a `capability="review"` task when each non-review subtask completes.
    pub auto_review: bool,
}

impl Default for BoardOrchestrateConfig {
    fn default() -> Self {
        Self {
            base: OrchestrateConfig::default(),
            workers: 0,
            lease_ms: DEFAULT_LEASE_MS,
            max_attempts: 2,
            poll_ms: 10,
            timeout_ms: 0,
            group: None,
            auto_review: false,
        }
    }
}

/// Result of [`orchestrate_on_board`] / [`run_plan_on_board`].
#[derive(Debug, Clone)]
pub struct BoardOrchestration {
    /// Board group holding this run's tasks.
    pub group: String,
    /// Board task ids, in plan order.
    pub task_ids: Vec<u64>,
    /// Same shape as [`orchestrate`]; `outcomes` holds the tasks that finished `done`.
    pub result: OrchestrationResult,
    /// `(board id, title, error)` for tasks that ended `failed`.
    pub failed: Vec<(u64, String, String)>,
}

/// Turn a deterministic decomposition into independent board plan nodes.
pub fn subtasks_to_plan(plan: &[SubTask]) -> Vec<PlanNode> {
    plan.iter()
        .map(|st| PlanNode {
            title: st.title.clone(),
            prompt: st.prompt.clone(),
            capability: st.capability.clone(),
            preferred_agent: st.preferred_peer.clone(),
            deps: Vec::new(),
            needs_review: false,
        })
        .collect()
}

static GROUP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn new_group_id() -> String {
    format!(
        "orch-{}-{}-{}",
        now_ms(),
        std::process::id(),
        GROUP_COUNTER.fetch_add(1, Ordering::Relaxed)
    )
}

/// Like [`orchestrate`], but the subtasks go onto `board` and worker threads pull them,
/// with leases, retries, and failure bookkeeping handled by the board.
pub fn orchestrate_on_board<F>(
    hub: &PeerHub,
    board: &TaskBoard,
    task: &str,
    context_summary: &str,
    cfg: &BoardOrchestrateConfig,
    local_fallback: F,
) -> Result<BoardOrchestration, String>
where
    F: FnMut(&str) -> Result<String, String> + Send,
{
    let plan = decompose_task(task, cfg.base.max_subtasks);
    if plan.is_empty() {
        return Err("task must not be empty".to_string());
    }
    run_plan_on_board(
        hub,
        board,
        task,
        &subtasks_to_plan(&plan),
        context_summary,
        cfg,
        local_fallback,
    )
}

struct RunMeta {
    handled_by: String,
    capability: String,
    fallback_used: bool,
    elapsed_ms: f64,
    attempts: Vec<HandoffAttempt>,
}

/// Pick the highest-scoring enabled peer in `hub` that handles `capability` using the board's
/// persisted scorecard, returning `None` when no peer strictly beats the neutral prior.
pub fn select_scorecard_peer(
    hub: &PeerHub,
    board: &TaskBoard,
    capability: &str,
) -> Result<Option<String>, String> {
    if hub.peers.is_empty() {
        return Ok(None);
    }
    let cap = capability.trim().to_ascii_lowercase();
    let mut candidates: Vec<&str> = hub
        .peers
        .iter()
        .filter(|p| {
            p.enabled
                && (p.capabilities.is_empty()
                    || p.capabilities
                        .iter()
                        .any(|c| c.eq_ignore_ascii_case(&cap) || c.eq_ignore_ascii_case("all")))
        })
        .map(|p| p.name.as_str())
        .collect();
    if candidates.is_empty() {
        for &fb in crate::hub::capability_fallbacks(&cap) {
            for p in &hub.peers {
                if p.enabled
                    && !candidates.contains(&p.name.as_str())
                    && p.capabilities.iter().any(|c| c.eq_ignore_ascii_case(fb))
                {
                    candidates.push(p.name.as_str());
                }
            }
        }
    }
    if candidates.is_empty() {
        return Ok(None);
    }
    Ok(board.scorecard()?.best_agent_for(&cap, &candidates))
}

/// Put an arbitrary task graph (`deps` are plan indices) on `board` and run it to completion.
///
/// Each worker claims a ready task in this run's group, runs it through
/// [`PeerHub::dispatch_with_fallback`] with the results of its dependencies prepended to the
/// prompt, and reports `complete` or `fail` (the board retries up to `max_attempts`).
/// Other processes may help by claiming from the same group on a shared file board.
pub fn run_plan_on_board<F>(
    hub: &PeerHub,
    board: &TaskBoard,
    task_label: &str,
    nodes: &[PlanNode],
    context_summary: &str,
    cfg: &BoardOrchestrateConfig,
    local_fallback: F,
) -> Result<BoardOrchestration, String>
where
    F: FnMut(&str) -> Result<String, String> + Send,
{
    let t0 = Instant::now();
    let group = cfg.group.clone().unwrap_or_else(new_group_id);
    let effective_nodes: Vec<PlanNode> = nodes
        .iter()
        .cloned()
        .map(|mut n| {
            if cfg.auto_review && !n.capability.eq_ignore_ascii_case("review") {
                n.needs_review = true;
            }
            n
        })
        .collect();
    let task_ids = board.add_plan(&group, &effective_nodes, cfg.max_attempts)?;

    let workers = if !cfg.base.parallel {
        1
    } else if cfg.workers > 0 {
        cfg.workers
    } else {
        nodes.len().clamp(1, 4)
    };
    let poll = Duration::from_millis(cfg.poll_ms.max(1));
    let deadline = (cfg.timeout_ms > 0).then(|| t0 + Duration::from_millis(cfg.timeout_ms));

    let local_lock = Mutex::new(local_fallback);
    let meta: Mutex<HashMap<u64, RunMeta>> = Mutex::new(HashMap::new());

    let worker_loop = |worker_idx: usize| -> Result<(), String> {
        let name = format!("{}-w{}", cfg.base.source_agent, worker_idx + 1);
        let me = AgentSpec {
            name: name.clone(),
            capabilities: Vec::new(),
        };
        loop {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err(format!(
                    "board run {group} timed out after {} ms",
                    cfg.timeout_ms
                ));
            }
            let Some(bt) = board.claim_in_group(&me, &group, cfg.lease_ms)? else {
                if board.group_finished(&group)? {
                    return Ok(());
                }
                thread::sleep(poll);
                continue;
            };
            let st_t0 = Instant::now();
            let prompt = board.prompt_with_dependency_results(&bt)?;
            let requested_peer = if bt.preferred_agent.is_some() {
                bt.preferred_agent.clone()
            } else {
                select_scorecard_peer(hub, board, &bt.capability)?
            };
            let packet = HandoffPacket {
                task: prompt,
                context_summary: context_summary.to_string(),
                requested_peer,
                target_capability: Some(bt.capability.clone()),
                source_agent: cfg.base.source_agent.clone(),
            };
            let res = hub.dispatch_with_fallback(&packet, |p| {
                let mut guard = local_lock
                    .lock()
                    .map_err(|_| "local fallback mutex poisoned".to_string())?;
                (*guard)(p)
            });
            match res {
                Ok(r) => {
                    let peer_cfg = hub.peers.iter().find(|p| p.name == r.handled_by);
                    let cost = estimate_agent_cost_usd(peer_cfg, &packet.task, &r.reply);
                    let opts = CompleteOptions {
                        executed_by: Some(&r.handled_by),
                        cost_usd: Some(cost),
                    };
                    if bt.review_of.is_some() {
                        let (approved, feedback) = parse_review_verdict(&r.reply);
                        board.submit_review(bt.id, &name, approved, feedback.as_deref(), opts)?;
                    } else {
                        board.complete_with(bt.id, &name, &r.reply, opts)?;
                    }
                    meta.lock()
                        .map_err(|_| "orchestrator meta mutex poisoned".to_string())?
                        .insert(
                            bt.id,
                            RunMeta {
                                handled_by: r.handled_by,
                                capability: r.capability,
                                fallback_used: r.fallback_used,
                                elapsed_ms: st_t0.elapsed().as_secs_f64() * 1000.0,
                                attempts: r.attempts,
                            },
                        );
                }
                Err(e) => {
                    board.fail_with(bt.id, &name, &e, CompleteOptions::default())?;
                }
            }
        }
    };

    if workers == 1 {
        worker_loop(0)?;
    } else {
        thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|i| {
                    let worker_loop = &worker_loop;
                    s.spawn(move || worker_loop(i))
                })
                .collect();
            let mut first_err: Option<String> = None;
            for h in handles {
                let r = h
                    .join()
                    .map_err(|_| "board worker thread panicked".to_string())?;
                if let Err(e) = r {
                    first_err.get_or_insert(e);
                }
            }
            first_err.map_or(Ok(()), Err)
        })?;
    }

    let mut meta = meta
        .into_inner()
        .map_err(|_| "orchestrator meta mutex poisoned".to_string())?;
    let tasks = board.group_tasks(&group)?;
    let by_id: HashMap<u64, _> = tasks.into_iter().map(|t| (t.id, t)).collect();

    let mut plan = Vec::with_capacity(nodes.len());
    let mut outcomes = Vec::new();
    let mut failed = Vec::new();
    for (idx, (node, id)) in nodes.iter().zip(&task_ids).enumerate() {
        let bt = by_id
            .get(id)
            .ok_or_else(|| format!("task #{id} vanished from the board"))?;
        plan.push(SubTask {
            id: idx + 1,
            title: bt.title.clone(),
            capability: bt.capability.clone(),
            prompt: node.prompt.clone(),
            preferred_peer: node.preferred_agent.clone(),
        });
        match bt.status {
            TaskStatus::Done => {
                let m = meta.remove(id);
                outcomes.push(SubTaskOutcome {
                    id: idx + 1,
                    title: bt.title.clone(),
                    capability: m
                        .as_ref()
                        .map(|m| m.capability.clone())
                        .unwrap_or_else(|| bt.capability.clone()),
                    handled_by: m
                        .as_ref()
                        .map(|m| m.handled_by.clone())
                        .or_else(|| bt.assignee.clone())
                        .unwrap_or_default(),
                    fallback_used: m.as_ref().is_some_and(|m| m.fallback_used),
                    elapsed_ms: m.as_ref().map_or(0.0, |m| m.elapsed_ms),
                    reply: bt.result.clone().unwrap_or_default(),
                    attempts: m.map(|m| m.attempts).unwrap_or_default(),
                });
            }
            _ => failed.push((
                *id,
                bt.title.clone(),
                bt.error
                    .clone()
                    .unwrap_or_else(|| "not finished".to_string()),
            )),
        }
    }

    let mut final_reply = synthesize_outcomes(&outcomes);
    if !failed.is_empty() {
        let lines: Vec<String> = failed
            .iter()
            .map(|(id, title, err)| format!("- #{id} {title}: {err}"))
            .collect();
        if !final_reply.is_empty() {
            final_reply.push_str("\n\n");
        }
        final_reply.push_str("### Failed subtasks\n");
        final_reply.push_str(&lines.join("\n"));
    }

    Ok(BoardOrchestration {
        group,
        task_ids,
        result: OrchestrationResult {
            task: task_label.to_string(),
            plan,
            outcomes,
            final_reply,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
        },
        failed,
    })
}

/// JSON for a board run: the usual orchestration JSON plus `group`, `task_ids`, `failed`.
pub fn format_board_orchestration_json(run: &BoardOrchestration) -> String {
    let base = format_orchestration_json(&run.result);
    let ids: Vec<String> = run.task_ids.iter().map(u64::to_string).collect();
    let failed: Vec<String> = run
        .failed
        .iter()
        .map(|(id, title, err)| {
            format!(
                "{{\"id\":{id},\"title\":\"{}\",\"error\":\"{}\"}}",
                json_escape(title),
                json_escape(err)
            )
        })
        .collect();
    format!(
        "{{\"group\":\"{}\",\"task_ids\":[{}],\"failed\":[{}],{}",
        json_escape(&run.group),
        ids.join(","),
        failed.join(","),
        &base[1..]
    )
}

/// JSON for a planned board run: adds `plan_mode`, `planner`, `planning_task_id`, and
/// optional `plan_fallback` to [`format_board_orchestration_json`].
pub fn format_planned_board_orchestration_json(
    run: &BoardOrchestration,
    mode: PlanMode,
    planner: &str,
    planning_task_id: Option<u64>,
    fallback_reason: Option<&str>,
) -> String {
    let base = format_board_orchestration_json(run);
    let tid = planning_task_id
        .map(|id| id.to_string())
        .unwrap_or_else(|| "null".to_string());
    let fb = match fallback_reason {
        Some(reason) => format!(",\"plan_fallback\":\"{}\"", json_escape(reason)),
        None => String::new(),
    };
    format!(
        "{{\"plan_mode\":\"{}\",\"planner\":\"{}\",\"planning_task_id\":{}{fb},{}",
        mode.as_str(),
        json_escape(planner),
        tid,
        &base[1..]
    )
}

pub fn format_orchestration_json(res: &OrchestrationResult) -> String {
    let plan_items: Vec<String> = res
        .plan
        .iter()
        .map(|st| {
            let peer_json = match &st.preferred_peer {
                Some(p) => format!("\"{}\"", json_escape(p)),
                None => "null".to_string(),
            };
            format!(
                "{{\"id\":{},\"title\":\"{}\",\"capability\":\"{}\",\"preferred_peer\":{}}}",
                st.id,
                json_escape(&st.title),
                json_escape(&st.capability),
                peer_json
            )
        })
        .collect();

    let outcome_items: Vec<String> = res
        .outcomes
        .iter()
        .map(|o| {
            let attempts: Vec<String> = o
                .attempts
                .iter()
                .map(|a| {
                    format!(
                        "{{\"peer\":\"{}\",\"ok\":{},\"detail\":\"{}\"}}",
                        json_escape(&a.peer),
                        a.ok,
                        json_escape(&a.detail)
                    )
                })
                .collect();
            format!(
                "{{\"id\":{},\"title\":\"{}\",\"capability\":\"{}\",\"handled_by\":\"{}\",\"fallback_used\":{},\"elapsed_ms\":{:.2},\"reply\":\"{}\",\"attempts\":[{}]}}",
                o.id,
                json_escape(&o.title),
                json_escape(&o.capability),
                json_escape(&o.handled_by),
                o.fallback_used,
                o.elapsed_ms,
                json_escape(&o.reply),
                attempts.join(",")
            )
        })
        .collect();

    format!(
        "{{\"task\":\"{}\",\"subtask_count\":{},\"total_ms\":{:.2},\"plan\":[{}],\"outcomes\":[{}],\"final_reply\":\"{}\"}}",
        json_escape(&res.task),
        res.outcomes.len(),
        res.total_ms,
        plan_items.join(","),
        outcome_items.join(","),
        json_escape(&res.final_reply)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::parse_json;

    #[test]
    fn decompose_explicit_and_multi_capability() {
        let explicit = decompose_task(
            "[research] 최신 SIMD 벤치마크 조사 ; [code] @claude Rust 커널 구현",
            4,
        );
        assert_eq!(explicit.len(), 2);
        assert_eq!(explicit[0].capability, "research");
        assert_eq!(explicit[0].preferred_peer, None);
        assert_eq!(explicit[1].capability, "code");
        assert_eq!(explicit[1].preferred_peer.as_deref(), Some("claude"));

        let auto = decompose_task("최신 논문 조사하고 Rust 코드 구현한 뒤 요약해 줘", 4);
        assert_eq!(auto.len(), 3);
        assert_eq!(auto[0].capability, "research");
        assert_eq!(auto[1].capability, "code");
        assert_eq!(auto[2].capability, "general");

        let single = decompose_task("안녕하세요", 4);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].capability, "general");
    }

    #[test]
    fn orchestrate_parallel_local_fallback_and_json() {
        let hub = PeerHub::empty();
        let cfg = OrchestrateConfig::default();
        let res = orchestrate(
            &hub,
            "[research] check docs ; [code] write test",
            "user: prior context",
            &cfg,
            |prompt| Ok(format!("echo:{}", prompt.lines().last().unwrap_or(""))),
        )
        .unwrap();

        assert_eq!(res.outcomes.len(), 2);
        assert_eq!(res.outcomes[0].capability, "research");
        assert_eq!(res.outcomes[1].capability, "code");
        assert_eq!(res.outcomes[0].handled_by, "local-minibrain");
        assert!(res.final_reply.contains("[1/2]"));
        assert!(res.final_reply.contains("[2/2]"));

        let json = format_orchestration_json(&res);
        assert!(parse_json(&json).is_ok(), "invalid JSON: {json}");
    }

    #[test]
    fn board_run_respects_dependencies_and_retries() {
        let hub = PeerHub::empty();
        let board = TaskBoard::in_memory();
        let cfg = BoardOrchestrateConfig {
            max_attempts: 2,
            ..BoardOrchestrateConfig::default()
        };
        let nodes = vec![
            PlanNode {
                title: "facts".into(),
                prompt: "gather facts".into(),
                capability: "research".into(),
                preferred_agent: None,
                deps: vec![],
                needs_review: false,
            },
            PlanNode {
                title: "code".into(),
                prompt: "write code".into(),
                capability: "code".into(),
                preferred_agent: None,
                deps: vec![0],
                needs_review: false,
            },
            PlanNode {
                title: "flaky".into(),
                prompt: "flaky step".into(),
                capability: "general".into(),
                preferred_agent: None,
                deps: vec![],
                needs_review: false,
            },
        ];
        let flaky_calls = std::sync::atomic::AtomicUsize::new(0);
        let run = run_plan_on_board(&hub, &board, "demo", &nodes, "", &cfg, |prompt| {
            if prompt.contains("flaky step") && flaky_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err("transient".to_string());
            }
            if prompt.contains("write code") {
                // The dependent task sees the prerequisite's result.
                assert!(prompt.contains("FACT-42"), "{prompt}");
                return Ok("CODE".to_string());
            }
            if prompt.contains("gather facts") {
                return Ok("FACT-42".to_string());
            }
            Ok("ok".to_string())
        })
        .unwrap();

        assert!(run.failed.is_empty(), "{:?}", run.failed);
        assert_eq!(run.result.outcomes.len(), 3);
        assert_eq!(run.result.outcomes[1].reply, "CODE");
        assert_eq!(flaky_calls.load(Ordering::SeqCst), 2);
        let flaky = board.get(run.task_ids[2]).unwrap().unwrap();
        assert_eq!(flaky.attempts, 2);
        assert!(board.group_finished(&run.group).unwrap());
        assert!(parse_json(&format_board_orchestration_json(&run)).is_ok());
    }

    #[test]
    fn board_run_reports_permanent_failures_and_skips_dependents() {
        let hub = PeerHub::empty();
        let board = TaskBoard::in_memory();
        let cfg = BoardOrchestrateConfig {
            max_attempts: 2,
            base: OrchestrateConfig {
                parallel: false,
                ..OrchestrateConfig::default()
            },
            ..BoardOrchestrateConfig::default()
        };
        let res = orchestrate_on_board(
            &hub,
            &board,
            "[code] always breaks ; [research] fine",
            "",
            &cfg,
            |prompt| {
                if prompt.contains("always breaks") {
                    Err("nope".to_string())
                } else {
                    Ok("fine".to_string())
                }
            },
        )
        .unwrap();
        assert_eq!(res.result.outcomes.len(), 1);
        assert_eq!(res.failed.len(), 1);
        assert!(res.result.final_reply.contains("Failed subtasks"));
        assert_eq!(board.get(res.task_ids[0]).unwrap().unwrap().attempts, 2);
    }

    #[test]
    fn board_run_auto_review_rejects_retries_with_feedback_and_approves() {
        let hub = PeerHub::empty();
        let board = TaskBoard::in_memory();
        let cfg = BoardOrchestrateConfig {
            auto_review: true,
            base: OrchestrateConfig {
                parallel: false,
                ..OrchestrateConfig::default()
            },
            ..BoardOrchestrateConfig::default()
        };
        let nodes = vec![PlanNode {
            title: "impl".into(),
            prompt: "build parser".into(),
            capability: "code".into(),
            preferred_agent: None,
            deps: vec![],
            needs_review: false,
        }];
        let drafts = std::sync::atomic::AtomicUsize::new(0);
        let run = run_plan_on_board(&hub, &board, "review demo", &nodes, "", &cfg, |prompt| {
            if prompt.contains("Review the result of task") {
                if prompt.contains("draft-1") {
                    Ok("REJECT: handle empty input".to_string())
                } else {
                    assert!(prompt.contains("draft-2"), "{prompt}");
                    Ok("APPROVE: looks good".to_string())
                }
            } else {
                let n = drafts.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    assert!(!prompt.contains("handle empty input"), "{prompt}");
                    Ok("draft-1".to_string())
                } else {
                    assert!(prompt.contains("handle empty input"), "{prompt}");
                    Ok("draft-2".to_string())
                }
            }
        })
        .unwrap();

        assert!(run.failed.is_empty(), "{:?}", run.failed);
        assert_eq!(drafts.load(Ordering::SeqCst), 2);
        assert_eq!(run.result.outcomes.len(), 1);
        assert_eq!(run.result.outcomes[0].reply, "draft-2");
        let tasks = board.group_tasks(&run.group).unwrap();
        assert_eq!(tasks.len(), 3);
        assert!(tasks.iter().all(|t| t.status == TaskStatus::Done));

        let sc = board.scorecard().unwrap();
        assert_eq!(sc.get("local-minibrain", "code").unwrap().successes, 2);
        assert_eq!(sc.get("local-minibrain", "review").unwrap().successes, 2);

        let planned_json = format_planned_board_orchestration_json(
            &run,
            PlanMode::Llm,
            "rule-fallback",
            None,
            Some("truncated"),
        );
        let parsed = parse_json(&planned_json).unwrap();
        let obj = parsed.as_obj().unwrap();
        assert_eq!(obj.get("plan_mode").and_then(|v| v.as_str()), Some("llm"));
        assert_eq!(
            obj.get("plan_fallback").and_then(|v| v.as_str()),
            Some("truncated")
        );
    }
}
