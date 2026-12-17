//! LLM-driven DAG task planning (`docs/task-board.md` §7 item 1).
//!
//! Constrains the local GGUF model with [`PLAN_GBNF`] so it emits a JSON array
//! `[{title, prompt, capability, deps: [index], ...}]`, validates the resulting
//! DAG with [`crate::board::validate_plan`], and feeds it directly into
//! [`crate::orchestrator::run_plan_on_board`].
//!
//! Also supports posting the planning step itself as a `capability="planning"`
//! task on a shared [`TaskBoard`] ([`plan_on_board`]) so another agent or peer
//! can produce the plan.

use std::thread;
use std::time::{Duration, Instant};

use crate::board::{
    validate_plan, AgentSpec, CompleteOptions, NewTask, PlanNode, TaskBoard, TaskStatus,
};
use crate::chat::{
    encode_messages_fit, generate_reply_with_grammar, ChatMessage, GenerateConfig, InferenceSession,
};
use crate::cost::estimate_agent_cost_usd;
use crate::distill::strip_think_blocks;
use crate::grammar::Grammar;
use crate::hub::{infer_capability, HandoffPacket, PeerHub};
use crate::model::LlamaModel;
use crate::orchestrator::{
    decompose_task, select_scorecard_peer, subtasks_to_plan, BoardOrchestrateConfig,
};
use crate::server::{parse_json, JsonVal};
use crate::tokenizer::Tokenizer;

/// GBNF grammar matching `[{title, prompt, capability, deps: [index], preferred_agent?}]`.
///
/// Whitespace is capped to at most one character per slot and no trailing whitespace is
/// allowed after `]`, so small local models stop immediately when the array closes.
pub const PLAN_GBNF: &str = r#"
root ::= "[" ws item ("," ws item)* ws "]"
item ::= "{" ws "\"title\"" ws ":" ws text ws "," ws "\"prompt\"" ws ":" ws text ws "," ws "\"capability\"" ws ":" ws cap ws "," ws "\"deps\"" ws ":" ws deps opt-pref ws "}"
opt-pref ::= ("," ws "\"preferred_agent\"" ws ":" ws opt-agent)?
cap ::= "\"code\"" | "\"research\"" | "\"deep-reasoning\"" | "\"general\"" | "\"writing\"" | "\"refactor\"" | "\"planning\""
deps ::= "[" ws (index ("," ws index)*)? ws "]"
index ::= [0-9]
opt-agent ::= "null" | text
text ::= "\"" char+ "\""
char ::= [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" hex hex hex hex)
hex ::= [0-9a-fA-F]
ws ::= [ \t\n]?
"#;

/// How `orchestrate` creates the task DAG before execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanMode {
    /// Deterministic rule-based splitter (`decompose_task`).
    Rule,
    /// Local GGUF model constrained by [`PLAN_GBNF`].
    Llm,
    /// Post a `capability="planning"` task onto the [`TaskBoard`] and execute it
    /// via peers (or local GBNF fallback / external board worker).
    Board,
}

impl PlanMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rule => "rule",
            Self::Llm => "llm",
            Self::Board => "board",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rule" => Ok(Self::Rule),
            "llm" => Ok(Self::Llm),
            "board" => Ok(Self::Board),
            other => Err(format!(
                "invalid --plan-mode {other:?}: expected rule, llm, or board"
            )),
        }
    }
}

/// Output of a successful planning run.
#[derive(Debug, Clone)]
pub struct PlanningResult {
    pub nodes: Vec<PlanNode>,
    pub planner: String,
    pub planning_task_id: Option<u64>,
    pub raw_json: String,
}

/// Outcome of resolving a task plan according to [`PlanMode`] and strictness.
#[derive(Debug, Clone)]
pub struct PlanResolution {
    pub nodes: Vec<PlanNode>,
    pub planner: String,
    pub planning_task_id: Option<u64>,
    /// Present when LLM or board planning failed and fell back to rule-based decomposition.
    pub fallback_reason: Option<String>,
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

/// Build the planning prompt instructing an LLM or external peer to output a JSON DAG array.
pub fn build_plan_prompt(
    task: &str,
    context_summary: &str,
    max_subtasks: usize,
) -> Vec<ChatMessage> {
    let limit = max_subtasks.clamp(1, 8);
    let sys = format!(
        "Decompose the user task into 1 to {limit} ordered subtasks as a JSON array ONLY (no prose, no markdown fences). \
Each element must have: \"title\" (short string), \"prompt\" (clear instruction), \
\"capability\" (one of \"code\", \"research\", \"deep-reasoning\", \"general\", \"writing\", \"refactor\"), \
\"deps\" (array of 0-based indices of prerequisite subtasks in this array). \
Use the same language as the user task."
    );
    let user = if context_summary.trim().is_empty() {
        format!("Task:\n{}", task.trim())
    } else {
        format!(
            "Context:\n{}\n\nTask:\n{}",
            context_summary.trim(),
            task.trim()
        )
    };
    vec![
        ChatMessage {
            role: "system".to_string(),
            content: sys,
        },
        ChatMessage {
            role: "user".to_string(),
            content: user,
        },
    ]
}

/// Extract the outermost JSON array slice, tolerating `<think>` blocks and markdown fences.
pub fn extract_json_array(raw: &str) -> Option<String> {
    let stripped = strip_think_blocks(raw);
    let bytes = stripped.as_bytes();
    let mut start: Option<usize> = None;
    let mut depth = 0_usize;
    let mut in_str = false;
    let mut escaped = false;

    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'[' => {
                if start.is_none() {
                    start = Some(i);
                }
                depth += 1;
            }
            b']' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    if let Some(s) = start {
                        return Some(stripped[s..=i].to_string());
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Subtask capabilities accepted by both [`PLAN_GBNF`] and [`parse_plan_json`].
const ALLOWED_PLAN_CAPABILITIES: &[&str] = &[
    "code",
    "research",
    "deep-reasoning",
    "general",
    "writing",
    "refactor",
    "planning",
];

/// Parse a JSON array into validated [`PlanNode`]s (bounds, self-dep, and cycle checked).
pub fn parse_plan_json(raw: &str, max_subtasks: usize) -> Result<Vec<PlanNode>, String> {
    let limit = max_subtasks.clamp(1, 8);
    let slice = extract_json_array(raw)
        .ok_or_else(|| "no JSON array found in planner output".to_string())?;
    let val = parse_json(&slice).map_err(|e| format!("invalid plan JSON: {e}"))?;
    let Some(items) = val.as_arr() else {
        return Err("plan JSON root must be an array".to_string());
    };
    if items.is_empty() {
        return Err("plan must contain at least one task".to_string());
    }
    if items.len() > limit {
        return Err(format!(
            "plan contains {} tasks, exceeding max_subtasks {limit}",
            items.len()
        ));
    }

    let mut nodes = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let Some(obj) = item.as_obj() else {
            return Err(format!("plan task {idx} must be a JSON object"));
        };
        let prompt = obj
            .get("prompt")
            .and_then(JsonVal::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        if prompt.is_empty() {
            return Err(format!("plan task {idx} has an empty prompt"));
        }
        let title = obj
            .get("title")
            .and_then(JsonVal::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| short_title(&prompt, 48));
        let capability = match obj.get("capability") {
            None | Some(JsonVal::Null) => infer_capability(&prompt).to_string(),
            Some(JsonVal::Str(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    infer_capability(&prompt).to_string()
                } else {
                    let lower = trimmed.to_ascii_lowercase();
                    if !ALLOWED_PLAN_CAPABILITIES.contains(&lower.as_str()) {
                        return Err(format!(
                            "plan task {idx} has unsupported capability {lower:?} (expected one of: {})",
                            ALLOWED_PLAN_CAPABILITIES.join(", ")
                        ));
                    }
                    lower
                }
            }
            Some(_) => {
                return Err(format!(
                    "plan task {idx} 'capability' must be a string or null"
                ));
            }
        };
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
                        "plan task {idx} dependency {num} must be a non-negative integer"
                    ));
                }
                let dep_idx = num as usize;
                if !deps.contains(&dep_idx) {
                    deps.push(dep_idx);
                }
            }
        }
        let needs_review = match obj.get("needs_review") {
            None | Some(JsonVal::Null) => false,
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

/// Generate a validated plan using the local GGUF model constrained by [`PLAN_GBNF`].
pub fn plan_with_local_llm(
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &mut InferenceSession,
    task: &str,
    context_summary: &str,
    cfg: &GenerateConfig,
    max_subtasks: usize,
) -> Result<PlanningResult, String> {
    let grammar = Grammar::parse(PLAN_GBNF)?;
    let msgs = build_plan_prompt(task, context_summary, max_subtasks);
    let prompt_ids = encode_messages_fit(tok, &msgs, cfg.raw_mode, session.state.max_ctx);
    let gen = generate_reply_with_grammar(
        model,
        tok,
        session,
        &prompt_ids,
        cfg,
        Some(&grammar),
        |_| Ok(()),
    )?;
    let nodes = parse_plan_json(&gen.text, max_subtasks)?;
    Ok(PlanningResult {
        nodes,
        planner: format!("local:{}", model.cfg.name),
        planning_task_id: None,
        raw_json: gen.text,
    })
}

/// Post a `capability="planning"` task onto `board` inside `group` and wait for a worker
/// (or this process dispatching through `hub` with `local_planner` fallback) to complete it.
#[allow(clippy::too_many_arguments)]
pub fn plan_on_board<F>(
    hub: &PeerHub,
    board: &TaskBoard,
    group: &str,
    task: &str,
    context_summary: &str,
    preferred_planner: Option<&str>,
    bcfg: &BoardOrchestrateConfig,
    mut local_planner: F,
) -> Result<PlanningResult, String>
where
    F: FnMut() -> Result<String, String>,
{
    let msgs = build_plan_prompt(task, context_summary, bcfg.base.max_subtasks);
    let combined_prompt = format!("{}\n\n{}", msgs[0].content, msgs[1].content);
    let mut nt = NewTask::new(
        &format!("plan: {}", short_title(task, 40)),
        &combined_prompt,
        "planning",
    );
    nt.group = group.to_string();
    nt.preferred_agent = preferred_planner.map(str::to_string);
    nt.max_attempts = 1;
    let plan_id = board.add_task(nt)?;

    let worker_name = format!("{}-planner", bcfg.base.source_agent);
    let me = AgentSpec::new(&worker_name, &["planning"]);
    let poll = Duration::from_millis(bcfg.poll_ms.max(1));
    let deadline =
        (bcfg.timeout_ms > 0).then(|| Instant::now() + Duration::from_millis(bcfg.timeout_ms));
    let mut handled_by: Option<String> = None;

    loop {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(format!(
                "planning task #{plan_id} timed out after {} ms",
                bcfg.timeout_ms
            ));
        }
        if let Some(bt) = board.claim_in_group(&me, group, bcfg.lease_ms)? {
            let mut requested_peer = if preferred_planner.is_some() {
                preferred_planner.map(str::to_string)
            } else {
                select_scorecard_peer(hub, board, "planning")?
            };
            let mut attempt_hub = hub.clone();
            let mut last_invalid: Option<(String, String, f64)> = None;
            loop {
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    let msg = format!(
                        "planning task #{plan_id} timed out after {} ms",
                        bcfg.timeout_ms
                    );
                    board.fail_with(bt.id, &worker_name, &msg, CompleteOptions::default())?;
                    return Err(msg);
                }
                let packet = HandoffPacket {
                    task: bt.prompt.clone(),
                    context_summary: context_summary.to_string(),
                    requested_peer: requested_peer.clone(),
                    target_capability: Some("planning".to_string()),
                    source_agent: bcfg.base.source_agent.clone(),
                };
                // Only invoke the tiny local GBNF planner on the initial attempt (when no peer
                // exists or every peer errored at transport level). Once a peer replies with
                // invalid plan JSON, retry only remaining capable peers so resolve_plan can fall
                // back cleanly to rule-based decomposition instead of accepting tiny-model JSON.
                let dispatch_res = if last_invalid.is_some() {
                    if attempt_hub.select_candidates(&packet).1.is_empty() {
                        Err("no remaining planner peers".to_string())
                    } else {
                        attempt_hub.dispatch_with_fallback(&packet, |_| {
                            Err("all remaining planner peers failed".to_string())
                        })
                    }
                } else {
                    attempt_hub.dispatch_with_fallback(&packet, |_| local_planner())
                };
                match dispatch_res {
                    Ok(res) => {
                        let peer_cfg = hub.peers.iter().find(|p| p.name == res.handled_by);
                        let cost = estimate_agent_cost_usd(peer_cfg, &packet.task, &res.reply);
                        let opts = CompleteOptions {
                            executed_by: Some(&res.handled_by),
                            cost_usd: Some(cost),
                        };
                        match parse_plan_json(&res.reply, bcfg.base.max_subtasks) {
                            Ok(_) => {
                                handled_by = Some(res.handled_by.clone());
                                board.complete_with(bt.id, &worker_name, &res.reply, opts)?;
                                break;
                            }
                            Err(e) => {
                                let msg = format!("invalid plan JSON: {e}");
                                if res.handled_by == "local-minibrain" {
                                    board.fail_with(bt.id, &worker_name, &msg, opts)?;
                                    return Err(msg);
                                }
                                for p in &mut attempt_hub.peers {
                                    if p.name.eq_ignore_ascii_case(&res.handled_by)
                                        || res
                                            .attempts
                                            .iter()
                                            .any(|a| !a.ok && p.name.eq_ignore_ascii_case(&a.peer))
                                    {
                                        p.enabled = false;
                                    }
                                }
                                if requested_peer.as_deref().is_some_and(|rp| {
                                    !attempt_hub
                                        .peers
                                        .iter()
                                        .any(|p| p.enabled && p.name.eq_ignore_ascii_case(rp))
                                }) {
                                    requested_peer = None;
                                }
                                last_invalid = Some((res.handled_by, msg, cost));
                                let _ = board.heartbeat(bt.id, &worker_name, bcfg.lease_ms);
                            }
                        }
                    }
                    Err(e) => {
                        if let Some((bad_peer, bad_msg, bad_cost)) = last_invalid {
                            let opts = CompleteOptions {
                                executed_by: Some(&bad_peer),
                                cost_usd: Some(bad_cost),
                            };
                            let msg = if e == "no remaining planner peers" {
                                bad_msg
                            } else {
                                format!("{bad_msg} ({e})")
                            };
                            board.fail_with(bt.id, &worker_name, &msg, opts)?;
                            return Err(msg);
                        }
                        board.fail_with(bt.id, &worker_name, &e, CompleteOptions::default())?;
                        return Err(e);
                    }
                }
            }
        }
        let bt = board
            .get(plan_id)?
            .ok_or_else(|| format!("planning task #{plan_id} vanished from board"))?;
        match bt.status {
            TaskStatus::Done => {
                let raw = bt.result.unwrap_or_default();
                let nodes = parse_plan_json(&raw, bcfg.base.max_subtasks)?;
                let planner = handled_by
                    .or(bt.assignee)
                    .unwrap_or_else(|| "unknown".to_string());
                return Ok(PlanningResult {
                    nodes,
                    planner,
                    planning_task_id: Some(plan_id),
                    raw_json: raw,
                });
            }
            TaskStatus::Failed => {
                return Err(bt
                    .error
                    .unwrap_or_else(|| format!("planning task #{plan_id} failed")));
            }
            TaskStatus::Pending | TaskStatus::Running => thread::sleep(poll),
        }
    }
}

/// Resolve a validated plan for `task` using `mode`, falling back to rule-based
/// decomposition unless `plan_strict` is set.
#[allow(clippy::too_many_arguments)]
pub fn resolve_plan<F>(
    mode: PlanMode,
    hub: &PeerHub,
    board: &TaskBoard,
    group: &str,
    task: &str,
    context_summary: &str,
    preferred_planner: Option<&str>,
    plan_strict: bool,
    bcfg: &BoardOrchestrateConfig,
    mut local_llm_plan: F,
) -> Result<PlanResolution, String>
where
    F: FnMut() -> Result<PlanningResult, String>,
{
    if task.trim().is_empty() {
        return Err("task must not be empty".to_string());
    }
    let rule_nodes = || {
        let nodes = subtasks_to_plan(&decompose_task(task, bcfg.base.max_subtasks));
        if nodes.is_empty() {
            Err("task must not be empty".to_string())
        } else {
            Ok(nodes)
        }
    };
    let attempt = match mode {
        PlanMode::Rule => {
            return Ok(PlanResolution {
                nodes: rule_nodes()?,
                planner: "rule".to_string(),
                planning_task_id: None,
                fallback_reason: None,
            });
        }
        PlanMode::Llm => local_llm_plan(),
        PlanMode::Board => plan_on_board(
            hub,
            board,
            group,
            task,
            context_summary,
            preferred_planner,
            bcfg,
            || local_llm_plan().map(|r| r.raw_json),
        ),
    };
    match attempt {
        Ok(pr) => Ok(PlanResolution {
            nodes: pr.nodes,
            planner: pr.planner,
            planning_task_id: pr.planning_task_id,
            fallback_reason: None,
        }),
        Err(e) if plan_strict => Err(format!("planning failed: {e}")),
        Err(e) => Ok(PlanResolution {
            nodes: rule_nodes()?,
            planner: "rule-fallback".to_string(),
            planning_task_id: None,
            fallback_reason: Some(e),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orchestrator::run_plan_on_board;

    #[test]
    fn plan_gbnf_compiles_and_matches_valid_plans() {
        let g = Grammar::parse(PLAN_GBNF).unwrap();
        let compact = r#"[{"title":"조사","prompt":"SIMD 벤치마크 조사","capability":"research","deps":[]},{"title":"구현","prompt":"커널 작성","capability":"code","deps":[0],"preferred_agent":"claude"}]"#;
        assert!(g.matches_full(compact));

        let spaced = r#"[{"title": "A", "prompt": "Do A", "capability": "general", "deps": []}]"#;
        assert!(g.matches_full(spaced));

        assert!(!g.matches_full("[]"));
        assert!(!g.matches_full(r#"[{"title":"A","prompt":"B","capability":"bogus","deps":[]}]"#));
        assert!(!g.matches_full(r#"[{"title":"","prompt":"B","capability":"code","deps":[]}]"#));
        assert!(!g.matches_full(r#"[{"title":"A","prompt":"B","capability":"code","deps":[]}] "#));
    }

    #[test]
    fn parse_plan_json_handles_fences_think_and_validation() {
        let raw = "<think>계획 고민 [임시]</think>\n```json\n[\n  {\"title\": \"조사\", \"prompt\": \"[research] 자료 수집\", \"capability\": \"research\", \"deps\": []},\n  {\"prompt\": \"Rust 코드 구현\", \"capability\": \"code\", \"deps\": [0, 0], \"preferred_agent\": \"claude\"}\n]\n```";
        let nodes = parse_plan_json(raw, 4).unwrap();
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].title, "조사");
        assert_eq!(nodes[0].deps, Vec::<usize>::new());
        assert_eq!(nodes[1].title, "Rust 코드 구현");
        assert_eq!(nodes[1].deps, vec![0]);
        assert_eq!(nodes[1].preferred_agent.as_deref(), Some("claude"));

        // Reject cycle, self-dep, out-of-range, and exceeding max_subtasks.
        assert!(parse_plan_json(
            r#"[{"prompt":"a","deps":[1]},{"prompt":"b","deps":[0]}]"#,
            4
        )
        .is_err());
        assert!(parse_plan_json(r#"[{"prompt":"a","deps":[0]}]"#, 4).is_err());
        assert!(parse_plan_json(r#"[{"prompt":"a","deps":[2]}]"#, 4).is_err());
        assert!(
            parse_plan_json(r#"[{"prompt":"a","deps":[]},{"prompt":"b","deps":[]}]"#, 1).is_err()
        );
        assert!(parse_plan_json(r#"[{"prompt":"a","deps":[-1]}]"#, 4).is_err());
        assert!(parse_plan_json("no array here", 4).is_err());
        // Reject unsupported or non-string capability; accept PLAN_GBNF-allowed "planning".
        assert!(
            parse_plan_json(r#"[{"prompt":"a","capability":"testing","deps":[]}]"#, 4).is_err()
        );
        assert!(parse_plan_json(r#"[{"prompt":"a","capability":123,"deps":[]}]"#, 4).is_err());
        let nested =
            parse_plan_json(r#"[{"prompt":"a","capability":"planning","deps":[]}]"#, 4).unwrap();
        assert_eq!(nested[0].capability, "planning");
    }

    #[test]
    fn plan_on_board_posts_planning_task_and_runs_dag() {
        let hub = PeerHub::empty();
        let board = TaskBoard::in_memory();
        let bcfg = BoardOrchestrateConfig {
            group: Some("g-plan".to_string()),
            ..BoardOrchestrateConfig::default()
        };
        let planned = plan_on_board(
            &hub,
            &board,
            "g-plan",
            "조사 후 구현",
            "",
            None,
            &bcfg,
            || {
                Ok(r#"[{"title":"조사","prompt":"step-research","capability":"research","deps":[]},{"title":"구현","prompt":"step-code","capability":"code","deps":[0]}]"#.to_string())
            },
        )
        .unwrap();
        let pid = planned.planning_task_id.unwrap();
        let pt = board.get(pid).unwrap().unwrap();
        assert_eq!(pt.capability, "planning");
        assert_eq!(pt.status, TaskStatus::Done);
        assert_eq!(planned.nodes.len(), 2);

        let run = run_plan_on_board(
            &hub,
            &board,
            "조사 후 구현",
            &planned.nodes,
            "",
            &bcfg,
            |prompt| {
                if prompt.contains("step-code") {
                    assert!(prompt.contains("R-OUT"), "{prompt}");
                    Ok("C-OUT".to_string())
                } else {
                    Ok("R-OUT".to_string())
                }
            },
        )
        .unwrap();
        assert!(run.failed.is_empty());
        assert_eq!(run.result.outcomes.len(), 2);
        assert_eq!(run.result.outcomes[1].reply, "C-OUT");
        let sc = board.scorecard().unwrap();
        assert_eq!(sc.get("local-minibrain", "planning").unwrap().successes, 1);
        assert!(sc.get("minibrain-planner", "planning").is_none());
    }

    #[test]
    fn plan_on_board_marks_planning_task_failed_on_invalid_json() {
        let hub = PeerHub::empty();
        let board = TaskBoard::in_memory();
        let bcfg = BoardOrchestrateConfig::default();
        let err = plan_on_board(&hub, &board, "g-bad", "bad", "", None, &bcfg, || {
            Ok("not json at all".to_string())
        })
        .unwrap_err();
        assert!(err.contains("invalid plan JSON"), "{err}");
        let tasks = board.group_tasks("g-bad").unwrap();
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].status, TaskStatus::Failed);
        let sc = board.scorecard().unwrap();
        assert_eq!(sc.get("local-minibrain", "planning").unwrap().failures, 1);
    }

    #[cfg(unix)]
    #[test]
    fn plan_on_board_prefers_scorecard_winner_and_records_executed_by() {
        let hub = PeerHub::from_json(
            r#"{"peers":[
                {"name":"planner-a","kind":"cli","command":"printf","args":["%s","[{\"prompt\":\"from-a\",\"capability\":\"code\",\"deps\":[]}]"],"prompt_mode":"arg","capabilities":["planning"],"priority":90,"enabled":true},
                {"name":"planner-b","kind":"cli","command":"printf","args":["%s","[{\"prompt\":\"from-b\",\"capability\":\"code\",\"deps\":[]}]"],"prompt_mode":"arg","capabilities":["planning"],"priority":10,"enabled":true}
            ]}"#,
        )
        .unwrap();
        let board = TaskBoard::in_memory();
        let seed_id = board
            .add_task(NewTask::new("seed", "seed", "planning"))
            .unwrap();
        let _ = board
            .claim(&AgentSpec::new("w", &["planning"]), 60_000)
            .unwrap();
        board
            .complete_with(
                seed_id,
                "w",
                "ok",
                CompleteOptions {
                    executed_by: Some("planner-b"),
                    cost_usd: Some(0.0),
                },
            )
            .unwrap();

        let bcfg = BoardOrchestrateConfig::default();
        let planned = plan_on_board(&hub, &board, "g-sc", "task", "", None, &bcfg, || {
            Err("unexpected fallback".to_string())
        })
        .unwrap();
        assert_eq!(planned.planner, "planner-b");
        assert_eq!(planned.nodes[0].prompt, "from-b");
        let sc = board.scorecard().unwrap();
        assert_eq!(sc.get("planner-b", "planning").unwrap().successes, 2);
        assert!(sc
            .get("minibrain-orchestrator-planner", "planning")
            .is_none());
    }

    #[cfg(unix)]
    #[test]
    fn plan_on_board_fails_over_on_invalid_json_without_calling_local_planner() {
        let hub = PeerHub::from_json(
            r#"{"peers":[
                {"name":"bad-planner","kind":"cli","command":"printf","args":["%s","not valid json"],"prompt_mode":"arg","capabilities":["planning"],"priority":90,"enabled":true},
                {"name":"reasoner","kind":"cli","command":"printf","args":["%s","[{\"prompt\":\"from-reasoner\",\"capability\":\"code\",\"deps\":[]}]"],"prompt_mode":"arg","capabilities":["deep-reasoning"],"priority":60,"enabled":true}
            ]}"#,
        )
        .unwrap();
        let board = TaskBoard::in_memory();
        let bcfg = BoardOrchestrateConfig::default();
        let planned = plan_on_board(&hub, &board, "g-fo", "task", "", None, &bcfg, || {
            Err("local planner should not run after peer reply".to_string())
        })
        .unwrap();
        assert_eq!(planned.planner, "reasoner");
        assert_eq!(planned.nodes[0].prompt, "from-reasoner");
        let sc = board.scorecard().unwrap();
        assert_eq!(sc.get("reasoner", "planning").unwrap().successes, 1);

        // When every candidate returns invalid JSON, fail cleanly without calling local_planner.
        let all_bad = PeerHub::from_json(
            r#"{"peers":[
                {"name":"bad-1","kind":"cli","command":"printf","args":["%s","[{\"prompt\":\"x\",\"capability\":\"testing\",\"deps\":[]}]"],"prompt_mode":"arg","capabilities":["planning"],"priority":90,"enabled":true},
                {"name":"bad-2","kind":"cli","command":"printf","args":["%s","still broken"],"prompt_mode":"arg","capabilities":["deep-reasoning"],"priority":60,"enabled":true}
            ]}"#,
        )
        .unwrap();
        let mut local_called = false;
        let err = plan_on_board(
            &all_bad,
            &board,
            "g-allbad",
            "task",
            "",
            None,
            &bcfg,
            || {
                local_called = true;
                Ok(r#"[{"prompt":"tiny","capability":"code","deps":[]}]"#.to_string())
            },
        )
        .unwrap_err();
        assert!(!local_called);
        assert!(err.contains("invalid plan JSON"), "{err}");
        let tasks = board.group_tasks("g-allbad").unwrap();
        assert_eq!(tasks[0].status, TaskStatus::Failed);
        let sc2 = board.scorecard().unwrap();
        assert_eq!(sc2.get("bad-2", "planning").unwrap().failures, 1);
    }

    #[test]
    fn parse_plan_json_parses_needs_review_flag() {
        let nodes = parse_plan_json(
            r#"[{"prompt":"a","deps":[]},{"prompt":"b","deps":[0],"needs_review":true},{"prompt":"c","deps":[],"needs_review":null}]"#,
            4,
        )
        .unwrap();
        assert!(!nodes[0].needs_review);
        assert!(nodes[1].needs_review);
        assert!(!nodes[2].needs_review);
        assert!(parse_plan_json(r#"[{"prompt":"a","needs_review":"yes"}]"#, 4).is_err());
    }
}
