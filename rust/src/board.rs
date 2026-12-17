//! Shared task board: a persistent, dependency-aware work queue that many agents pull from.
//!
//! Instead of splitting a request once and fanning it out, the orchestrator writes a task
//! graph to the board and agents (threads in this process, other `minibrain-rs` processes,
//! or external tools via the CLI / MCP) repeatedly *claim* whatever work they can do:
//!
//! * a task is claimable when it is `pending`, every dependency is `done`, and the agent's
//!   capabilities cover the task's capability;
//! * a claim is a time-limited lease: if the agent dies, the lease expires and the next
//!   claim hands the task to another agent;
//! * a failed attempt is retried until `max_attempts`, after which the task and every task
//!   that depends on it are marked `failed`.
//!
//! Storage is zero-dependency: either in memory, or a single JSON file guarded by an
//! exclusive lock file (`<board>.lock`, created with `create_new`) and replaced atomically
//! (write temp file, `fsync`, `rename`). Every mutation is read-modify-write under that lock,
//! so claims are atomic across threads *and* processes. See `docs/task-board.md`.

use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::cost::AgentScorecard;
use crate::distill::strip_think_blocks;
use crate::server::{json_escape, parse_json, JsonVal};

/// On-disk format version written to the board file (v1 files remain readable).
pub const BOARD_FORMAT_VERSION: u32 = 2;
/// Maximum number of auto-spawned review tasks for a single task before stopping.
pub const MAX_AUTO_REVIEW_ROUNDS: usize = 3;
/// Default claim lease (10 minutes): long enough for a slow peer reply.
pub const DEFAULT_LEASE_MS: u64 = 10 * 60 * 1000;
/// Default number of attempts before a task is marked `failed`.
pub const DEFAULT_MAX_ATTEMPTS: u32 = 3;
/// Error prefix used for tasks failed because a dependency failed (lets `requeue` undo them).
pub const DEPENDENCY_FAILED_PREFIX: &str = "dependency #";
/// Max characters of each dependency result forwarded into a dependent task's prompt.
pub const MAX_DEP_RESULT_CHARS: usize = 4000;

/// Current wall-clock time in milliseconds since the Unix epoch.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskStatus {
    Pending,
    Running,
    Done,
    Failed,
}

impl TaskStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pending" => Ok(Self::Pending),
            "running" => Ok(Self::Running),
            "done" => Ok(Self::Done),
            "failed" => Ok(Self::Failed),
            other => Err(format!(
                "unknown task status {other:?} (expected pending, running, done, or failed)"
            )),
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Failed)
    }
}

/// One unit of work on the board.
#[derive(Debug, Clone, PartialEq)]
pub struct BoardTask {
    pub id: u64,
    /// Free-form grouping key (e.g. one orchestration run). Empty when unused.
    pub group: String,
    pub title: String,
    pub prompt: String,
    /// Capability tag (`code`, `research`, `deep-reasoning`, `general`, `review`, ...).
    pub capability: String,
    /// Soft preference: this agent is served the task first, others may still take it.
    pub preferred_agent: Option<String>,
    /// Ids of tasks that must be `done` before this one can be claimed.
    pub deps: Vec<u64>,
    pub status: TaskStatus,
    /// Agent holding the lease (running) or the agent that finished it (done / failed).
    pub assignee: Option<String>,
    /// Lease expiry in epoch ms while `running`, 0 otherwise.
    pub lease_until_ms: u64,
    /// Epoch ms when the current attempt was claimed, 0 when not running / unknown (v1).
    pub started_ms: u64,
    /// Number of claims so far (each claim is one attempt).
    pub attempts: u32,
    pub max_attempts: u32,
    /// When true, completing this task auto-creates a `capability="review"` follow-up task.
    pub needs_review: bool,
    /// For a review task, the id of the original task it reviews.
    pub review_of: Option<u64>,
    /// Feedback attached when requeuing (prepended to the next attempt's prompt).
    pub feedback: Option<String>,
    /// Optional estimated or actual USD cost recorded for the last completed/failed attempt.
    pub cost_usd: Option<f64>,
    pub result: Option<String>,
    pub error: Option<String>,
    pub created_ms: u64,
    pub updated_ms: u64,
}

/// Input for [`TaskBoard::add_task`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewTask {
    pub group: String,
    pub title: String,
    pub prompt: String,
    pub capability: String,
    pub preferred_agent: Option<String>,
    pub deps: Vec<u64>,
    pub max_attempts: u32,
    pub needs_review: bool,
}

impl NewTask {
    pub fn new(title: &str, prompt: &str, capability: &str) -> Self {
        Self {
            group: String::new(),
            title: title.to_string(),
            prompt: prompt.to_string(),
            capability: capability.to_string(),
            preferred_agent: None,
            deps: Vec::new(),
            max_attempts: DEFAULT_MAX_ATTEMPTS,
            needs_review: false,
        }
    }
}

/// One node of a task graph added in a single batch with [`TaskBoard::add_plan`].
/// `deps` are indices into the same plan, so a planner (deterministic splitter today,
/// an LLM emitting a JSON DAG later) never needs to know board ids in advance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanNode {
    pub title: String,
    pub prompt: String,
    pub capability: String,
    pub preferred_agent: Option<String>,
    pub deps: Vec<usize>,
    pub needs_review: bool,
}

/// Optional scorecard metadata supplied when finishing or failing a task.
#[derive(Debug, Clone, Default)]
pub struct CompleteOptions<'a> {
    /// Executor credited in the scorecard (defaults to the lease-holding `agent`).
    pub executed_by: Option<&'a str>,
    /// Estimated or actual USD cost for the attempt.
    pub cost_usd: Option<f64>,
}

/// What happened after [`TaskBoard::complete_with`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompleteOutcome {
    /// Id of the auto-created `capability="review"` task, if any.
    pub review_task_id: Option<u64>,
}

/// What happened after [`TaskBoard::submit_review`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReviewOutcome {
    pub review_task_id: u64,
    pub target_task_id: u64,
    pub approved: bool,
    /// Ids requeued because the review rejected the target task.
    pub requeued: Vec<u64>,
}

/// Who is asking for work, and what they can do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentSpec {
    pub name: String,
    /// Empty or containing `all` means "any capability".
    pub capabilities: Vec<String>,
}

impl AgentSpec {
    pub fn new(name: &str, capabilities: &[&str]) -> Self {
        Self {
            name: name.to_string(),
            capabilities: capabilities.iter().map(|c| c.to_string()).collect(),
        }
    }

    pub fn can_handle(&self, capability: &str) -> bool {
        self.capabilities.is_empty()
            || self.capabilities.iter().any(|c| {
                c.eq_ignore_ascii_case("all") || c.trim().eq_ignore_ascii_case(capability.trim())
            })
    }
}

/// What happened after [`TaskBoard::fail`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FailOutcome {
    /// Back to `pending`; another claim will retry it.
    Retrying { attempts: u32, max_attempts: u32 },
    /// Attempts exhausted. `cascaded` lists dependents that were failed with it.
    Failed { cascaded: Vec<u64> },
}

/// Task counts by state. `ready` is the subset of `pending` whose dependencies are done.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoardCounts {
    pub pending: usize,
    pub ready: usize,
    pub running: usize,
    pub done: usize,
    pub failed: usize,
}

impl BoardCounts {
    pub fn total(&self) -> usize {
        self.pending + self.running + self.done + self.failed
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
struct BoardState {
    next_id: u64,
    tasks: Vec<BoardTask>, // kept sorted by id
    scorecard: AgentScorecard,
}

impl BoardState {
    fn index_of(&self, id: u64) -> Option<usize> {
        self.tasks.binary_search_by_key(&id, |t| t.id).ok()
    }

    fn task_mut(&mut self, id: u64) -> Result<&mut BoardTask, String> {
        let idx = self
            .index_of(id)
            .ok_or_else(|| format!("no task #{id} on the board"))?;
        Ok(&mut self.tasks[idx])
    }

    fn status_of(&self, id: u64) -> Option<TaskStatus> {
        self.index_of(id).map(|i| self.tasks[i].status)
    }

    fn deps_done(&self, task: &BoardTask) -> bool {
        task.deps
            .iter()
            .all(|d| self.status_of(*d) == Some(TaskStatus::Done))
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id.max(1);
        self.next_id = id + 1;
        id
    }

    /// Return expired leases to the queue (or fail them when attempts are exhausted).
    fn reap_expired(&mut self, now: u64) -> Vec<u64> {
        let mut newly_failed = Vec::new();
        let mut expired_records: Vec<(String, String, u64)> = Vec::new();
        for t in &mut self.tasks {
            if t.status == TaskStatus::Running && t.lease_until_ms <= now {
                let prev = t.assignee.take().unwrap_or_default();
                let elapsed = if t.started_ms > 0 {
                    now.saturating_sub(t.started_ms)
                } else {
                    0
                };
                if !prev.is_empty() {
                    expired_records.push((prev.clone(), t.capability.clone(), elapsed));
                }
                t.lease_until_ms = 0;
                t.started_ms = 0;
                t.updated_ms = now;
                if t.attempts >= t.max_attempts {
                    t.status = TaskStatus::Failed;
                    t.error = Some(format!(
                        "lease expired (agent {prev}) after {} attempts",
                        t.attempts
                    ));
                    newly_failed.push(t.id);
                } else {
                    t.status = TaskStatus::Pending;
                    t.error = Some(format!("lease expired (agent {prev}); requeued"));
                }
            }
        }
        for (agent, cap, elapsed) in expired_records {
            self.scorecard
                .record(&agent, &cap, false, elapsed, 0.0, now);
        }
        if !newly_failed.is_empty() {
            self.cascade_failures(now);
        }
        newly_failed
    }

    fn requeue_inner(
        &mut self,
        id: u64,
        feedback: Option<&str>,
        now: u64,
    ) -> Result<Vec<u64>, String> {
        let initial_status = self.task_mut(id)?.status;
        if !matches!(initial_status, TaskStatus::Failed | TaskStatus::Done) {
            return Err(format!(
                "task #{id} is {}, only failed or done tasks can be requeued",
                initial_status.as_str()
            ));
        }
        let mut revived: Vec<u64> = vec![id];
        if initial_status == TaskStatus::Failed {
            let mut queue = vec![id];
            while let Some(cur) = queue.pop() {
                for dep_t in &self.tasks {
                    let cascaded_from_cur = dep_t.status == TaskStatus::Failed
                        && dep_t.deps.contains(&cur)
                        && dep_t
                            .error
                            .as_deref()
                            .is_some_and(|e| e.starts_with(DEPENDENCY_FAILED_PREFIX));
                    if cascaded_from_cur && !revived.contains(&dep_t.id) {
                        revived.push(dep_t.id);
                        queue.push(dep_t.id);
                    }
                }
            }
        }
        let clean_fb = feedback
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        for rid in &revived {
            let t = self.task_mut(*rid)?;
            t.status = TaskStatus::Pending;
            t.assignee = None;
            t.lease_until_ms = 0;
            t.started_ms = 0;
            t.attempts = 0;
            t.error = None;
            t.result = None;
            if *rid == id {
                t.feedback = clean_fb.clone();
            }
            t.updated_ms = now;
        }
        self.cascade_failures(now);
        revived.sort_unstable();
        Ok(revived)
    }

    /// Fail every pending task that depends (transitively) on a failed task.
    fn cascade_failures(&mut self, now: u64) -> Vec<u64> {
        let mut cascaded = Vec::new();
        loop {
            let failed: HashSet<u64> = self
                .tasks
                .iter()
                .filter(|t| t.status == TaskStatus::Failed)
                .map(|t| t.id)
                .collect();
            let mut changed = false;
            for t in &mut self.tasks {
                if t.status != TaskStatus::Pending {
                    continue;
                }
                if let Some(bad) = t.deps.iter().find(|d| failed.contains(d)) {
                    t.status = TaskStatus::Failed;
                    t.error = Some(format!("{DEPENDENCY_FAILED_PREFIX}{bad} failed"));
                    t.updated_ms = now;
                    cascaded.push(t.id);
                    changed = true;
                }
            }
            if !changed {
                return cascaded;
            }
        }
    }

    fn insert(&mut self, t: BoardTask) {
        match self.tasks.binary_search_by_key(&t.id, |x| x.id) {
            Ok(i) => self.tasks[i] = t,
            Err(i) => self.tasks.insert(i, t),
        }
    }
}

enum Backing {
    Memory,
    File { path: PathBuf, lock_path: PathBuf },
}

/// A persistent (file-backed) or in-memory shared task board.
///
/// All methods take `&self` and are safe to call from many threads; file-backed boards are
/// also safe across processes that open the same path.
pub struct TaskBoard {
    backing: Backing,
    state: Mutex<BoardState>,
    lock_timeout: Duration,
    stale_lock_after: Duration,
}

impl std::fmt::Debug for TaskBoard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.backing {
            Backing::Memory => f.write_str("TaskBoard(memory)"),
            Backing::File { path, .. } => write!(f, "TaskBoard({})", path.display()),
        }
    }
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Exclusive cross-process lock: a `<board>.lock` file created with `create_new`.
struct FileLock {
    path: PathBuf,
}

impl FileLock {
    fn acquire(path: &Path, timeout: Duration, stale_after: Duration) -> Result<Self, String> {
        let start = Instant::now();
        let mut backoff_ms = 1u64;
        loop {
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(mut f) => {
                    let _ = writeln!(f, "{} {}", std::process::id(), now_ms());
                    return Ok(Self {
                        path: path.to_path_buf(),
                    });
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                    if lock_is_stale(path, stale_after) {
                        break_stale_lock(path, stale_after);
                        continue;
                    }
                    if start.elapsed() >= timeout {
                        return Err(format!(
                            "timed out after {:?} waiting for board lock {}",
                            timeout,
                            path.display()
                        ));
                    }
                    thread::sleep(Duration::from_millis(backoff_ms));
                    backoff_ms = (backoff_ms * 2).min(20);
                }
                #[cfg(windows)]
                Err(e) if e.kind() == ErrorKind::PermissionDenied && start.elapsed() < timeout => {
                    // On Windows, `create_new` on a concurrently unlinked lock file transiently
                    // returns ERROR_ACCESS_DENIED (os error 5 / STATUS_DELETE_PENDING).
                    thread::sleep(Duration::from_millis(backoff_ms));
                    backoff_ms = (backoff_ms * 2).min(20);
                }
                Err(e) => return Err(format!("cannot create board lock {}: {e}", path.display())),
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn lock_is_stale(path: &Path, stale_after: Duration) -> bool {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|m| m.elapsed().ok())
        .map(|age| age > stale_after)
        .unwrap_or(false)
}

/// Remove a lock left behind by a crashed process. The lock is first renamed to a unique
/// name (only one breaker can win that rename); if what we grabbed turns out to be fresh
/// (another process re-created it in between), it is put back with `hard_link`, which never
/// overwrites a lock someone else holds.
fn break_stale_lock(path: &Path, stale_after: Duration) {
    let grave = path.with_extension(format!(
        "lock.stale.{}.{}",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    if fs::rename(path, &grave).is_err() {
        return;
    }
    if !lock_is_stale(&grave, stale_after) {
        let _ = fs::hard_link(&grave, path);
    }
    let _ = fs::remove_file(&grave);
}

impl TaskBoard {
    /// A board that lives only in this process.
    pub fn in_memory() -> Self {
        Self {
            backing: Backing::Memory,
            state: Mutex::new(BoardState {
                next_id: 1,
                tasks: Vec::new(),
                scorecard: AgentScorecard::default(),
            }),
            lock_timeout: Duration::from_secs(10),
            stale_lock_after: Duration::from_secs(30),
        }
    }

    /// Open (or lazily create) a JSON board file shared by every process that opens `path`.
    pub fn open(path: &Path) -> Result<Self, String> {
        let lock_path = {
            let mut os = path.as_os_str().to_os_string();
            os.push(".lock");
            PathBuf::from(os)
        };
        let board = Self {
            backing: Backing::File {
                path: path.to_path_buf(),
                lock_path,
            },
            state: Mutex::new(BoardState::default()),
            lock_timeout: Duration::from_secs(10),
            stale_lock_after: Duration::from_secs(30),
        };
        // Validate an existing file early so a corrupt board is reported at open time.
        board.load()?;
        Ok(board)
    }

    /// Override how long to wait for the file lock and when a lock counts as abandoned.
    pub fn with_lock_timing(mut self, timeout: Duration, stale_after: Duration) -> Self {
        self.lock_timeout = timeout;
        self.stale_lock_after = stale_after;
        self
    }

    pub fn path(&self) -> Option<&Path> {
        match &self.backing {
            Backing::Memory => None,
            Backing::File { path, .. } => Some(path),
        }
    }

    fn load(&self) -> Result<BoardState, String> {
        match &self.backing {
            Backing::Memory => Ok(self
                .state
                .lock()
                .map_err(|_| "board mutex poisoned".to_string())?
                .clone()),
            Backing::File { path, .. } => match fs::read_to_string(path) {
                Ok(text) if text.trim().is_empty() => Ok(BoardState {
                    next_id: 1,
                    tasks: Vec::new(),
                    scorecard: AgentScorecard::default(),
                }),
                Ok(text) => parse_board_json(&text)
                    .map_err(|e| format!("invalid board file {}: {e}", path.display())),
                Err(e) if e.kind() == ErrorKind::NotFound => Ok(BoardState {
                    next_id: 1,
                    tasks: Vec::new(),
                    scorecard: AgentScorecard::default(),
                }),
                Err(e) => Err(format!("cannot read board {}: {e}", path.display())),
            },
        }
    }

    /// Run `f` on the current state. When `f` succeeds and `mutate` is set, the new state is
    /// persisted. File boards hold the cross-process lock for the whole read-modify-write.
    fn with_state<R>(
        &self,
        mutate: bool,
        f: impl FnOnce(&mut BoardState) -> Result<R, String>,
    ) -> Result<R, String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "board mutex poisoned".to_string())?;
        match &self.backing {
            Backing::Memory => {
                if mutate {
                    let mut next = guard.clone();
                    let out = f(&mut next)?;
                    *guard = next;
                    Ok(out)
                } else {
                    let mut snapshot = guard.clone();
                    f(&mut snapshot)
                }
            }
            Backing::File { path, lock_path } => {
                if !mutate {
                    drop(guard);
                    let mut snapshot = self.load()?;
                    return f(&mut snapshot);
                }
                let _lock = FileLock::acquire(lock_path, self.lock_timeout, self.stale_lock_after)?;
                let mut st = self.load()?;
                let out = f(&mut st)?;
                write_atomic(path, &board_to_json(&st))?;
                *guard = st;
                Ok(out)
            }
        }
    }

    // ----- writes -------------------------------------------------------------------------

    pub fn add_task(&self, task: NewTask) -> Result<u64, String> {
        self.add_task_at(task, now_ms())
    }

    pub fn add_task_at(&self, task: NewTask, now: u64) -> Result<u64, String> {
        if task.prompt.trim().is_empty() {
            return Err("task prompt must not be empty".to_string());
        }
        self.with_state(true, |st| {
            for d in &task.deps {
                if st.index_of(*d).is_none() {
                    return Err(format!("dependency #{d} does not exist"));
                }
            }
            let id = st.alloc_id();
            let mut deps = task.deps.clone();
            deps.sort_unstable();
            deps.dedup();
            st.insert(BoardTask {
                id,
                group: task.group.clone(),
                title: non_empty_title(&task.title, &task.prompt),
                prompt: task.prompt.clone(),
                capability: normalize_capability(&task.capability),
                preferred_agent: task
                    .preferred_agent
                    .clone()
                    .filter(|s| !s.trim().is_empty()),
                deps,
                status: TaskStatus::Pending,
                assignee: None,
                lease_until_ms: 0,
                started_ms: 0,
                attempts: 0,
                max_attempts: task.max_attempts.max(1),
                needs_review: task.needs_review,
                review_of: None,
                feedback: None,
                cost_usd: None,
                result: None,
                error: None,
                created_ms: now,
                updated_ms: now,
            });
            st.cascade_failures(now);
            Ok(id)
        })
    }

    /// Add a whole task graph atomically. Returns board ids in plan order.
    pub fn add_plan(
        &self,
        group: &str,
        nodes: &[PlanNode],
        max_attempts: u32,
    ) -> Result<Vec<u64>, String> {
        self.add_plan_at(group, nodes, max_attempts, now_ms())
    }

    pub fn add_plan_at(
        &self,
        group: &str,
        nodes: &[PlanNode],
        max_attempts: u32,
        now: u64,
    ) -> Result<Vec<u64>, String> {
        validate_plan(nodes)?;
        self.with_state(true, |st| {
            let ids: Vec<u64> = nodes.iter().map(|_| st.alloc_id()).collect();
            for (i, n) in nodes.iter().enumerate() {
                let mut deps: Vec<u64> = n.deps.iter().map(|d| ids[*d]).collect();
                deps.sort_unstable();
                deps.dedup();
                st.insert(BoardTask {
                    id: ids[i],
                    group: group.to_string(),
                    title: non_empty_title(&n.title, &n.prompt),
                    prompt: n.prompt.clone(),
                    capability: normalize_capability(&n.capability),
                    preferred_agent: n.preferred_agent.clone().filter(|s| !s.trim().is_empty()),
                    deps,
                    status: TaskStatus::Pending,
                    assignee: None,
                    lease_until_ms: 0,
                    started_ms: 0,
                    attempts: 0,
                    max_attempts: max_attempts.max(1),
                    needs_review: n.needs_review,
                    review_of: None,
                    feedback: None,
                    cost_usd: None,
                    result: None,
                    error: None,
                    created_ms: now,
                    updated_ms: now,
                });
            }
            Ok(ids)
        })
    }

    /// Atomically claim the best ready task for `agent` (any group).
    pub fn claim(&self, agent: &AgentSpec, lease_ms: u64) -> Result<Option<BoardTask>, String> {
        self.claim_at(agent, None, lease_ms, now_ms())
    }

    /// Atomically claim the best ready task for `agent` within `group`.
    pub fn claim_in_group(
        &self,
        agent: &AgentSpec,
        group: &str,
        lease_ms: u64,
    ) -> Result<Option<BoardTask>, String> {
        self.claim_at(agent, Some(group), lease_ms, now_ms())
    }

    /// Claim with an explicit clock. Expired leases are reclaimed first; among ready tasks,
    /// `preferred_agent` matching `agent` wins first, then the highest scorecard score for
    /// `(agent, task.capability)`, then the oldest (lowest id).
    pub fn claim_at(
        &self,
        agent: &AgentSpec,
        group: Option<&str>,
        lease_ms: u64,
        now: u64,
    ) -> Result<Option<BoardTask>, String> {
        if agent.name.trim().is_empty() {
            return Err("agent name must not be empty".to_string());
        }
        self.with_state(true, |st| {
            st.reap_expired(now);
            let mut best: Option<(u8, u32, u64, usize)> = None;
            for (idx, t) in st.tasks.iter().enumerate() {
                if t.status != TaskStatus::Pending
                    || group.is_some_and(|g| t.group != g)
                    || !agent.can_handle(&t.capability)
                    || !st.deps_done(t)
                {
                    continue;
                }
                let rank = match &t.preferred_agent {
                    Some(p) if p.eq_ignore_ascii_case(&agent.name) => 0,
                    _ => 1,
                };
                let q =
                    (st.scorecard.score(&agent.name, &t.capability) * 1_000_000.0).round() as u32;
                let inv_score = u32::MAX - q;
                let key = (rank, inv_score, t.id, idx);
                if best.is_none_or(|b| (key.0, key.1, key.2) < (b.0, b.1, b.2)) {
                    best = Some(key);
                }
            }
            let Some((_, _, _, idx)) = best else {
                return Ok(None);
            };
            let t = &mut st.tasks[idx];
            t.status = TaskStatus::Running;
            t.assignee = Some(agent.name.clone());
            t.lease_until_ms = now.saturating_add(lease_ms.max(1));
            t.started_ms = now;
            t.attempts += 1;
            t.updated_ms = now;
            Ok(Some(t.clone()))
        })
    }

    /// Atomically claim one specific task by id (used by targeted review/UI actions).
    pub fn claim_by_id(&self, id: u64, agent: &str, lease_ms: u64) -> Result<BoardTask, String> {
        self.claim_by_id_at(id, agent, lease_ms, now_ms())
    }

    /// Like [`TaskBoard::claim_by_id`], with an explicit clock. Reaps expired leases first.
    /// Returns a `lease lost` error if another agent currently holds a live lease on `id`.
    pub fn claim_by_id_at(
        &self,
        id: u64,
        agent: &str,
        lease_ms: u64,
        now: u64,
    ) -> Result<BoardTask, String> {
        if agent.trim().is_empty() {
            return Err("agent name must not be empty".to_string());
        }
        self.with_state(true, |st| {
            st.reap_expired(now);
            let idx = st
                .index_of(id)
                .ok_or_else(|| format!("no task #{id} on the board"))?;
            let status = st.tasks[idx].status;
            let assignee = st.tasks[idx].assignee.clone();
            match status {
                TaskStatus::Pending => {
                    if !st.deps_done(&st.tasks[idx]) {
                        return Err(format!("task #{id} has unfinished dependencies"));
                    }
                    let t = &mut st.tasks[idx];
                    t.status = TaskStatus::Running;
                    t.assignee = Some(agent.to_string());
                    t.lease_until_ms = now.saturating_add(lease_ms.max(1));
                    t.started_ms = now;
                    t.attempts += 1;
                    t.updated_ms = now;
                    Ok(t.clone())
                }
                TaskStatus::Running if assignee.as_deref() == Some(agent) => {
                    let t = &mut st.tasks[idx];
                    t.lease_until_ms = now.saturating_add(lease_ms.max(1));
                    t.updated_ms = now;
                    Ok(t.clone())
                }
                TaskStatus::Running => Err(format!(
                    "lease lost: task #{id} is running (leased to {})",
                    assignee.as_deref().unwrap_or("nobody")
                )),
                other => Err(format!("task #{id} is {}, not pending", other.as_str())),
            }
        })
    }

    /// Extend the lease of a task this agent is still running.
    pub fn heartbeat(&self, id: u64, agent: &str, lease_ms: u64) -> Result<u64, String> {
        self.heartbeat_at(id, agent, lease_ms, now_ms())
    }

    pub fn heartbeat_at(
        &self,
        id: u64,
        agent: &str,
        lease_ms: u64,
        now: u64,
    ) -> Result<u64, String> {
        self.with_state(true, |st| {
            let t = owned_running(st, id, agent)?;
            t.lease_until_ms = now.saturating_add(lease_ms.max(1));
            t.updated_ms = now;
            Ok(t.lease_until_ms)
        })
    }

    /// Record a successful result. Fails if the agent no longer holds the lease.
    pub fn complete(&self, id: u64, agent: &str, result: &str) -> Result<(), String> {
        self.complete_with_at(id, agent, result, CompleteOptions::default(), now_ms())
            .map(|_| ())
    }

    pub fn complete_at(&self, id: u64, agent: &str, result: &str, now: u64) -> Result<(), String> {
        self.complete_with_at(id, agent, result, CompleteOptions::default(), now)
            .map(|_| ())
    }

    /// Record a successful result with scorecard metadata and optional auto-review spawning.
    pub fn complete_with(
        &self,
        id: u64,
        agent: &str,
        result: &str,
        opts: CompleteOptions<'_>,
    ) -> Result<CompleteOutcome, String> {
        self.complete_with_at(id, agent, result, opts, now_ms())
    }

    pub fn complete_with_at(
        &self,
        id: u64,
        agent: &str,
        result: &str,
        opts: CompleteOptions<'_>,
        now: u64,
    ) -> Result<CompleteOutcome, String> {
        self.with_state(true, |st| {
            let cost = opts.cost_usd.filter(|c| c.is_finite() && *c >= 0.0);
            let (cap, elapsed, spawn_info) = {
                let t = owned_running(st, id, agent)?;
                let elapsed = if t.started_ms > 0 {
                    now.saturating_sub(t.started_ms)
                } else {
                    0
                };
                t.status = TaskStatus::Done;
                t.lease_until_ms = 0;
                t.started_ms = 0;
                t.result = Some(result.to_string());
                t.error = None;
                t.cost_usd = cost;
                t.updated_ms = now;
                let spawn = if t.needs_review && t.capability != "review" {
                    Some((t.group.clone(), t.title.clone(), t.prompt.clone()))
                } else {
                    None
                };
                (t.capability.clone(), elapsed, spawn)
            };
            let credit = opts
                .executed_by
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(agent);
            st.scorecard
                .record(credit, &cap, true, elapsed, cost.unwrap_or(0.0), now);
            let review_task_id = if let Some((group, orig_title, orig_prompt)) = spawn_info {
                let existing = st.tasks.iter().filter(|x| x.review_of == Some(id)).count();
                if existing < MAX_AUTO_REVIEW_ROUNDS {
                    let rid = st.alloc_id();
                    st.insert(BoardTask {
                        id: rid,
                        group,
                        title: format!("review: {orig_title}"),
                        prompt: build_review_prompt(id, &orig_title, &orig_prompt),
                        capability: "review".to_string(),
                        preferred_agent: None,
                        deps: vec![id],
                        status: TaskStatus::Pending,
                        assignee: None,
                        lease_until_ms: 0,
                        started_ms: 0,
                        attempts: 0,
                        max_attempts: DEFAULT_MAX_ATTEMPTS,
                        needs_review: false,
                        review_of: Some(id),
                        feedback: None,
                        cost_usd: None,
                        result: None,
                        error: None,
                        created_ms: now,
                        updated_ms: now,
                    });
                    Some(rid)
                } else {
                    None
                }
            } else {
                None
            };
            Ok(CompleteOutcome { review_task_id })
        })
    }

    /// Record a failed attempt: requeue while attempts remain, otherwise fail the task and
    /// every task that depends on it.
    pub fn fail(&self, id: u64, agent: &str, error: &str) -> Result<FailOutcome, String> {
        self.fail_with_at(id, agent, error, CompleteOptions::default(), now_ms())
    }

    pub fn fail_at(
        &self,
        id: u64,
        agent: &str,
        error: &str,
        now: u64,
    ) -> Result<FailOutcome, String> {
        self.fail_with_at(id, agent, error, CompleteOptions::default(), now)
    }

    pub fn fail_with(
        &self,
        id: u64,
        agent: &str,
        error: &str,
        opts: CompleteOptions<'_>,
    ) -> Result<FailOutcome, String> {
        self.fail_with_at(id, agent, error, opts, now_ms())
    }

    pub fn fail_with_at(
        &self,
        id: u64,
        agent: &str,
        error: &str,
        opts: CompleteOptions<'_>,
        now: u64,
    ) -> Result<FailOutcome, String> {
        self.with_state(true, |st| {
            let cost = opts.cost_usd.filter(|c| c.is_finite() && *c >= 0.0);
            let (cap, elapsed, outcome) = {
                let t = owned_running(st, id, agent)?;
                let elapsed = if t.started_ms > 0 {
                    now.saturating_sub(t.started_ms)
                } else {
                    0
                };
                t.lease_until_ms = 0;
                t.started_ms = 0;
                t.error = Some(error.to_string());
                t.cost_usd = cost;
                t.updated_ms = now;
                let cap = t.capability.clone();
                if t.attempts < t.max_attempts {
                    t.status = TaskStatus::Pending;
                    t.assignee = None;
                    (
                        cap,
                        elapsed,
                        Some(FailOutcome::Retrying {
                            attempts: t.attempts,
                            max_attempts: t.max_attempts,
                        }),
                    )
                } else {
                    t.status = TaskStatus::Failed;
                    (cap, elapsed, None)
                }
            };
            let credit = opts
                .executed_by
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(agent);
            st.scorecard
                .record(credit, &cap, false, elapsed, cost.unwrap_or(0.0), now);
            match outcome {
                Some(retrying) => Ok(retrying),
                None => {
                    let cascaded = st.cascade_failures(now);
                    Ok(FailOutcome::Failed { cascaded })
                }
            }
        })
    }

    /// Atomically finish a `review` task and, when `approved` is false, requeue its target
    /// task with `feedback`.
    pub fn submit_review(
        &self,
        review_id: u64,
        agent: &str,
        approved: bool,
        feedback: Option<&str>,
        opts: CompleteOptions<'_>,
    ) -> Result<ReviewOutcome, String> {
        self.submit_review_at(review_id, agent, approved, feedback, opts, now_ms())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_review_at(
        &self,
        review_id: u64,
        agent: &str,
        approved: bool,
        feedback: Option<&str>,
        opts: CompleteOptions<'_>,
        now: u64,
    ) -> Result<ReviewOutcome, String> {
        self.with_state(true, |st| {
            let cost = opts.cost_usd.filter(|c| c.is_finite() && *c >= 0.0);
            let clean_fb = feedback.map(str::trim).filter(|s| !s.is_empty());
            let (target_id, cap, elapsed) = {
                let t = owned_running(st, review_id, agent)?;
                let target = t
                    .review_of
                    .or_else(|| {
                        (t.capability == "review" && t.deps.len() == 1).then_some(t.deps[0])
                    })
                    .ok_or_else(|| {
                        format!("task #{review_id} is not linked to a target task for review")
                    })?;
                let elapsed = if t.started_ms > 0 {
                    now.saturating_sub(t.started_ms)
                } else {
                    0
                };
                t.status = TaskStatus::Done;
                t.lease_until_ms = 0;
                t.started_ms = 0;
                t.cost_usd = cost;
                t.error = None;
                t.result = Some(match (approved, clean_fb) {
                    (true, Some(fb)) => format!("APPROVE: {fb}"),
                    (true, None) => "APPROVE".to_string(),
                    (false, Some(fb)) => format!("REJECT: {fb}"),
                    (false, None) => "REJECT".to_string(),
                });
                t.updated_ms = now;
                (target, t.capability.clone(), elapsed)
            };
            let credit = opts
                .executed_by
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(agent);
            st.scorecard
                .record(credit, &cap, true, elapsed, cost.unwrap_or(0.0), now);
            let requeued = if !approved {
                st.requeue_inner(target_id, clean_fb, now)?
            } else {
                Vec::new()
            };
            Ok(ReviewOutcome {
                review_task_id: review_id,
                target_task_id: target_id,
                approved,
                requeued,
            })
        })
    }

    /// Give a claimed task back without spending an attempt (e.g. the agent is shutting down).
    pub fn release(&self, id: u64, agent: &str) -> Result<(), String> {
        let now = now_ms();
        self.with_state(true, |st| {
            let t = owned_running(st, id, agent)?;
            t.status = TaskStatus::Pending;
            t.assignee = None;
            t.lease_until_ms = 0;
            t.started_ms = 0;
            t.attempts = t.attempts.saturating_sub(1);
            t.updated_ms = now;
            Ok(())
        })
    }

    /// Put a failed or done task back in the queue with a fresh attempt budget. Dependents
    /// that were failed only because of a failed task are requeued too. Returns every requeued id.
    pub fn requeue(&self, id: u64) -> Result<Vec<u64>, String> {
        self.requeue_with_feedback_at(id, None, now_ms())
    }

    /// Like [`TaskBoard::requeue`], attaching optional review `feedback` shown on the next run.
    pub fn requeue_with_feedback(
        &self,
        id: u64,
        feedback: Option<&str>,
    ) -> Result<Vec<u64>, String> {
        self.requeue_with_feedback_at(id, feedback, now_ms())
    }

    pub fn requeue_with_feedback_at(
        &self,
        id: u64,
        feedback: Option<&str>,
        now: u64,
    ) -> Result<Vec<u64>, String> {
        self.with_state(true, |st| st.requeue_inner(id, feedback, now))
    }

    /// Reclaim expired leases now (normally done lazily on every claim).
    pub fn reap_expired_at(&self, now: u64) -> Result<Vec<u64>, String> {
        self.with_state(true, |st| Ok(st.reap_expired(now)))
    }

    // ----- reads --------------------------------------------------------------------------

    pub fn get(&self, id: u64) -> Result<Option<BoardTask>, String> {
        self.with_state(false, |st| Ok(st.index_of(id).map(|i| st.tasks[i].clone())))
    }

    pub fn list(&self) -> Result<Vec<BoardTask>, String> {
        self.with_state(false, |st| Ok(st.tasks.clone()))
    }

    pub fn group_tasks(&self, group: &str) -> Result<Vec<BoardTask>, String> {
        self.with_state(false, |st| {
            Ok(st
                .tasks
                .iter()
                .filter(|t| t.group == group)
                .cloned()
                .collect())
        })
    }

    /// True when every task in `group` is `done` or `failed`.
    pub fn group_finished(&self, group: &str) -> Result<bool, String> {
        self.with_state(false, |st| {
            Ok(st
                .tasks
                .iter()
                .filter(|t| t.group == group)
                .all(|t| t.status.is_terminal()))
        })
    }

    pub fn counts(&self) -> Result<BoardCounts, String> {
        self.with_state(false, |st| {
            let mut c = BoardCounts::default();
            for t in &st.tasks {
                match t.status {
                    TaskStatus::Pending => {
                        c.pending += 1;
                        if st.deps_done(t) {
                            c.ready += 1;
                        }
                    }
                    TaskStatus::Running => c.running += 1,
                    TaskStatus::Done => c.done += 1,
                    TaskStatus::Failed => c.failed += 1,
                }
            }
            Ok(c)
        })
    }

    /// The prompt an agent should actually run: the task prompt preceded by the results of
    /// its (done) dependencies and any review feedback attached via `requeue_with_feedback`.
    pub fn prompt_with_dependency_results(&self, task: &BoardTask) -> Result<String, String> {
        let has_feedback = task
            .feedback
            .as_deref()
            .is_some_and(|f| !f.trim().is_empty());
        if task.deps.is_empty() && !has_feedback {
            return Ok(task.prompt.clone());
        }
        let deps = if task.deps.is_empty() {
            Vec::new()
        } else {
            self.with_state(false, |st| {
                Ok(task
                    .deps
                    .iter()
                    .filter_map(|d| st.index_of(*d).map(|i| st.tasks[i].clone()))
                    .collect::<Vec<_>>())
            })?
        };
        Ok(render_prompt_with_deps(task, &deps))
    }

    pub fn scorecard(&self) -> Result<AgentScorecard, String> {
        self.with_state(false, |st| Ok(st.scorecard.clone()))
    }

    pub fn to_json(&self) -> Result<String, String> {
        self.with_state(false, |st| Ok(board_to_json(st)))
    }
}

fn owned_running<'a>(
    st: &'a mut BoardState,
    id: u64,
    agent: &str,
) -> Result<&'a mut BoardTask, String> {
    let t = st.task_mut(id)?;
    if t.status != TaskStatus::Running {
        return Err(format!(
            "task #{id} is {}, not running (lease lost?)",
            t.status.as_str()
        ));
    }
    if t.assignee.as_deref() != Some(agent) {
        return Err(format!(
            "task #{id} is leased to {}, not {agent} (lease lost?)",
            t.assignee.as_deref().unwrap_or("nobody")
        ));
    }
    Ok(t)
}

fn non_empty_title(title: &str, prompt: &str) -> String {
    let t = title.trim();
    if !t.is_empty() {
        return t.to_string();
    }
    let clean: String = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = clean.chars().take(48).collect();
    if clean.chars().count() > 48 {
        out.push_str("...");
    }
    out
}

fn normalize_capability(cap: &str) -> String {
    let c = cap.trim().to_ascii_lowercase();
    if c.is_empty() {
        "general".to_string()
    } else {
        c
    }
}

/// Reject out-of-range or cyclic dependencies in a plan (Kahn's algorithm).
pub fn validate_plan(nodes: &[PlanNode]) -> Result<(), String> {
    if nodes.is_empty() {
        return Err("plan must contain at least one task".to_string());
    }
    let n = nodes.len();
    let mut indeg = vec![0usize; n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in nodes.iter().enumerate() {
        if node.prompt.trim().is_empty() {
            return Err(format!("plan task {i} has an empty prompt"));
        }
        let mut seen = HashSet::new();
        for &d in &node.deps {
            if d >= n {
                return Err(format!("plan task {i} depends on missing task {d}"));
            }
            if d == i {
                return Err(format!("plan task {i} depends on itself"));
            }
            if seen.insert(d) {
                indeg[i] += 1;
                children[d].push(i);
            }
        }
    }
    let mut queue: Vec<usize> = (0..n).filter(|i| indeg[*i] == 0).collect();
    let mut visited = 0;
    while let Some(i) = queue.pop() {
        visited += 1;
        for &c in &children[i] {
            indeg[c] -= 1;
            if indeg[c] == 0 {
                queue.push(c);
            }
        }
    }
    if visited != n {
        return Err("plan has a dependency cycle".to_string());
    }
    Ok(())
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars).collect();
    out.push_str(" ...[truncated]");
    out
}

fn build_review_prompt(task_id: u64, title: &str, orig_prompt: &str) -> String {
    format!(
        "Review the result of task #{task_id} (\"{title}\").\n\nOriginal prompt:\n{}\n\nRespond starting with \"APPROVE\" if the result is correct and complete, or \"REJECT: <specific feedback>\" explaining what must be fixed.",
        orig_prompt.trim()
    )
}

/// Parse a review agent's reply into `(approved, feedback)`.
///
/// Replies starting (after stripping `<think>` blocks) with `REJECT` return `(false, reason)`;
/// `APPROVE` or other replies default to `(true, None)`.
pub fn parse_review_verdict(reply: &str) -> (bool, Option<String>) {
    let stripped = strip_think_blocks(reply);
    let trimmed = stripped.trim();
    let first = trimmed
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let upper = first.to_ascii_uppercase();
    if upper.starts_with("REJECT") {
        let rest = first
            .get("REJECT".len()..)
            .unwrap_or("")
            .trim_start_matches(|c: char| c.is_ascii_alphabetic())
            .trim_start_matches([':', '-', ' ', '\t'])
            .trim();
        let extra: Vec<&str> = trimmed
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .skip(1)
            .collect();
        let mut fb = String::new();
        if !rest.is_empty() {
            fb.push_str(rest);
        }
        if !extra.is_empty() {
            if !fb.is_empty() {
                fb.push('\n');
            }
            fb.push_str(&extra.join("\n"));
        }
        let fb_opt = if fb.is_empty() { None } else { Some(fb) };
        return (false, fb_opt);
    }
    (true, None)
}

/// Build the dependency- and feedback-aware prompt for `task`.
pub fn render_prompt_with_deps(task: &BoardTask, deps: &[BoardTask]) -> String {
    let mut out = String::new();
    if !deps.is_empty() {
        out.push_str("Results from prerequisite tasks:\n");
        for d in deps {
            let body = d.result.as_deref().unwrap_or("(no result)");
            out.push_str(&format!(
                "\n### #{} {}\n{}\n",
                d.id,
                d.title,
                truncate_chars(body.trim(), MAX_DEP_RESULT_CHARS)
            ));
        }
    }
    if let Some(fb) = task
        .feedback
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("Previous attempt feedback (address these issues):\n");
        out.push_str(&truncate_chars(fb, MAX_DEP_RESULT_CHARS));
        out.push('\n');
    }
    if !out.is_empty() {
        out.push_str("\nTask:\n");
    }
    out.push_str(task.prompt.trim());
    out
}

fn write_atomic(path: &Path, contents: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(
        ".tmp.{}.{}",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = PathBuf::from(tmp_os);
    let res = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(contents.as_bytes())?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("cannot write board {}: {e}", path.display()));
    }
    Ok(())
}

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

fn board_to_json(st: &BoardState) -> String {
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

fn parse_board_json(text: &str) -> Result<BoardState, String> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn temp_board_path(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "minibrain_board_{}_{}_{name}.json",
            std::process::id(),
            TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_file(&p);
        p
    }

    fn node(prompt: &str, cap: &str, deps: &[usize]) -> PlanNode {
        PlanNode {
            title: String::new(),
            prompt: prompt.to_string(),
            capability: cap.to_string(),
            preferred_agent: None,
            deps: deps.to_vec(),
            needs_review: false,
        }
    }

    #[test]
    fn dependencies_gate_claims_in_order() {
        let board = TaskBoard::in_memory();
        let ids = board
            .add_plan_at(
                "g",
                &[
                    node("research it", "research", &[]),
                    node("write code", "code", &[0]),
                    node("summarize", "general", &[0, 1]),
                ],
                3,
                1_000,
            )
            .unwrap();
        let any = AgentSpec::new("a", &[]);

        let t1 = board.claim_at(&any, None, 5_000, 1_000).unwrap().unwrap();
        assert_eq!(t1.id, ids[0]);
        // Nothing else is ready until #1 is done.
        assert!(board.claim_at(&any, None, 5_000, 1_001).unwrap().is_none());
        board.complete_at(t1.id, "a", "facts", 1_002).unwrap();

        let t2 = board.claim_at(&any, None, 5_000, 1_003).unwrap().unwrap();
        assert_eq!(t2.id, ids[1]);
        assert!(board.claim_at(&any, None, 5_000, 1_004).unwrap().is_none());
        board.complete_at(t2.id, "a", "code", 1_005).unwrap();

        let t3 = board.claim_at(&any, None, 5_000, 1_006).unwrap().unwrap();
        assert_eq!(t3.id, ids[2]);
        let prompt = board.prompt_with_dependency_results(&t3).unwrap();
        assert!(prompt.contains("facts") && prompt.contains("code"));
        assert!(prompt.ends_with("summarize"));
        board.complete_at(t3.id, "a", "summary", 1_007).unwrap();
        assert!(board.group_finished("g").unwrap());
    }

    #[test]
    fn capability_matching_and_preferred_agent() {
        let board = TaskBoard::in_memory();
        board
            .add_task_at(NewTask::new("r", "look up docs", "research"), 1)
            .unwrap();
        let mut pref = NewTask::new("c", "write code", "code");
        pref.preferred_agent = Some("claude".to_string());
        let code_id = board.add_task_at(pref, 1).unwrap();
        board
            .add_task_at(NewTask::new("c2", "more code", "code"), 1)
            .unwrap();

        let coder = AgentSpec::new("claude", &["code"]);
        let got = board.claim_at(&coder, None, 100, 2).unwrap().unwrap();
        assert_eq!(got.id, code_id, "preferred task first");
        let got2 = board.claim_at(&coder, None, 100, 2).unwrap().unwrap();
        assert_eq!(got2.capability, "code");
        assert!(board.claim_at(&coder, None, 100, 2).unwrap().is_none());

        let researcher = AgentSpec::new("gemini", &["research"]);
        assert_eq!(
            board
                .claim_at(&researcher, None, 100, 2)
                .unwrap()
                .unwrap()
                .capability,
            "research"
        );
    }

    #[test]
    fn expired_lease_is_taken_over_and_stale_owner_rejected() {
        let board = TaskBoard::in_memory();
        let id = board
            .add_task_at(NewTask::new("t", "do it", "general"), 0)
            .unwrap();
        let a = AgentSpec::new("a", &[]);
        let b = AgentSpec::new("b", &[]);

        let ta = board.claim_at(&a, None, 1_000, 10).unwrap().unwrap();
        assert_eq!(ta.attempts, 1);
        // Lease still valid: b gets nothing.
        assert!(board.claim_at(&b, None, 1_000, 500).unwrap().is_none());
        // Heartbeat extends the lease.
        board.heartbeat_at(id, "a", 1_000, 900).unwrap();
        assert!(board.claim_at(&b, None, 1_000, 1_500).unwrap().is_none());
        // a goes silent; after expiry b takes over.
        let tb = board.claim_at(&b, None, 1_000, 2_000).unwrap().unwrap();
        assert_eq!(tb.id, id);
        assert_eq!(tb.attempts, 2);
        assert_eq!(tb.assignee.as_deref(), Some("b"));
        // The original owner can no longer report.
        assert!(board.complete_at(id, "a", "late", 2_001).is_err());
        board.complete_at(id, "b", "ok", 2_002).unwrap();
        assert_eq!(
            board.get(id).unwrap().unwrap().result.as_deref(),
            Some("ok")
        );
    }

    #[test]
    fn retries_then_fails_and_cascades_then_requeue_revives() {
        let board = TaskBoard::in_memory();
        let ids = board
            .add_plan_at(
                "g",
                &[
                    node("flaky", "code", &[]),
                    node("after flaky", "general", &[0]),
                    node("after after", "general", &[1]),
                    node("independent", "general", &[]),
                ],
                2,
                0,
            )
            .unwrap();
        let a = AgentSpec::new("a", &["code"]);

        let t = board.claim_at(&a, None, 100, 1).unwrap().unwrap();
        assert_eq!(
            board.fail_at(t.id, "a", "boom", 2).unwrap(),
            FailOutcome::Retrying {
                attempts: 1,
                max_attempts: 2
            }
        );
        let t = board.claim_at(&a, None, 100, 3).unwrap().unwrap();
        let out = board.fail_at(t.id, "a", "boom again", 4).unwrap();
        assert_eq!(
            out,
            FailOutcome::Failed {
                cascaded: vec![ids[1], ids[2]]
            }
        );
        let c = board.counts().unwrap();
        assert_eq!((c.failed, c.pending, c.ready), (3, 1, 1));
        assert!(!board.group_finished("g").unwrap());

        let revived = board.requeue(ids[0]).unwrap();
        assert_eq!(revived, vec![ids[0], ids[1], ids[2]]);
        let t = board.claim_at(&a, None, 100, 5).unwrap().unwrap();
        assert_eq!((t.id, t.attempts), (ids[0], 1));
        assert!(
            board.requeue(ids[3]).is_err(),
            "pending task cannot be requeued"
        );
    }

    #[test]
    fn lease_expiry_on_last_attempt_fails_task() {
        let board = TaskBoard::in_memory();
        let mut nt = NewTask::new("t", "once", "general");
        nt.max_attempts = 1;
        let id = board.add_task_at(nt, 0).unwrap();
        let dep = NewTask {
            deps: vec![id],
            ..NewTask::new("d", "after", "general")
        };
        let dep_id = board.add_task_at(dep, 0).unwrap();
        let a = AgentSpec::new("a", &[]);
        board.claim_at(&a, None, 10, 1).unwrap().unwrap();
        assert_eq!(board.reap_expired_at(100).unwrap(), vec![id]);
        let t = board.get(id).unwrap().unwrap();
        assert_eq!(t.status, TaskStatus::Failed);
        assert_eq!(
            board.get(dep_id).unwrap().unwrap().status,
            TaskStatus::Failed
        );
    }

    #[test]
    fn release_returns_attempt_and_validation_errors() {
        let board = TaskBoard::in_memory();
        let id = board
            .add_task_at(NewTask::new("t", "x", "general"), 0)
            .unwrap();
        let a = AgentSpec::new("a", &[]);
        board.claim_at(&a, None, 10, 1).unwrap().unwrap();
        board.release(id, "a").unwrap();
        let t = board.get(id).unwrap().unwrap();
        assert_eq!((t.status, t.attempts), (TaskStatus::Pending, 0));

        assert!(board.add_task(NewTask::new("t", "  ", "general")).is_err());
        let bad_dep = NewTask {
            deps: vec![99],
            ..NewTask::new("t", "x", "general")
        };
        assert!(board.add_task(bad_dep).is_err());
        assert!(validate_plan(&[node("a", "", &[1]), node("b", "", &[0])])
            .unwrap_err()
            .contains("cycle"));
        assert!(validate_plan(&[node("a", "", &[0])]).is_err());
        assert!(validate_plan(&[node("a", "", &[5])]).is_err());
        assert!(board.claim(&AgentSpec::new(" ", &[]), 10).is_err());
    }

    #[test]
    fn concurrent_claims_never_double_assign_in_memory() {
        let board = Arc::new(TaskBoard::in_memory());
        for i in 0..64 {
            board
                .add_task(NewTask::new("t", &format!("task {i}"), "general"))
                .unwrap();
        }
        let claimed = Arc::new(Mutex::new(Vec::new()));
        thread::scope(|s| {
            for w in 0..8 {
                let board = Arc::clone(&board);
                let claimed = Arc::clone(&claimed);
                s.spawn(move || {
                    let name = format!("w{w}");
                    let me = AgentSpec::new(&name, &[]);
                    while let Some(t) = board.claim(&me, DEFAULT_LEASE_MS).unwrap() {
                        board.complete(t.id, &name, "ok").unwrap();
                        claimed.lock().unwrap().push(t.id);
                    }
                });
            }
        });
        let mut ids = claimed.lock().unwrap().clone();
        ids.sort_unstable();
        assert_eq!(ids, (1..=64).collect::<Vec<u64>>());
        assert_eq!(board.counts().unwrap().done, 64);
    }

    #[test]
    fn file_board_is_shared_across_handles_and_persists() {
        let path = temp_board_path("shared");
        {
            let board = TaskBoard::open(&path).unwrap();
            let first = board
                .add_task(NewTask::new("first", "step \"one\"\nline2", "code"))
                .unwrap();
            let second = NewTask {
                deps: vec![first],
                ..NewTask::new("", "step two", "")
            };
            board.add_task(second).unwrap();
        }
        // Many independent handles on the same file (as separate processes would have).
        let total = 40u64;
        {
            let board = TaskBoard::open(&path).unwrap();
            for i in 0..(total - 2) {
                board
                    .add_task(NewTask::new("bulk", &format!("bulk {i}"), "general"))
                    .unwrap();
            }
        }
        let claimed = Arc::new(Mutex::new(Vec::new()));
        thread::scope(|s| {
            for w in 0..6 {
                let path = path.clone();
                let claimed = Arc::clone(&claimed);
                s.spawn(move || {
                    let board = TaskBoard::open(&path).unwrap();
                    let name = format!("proc{w}");
                    let me = AgentSpec::new(&name, &[]);
                    loop {
                        match board.claim(&me, DEFAULT_LEASE_MS).unwrap() {
                            Some(t) => {
                                board.complete(t.id, &name, &format!("by {name}")).unwrap();
                                claimed.lock().unwrap().push(t.id);
                            }
                            None => {
                                if board.counts().unwrap().done == total as usize {
                                    break;
                                }
                                thread::sleep(Duration::from_millis(1));
                            }
                        }
                    }
                });
            }
        });
        let mut ids = claimed.lock().unwrap().clone();
        ids.sort_unstable();
        assert_eq!(ids, (1..=total).collect::<Vec<u64>>());

        let reopened = TaskBoard::open(&path).unwrap();
        let t1 = reopened.get(1).unwrap().unwrap();
        assert_eq!(t1.prompt, "step \"one\"\nline2");
        assert_eq!(t1.status, TaskStatus::Done);
        let t2 = reopened.get(2).unwrap().unwrap();
        assert_eq!(
            (t2.deps.clone(), t2.capability.as_str()),
            (vec![1], "general")
        );
        assert_eq!(t2.title, "step two");
        // New ids continue after the persisted ones.
        let next = reopened
            .add_task(NewTask::new("n", "next", "general"))
            .unwrap();
        assert_eq!(next, total + 1);
        assert!(!PathBuf::from(format!("{}.lock", path.display())).exists());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn stale_lock_is_broken_and_fresh_lock_times_out() {
        let path = temp_board_path("lock");
        let lock = PathBuf::from(format!("{}.lock", path.display()));
        fs::write(&lock, "999999 0").unwrap();

        let strict = TaskBoard::open(&path)
            .unwrap()
            .with_lock_timing(Duration::from_millis(50), Duration::from_secs(3600));
        let err = strict
            .add_task(NewTask::new("t", "x", "general"))
            .unwrap_err();
        assert!(err.contains("timed out"), "{err}");

        let lenient = TaskBoard::open(&path)
            .unwrap()
            .with_lock_timing(Duration::from_secs(5), Duration::from_millis(0));
        thread::sleep(Duration::from_millis(5));
        lenient.add_task(NewTask::new("t", "x", "general")).unwrap();
        assert!(!lock.exists());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn corrupt_board_file_is_reported() {
        let path = temp_board_path("corrupt");
        fs::write(&path, "{not json").unwrap();
        assert!(TaskBoard::open(&path)
            .unwrap_err()
            .contains("invalid board file"));
        fs::write(&path, "{\"version\":99,\"tasks\":[]}").unwrap();
        assert!(TaskBoard::open(&path).unwrap_err().contains("newer"));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn v1_board_file_loads_and_upgrades_to_v2() {
        let path = temp_board_path("v1");
        let v1 = r#"{"version":1,"next_id":2,"tasks":[{"id":1,"group":"g","title":"old","prompt":"legacy","capability":"code","preferred_agent":null,"deps":[],"status":"done","assignee":"a","lease_until_ms":0,"attempts":1,"max_attempts":3,"result":"ok","error":null,"created_ms":10,"updated_ms":20}]}"#;
        fs::write(&path, v1).unwrap();
        let board = TaskBoard::open(&path).unwrap();
        let t = board.get(1).unwrap().unwrap();
        assert_eq!(t.status, TaskStatus::Done);
        assert!(!t.needs_review);
        assert_eq!(t.feedback, None);
        assert_eq!(t.started_ms, 0);
        assert!(board.scorecard().unwrap().is_empty());

        board
            .requeue_with_feedback_at(1, Some("fix edge case"), 30)
            .unwrap();
        let raw = fs::read_to_string(&path).unwrap();
        assert!(raw.contains("\"version\":2"), "{raw}");
        let t2 = TaskBoard::open(&path).unwrap().get(1).unwrap().unwrap();
        assert_eq!(t2.status, TaskStatus::Pending);
        assert_eq!(t2.feedback.as_deref(), Some("fix edge case"));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn review_spawns_rejects_with_feedback_and_caps_rounds() {
        let board = TaskBoard::in_memory();
        let mut nt = NewTask::new("impl", "write parser", "code");
        nt.needs_review = true;
        nt.group = "g1".to_string();
        let id = board.add_task_at(nt, 1).unwrap();
        let coder = AgentSpec::new("coder", &["code"]);
        let reviewer = AgentSpec::new("rev", &["review"]);

        for round in 0..MAX_AUTO_REVIEW_ROUNDS {
            let t = board
                .claim_at(&coder, None, 1000, 10 + (round as u64) * 10)
                .unwrap()
                .unwrap();
            assert_eq!(t.id, id);
            if round > 0 {
                let p = board.prompt_with_dependency_results(&t).unwrap();
                assert!(p.contains("missing test"), "{p}");
            }
            let out = board
                .complete_with_at(
                    id,
                    "coder",
                    "draft",
                    CompleteOptions::default(),
                    12 + (round as u64) * 10,
                )
                .unwrap();
            let rid = out.review_task_id.expect("review task spawned");
            let rt = board
                .claim_at(&reviewer, None, 1000, 13 + (round as u64) * 10)
                .unwrap()
                .unwrap();
            assert_eq!(
                (rt.id, rt.review_of, rt.capability.as_str()),
                (rid, Some(id), "review")
            );
            let ro = board
                .submit_review_at(
                    rid,
                    "rev",
                    false,
                    Some("missing test"),
                    CompleteOptions::default(),
                    14 + (round as u64) * 10,
                )
                .unwrap();
            assert_eq!(ro.requeued, vec![id]);
            assert_eq!(board.get(id).unwrap().unwrap().status, TaskStatus::Pending);
        }

        let t = board.claim_at(&coder, None, 1000, 100).unwrap().unwrap();
        let out = board
            .complete_with_at(t.id, "coder", "final", CompleteOptions::default(), 101)
            .unwrap();
        assert_eq!(out.review_task_id, None);
        assert!(board.group_finished("g1").unwrap());
    }

    #[test]
    fn scorecard_prioritizes_stronger_capability_on_claim() {
        let board = TaskBoard::in_memory();
        let agent = AgentSpec::new("alice", &[]);
        for i in 0..2 {
            let cid = board
                .add_task_at(NewTask::new("c", "c", "code"), i)
                .unwrap();
            board.claim_at(&agent, None, 100, i).unwrap().unwrap();
            board.complete_at(cid, "alice", "ok", i + 10).unwrap();

            let mut rt = NewTask::new("r", "r", "research");
            rt.max_attempts = 1;
            let rid = board.add_task_at(rt, i).unwrap();
            board.claim_at(&agent, None, 100, i).unwrap().unwrap();
            board.fail_at(rid, "alice", "err", i + 10).unwrap();
        }
        let r_new = board
            .add_task_at(NewTask::new("r-new", "r", "research"), 50)
            .unwrap();
        let c_new = board
            .add_task_at(NewTask::new("c-new", "c", "code"), 50)
            .unwrap();
        assert!(r_new < c_new);
        let picked = board.claim_at(&agent, None, 100, 51).unwrap().unwrap();
        assert_eq!(picked.id, c_new);
    }

    #[test]
    fn parse_review_verdict_handles_approve_reject_and_think() {
        assert_eq!(parse_review_verdict("APPROVE"), (true, None));
        assert_eq!(
            parse_review_verdict("<think>hmm</think>\nREJECT: add null check\nline2"),
            (false, Some("add null check\nline2".to_string()))
        );
        assert_eq!(
            parse_review_verdict("REJECTED - bad"),
            (false, Some("bad".to_string()))
        );
        assert_eq!(parse_review_verdict("Looks fine"), (true, None));
    }

    #[test]
    fn claim_by_id_enforces_deps_lease_and_expiry() {
        let board = TaskBoard::in_memory();
        let a = board
            .add_task_at(NewTask::new("a", "first", "code"), 1)
            .unwrap();
        let b = board
            .add_task_at(
                NewTask {
                    deps: vec![a],
                    ..NewTask::new("b", "second", "review")
                },
                1,
            )
            .unwrap();
        assert!(board
            .claim_by_id_at(999, "u", 100, 2)
            .unwrap_err()
            .contains("no task #"));
        assert!(board
            .claim_by_id_at(b, "u", 100, 2)
            .unwrap_err()
            .contains("unfinished"));

        let t = board.claim_by_id_at(a, "u1", 100, 10).unwrap();
        assert_eq!(
            (t.status, t.attempts, t.lease_until_ms),
            (TaskStatus::Running, 1, 110)
        );
        let refreshed = board.claim_by_id_at(a, "u1", 200, 50).unwrap();
        assert_eq!((refreshed.attempts, refreshed.lease_until_ms), (1, 250));
        assert!(board
            .claim_by_id_at(a, "u2", 100, 60)
            .unwrap_err()
            .contains("lease lost"));

        let taken = board.claim_by_id_at(a, "u2", 100, 300).unwrap();
        assert_eq!((taken.assignee.as_deref(), taken.attempts), (Some("u2"), 2));
        board.complete_at(a, "u2", "done", 310).unwrap();
        assert!(board.claim_by_id_at(a, "u2", 100, 320).is_err());

        let tb = board.claim_by_id_at(b, "ui", 100, 320).unwrap();
        assert_eq!(tb.id, b);
    }
}
