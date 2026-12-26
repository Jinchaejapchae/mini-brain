use super::storage::TMP_COUNTER;
use super::*;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;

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
        parse_review_verdict("APPROVE: looks good"),
        (true, Some("looks good".to_string()))
    );
    assert_eq!(
        parse_review_verdict("<think>hmm</think>\nREJECT: add null check\nline2"),
        (false, Some("add null check\nline2".to_string()))
    );
    assert_eq!(
        parse_review_verdict("REJECTED - bad"),
        (false, Some("bad".to_string()))
    );
    // Markdown wrappers, label prefixes, Korean equivalents, and preambles.
    assert_eq!(
        parse_review_verdict("**REJECT:** wrong arithmetic"),
        (false, Some("wrong arithmetic".to_string()))
    );
    assert_eq!(
        parse_review_verdict("**REJECT: wrong arithmetic**"),
        (false, Some("wrong arithmetic".to_string()))
    );
    assert_eq!(
        parse_review_verdict("Verdict: REJECT - off topic"),
        (false, Some("off topic".to_string()))
    );
    assert_eq!(
        parse_review_verdict("판정: 반려: 2+2는 4입니다."),
        (false, Some("2+2는 4입니다.".to_string()))
    );
    assert_eq!(
        parse_review_verdict("승인 불가: 결과가 비어 있음"),
        (false, Some("결과가 비어 있음".to_string()))
    );
    assert_eq!(
        parse_review_verdict("승인 불가합니다: 2+2는 4입니다."),
        (false, Some("승인 불가합니다: 2+2는 4입니다.".to_string()))
    );
    assert_eq!(
        parse_review_verdict("승인 안됨"),
        (false, Some("승인 안됨".to_string()))
    );
    assert_eq!(
        parse_review_verdict("승인 거부합니다"),
        (false, Some("승인 거부합니다".to_string()))
    );
    assert_eq!(
        parse_review_verdict("승인할 수 없습니다."),
        (false, Some("승인할 수 없습니다.".to_string()))
    );
    assert_eq!(
        parse_review_verdict("반려합니다"),
        (false, Some("반려합니다".to_string()))
    );
    assert_eq!(
        parse_review_verdict("승인: 정확합니다."),
        (true, Some("정확합니다.".to_string()))
    );
    assert_eq!(
        parse_review_verdict("2+2는 4인데 650MB라고 답했습니다.\nREJECT:"),
        (false, Some("2+2는 4인데 650MB라고 답했습니다.".to_string()))
    );
    // Fail closed on empty, think-only, or ambiguous replies.
    let (ok_empty, fb_empty) = parse_review_verdict("   ");
    assert!(!ok_empty && fb_empty.unwrap().contains("empty review response"));
    let (ok_think, fb_think) = parse_review_verdict("<think>only reasoning</think>");
    assert!(!ok_think && fb_think.unwrap().contains("empty review response"));
    let (ok_unclosed, _) = parse_review_verdict("<think>truncated");
    assert!(!ok_unclosed);
    let (ok_amb, fb_amb) = parse_review_verdict("Looks fine");
    assert!(!ok_amb && fb_amb.unwrap().contains("ambiguous review response"));
}

#[test]
fn review_prompt_strips_candidate_think_and_states_strict_criteria() {
    let board = TaskBoard::in_memory();
    let tid = board
        .add_task_at(
            NewTask {
                needs_review: true,
                ..NewTask::new("calc", "2+2의 결과를 계산하세요.", "research")
            },
            1,
        )
        .unwrap();
    let w = AgentSpec::new("w1", &["research"]);
    board.claim_at(&w, None, 1000, 2).unwrap().unwrap();
    let out = board
        .complete_with_at(
            tid,
            "w1",
            "<think>120의 25%는 36</think>\n<answer>650MB</answer>",
            CompleteOptions::default(),
            3,
        )
        .unwrap();
    let rid = out.review_task_id.unwrap();
    let rtask = board.get(rid).unwrap().unwrap();
    let rendered = board.prompt_with_dependency_results(&rtask).unwrap();
    assert!(rendered.contains("Candidate result to review"));
    assert!(rendered.contains("<answer>650MB</answer>"));
    assert!(!rendered.contains("120의 25%는 36"));
    assert!(rendered.contains("Review the result of task"));
    assert!(rendered.contains("Recompute arithmetic"));
    assert!(rendered.contains("VERY FIRST non-empty token"));
    assert!(rendered.contains("harness label"));

    // Think-only candidate result is labeled explicitly as empty visible output.
    let tid2 = board
        .add_task_at(
            NewTask {
                needs_review: true,
                ..NewTask::new("empty", "say hi", "general")
            },
            4,
        )
        .unwrap();
    board
        .claim_at(&AgentSpec::new("w2", &["general"]), None, 1000, 5)
        .unwrap()
        .unwrap();
    let out2 = board
        .complete_with_at(
            tid2,
            "w2",
            "<think>silent</think>",
            CompleteOptions::default(),
            6,
        )
        .unwrap();
    let rtask2 = board.get(out2.review_task_id.unwrap()).unwrap().unwrap();
    let rendered2 = board.prompt_with_dependency_results(&rtask2).unwrap();
    assert!(rendered2.contains("empty visible output"));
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

#[cfg(unix)]
#[test]
fn file_board_skips_the_write_when_a_call_changes_nothing() {
    use std::os::unix::fs::MetadataExt;
    let path = temp_board_path("noop");
    let board = TaskBoard::open(&path).unwrap();
    let id = board
        .add_task(NewTask::new("t", "only task", "code"))
        .unwrap();
    let me = AgentSpec::new("worker", &[]);
    let t = board.claim(&me, DEFAULT_LEASE_MS).unwrap().unwrap();
    assert_eq!(t.id, id);
    let before = fs::metadata(&path).unwrap();
    let text = fs::read_to_string(&path).unwrap();
    // Nothing left to claim: the file must not be rewritten (a write replaces it, so the inode changes).
    for _ in 0..3 {
        assert!(board.claim(&me, DEFAULT_LEASE_MS).unwrap().is_none());
    }
    let after = fs::metadata(&path).unwrap();
    assert_eq!(before.ino(), after.ino());
    assert_eq!(fs::read_to_string(&path).unwrap(), text);
    // A real change is still written.
    board.complete(id, "worker", "done").unwrap();
    assert_ne!(fs::metadata(&path).unwrap().ino(), after.ino());
    assert_eq!(
        TaskBoard::open(&path)
            .unwrap()
            .get(id)
            .unwrap()
            .unwrap()
            .status,
        TaskStatus::Done
    );
    let _ = fs::remove_file(&path);
}
