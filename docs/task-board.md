# 공유 작업판 (Task Board) 설계

여러 에이전트가 한 곳에 놓인 일감을 **집어 가고**, 결과를 **남기고**, 실패하면 **다시 올리는** 작업판이다.
`rust/src/board.rs`에 구현되어 있고, `orchestrate --board`, `board` CLI, MCP `minibrain_board_*` 도구로 쓴다.

## 1. 왜 필요한가

지금 `orchestrator.rs`의 `orchestrate`는 다음 순서로 한 번에 끝난다.

1. `decompose_task`가 줄바꿈·`;`·키워드로 요청을 나눈다.
2. 나눈 조각을 `std::thread::scope`로 한꺼번에 피어에 뿌린다 (`PeerHub::dispatch_with_fallback`).
3. `synthesize_outcomes`가 답을 이어 붙인다.

이 구조로는 다음이 안 된다.

| 안 되는 것 | 이유 |
| --- | --- |
| 순서가 있는 일 (조사 → 구현 → 요약) | 조각끼리 의존 관계가 없다 |
| 앞 단계 결과를 보고 다음 단계 진행 | 각 조각이 같은 원래 문맥만 받는다 |
| 틀린/실패한 조각 다시 하기 | 실패하면 전체가 `Err`로 끝난다 |
| 에이전트가 죽었을 때 이어받기 | 상태가 메모리에만, 한 프로세스 안에만 있다 |
| 다른 프로세스·외부 도구의 참여 | 작업을 볼 수 있는 공유 장소가 없다 |

작업판은 "쪼개서 뿌리기" 대신 "**공유 장소에 일감을 올리고, 할 수 있는 쪽이 집어 간다**"로 바꾼다.
1번(LLM 계획)·4번(검토)·5번(성적표) 개선은 모두 이 작업판 위에 올라간다 (아래 7절).

## 2. 데이터 모델

```text
BoardTask
  id               u64      작업판 안에서 유일, 1부터 증가
  group            String   한 번의 orchestrate 실행 같은 묶음 (비어 있으면 없음)
  title            String
  prompt           String
  capability       String   code / research / deep-reasoning / general ...
  preferred_agent  Option   이 에이전트에게 먼저 준다 (독점은 아님)
  deps             [u64]    먼저 done이어야 하는 작업들
  status           pending | running | done | failed
  assignee         Option   running이면 임대 보유자, done/failed면 마지막 담당자
  lease_until_ms   u64      running일 때 임대 만료 시각 (epoch ms), 아니면 0
  attempts         u32      claim 횟수 = 시도 횟수
  max_attempts     u32      이 횟수를 다 쓰면 failed
  result / error   Option
  created_ms / updated_ms
```

"준비됨(ready)"은 따로 저장하지 않고 계산한다: `pending`이고 모든 `deps`가 `done`인 작업.

### 상태 전이

```text
            claim (deps done, 능력 일치)
  pending ───────────────────────────────▶ running
     ▲  ▲                                   │  │  │
     │  │ fail (시도 남음) / 임대 만료        │  │  │ complete
     │  └───────────────────────────────────┘  │  ▼
     │                                         │ done
     │ requeue                fail (시도 소진)  │
     └──────────────── failed ◀────────────────┘
                         │
                         └─ 이 작업에 의존하던 pending 작업들도 failed ("dependency #N failed")
```

- `release`: 임대를 반납하고 `pending`으로 되돌린다. 이번 claim으로 늘어난 시도 횟수도 되돌린다.
- `requeue`: `failed` 작업을 시도 횟수 0으로 되살린다. 의존 실패로 같이 떨어진 후속 작업도 함께 되살린다.

## 3. 핵심 동작

### claim (일감 집기)

하나의 원자적 읽기-수정-쓰기 안에서:

1. **임대 만료 회수**: `running`인데 `lease_until_ms <= now`인 작업을 `pending`으로 돌린다
   (시도 횟수를 이미 다 썼으면 `failed` + 의존 작업 연쇄 실패).
2. **후보 고르기**: `pending` + 의존 모두 `done` + 에이전트 능력이 작업 능력을 포함 (+ `group` 필터).
3. **우선순위**: `preferred_agent`가 나인 작업 먼저, 그다음 id가 작은(오래된) 작업.
4. 고른 작업을 `running`으로 바꾸고 `assignee`, `lease_until_ms = now + lease`, `attempts += 1`.

에이전트 능력이 비어 있거나 `all`이면 모든 능력을 받는다 (`PeerConfig.capabilities`와 같은 규칙).

### complete / fail / heartbeat

- 셋 다 **지금 임대를 가진 에이전트만** 할 수 있다. 임대가 만료돼 다른 에이전트가 가져갔으면
  원래 에이전트의 보고는 `lease lost` 오류로 거절된다. 결과가 두 번 기록되는 일이 없다.
- `heartbeat`는 오래 걸리는 작업의 임대를 연장한다.
- `fail`은 시도가 남았으면 `pending`으로(재시도), 다 썼으면 `failed` + 연쇄 실패.

### 의존 결과 전달

`prompt_with_dependency_results`는 작업 프롬프트 앞에 선행 작업들의 결과를 붙인다
(작업당 최대 4,000자). 그래서 "코드 짜기"는 "조사" 결과를 보고 일한다.

```text
Results from prerequisite tasks:

### #1 research it
<#1의 결과>

Task:
<이 작업의 프롬프트>
```

## 4. 저장 방식과 동시성

**새 의존성 없이** 구현했다 (`Cargo.toml`의 `[dependencies]`는 여전히 비어 있다).
SQLite를 쓰면 `rusqlite` + 번들 C 라이브러리가 들어와 "Zero-dependency Pure-Rust" 원칙과 1MB대 바이너리가 깨진다.
작업판 규모(수십~수천 건)에서는 파일 하나로 충분하다.

| 방식 | 내용 |
| --- | --- |
| `TaskBoard::in_memory()` | 한 프로세스 안. `Mutex`로 보호 |
| `TaskBoard::open(path)` | JSON 파일 하나. 여러 프로세스가 같은 파일을 공유 |

파일 방식의 원자성:

1. **잠금**: `<board>.lock`을 `OpenOptions::create_new`로 만든다. 이미 있으면 기다린다(최대 10초, 지수 백오프).
   운영체제가 보장하는 "없을 때만 생성"이라 스레드·프로세스 모두에서 한 명만 잡는다.
2. **읽기-수정-쓰기**: 잠금을 잡은 채 파일을 새로 읽고, 바꾸고, 임시 파일에 쓰고 `fsync` 후 `rename`으로 교체한다.
   읽는 쪽은 잠금 없이 읽어도 항상 완전한 이전본이나 새본만 본다.
3. **죽은 잠금 정리**: 잠금 파일이 30초보다 오래되면(정상 임계 구역은 몇 ms) 잠금을 가진 프로세스가 죽은 것으로 본다.
   고유 이름으로 `rename`해서 한 명만 치우게 하고, 치운 게 사실 새 잠금이었으면 `hard_link`로 되돌린다.

파일 형식 (`version`이 지원 버전보다 크면 열지 않는다):

```json
{"version":1,"next_id":4,"tasks":[
{"id":1,"group":"","title":"research it","prompt":"...","capability":"research","preferred_agent":null,
 "deps":[],"status":"done","assignee":"proc3","lease_until_ms":0,"attempts":1,"max_attempts":3,
 "result":"...","error":null,"created_ms":1765700000000,"updated_ms":1765700001234}
]}
```

한계: 모든 변경이 파일 전체를 다시 쓰므로 수만 건 이상이나 초당 수백 건 이상의 claim에는 맞지 않는다.
그때는 같은 `TaskBoard` API 뒤에서 저장소만 SQLite로 바꾸면 된다 (호출하는 쪽은 그대로).

## 5. orchestrate와의 연결

기존 `orchestrate`와 공개 API는 **그대로**다. 새 경로를 추가했다.

| 함수 | 하는 일 |
| --- | --- |
| `orchestrate_on_board(hub, board, task, ctx, cfg, local)` | `decompose_task` 결과를 작업판에 올리고 워커가 집어 가며 실행 |
| `run_plan_on_board(hub, board, label, nodes, ctx, cfg, local)` | 임의의 작업 그래프(`PlanNode.deps` = 계획 안 인덱스)를 실행. LLM 계획(1번)이 쓸 입구 |
| `subtasks_to_plan(&[SubTask])` | 기존 분해 결과를 의존 없는 `PlanNode`로 변환 |

실행 방식:

1. `add_plan`으로 계획 전체를 한 번에(원자적으로) 올린다. 순환 의존은 Kahn 알고리즘으로 거절.
2. 워커 N개(기본: 작업 수, 최대 4, `--sequential`이면 1)가 자기 그룹에서 `claim_in_group`을 반복한다.
3. 각 작업은 의존 결과를 붙인 프롬프트로 기존 `PeerHub::dispatch_with_fallback`을 탄다
   (능력별 피어 → 실패 시 다음 피어 → 로컬 MiniBrain, 기존과 동일).
4. 성공은 `complete`, 오류는 `fail` → 작업판이 `max_attempts`(기본 2)까지 재시도.
5. 그룹의 모든 작업이 `done`/`failed`가 되면 끝. 결과는 기존과 같은 `OrchestrationResult` 모양이고,
   영구 실패한 작업은 `failed` 목록과 답 끝의 "Failed subtasks"에 나온다.

파일 작업판을 쓰면 다른 프로세스의 `board work --group <그룹>`도 같은 실행을 도울 수 있다.

## 6. 사용법

### CLI

```bash
B=minibrain.board.json   # --board 생략 시 기본값

minibrain-rs board add --board $B --prompt "SIMD 벤치마크 조사" --capability research        # → 1
minibrain-rs board add --board $B --prompt "AVX2 커널 구현" --capability code --deps 1       # → 2
minibrain-rs board list --board $B

# 에이전트 쪽: 집기 → 결과 보고
minibrain-rs board claim --board $B --agent claude --caps code,research   # {"task":{...},"run_prompt":"..."} 또는 {"task":null}
minibrain-rs board complete --board $B --id 1 --agent claude --result-file out.md
minibrain-rs board fail --board $B --id 2 --agent claude --error "컴파일 실패"
minibrain-rs board heartbeat --board $B --id 2 --agent claude --lease-sec 600
minibrain-rs board requeue --board $B --id 2

# 상주 워커: 피어 허브 + 로컬 모델로 작업판을 계속 비운다
minibrain-rs board work --board $B --agent mb-1 --model low-q4.gguf --peers minibrain.peers.json --idle-exit-sec 60

# 기존 orchestrate를 작업판 위에서
minibrain-rs orchestrate --model low-q4.gguf --peers minibrain.peers.json \
  --task "[research] SIMD 비교 ; [code] 커널 작성" --board $B --workers 2 --json
```

### MCP

`minibrain-rs mcp --model ... --board minibrain.board.json`로 띄우면 기존 6개 도구에 더해
`minibrain_board_list / add / claim / heartbeat / complete / fail`이 나온다.
Claude Code·Gemini CLI 같은 외부 에이전트가 이 도구로 직접 일감을 집고 결과를 남길 수 있다.
`--board`를 주지 않으면 도구 목록은 예전과 같다.

## 7. 다음 단계가 올라갈 자리

| 개선 | 작업판에서 붙는 곳 |
| --- | --- |
| **1. LLM 계획** | **구현 완료** (`rust/src/grammar.rs`, `rust/src/planner.rs`). `orchestrate --plan-mode llm`은 로컬 모델을 `PLAN_GBNF` 문법으로 제한해 `[{title,prompt,capability,deps:[인덱스]}]` JSON을 생성하고 `validate_plan` → `run_plan_on_board`로 실행한다. `--plan-mode board [--planner <peer>]`는 `capability="planning"` 작업을 작업판에 올려 피어나 외부 워커가 계획을 짜게 하며, 파싱·검증 실패 시 `--plan-strict`가 없으면 규칙 기반 분해로 폴백한다. |
| **4. 검토 에이전트** | 작업이 `done`이 되면 `capability="review"`, `deps=[원 작업]`인 검토 작업을 자동으로 추가한다. 검토가 "틀림"이면 원 작업을 다시 올린다. 지금 `requeue`는 `failed`만 받으므로, 이때 `done → pending` 전이와 검토 의견을 프롬프트에 붙이는 필드(`feedback`)를 더한다. 형식 버전을 2로 올리고 v1 파일은 그대로 읽는다. |
| **5. 성적표 분배** | 각 `complete`/`fail`에 `assignee`·`attempts`·소요 시간이 남는다. 이를 `cost.rs`의 `SavingsLedger` 옆에 에이전트×능력별 성공률·평균 시간·비용으로 쌓고, `claim`의 우선순위(지금은 `preferred_agent` → id)에 "이 능력에서 실적이 좋은 에이전트에게 먼저" 규칙을 더한다. 그전까지는 `preferred_agent`로 수동 지정. |
| **3. git worktree** | 코드 작업의 `result`에 브랜치 이름을 남기고, 합치기는 "테스트 통과" 검토 작업을 `deps`로 둔다. 작업판 쪽 변경은 필요 없다. |
| HTTP | `serve`에 `GET/POST /v1/board/*`를 더하면 A2A 피어가 같은 작업판을 쓴다. 이번 범위에는 넣지 않았다. |

## 8. 테스트

- `board.rs` 단위 테스트: 의존 순서, 능력 매칭과 선호 에이전트, 임대 만료 후 이어받기와 늦은 보고 거절,
  재시도 → 영구 실패 → 연쇄 실패 → `requeue` 복구, 마지막 시도에서 임대 만료, 스레드 8개 동시 claim(중복 0),
  파일 핸들 6개 동시 claim과 재시작 후 유지, 죽은 잠금 정리와 살아 있는 잠금 대기, 깨진 파일 거절.
- `orchestrator.rs`: 작업판 위 실행에서 선행 결과 전달, 일시 오류 재시도, 영구 실패 보고.
- `mcp.rs`: 도구 목록(6/12개), claim·complete·fail·list 왕복.
- `tests/integration.rs`: **프로세스 8개가 동시에 `board claim`** → 준비된 6건이 정확히 한 번씩, 의존 작업은 대기.
  남의 임대로 `complete` 거절, `work --once`, `orchestrate --board` 종단 실행.
