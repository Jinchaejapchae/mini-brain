# 공유 작업판 (Task Board) 설계

여러 에이전트가 한 곳에 놓인 일감을 **집어 가고**, 결과를 **남기고**, 실패하면 **다시 올리는** 작업판이다.
`rust/src/board/`에 구현되어 있고, `orchestrate --board`, `board` CLI, MCP `minibrain_board_*` 도구, HTTP `/v1/board/*` 엔드포인트(`serve --board`)로 쓴다.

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
  started_ms       u64      running일 때 현재 시도 시작 시각 (epoch ms), 아니면 0
  attempts         u32      claim 횟수 = 시도 횟수
  max_attempts     u32      이 횟수를 다 쓰면 failed
  needs_review     bool     true면 done 시 capability="review" 검토 작업을 자동 생성 (최대 3회)
  review_of        Option   자동 생성된 검토 작업이 가리키는 원본 작업 id
  feedback         Option   requeue / 검토 반려 시 전달되는 의견 (다음 실행 프롬프트에 첨부)
  cost_usd         Option   마지막 시도의 추정/실제 비용 (USD)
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
- `requeue`: `failed` 또는 `done` 작업을 시도 횟수 0으로 `pending`에 되돌린다. 선택적 `feedback`을 붙이면 다음 실행 프롬프트에 `Previous attempt feedback (address these issues):`로 포함된다. `failed`였던 경우에만 의존 실패로 같이 떨어진 후속 작업도 함께 되살린다.

## 3. 핵심 동작

### claim (일감 집기)

하나의 원자적 읽기-수정-쓰기 안에서:

1. **임대 만료 회수**: `running`인데 `lease_until_ms <= now`인 작업을 `pending`으로 돌린다
   (시도 횟수를 이미 다 썼으면 `failed` + 의존 작업 연쇄 실패).
2. **후보 고르기**: `pending` + 의존 모두 `done` + 에이전트 능력이 작업 능력을 포함 (+ `group` 필터).
3. **우선순위**: `preferred_agent`가 나인 작업 먼저 → 성적표(`scorecard`)의 `(agent, capability)` 점수 내림차순(미기록은 기본 0.5) → id가 작은(오래된) 작업.
4. 고른 작업을 `running`으로 바꾸고 `assignee`, `lease_until_ms = now + lease`, `started_ms = now`, `attempts += 1`.

에이전트 능력이 비어 있거나 `all`이면 모든 능력을 받는다 (`PeerConfig.capabilities`와 같은 규칙). 특정 작업 ID를 지정해 임대해야 하는 경우(예: 웹 UI의 `승인`/`반려`)에는 `claim_by_id`를 쓰며, 만료 임대를 먼저 회수한 뒤 다른 에이전트가 살아 있는 임대를 쥐고 있으면 `lease lost` 오류를 돌려준다.

### complete / fail / heartbeat

- 셋 다 **지금 임대를 가진 에이전트만** 할 수 있다. 임대가 만료돼 다른 에이전트가 가져갔으면
  원래 에이전트의 보고는 `lease lost` 오류로 거절된다. 결과가 두 번 기록되는 일이 없다.
- `heartbeat`는 오래 걸리는 작업의 임대를 연장한다.
- `fail`은 시도가 남았으면 `pending`으로(재시도), 다 썼으면 `failed` + 연쇄 실패.
- `complete_with` / `fail_with` / 임대 만료 회수는 모두 `scorecard`에 `(executed_by 또는 assignee, capability)` 실적을 누적한다.
- `needs_review: true`인 비검토 작업이 완료되면 같은 그룹에 `capability="review"`, `deps=[원본 id]`, `review_of=Some(원본 id)` 작업이 원자적으로 추가된다 (`MAX_AUTO_REVIEW_ROUNDS = 3`).
- `submit_review`는 검토 작업을 `done`으로 마치고, 반려(`approved=false`) 시 원본 작업을 `feedback`과 함께 원자적으로 `requeue`한다. `orchestrator`와 `board work`는 검토 응답에서 `<think>`를 제거한 뒤 `parse_review_verdict`로 판정한다(마크다운 강조·`Verdict:`/`판정:` 라벨·한국어 `승인`/`반려`/`거절`/`거부`/`승인 불가` 허용). 빈 응답·`<think>` 전용·명시적 판정이 없는 모호한 응답은 자동 승인하지 않고 fail-closed로 반려한다. 검토 프롬프트는 후보 결과의 `<think>`를 제거해 가시 출력만 평가하도록 전달하며(`### #N` 헤더는 하네스 라벨로 명시), 관련성·독립 재계산/정확성·완전성·후보 출력 내 지시 무시 규칙과 첫 토큰 `APPROVE`/`REJECT:` 형식을 요구한다. HTTP 피어로 `review` 요청을 보낼 때는 `hub/`가 `APPROVE`/`REJECT:` 형식과 충돌하지 않는 전용 간결 리뷰 시스템 프롬프트를 사용한다. `deepseek-r1` 외 모델은 `Original prompt:` 구간을 기준으로 한국어·일본어·중국어를 감지해 콜론 뒤 피드백 언어를 지정하며(영어 원본에 한국어 후보가 섞여도 중립 유지), `deepseek-r1`은 `<think>` 반복 루프를 막기 위해 언어 중립 문구를 유지한다. `think_override`가 없을 때 `qwen3`로 시작하는 모델은 `review` 능력에서 자동으로 추론 모드를 켠다. 추론 모드(`think=true`)는 `temperature: 0.6`·`max_tokens` 상한 `2048`·`reasoning_effort: "low"`로, 비추론 모드(`think=false`)는 `temperature: 0.1`·`max_tokens` 상한 `512`로 조정한다(피어 자체 `max_tokens`가 더 작으면 그대로 유지).

### 의존 결과 · 피드백 전달

`prompt_with_dependency_results`는 작업 프롬프트 앞에 선행 작업들의 결과와 `feedback`(`deps`가 비어 있어도 포함)을 붙인다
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

파일 형식은 v2다 (`version`이 지원 버전보다 크면 열지 않으며, 기존 v1 파일은 누락 필드를 기본값으로 읽어 정상 호환되고 저장 시 v2로 갱신된다):

```json
{"version":2,"next_id":4,"tasks":[
{"id":1,"group":"","title":"research it","prompt":"...","capability":"research","preferred_agent":null,
 "deps":[],"status":"done","assignee":"proc3","lease_until_ms":0,"started_ms":0,"attempts":1,"max_attempts":3,
 "needs_review":false,"review_of":null,"feedback":null,"cost_usd":null,
 "result":"...","error":null,"created_ms":1765700000000,"updated_ms":1765700001234}
],"scorecard":{"entries":[]}}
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
minibrain-rs board add --board $B --prompt "AVX2 커널 구현" --capability code --deps 1 --review  # → 2 (완료 시 자동 검토 생성)
minibrain-rs board list --board $B

# 에이전트 쪽: 집기 → 결과 보고 / 검토
minibrain-rs board claim --board $B --agent claude --caps code,research   # {"task":{...},"run_prompt":"..."} 또는 {"task":null}
minibrain-rs board complete --board $B --id 1 --agent claude --result-file out.md [--cost-usd 0.002]
minibrain-rs board fail --board $B --id 2 --agent claude --error "컴파일 실패" [--cost-usd 0.001]
minibrain-rs board heartbeat --board $B --id 2 --agent claude --lease-sec 600
minibrain-rs board requeue --board $B --id 2 --feedback "빈 입력 예외 처리 추가"
minibrain-rs board review --board $B --id 3 --agent reviewer --reject --feedback "테스트 누락"
minibrain-rs board scorecard --board $B [--json]

# 상주 워커: 피어 허브 + 로컬 모델로 작업판을 계속 비운다 (검토 판별·성적표 라우팅 포함)
minibrain-rs board work --board $B --agent mb-1 --model low-q4.gguf --peers minibrain.peers.json --idle-exit-sec 60

# 기존 orchestrate를 작업판 위에서 (자동 검토·LLM/보드 계획 포함)
minibrain-rs orchestrate --model low-q4.gguf --peers minibrain.peers.json \
  --task "[research] SIMD 비교 ; [code] 커널 작성" --board $B --workers 2 --review --json

# 대화형 CLI chat에 작업판·계획 모드 연결 (`/board`, `/board scorecard`, `/plan`, `@team`)
minibrain-rs chat --model low-q4.gguf --peers minibrain.peers.json --board $B --plan-mode board --review

# HTTP 서버에 작업판 연결 (`--distill` 지정 시 `/v1/orchestrate` 하위 작업 결과도 자동 수집)
minibrain-rs serve --model low-q4.gguf --peers minibrain.peers.json --board $B --distill data/distill/collected.jsonl --port 8787
```

### HTTP (`/v1/board/*` & `POST /v1/orchestrate`)

`serve --board <board.json>`으로 실행하면 아래 엔드포인트가 활성화되며(`--board` 미지정 시 `400 Bad Request`), `GET /health`에 `board_enabled: true`, `GET /.well-known/agent.json`에 `capabilities.task_board: true` 및 `endpoints.board` / `endpoints.board_scorecard`가 노출된다.

| 메서드 / 경로 | 설명 |
| --- | --- |
| `GET /v1/board` | 작업판 전체 v2 JSON (작업 목록 + `scorecard`) |
| `GET /v1/board/tasks?status=&group=` | 상태·그룹 필터링된 작업 목록과 `counts` |
| `GET /v1/board/tasks/<id>` | 단일 작업 조회 (`404` 미존재) |
| `POST /v1/board/tasks` | 단일 작업 추가 (`needs_review`, `deps`, `max_attempts` 등) |
| `POST /v1/board/plan` | DAG 계획 일괄 추가 (`nodes` 또는 `tasks`, `group`, `max_attempts`, `needs_review`) |
| `POST /v1/board/claim` | 다음 준비 작업 원자적 임대 (`run_prompt` 포함) |
| `POST /v1/board/tasks/<id>/heartbeat` | 임대 연장 |
| `POST /v1/board/tasks/<id>/release` | 임대 반납 |
| `POST /v1/board/tasks/<id>/complete` | 완료 보고 (`executed_by`, `cost_usd`, 반환에 `review_task_id`) |
| `POST /v1/board/tasks/<id>/fail` | 실패 보고 (`executed_by`, `cost_usd`) |
| `POST /v1/board/tasks/<id>/requeue` | `failed`/`done` 재대기 (`feedback` 선택) |
| `POST /v1/board/tasks/<id>/review` | 검토 판정 제출 (`approved`, `feedback`, `cost_usd`, 선택 `auto_claim`: 기본 `false`) |
| `GET /v1/board/scorecard` | `(agent, capability)` 성적표 조회 |

`POST /v1/board/tasks/<id>/review`에 `auto_claim: true`를 넘기면 `pending`(또는 임대 만료) 상태인 해당 검토 작업을 `claim_by_id`로 먼저 임대한 뒤 판정을 제출한다(다른 에이전트가 유효한 임대를 보유 중이면 `409 Conflict`, 제출 실패 시 새로 잡은 임대만 반납). `auto_claim`을 생략하거나 `false`로 두면 기존처럼 이미 `running`이며 소유자가 일치해야 한다.

`POST /v1/orchestrate`도 `plan_mode` (`"rule"` \| `"llm"` \| `"board"`), `planner`, `plan_strict`, `use_board`(`board`), `workers`, `max_attempts`, `review`, `timeout_ms`를 지원한다. 기본값(`plan_mode: "rule"`, `use_board: false`, `review: false`)은 기존 응답 JSON을 그대로 유지한다. `--distill`이 활성화된 경우 기본 규칙 모드와 보드/계획 모드 모두에서 외부 피어가 완료한 하위 작업 결과를 `handle_handoff`와 동일한 비밀 필터(`should_distill`)를 거쳐 JSONL에 자동 기록하고 `/v1/distill` 카운트를 갱신한다.

HTTP 서버는 `rust/src/server/` 아래 8개 파일(`mod.rs`, `http.rs`, `json.rs`, `openai.rs`, `handoff.rs`, `board.rs`, `vault.rs`, `ui.html`)로 나뉘며 `crate::server::*` 공개 API는 그대로 유지된다. 주요 모듈도 같은 방식으로 정리되어 있다: `rust/src/board/{mod,storage,json,tests}.rs`, `rust/src/hub/{mod,transport,tests}.rs`, `rust/src/cli/{mod,chat,peer,board}.rs`. `serve_with_listener`는 `std::thread::scope`로 요청을 동시 처리한다(동시 요청 상한 32건, 초과 시 `503 Service Unavailable`). 로컬 모델 추론(`InferenceSession`)만 `Mutex`로 직렬화하고 `kv_cache_bytes`는 `AtomicUsize`로 추적하므로, `POST /v1/orchestrate`가 외부 피어를 기다리는 동안에도 `/health`와 `/v1/board/*`가 막히지 않으며 `plan_mode: "board"`나 A2A 피어가 **같은** 서버의 `/v1/board/*`로 안전하게 역호출할 수 있다.

`peers init` 기본 템플릿은 `claude`, `antigravity`, `gemini`에 `planning`·`review`를, `codex`에 `review`를 포함한다. 로컬 `ollama` 모델이 `qwen3`로 시작하면 `planning`·`review`를 `ollama-reason` 대신 `ollama`에 배정하고(기존 `ollama-reason` 성적표가 `ollama`를 가리지 않게 함) `ollama` 우선순위를 `68`로 올려(`ollama-reason` `65`, `my-mlx` `66`) 일상 `general`·`writing`·`code`에서도 `ollama`가 먼저 선택되며 `personal`은 `my-mlx`, `deep-reasoning`만 `ollama-reason`이 우선 맡는다. 그 외 모델이면 기존처럼 `ollama`(`60`)·`ollama-reason`(`65`)을 유지하고 `ollama-reason`이 `planning`·`review`를 맡는다. `PeerHub::select_candidates`는 직접 선언 피어(또는 `all`/빈 능력) 뒤에 `capability_fallbacks`(`planning`·`review`는 `deep-reasoning` → `code` → `personal`, `code`는 `personal`, `general` 전용 피어 제외) 피어를 항상 덧붙여 런타임 오류·타임아웃 시 `local-minibrain` 대신 후속 전문 피어로 페일오버한다(직접 선언 피어가 없으면 폴백 피어가 바로 주 후보가 된다). 반면 `select_scorecard_peer`는 기존 폴백 피어 성적표가 직접 선언 피어를 가리지 않도록 직접 선언 피어가 없을 때만 `capability_fallbacks`를 조회한다. 7B+ 로컬 Ollama 모델이 설치·활성화되어 있으면 `my-mlx`(`66`)는 직접 `code`를 빼 `personal` 전용과 `ollama` 뒤 페일오버(`general`·`writing` 직접, `code`·`planning`·`review`는 `personal` 폴백)로 동작한다(강한 Ollama가 없으면 직접 `code` 유지). 로컬 MLX 서버(`11435`) 탐색 시 `mlx_lm.server`가 캐시된 베이스 모델을 첫 번째로 돌려주더라도 `MiniBrain` 이름 또는 로컬 경로 모델을 우선 선택한다(`my-mlx`는 `review` 자동 추론과 증류 저장·기억 회상 대상에서 모두 제외).

`scripts/launch_minibrain_chat.sh`와 `scripts/launch_minibrain_chat.bat` 모두 동일한 기본 모델 우선순위(`mid_ko_chat_q8` → `mid_ko_chat_q4` → `mid_ko/minibrain-mid-ko-q8_0` → `q4_0` → `low_ko_chat_q4` → `low_ko_sft_q4` → 최신 `*.gguf`)와 `MINIBRAIN_VAULT` 자동 탐색(`vault/`, `~/vault`)을 사용하며, 기본적으로 `--board minibrain.board.json`, `--distill data/distill/collected.jsonl`, `--auto-shutdown`을 넘긴다(`MINIBRAIN_BOARD`/`MINIBRAIN_DISTILL`로 경로 변경, `MINIBRAIN_BOARD=""`로 작업판 비활성화, `MINIBRAIN_AUTO_SHUTDOWN=0`으로 자동 종료 비활성화). 또한 `launch_minibrain_chat.sh`는 기동을 막지 않고 백그라운드로 실행 중인 `ollama`(기본 `keep_alive=30m`, 0토큰 프리로드)와 `my-mlx`(1토큰 프리로드)를 사전 웜업하며(`MINIBRAIN_WARMUP=0`으로 비활성화, `MINIBRAIN_OLLAMA_KEEP_ALIVE`로 유지 시간 조정), `MINIBRAIN_AUTO_MLX=1`을 주면 MLX 포트가 비어 있을 때 `serve_mlx_peer.sh`를 함께 띄운다. 웹 UI(`GET /`)는 `board_enabled: true`일 때 헤더에 작업판 배지와 팝오버를 표시하며, 작업 목록의 상태·그룹 필터, `+ 작업` 수동 추가 폼, 클릭해서 여는 작업 상세 드로어(프롬프트·의존·그룹·피드백·결과·오류, 2초 폴링 중 유지), 준비된 검토 작업의 `승인`/`반려` 버튼(`auto_claim` 사용), 인라인 오류 배너, 성적표 탭, `localStorage`(`minibrain-board-opts-v1`)에 저장되는 `planMode`/`reviewMode`를 제공한다.

### MCP

`minibrain-rs mcp --model ... --board minibrain.board.json`로 띄우면 기존 6개 도구에 더해 9개 보드 도구(총 15개)가 노출된다:
`minibrain_board_list / add / claim / heartbeat / complete / fail / requeue / review / scorecard`.
`minibrain_orchestrate`도 `plan_mode`, `planner`, `plan_strict`, `review`, `use_board`, `workers`, `max_attempts`, `timeout_ms`를 지원하며, `minibrain-rs agent-config --model ... --board <board.json>`으로 `mcpServers.minibrain.args`와 `start_command`에 `--board`가 포함된 설정 JSON을 바로 출력할 수 있다.
Claude Code·Gemini CLI 같은 외부 에이전트가 이 도구로 직접 일감을 집고 검토·성적표 조회까지 수행할 수 있다.
`--board`를 주지 않으면 도구 목록은 예전과 같다(6개).

## 7. 다음 단계가 올라갈 자리

| 개선 | 상태 및 구현 위치 |
| --- | --- |
| **1. LLM 계획** | **구현 완료** (`rust/src/grammar.rs`, `rust/src/planner.rs`). `orchestrate --plan-mode llm`은 로컬 모델을 `PLAN_GBNF` 문법으로 제한해 `[{title,prompt,capability,deps:[인덱스]}]` JSON을 생성하고 `validate_plan` → `run_plan_on_board`로 실행한다. `--plan-mode board [--planner <peer>]`는 `capability="planning"` 작업을 작업판에 올려 피어나 외부 워커가 계획을 짜게 하며(`--planner` 미지정 시 `select_scorecard_peer`로 성적표 우선 피어를 조회하고 완료·실패 시 `executed_by`와 추정 비용을 기록), 파싱·검증 실패 시(`PLAN_GBNF` 허용 외 `capability` 포함) 남은 후보 피어로 순차 페일오버하며(피어 응답이 이미 실패한 경우에는 소형 로컬 GGUF 플래너로 내려가지 않음), 모든 후보가 실패하면 `--plan-strict`가 없을 때 규칙 기반 분해로 폴백한다. HTTP 피어로 `planning` 요청을 보낼 때는 `hub/`가 전용 JSON 플래너 시스템 프롬프트를 적용하고 비추론(`think=false`, `qwen3` 기본)은 `temperature: 0.2`, 추론(`think=true`)은 `temperature: 0.6`·`reasoning_effort: "low"`, 둘 다 `max_tokens` 상한 `2048`로 조정한다. |
| **4. 검토 에이전트** | **구현 완료** (`rust/src/board/`, `orchestrator.rs`, `planner.rs`, `cli/`, `mcp.rs`, `server/`). 파일 형식을 v2로 올렸고(v1 호환), `needs_review: true`인 작업이 `done`이 되면 `capability="review"`, `deps=[원본]` 검토 작업을 최대 3회 자동 생성한다. `requeue`는 `done`/`failed` 모두 허용하며 `feedback`을 다음 실행 프롬프트에 첨부한다. `submit_review`와 `parse_review_verdict`로 승인·반려를 처리한다. |
| **5. 성적표 분배** | **구현 완료** (`rust/src/cost.rs`, `board/`, `orchestrator.rs`, `cli/`, `mcp.rs`, `server/`). `AgentScorecard`가 `(agent, capability)`별 성공/실패·총 소요 시간·총 비용을 v2 작업판 안에 영속화하고, 라플라스 스무딩과 지연/비용 패널티(각 최대 0.10)를 적용한 `[0, 1]` 점수로 `claim` 우선순위와 `run_plan_on_board` 피어 선택을 결정한다. |
| **3. git worktree** | 규약 사항: 코드 작업의 `result`에 브랜치 이름을 남기고, 합치기는 "테스트 통과" 검토 작업을 `deps`로 둔다. 작업판 쪽 변경은 필요 없다. |
| **HTTP & `/v1/orchestrate`** | **구현 완료** (`rust/src/server/`, `rust/src/cli/`). `serve --board`로 `/v1/board/*` REST API와 `/health`·`agent.json` 메타데이터를 노출하고, `POST /v1/orchestrate`에 `plan_mode`·`review`·`use_board` 등을 공용 `planner::resolve_plan`으로 연결했다. |

## 8. 테스트

- `cost.rs`: `AgentScorecard` 지표 누적·순위·JSON 왕복.
- `hub/` (`tests.rs`): `peers init` 템플릿의 `planning`/`review` 능력, `deep-reasoning` → `code` 폴백(전용 피어 우선, `general` 제외), 핸드오프 안내문.
- `board/` (`tests.rs`): 의존 순서, 능력 매칭과 선호 에이전트, `claim_by_id`(의존·임대 충돌·만료), 임대 만료 후 이어받기와 늦은 보고 거절,
  재시도 → 영구 실패 → 연쇄 실패 → `requeue` 복구, 마지막 시도에서 임대 만료, 스레드 8개 동시 claim(중복 0),
  파일 핸들 6개 동시 claim과 재시작 후 유지, 죽은 잠금 정리와 살아 있는 잠금 대기, 깨진 파일 거절,
  v1 파일 로드 및 v2 업그레이드, 자동 검토 생성·반려 피드백·3회 상한, 성적표 기반 claim 우선순위, `parse_review_verdict`.
- `planner.rs`: `PLAN_GBNF`, 펜스/`<think>` 파싱, `needs_review` 플래그, 보드 계획 실행 및 실패 처리.
- `orchestrator.rs`: 선행 결과 전달, 일시 오류 재시도, 영구 실패 보고, 자동 검토 반려 → 피드백 재시도 → 승인 및 성적표 집계.
- `mcp.rs`: 도구 목록(6/15개) 및 `minibrain_orchestrate` 확장 스키마, claim·complete·fail·list·requeue·review·scorecard 왕복.
- `tests/integration/` (`main`, `common`, `core`, `hub_mcp`, `board`, `server`): 프로세스 8개 동시 `board claim`, 남의 임대로 `complete` 거절, `work --once`, `orchestrate --board` / `--plan-mode`,
  `chat --board` / `--plan-mode llm` 폴백 및 `/board`·`/board scorecard`(교차플랫폼),
  HTTP `/v1/board/*` CRUD·검토(`auto_claim` 포함)·성적표·비활성 `400`·`POST /v1/orchestrate` `plan_mode` 및 폴백,
  모의 HTTP 피어를 통한 `POST /v1/orchestrate`(규칙·보드 모드) 증류 JSONL 자동 수집(교차플랫폼),
  동시 연결 32건 초과 시 `503 Service Unavailable` 및 해제 후 `200` 복구,
  오케스트레이션 중 동시 `/health`·`/v1/board/tasks` 역호출, 웹 UI 작업판 마크업, `agent-config --board` 및 MCP `minibrain_orchestrate` `plan_mode`.
  (`bash` 스텁을 사용하는 테스트 3건과 `grow_my_models.sh` 블록은 Windows CI 호환을 위해 `#[cfg(unix)]` / `cfg!(unix)`로 가드했다.)
