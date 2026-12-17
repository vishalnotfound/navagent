# Autonomous 3D Navigation Agent

An LLM agent that turns a natural-language request ("Use case B obstacles and limit altitude to 4 m") into
structured constraints. It then plans up to three distinct drone routes through a 3D scene of box obstacles,
validates every route exactly and recommends one.

The LLM decides which tool to call next. Deterministic code does all the geometry: it generates, validates,
measures and ranks routes, proves infeasibility, and decides the final status. The model cannot invent a route
or a number.

```powershell
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json
```

## Results

All four [required runs](results) used GPT-6 Luna with medium reasoning through the OpenAI Responses API.
The first three shared one session. Case C started independently. The [retry demo](logs/fault_injection_demo_result.json)
uses the offline stub. To rerun the sequence, use `python scripts/reproduce_results.py --provider openai`.

| file | request | status | R1 | R2 | R3 |
|---|---|---|---|---|---|
| [`result_A.json`](results/result_A.json) | Find three routes and recommend the shortest. | `ok` | 9.922 m / 0.511 m, −y side of O1 | 9.922 m / 0.511 m, +y side | 11.437 m / 0.510 m, over O1 |
| [`result_B.json`](results/result_B.json) | Use case B obstacles and limit altitude to 4 m. | `ok` | **9.903 m / 0.500 m, through the 1 m gap between O1 and O2** | 9.909 m / 0.500 m, +y side | 10.850 m / 0.500 m, gap at floor level |
| [`result_B_clearance.json`](results/result_B_clearance.json) | Now find the route with the greatest clearance among the feasible routes. | `ok` | 15.509 m / **3.000 m** | 16.216 m / 3.000 m | 14.827 m / 2.573 m |
| [`result_C.json`](results/result_C.json) | Find three routes and recommend the shortest. | `infeasible` | proven: `WALL_SEPARATES_START_GOAL` | | |

The cells give length / minimum clearance. The routes in each result are pairwise 2.0–4.9 m apart, well above
the 1.5 m distinctness rule.

![Case B routes](docs/result_B.svg)

Things worth noticing:

- **Case B has a knife-edge passage.** O1 (y ≥ 3) and O2 (y ≤ 2) leave a gap of exactly 1.0 m, which is
  2 × the 0.5 m clearance. A route can pass only in the plane y = 2.5, at exactly 0.5 m from both boxes. The
  brief counts touching the clearance as valid.
  - `check_feasibility` reports this as a `tight_passage`.
  - The agent then runs a planner in `exact_clearance` mode and finds the shortest route in the scene, at
    9.903 m.
  - The default planners keep a 0.01 m safety margin and cannot see the gap.
- **Case B: the altitude cap removes the over-the-top route.** O1's clearance zone reaches 5.5 m, above the
  4 m cap. The route from request A that went over O1 is re-validated, fails `altitude` and is listed under
  `rejected_routes`. A new +y route improves on the previous one by 0.013 m and ranks second.
- **Case B, clearance:**
  - 3.000 m is the best possible clearance, because the start and goal are themselves exactly 3 m from O1.
  - Among the routes that reach it, the shortest is recommended (tie-break on length).
  - All three routes carried over from the previous request had 0.500 m minimum clearance.
- **Case C is proven infeasible.** The proof is analytic, and the agent makes no planning attempt: the wall
  spans the whole y–z cross-section, so every point between x = 4 and x = 6 is within 0 m of it.

Pictures of all four runs: [A](docs/result_A.svg), [B](docs/result_B.svg),
[B clearance](docs/result_B_clearance.svg), [C](docs/result_C.svg). Sample logs, including a run with
simulated tool failures, are in [`logs/`](logs/INDEX.md).

## Setup

Python 3.10 or newer.

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt
```
```powershell
New-Item -ItemType Directory -Force "$HOME/.config/vavetek"
Copy-Item .env.example "$HOME/.config/vavetek/.env" -Confirm
```

Edit `~/.config/vavetek/.env` to choose the LLM. One setting, `LLM_PROVIDER`, selects it:

| `LLM_PROVIDER` | what it uses | settings |
|---|---|---|
| `openai` | Responses API for GPT-6 Luna, Chat Completions for other models | `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY` |
| `ollama` | a local [Ollama](https://ollama.com) server; pick a model with tool support, e.g. `qwen2.5:7b-instruct` or `llama3.1` | `OLLAMA_HOST`, `OLLAMA_MODEL` |
| `stub` (default) | a deterministic offline policy that talks to the agent through the same tool-calling protocol; used by the tests | none |

For GPT-6 Luna, set `LLM_PROVIDER=openai`, `OPENAI_MODEL=gpt-6-luna` and
`OPENAI_REASONING_EFFORT=medium`. The supported effort levels are `none`, `low`, `medium`, `high`, `xhigh`
and `max`. This adapter omits `temperature` for Luna and uses the Responses API so reasoning can stay
enabled during tool calls. A custom endpoint must support Responses for this model.
See the [GPT-6 Luna model guide](https://developers.openai.com/api/docs/models/gpt-6-luna).

Keep secrets outside the project. Environment variables take precedence, followed by project `.env` settings and then the user configuration. `--provider` on the command line overrides `LLM_PROVIDER` for one run.

## Run

The required sequence. Requests 1–3 share one session:

```powershell
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json --session results/session_AB.json
```
```powershell
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session results/session_AB.json
```
```powershell
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session results/session_AB.json
```
```powershell
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

To run all of them at once (this deletes the old session first, and also rewrites `logs/` and `docs/`):

```powershell
python scripts/reproduce_results.py --clean-logs
```

Command-line options:

- `--scene`: the scene file. Its folder is also where "case B" is looked up.
- `--request`: the request text.
- `--out`: the result file to write.
- `--session`: keeps constraints, validated routes and history between calls. A missing file is created.
- `--log-dir`: where the JSONL log goes (default `logs`).
- `--provider`: overrides `LLM_PROVIDER` for this run.

The exit code is `0` whenever a result file was written, including `infeasible`, `not_found` and `error`
results. It is `1` only if the result file itself could not be written.

## Tests

```powershell
python -m pytest
```

The tests run offline with stub or scripted LLMs and need no key or network.

| required case | tests |
|---|---|
| successful run | `test_successful_run_case_a`, `test_session_replans_and_keeps_other_constraints`, `test_cli_success_writes_a_valid_result`. Each route is re-checked by an independent dense-sampling validator and the schema is checked with `jsonschema`. |
| invalid route | `test_invalid_route_is_rejected_and_the_agent_retries`: the generator is patched to return a route through O1 for two attempts; the route is rejected with `obstacle_clearance` and the agent retries. Also `test_each_check_can_fail` and `test_whole_segments_are_checked_not_only_waypoints`. |
| infeasible scene | `test_infeasible_scene_case_c`, `test_start_inside_obstacle_is_proven_infeasible`, `test_wall_made_of_two_boxes_is_proven_by_the_grid`, `test_no_proof_means_not_found_not_infeasible` |
| malformed input | `test_malformed_scene` (7 variants: bad JSON, missing fields, wrong types, min > max, …), `test_missing_scene_file_and_empty_request`, `test_corrupt_session_is_malformed_input`, `test_request_for_a_missing_scene_is_malformed_input` |
| simulated tool failure | `test_simulated_tool_failure_is_retried`, `test_persistent_tool_failure_gives_error_result`, `test_llm_failure_after_bounded_retries` |

The suite also covers:

- exact geometry, checked against dense sampling;
- the published example routes (10.277 / 0.6, 10.576 / 0.8, 12.382 / 0.8);
- ranking tie-breaks and distinct selection;
- the attempt budget;
- bad tool calls from the model;
- the OpenAI adapter (fake client) and the Ollama adapter (`httpx.MockTransport`);
- provider selection and request interpretation;
- the CLI as a subprocess.

## Architecture

```mermaid
flowchart TB
    CLI["run.py / navagent.cli<br/>parse args, exit 0 when a result is written"] --> RUN["agent.loop.run_request<br/>load scene or session, build state"]
    RUN --> LOOP["Agent loop<br/>messages + tool specs, max 30 steps,<br/>LLM retries 3x with backoff"]
    LOOP <-->|"chat(messages, tools)"| LLM{{"LLM client (LLM_PROVIDER)<br/>OpenAI-compatible | Ollama | Stub"}}
    LOOP -->|tool calls| TB["ToolBox<br/>argument checks, 3 retries per tool,<br/>fault injection, finish-time cross-check"]
    TB --> T1["update_constraints<br/>scene refs, obstacles, caps, preference"]
    TB --> T2["check_feasibility<br/>proofs + tight passages"]
    TB --> T3["generate_routes<br/>one attempt = one generator call"]
    TB --> T4["rank_routes"]
    TB --> T5["get_state / finish"]
    T3 --> GEN["planning.generator<br/>direct | visibility_graph | grid_astar | max_clearance<br/>(+ exact_clearance mode)"]
    GEN --> VAL["validation.validate_route<br/>exact segment-box distance, bounds,<br/>altitude, distance, structure"]
    VAL --> POOL[("AgentState pool<br/>valid routes, rejected routes, attempts")]
    T4 --> RANK["ranking + distinct<br/>sort, tie-breaks, 1.5 m rule"]
    RANK --> POOL
    T2 --> FEAS["feasibility.analyze<br/>start/goal, distance bound,<br/>wall proof, conservative grid"]
    LOOP --> RES["agent.result.build_result<br/>status from validated routes and proofs,<br/>metric-based explanation"]
    RES --> OUT[/"result.json (schema-checked)"/]
    RES --> SES[/"session.json"/]
    TB -.-> LOG[/"logs/*.jsonl"/]
    LOOP -.-> LOG
```

One request, step by step:

1. **Interpret.** The LLM reads the request and the current state (constraints, preference, routes kept from
   the session). It calls `update_constraints` with only the fields the user changed. "case B" resolves to
   `case_b.json` in the folder of `--scene`, and is confined to that folder.
2. **Check feasibility.** If infeasibility is proven, the LLM calls `finish` and no attempts are spent. The
   same check reports tight passages.
3. **Search.** Each completed `generate_routes` call (one generation plus validation of everything it
   returned) is one attempt, at most 12 per request. A call that fails is retried and costs no attempt. Every candidate is
   validated before it can enter the pool. A failed candidate comes back to the model with its failed checks,
   and the model retries with another strategy or margin.
4. **Rank and finish.** `rank_routes` sorts the pool and picks up to three mutually distinct routes, always
   including the best one.
   - Every `finish` call and the final output check compare recognized request changes with the applied
     constraints. The model can correct discrepancies. `finish` is refused at most twice for this reason;
     the third time it is accepted and the result reports the conflict. Unresolved conflicts produce
     `LLM_FAILURE` and leave the session unchanged.
   - A request that names something missing (for example "case D" with no `case_d.json`) ends at once with
     `MALFORMED_INPUT`.
   - The cross-check covers the wording recognized by `navagent/nl.py`.
   - The model must continue until it finds three routes, proves infeasibility or uses all 12 attempts.
5. **Result.** Code, not the model, writes the result: status, ranking, metrics (3 decimals) and an
   explanation that quotes computed numbers. The result is checked against `schema/result.schema.json` before
   it is written.

### Tools the LLM can call

| tool | what it does |
|---|---|
| `get_state` | Current constraints, preference, validated routes, attempts used. |
| `update_constraints` | Changes the preference, `max_altitude`, `max_distance`, `clearance`, `start`/`goal`, `obstacles_from_scene` ("case B"), `load_scene`, `add_obstacles` and `remove_obstacle_ids`. Routes already in the pool are re-validated, and each change is logged. |
| `check_feasibility` | Tries to *prove* that no valid route exists, and lists tight passages. Not an attempt. |
| `generate_routes` | One attempt. Arguments: `strategy`, `num_routes` (1–5), `extra_margin` (0–5 m) and `exact_clearance`. Returns validated candidates, rejected candidates with failed checks, and `distinct_routes`. |
| `rank_routes` | Ranking by the current preference, plus pairwise separations. |
| `finish` | Ends the request, with a one-line decision summary. |

## How the geometry works

- **Exact clearance.** The distance from a segment to a box is a convex, piecewise-quadratic function along
  the segment. The validator evaluates it exactly: at the breakpoints and at each piece's stationary point. It
  never samples, so a segment that clips a box corner between two waypoints is always caught. Bounds and the
  altitude cap are checked at the waypoints, which is exact because the allowed region is convex. Tolerance
  is 1e-6, so touching the clearance is valid.
- **Route generators.**

  | strategy | method | notes |
  |---|---|---|
  | `direct` | the straight segment | |
  | `visibility_graph` | Dijkstra over nodes on the edges of the obstacle boxes, inflated by the clearance at several layers; edges are validated exactly and vectorised with numpy | about 0.1 s |
  | `grid_astar` | A\* over a 26-connected lattice of about 20k nodes; a node is usable only if its clearance covers half an edge (a Lipschitz bound), so lattice edges are safe | |
  | `max_clearance` | maximin (bottleneck) path via union-find, then the shortest path that keeps that bottleneck | best for the clearance preference |

  Every raw path is then tightened by refinement:
  - string pulling;
  - partial shortcuts;
  - a pattern-search local optimiser that keeps the clearance as a hard constraint;
  - waypoint pruning;
  - a cap of 30 waypoints.
- **Alternatives.** Each later route reruns the search with a penalty on edges near corridors already found,
  first at a 3 m radius and then at 2 m. A guard rejects alternatives that hug an earlier route. This finds the
  −y, +y and over-the-top corridors in case A in one 0.1 s call.
- **Safety margin vs. exact clearance.** By default the planners keep 0.01 m of extra clearance, so rounding
  waypoints to 4 decimals can never break validity. When `exact_clearance` is set, they plan at exactly the
  required clearance and keep full-precision waypoints where rounding would break a route. That is the only
  way through a passage exactly 2 × clearance wide.
- **Distinctness.** The brief's rule is applied literally: sample both routes every 0.02 m; two routes are
  distinct if some point of one is at least 1.5 m from every point of the other, in either direction. The
  selection aims higher: first at least 2.0 m in *both* directions, then 1.55 m in both, then 1.55 m in
  either. The achieved separations are reported under `distinctness`.
- **Ranking.**
  - `shortest` sorts by ascending length; `clearance` sorts by descending minimum clearance.
  - Ranking uses unrounded metrics. Primary values within 0.001 m tie. The other metric then decides,
    followed by fewer waypoints and lexicographic waypoint order. Output metrics use three decimals.

## Status logic and honesty

| status | when | `shortfall` |
|---|---|---|
| `ok` | 3 distinct validated routes | — |
| `partial` | 1–2 distinct validated routes after all 12 attempts | `budget_exhausted` (`SEARCH_BUDGET_EXHAUSTED`); the reason says how many attempts were used. A shortfall is never claimed as proven. |
| `infeasible` | 0 routes and a proof | `proven`, with the proof's code and a concrete reason |
| `not_found` | 0 routes after 12 attempts, no proof | `budget_exhausted` |
| `error` | malformed input, unresolved request conflicts, early model failure, or exhausted tool or LLM retries | `error.code`: `MALFORMED_INPUT`, `LLM_FAILURE`, `TOOL_FAILURE`, `OTHER` |

Honesty rules:

- Every reported route is re-validated when the result is built.
- `infeasible` requires one of these proofs:
  - **`START_OR_GOAL_INVALID`**: the start or goal is outside the bounds, above the cap, or within the
    clearance of an obstacle.
  - **`DISTANCE_LIMIT`**: the straight line is already longer than `max_distance`.
  - **`WALL_SEPARATES_START_GOAL`**, analytic: one obstacle covers the whole cross-section. The test uses the
    farthest corner of the cross-section, which is exact because distance to a box is convex.
  - **`WALL_SEPARATES_START_GOAL`**, by grid: a conservative grid marks a cell blocked only if every point in
    it is provably within the clearance of one obstacle. Flood fill then shows that the start and goal cells
    are disconnected.
- If the model stops with no proof and fewer than three routes before 12 attempts, the result is `error` with
  `LLM_FAILURE`. A search that exhausts all 12 attempts without a proof or route returns `not_found`.

## Failure handling

- **Tool failures.**
  - An unexpected exception in a tool is retried up to 3 times, and every retry is logged as `tool_retry`.
  - After the last retry, the model gets `{"ok": false, "tool_failure": true}` and can try something else.
  - A generator batch counts once after validation, even when empty or fully rejected. Failed calls and retries are logged separately.
  - Bad arguments from the model (unknown tool, invalid JSON, an unknown strategy, a negative distance)
    return a structured error. They are not retried and cost no attempt.
- **Simulated failures.** `NAV_FAULT_INJECTION=generate_routes:2` makes the generator fail twice;
  `generate_routes:always` makes it always fail, which gives an `error` / `TOOL_FAILURE` result.
- **LLM failures.**
  - A failed call is retried 3 times with exponential backoff; after that the result is `error` with code
    `LLM_FAILURE`.
  - A model that answers in prose is nudged twice and then stopped.
  - Tool calls written as JSON in the text are recovered, which helps with small local models.
- **Malformed input.** A bad scene, a bad session, an empty request, a missing `--scene` or a request that
  names a scene file that does not exist writes an `error` result with code `MALFORMED_INPUT`, and the exit
  code is still 0. A corrupt session is never overwritten.

## Sessions

With `--session`, each call loads the previous constraints, validated routes and history, and saves them
again after any non-error result. The save is atomic.

- Routes carried over from an earlier request are re-validated against the new constraints. Routes that
  still pass compete in the ranking; routes that fail are reported in `rejected_routes` with the failed check.
- In request B, A's over-the-top route fails `altitude`, A's −y route fails `obstacle_clearance` (O2 is too
  close), and A's +y route survives.
- Each change is listed under `constraint_changes` with its old and new value and its source, for example
  `obstacles O1 → O1, O2 (case_b.json)`.

## Logs

Each run writes `logs/<UTC time>-<scene>-<id>.jsonl`. Each line is one event:

- the model's tool choices and short reasoning (`llm_response`);
- every tool call and result;
- retries and failures;
- every attempt;
- one `validation` event per candidate, with its failed checks;
- constraint changes;
- feasibility proofs;
- the final decision.

[`logs/INDEX.md`](logs/INDEX.md) maps the sample logs to the results.

## Assumptions

- **The drone is a point and obstacles are closed axis-aligned boxes.**
  - Clearance is the Euclidean distance from the route to the box surface.
  - A route must stay inside the bounds (inclusive) with z ≤ `max_altitude`.
  - Length is the sum of the segment lengths.
  - The bounds and the altitude cap need no clearance.
- **"Use case B obstacles and limit altitude to 4 m"** replaces the obstacle set with case B's and sets the cap
  to 4 m. Everything else is kept from the session: start, goal, bounds, clearance, `max_distance` and
  preference.
  - `scene_id` stays `"A"`, the session's base scene; the obstacle source is recorded in `constraint_changes`.
  - Loading a whole scene ("switch to case C") is a separate intent, `load_scene`.
- **"The greatest clearance among the feasible routes"** switches the preference to `clearance`, under the
  constraints of request B, and searches for high-clearance routes. The routes found earlier stay in the pool
  and are re-ranked with the new ones, so both readings are covered: re-rank what exists, and find the best.
- **"Find three routes"** asks for three distinct routes; one or two after 12 attempts gives `partial`.
- **An attempt is one completed generation and validation batch.** Feasibility checks and failed calls consume no attempts.
- **The literal distinctness rule is the acceptance criterion;** the 2.0 m target is a preference. Two routes
  that share the start and goal can still be distinct, because the rule asks for *some* point far from the
  other route.
- **Waypoints are rounded to 4 decimals** unless rounding would break an exact-clearance route.

## Limitations

- **Live model choices can vary.** The submitted runs used GPT-6 Luna. Ollama was tested offline
  with a simulated endpoint. The offline stub recognizes only the phrasings in `navagent/nl.py`.
- **Infeasibility proofs are sufficient conditions, not complete ones.** An infeasible scene that needs a
  subtler argument (for example a maze whose blocked cells are narrower than one grid cell) ends `not_found`,
  never `infeasible`.
- **`DISTANCE_LIMIT` uses only the straight-line bound.** If every route around the obstacles is longer than
  `max_distance` while the straight line is not, the result is `not_found` with that explanation.
- **A `partial` shortfall is never proven.** The code always reports it as `budget_exhausted`.
- **The planners are near-optimal, not certified optimal.** In case A the margin-free optimum around O1 is
  about 9.903 m; the reported routes, which keep the 0.01 m margin, are 9.922 m.
- **Max-clearance routes follow lattice structure.** They can have up to about 20 waypoints and are refined
  but not perfectly smooth.
- **The scene model is limited.** Obstacles are static boxes only: no rotated boxes, no other shapes, no
  dynamics.

## Project layout

```
run.py                      entry point (python run.py --scene ... --request ... --out ...)
navagent/
  cli.py                    argparse, exit codes
  config.py                 settings from env / .env (LLM_PROVIDER, ...)
  scene.py                  strict scene parsing, Constraints, "case B" resolution
  geometry.py               exact point/segment-box distances (scalar + numpy)
  validation.py             the route validator (the single source of truth for validity)
  feasibility.py            infeasibility proofs, tight-passage detection
  distinct.py, ranking.py   1.5 m distinctness rule, ranking and tie-breaks, distinct selection
  describe.py               plain-language route descriptions for explanations
  nl.py                     deterministic request reading (stub policy + finish-time cross-check)
  planning/                 generator tool: visibility graph, lattice A*, maximin, refinement
  llm/                      OpenAI-compatible, Ollama, stub and scripted clients
  agent/                    loop, tools, state, prompts, result builder, session, JSONL event log
tests/                      offline tests (python -m pytest)
scripts/                    reproduce_results.py, plot_routes.py (SVG, no plotting library)
results/, logs/, docs/      required outputs, sample logs, route pictures
```
#   n a v a g e n t  
 