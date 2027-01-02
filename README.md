# ForgeMind: Planner, Worker, and Verifier for Physical Engineering

**ForgeMind** is a deterministic-first, multi-agent harness submission for Google's **Physical Engineering's Last Exam (PLE)**. It builds on the `minimal` starter by extending its agent loop into three distinct roles: **Planner, Worker, and Verifier**.

The system combines structured task planning, tool-driven implementation, independent deliverable inspection, and deterministic engineering utilities within the PLE submission environment.

> Built for the Physical Engineering's Last Exam (PLE) competition.

**Repository:** [Rerishabh/ForgeMind](https://github.com/Rerishabh/ForgeMind)  
**Submission:** `plan-verify`  
**Declared model:** `google-cloud/claude-opus-5-5`  
**Frozen commit:** `bfe6067b5b690151ebe7d8556f2b73c9f3fceabd`

---

## How It Works

ForgeMind wraps the starter's tool-calling loop in a reusable `agent()` function. The function supports message histories, configurable tool lists, step deadlines, backoff retries, and context-overflow trimming.

The main `solve()` function coordinates three stages.

### 1. Planner

**Tools:** `bash`, `read_file`

The Planner explores the task files and produces a structured implementation plan covering:

- Required deliverables.
- Expected file paths and output formats.
- Engineering methods and implementation strategy.
- Verification criteria for each deliverable.

Its objective is to establish a clear implementation strategy before work begins.

### 2. Worker

**Tools:** `bash`, `read_file`, `write_file`

The Worker receives the original task instruction and the Planner's implementation plan.

It is responsible for:

- Producing the required deliverables.
- Writing output files in the expected locations.
- Applying the specified engineering methods.
- Generating a final summary used as `final_message`.

### 3. Verifier

**Tools:** `bash`, `read_file`

The Verifier starts a fresh conversation containing only:

- The original task instruction.
- The Planner's implementation plan.
- The Worker's final summary.

It does not receive the Worker's intermediate reasoning. Instead, it independently inspects the generated deliverables and returns either:

- `PASS` when the deliverables satisfy the requirements.
- A numbered list of issues requiring correction.

Reported issues are sent back to the Worker for another implementation pass. The workflow supports up to **two verification-and-fix rounds**, subject to the remaining task time.

---

## Time Budget Allocation

Each role operates within the task's overall time budget.

| Stage | Deadline / Allocation | Constant |
|---|---|---|
| Planner | Wraps up after 10% of total task time is used | `PLAN_SHARE` |
| Worker | Wraps up when 25% of total task time remains | `CHECK_SHARE` |
| Verifier | Wraps up when 12.5% of total task time remains | Calculated deadline |
| Fix round | Wraps up when 4 minutes remain | `WRAP_UP_SEC` |

Additional safeguards:

- Verification or fix stages start only when at least 2 minutes remain before their wrap-up deadline (`MIN_STEP_SEC`).
- A stage is skipped if insufficient time remains, avoiding an incomplete tool-less turn.
- Each stage's final wrap-up call receives up to 4 minutes.
- The overall task deadline constrains all three roles and subsequent correction rounds.

---

## Engineering Components

In addition to the multi-agent workflow, the repository contains engineering-oriented modules and standalone solver packages.

| Component | Purpose |
|---|---|
| `serve.py` | Multi-role agent loop, orchestration, time budgeting, and role prompts |
| `taskbridge.py` | Shared task-serving protocol implementation |
| `site_optimizer.py` | Site optimization functionality |
| `site_constraint_checker.py` | Site constraint checking |
| `ifc_generator.py` | IFC model generation |
| `ifc_validator.py` | IFC validation |
| `wind_diaphragm/` | Standalone wind diaphragm engineering solver |
| `seismic_diaphragm/` | Standalone seismic diaphragm engineering solver |
| `mep_routing/` | Standalone MEP routing engineering utilities |
| `requirements.txt` | Python dependencies |
| `submission.yaml` | Model declaration, build configuration, and server startup command |

The standalone engineering packages provide additional solver and validation work. Their results should not be confused with official PLE competition scores or task-artifact coverage.

---

## Model Configuration

The default model declared in `submission.yaml` is:

```yaml
model_api: google-cloud/claude-opus-5-5
```

The model can be changed to another supported model listed in [`docs/models.md`](docs/models.md).

The implementation supports the following environment variables:

| Variable | Purpose |
|---|---|
| `OPENAI_BASE_URL` | OpenAI-compatible API endpoint |
| `OPENAI_API_KEY` | API authentication key |
| `MODEL_NAME` | Model identifier |
| `MAX_OUTPUT_TOKENS` | Maximum output token budget; defaults to `32000` |

`MAX_OUTPUT_TOKENS` can also be configured through the `env:` section of `submission.yaml`.

### Model evaluation transparency

The declared model and the model used in a compatibility run must be distinguished.

- The submission declares `google-cloud/claude-opus-5-5`.
- A local single-task compatibility run used a LiteLLM alias backed by **Gemini 3.5 Flash-Lite**, not genuine Claude Opus 5.5.
- That run completed the `data-center-site-model` task with a recorded reward of `1.0`.
- No genuine Claude Opus 5.5 evaluation result is claimed.

The compatibility run demonstrates that the local evaluation pipeline can execute a task through the configured model proxy. It does not establish Claude-specific performance or full competition generalization.

---

## Customization

The following configuration points are available near the top of `serve.py`:

| Setting | Purpose |
|---|---|
| `PLANNER` | Planner role instructions |
| `WORKER` | Worker role instructions |
| `VERIFIER` | Verifier role instructions |
| `PLAN_SHARE` | Planner time allocation |
| `CHECK_SHARE` | Worker deadline allocation |
| `WRAP_UP_SEC` | Final wrap-up time |
| `MIN_STEP_SEC` | Minimum time required to start a verification or fix stage |

These settings allow the balance between planning, implementation, and independent verification to be adjusted without changing the overall three-role architecture.

---

## Validation and Engineering Evidence

Validation was performed against the frozen repository state.

### Repository and harness validation

| Check | Result |
|---|---|
| Frozen Git commit | `bfe6067b5b690151ebe7d8556f2b73c9f3fceabd` |
| Working tree | Clean at final audit |
| Repository files | 121 |
| Repository size, excluding `.git` | Approximately 3.2 MB |
| Offline test suite | 108 passed |
| `kit validate` | Passed |
| Submission file validation | Passed |
| File validation | Passed |
| Docker build | Passed |

`kit validate` confirmed that the submission declaration was accepted with `google-cloud/claude-opus-5-5` and the configured `egress none` policy.

The local `kit check --no-smoke` also passed submission, file, and build checks. Its model preflight did not pass because the local LiteLLM proxy was stopped and unavailable at `host.docker.internal:4000`.

These checks establish repository, packaging, and harness validation. They do not establish successful access to the declared Claude model.

### Engineering solver evidence

The repository also contains independently tested engineering work.

| Component | Recorded result |
|---|---|
| Data Center site model | Official local grader score: `1.000` |
| MEP routing | Six targeted tests passed |
| Seismic diaphragm | Combined development/held-out score: approximately `0.904833` |
| Wind diaphragm | Combined development/held-out score: approximately `0.742332` |

These are component-level engineering results, not an aggregate PLE competition score.

### Wind diaphragm example

The standalone wind diaphragm solver produced the following recorded design and validation results:

| Metric | Result |
|---|---:|
| Optimized design cost | `$300,436.53` |
| Capital cap | `$310,000.00` |
| Remaining budget | `$9,563.47` |
| W12 hard-satisfaction record | `true` |
| Assigned zones | `12 / 12` |
| Deck capacity overruns | `0` |
| Diaphragm drift | `0.118 in` against a `0.55 in` limit |
| Pier drift | `0.013 in` against a `0.84 in` limit |

The recorded baseline cost was `$171,415.15`, but that baseline was infeasible because of engineering constraint violations. The optimized result should therefore not be interpreted as proof of a globally optimal design or as a result certified across all PLE tasks.

---

## Competition Artifact Coverage

The official PLE development artifact audit identified:

- **1 of 29** official development tasks with usable artifacts.
- **28 of 29** official development tasks without usable artifacts.
- Three additional standalone directories were ignored by `kit artifacts` because their names did not match official task IDs:
  - `mep_routing/`
  - `seismic_diaphragm/`
  - `wind_diaphragm/`

Those three directories are separate engineering records. They are not additional official task artifacts and are not subdivisions of the 28 missing tasks.

The existing Data Center artifact was recognized as usable by the artifact checker. Its manifest records an earlier harness commit, so it should not be represented as an artifact generated from the final frozen commit.

**Important scope limitation:** The available evidence does not demonstrate complete evaluation across all 29 public development tasks or the 56 hidden Stage 2 tasks. Component-level solver results, offline tests, and a single-task compatibility run are not substitutes for full competition evaluation.

---

## Limitations

- The implementation does not call task MCP servers. Consequently, `kit check` reports a warning at the MCP stage.
- The declared Claude Opus 5.5 model was not genuinely evaluated in the recorded local compatibility run.
- Full official development artifact coverage was not achieved.
- Standalone solver scores do not establish generalization to the complete PLE task set.
- Independent verification depends on the quality of the generated deliverables and the verifier's inspection criteria.
- Verification and correction rounds are constrained by the remaining task time.

---

## Reproducibility

The final repository state used for this documentation is:

```text
Repository: Rerishabh/ForgeMind
Branch:     main
Commit:     bfe6067b5b690151ebe7d8556f2b73c9f3fceabd
```

The repository was frozen at this commit for the final audit. Validation results and engineering records should be interpreted in the context of their individual run manifests and provenance.

For the official competition framework, see:

- [Google Research PLE](https://github.com/google-research/ple)
- [Physical Engineering's Last Exam on Kaggle](https://www.kaggle.com/competitions/physical-engineerings-last-exam)
