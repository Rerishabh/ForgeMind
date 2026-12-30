# Plan-Verify: Planner, Worker, and Verifier on Claude Opus 5.5

Builds on [`minimal`](../minimal/) by extending the same agent loop into three distinct roles: **Planner, Worker, and Verifier**. Each role operates in a separate conversation using `google-cloud/claude-opus-5-5`.

To inspect the exact changes from the minimal starter, run:

```bash
diff -u ../minimal/serve.py serve.py
```

## How It Works

The implementation wraps `minimal`'s tool-calling loop in a reusable `agent()` function. It retains backoff retries and context-overflow trimming while accepting a message history, tool list, and step deadline.

The main `solve()` function coordinates three stages:

### 1. Planner

Tools: `bash`, `read_file`

The planner explores the project files and creates a structured implementation plan covering:

- Every required deliverable.
- Expected file paths and formats.
- Engineering methods and implementation strategy.
- Verification criteria for each deliverable.

### 2. Worker

Tools: `bash`, `read_file`, `write_file`

The worker receives the original task instruction and the planner's implementation plan. It produces the required deliverables, writes the output files, and generates the summary used as `final_message`.

### 3. Verifier

Tools: `bash`, `read_file`

The verifier starts a fresh conversation containing only:
- The original task instruction.
- The planner's implementation plan.
- The worker's final summary.

It does not receive the worker's intermediate reasoning. Instead, it independently inspects the generated deliverables and responds with either:

- `PASS` if the deliverables satisfy the requirements.
- A numbered list of issues requiring correction.

Any reported issues are sent back to the worker for another implementation pass. The workflow supports up to **two verification-and-fix rounds**.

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
- Otherwise, the stage is skipped to avoid starting a tool-less turn.
- Each stage's final wrap-up call receives up to 4 minutes (`WRAP_UP_SEC`).

## Project Files

| File | Purpose |
|---|---|
| `serve.py` | Multi-role agent loop, time budgeting, and role prompts |
| `taskbridge.py` | Serve protocol implementation shared across Python samples |
| `requirements.txt` | Pinned `openai` and `websockets` dependencies |
| `submission.yaml` | Model declaration, build command, and server startup command |

## Model Configuration

The default model is `google-cloud/claude-opus-5-5`.

You can change `model_api` in `submission.yaml` to another supported model listed in [`docs/models.md`](../../docs/models.md).

The implementation reads the following environment variables:

| Variable | Purpose |
|---|---|
| `OPENAI_BASE_URL` | OpenAI-compatible API endpoint |
| `OPENAI_API_KEY` | API authentication key |
| `MODEL_NAME` | Model identifier |
| `MAX_OUTPUT_TOKENS` | Maximum output token budget; defaults to `32000` |

`MAX_OUTPUT_TOKENS` can also be configured through the `env:` section of `submission.yaml`.

## Customization

The following configuration points are available near the top of `serve.py`:

- `PLANNER`: Planner role instructions.
- `WORKER`: Worker role instructions.
- `VERIFIER`: Verifier role instructions.
- `PLAN_SHARE`: Planner time allocation.
- `CHECK_SHARE`: Worker deadline allocation.
- `WRAP_UP_SEC`: Final wrap-up time.
- `MIN_STEP_SEC`: Minimum time required to start a verification or fix stage.

These settings allow you to adjust the balance between planning, implementation, and independent verification.

## Limitations

Like the `minimal` starter, this implementation does not call task MCP servers. Consequently, `kit check` reports a warning at the `mcp` stage.

The planner-worker-verifier architecture improves task decomposition and introduces an independent deliverable review, but successful verification still depends on the quality of the generated artifacts and the verifier's checks.
