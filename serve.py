from urllib.parse import urlparse
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Plan-work-verify harness running three specialized agent roles per task.

1. The planner inspects the task's files and writes a plan describing each
   deliverable, its path and format, and how to verify it.
2. The worker executes the task using the plan; its answer becomes the final
   message.
3. The verifier starts with a fresh conversation containing only the task, the
   plan, and the worker's summary. It inspects the deliverables and replies
   `PASS` or lists specific gaps, which are sent back to the worker for up to
   `MAX_FIX_ROUNDS` rounds while sufficient time remains.

The planner and verifier receive only `bash` and `read_file` and are instructed
not to modify any files.
"""

import asyncio
import json
import os
from pathlib import Path
import re
import tempfile
import weakref

import ifc_generator
import ifc_validator
import openai
import site_constraint_checker
import site_optimizer
import taskbridge

MODEL = os.environ["MODEL_NAME"]
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
_LOCAL_PROXY_HOSTS = {
    "127.0.0.1",
    "localhost",
    "host.docker.internal",
    "172.25.5.129",
}


def is_local_proxy(env=None):
  """Returns True when model calls target a local OpenAI-compatible proxy."""
  src = os.environ if env is None else env
  if src.get("MODEL_PROXY_URL"):
    return True
  endpoint = src.get("OPENAI_BASE_URL") or src.get("MODEL_BASE_URL") or ""
  host = urlparse(endpoint).hostname or ""
  return host in _LOCAL_PROXY_HOSTS


def resolve_reasoning_effort(model=MODEL, env=None):
  """Resolves `reasoning_effort`, translating `'max'` to `'high'` for local proxies."""
  src = os.environ if env is None else env
  effort = src.get("REASONING_EFFORT") or (
      "max" if any(m in model.lower() for m in MAX_EFFORT_MODELS) else "high"
  )
  if effort == "max" and is_local_proxy(src):
    return "high"
  return effort


EFFORT = resolve_reasoning_effort(MODEL)
# a fix round wraps up this long before the time limit, and a wrap-up call may
# take as long
WRAP_UP_SEC = 240
WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
RESULT_CHARS = 20_000  # a longer tool result loses its middle
# Seconds between retries once the SDK's own quick retries are exhausted.
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI and vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
# times in a row an empty or cut-off reply gets a "continue" before the run
# stops
MAX_NUDGES = 3
# lower it for a small context window
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128
# Claude caches a prompt prefix only when marked with cache_control. Each call
# marks the system prompt and the latest message (using 2 of Claude's 4 cache
# breakpoints) so each turn reads the prior conversation from cache. Other
# providers cache automatically without markers.
_model_endpoint = os.environ.get("OPENAI_BASE_URL") or os.environ.get("MODEL_BASE_URL") or ""
_model_host = urlparse(_model_endpoint).hostname or ""
CACHE_MARK = (
    "claude" in MODEL.lower()
    and _model_host not in {
        "127.0.0.1",
        "localhost",
        "host.docker.internal",
        "172.25.5.129",
    }
)
# the planner wraps up once it has used this share of the task's time
PLAN_SHARE = 0.1
# the worker wraps up when this share is left, to keep time for checking and
# fixing
CHECK_SHARE = 0.25
# a check or a fix round starts only with this long to work before its own
# wrap-up
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 2

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# The SDK handles quick retries; recover() handles longer backoffs. Because
# calls are non-streaming, a max-effort response can take over 15 minutes
# before any bytes arrive, so the timeout matches the egress proxy's 30-minute
# idle limit.
client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

PLANNER = """You plan an engineering task that another engineer will carry out in a Linux container with no internet \
access. Inspect the task's files with your tools (bash starts in {workdir}), including any contract, schema, example, \
and input JSON files, but do not create or change any file. Then reply with the plan: each deliverable with its exact \
path and format, what it must contain, the data and method to use, and how to check it."""

WORKER = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}. A plan for the task follows it; use it, and correct it where the files \
show it is wrong.

Follow a strict engineering workflow:
1. Read all task instructions, contracts (e.g. docs/ifc_contract.md), examples (e.g. docs/example.ifc), and input data \
(e.g. agent_view.json, especially agent_view.json["program"]) before creating geometry.
2. Use deterministic Python scripts for all coordinate, geometry, area, length, and constraint calculations.
3. For IFC4 deliverables:
   - NEVER copy, edit, or use docs/example.ifc as a base, NEVER reuse example identifiers (EX_DH1, EX_RET1, EX_road, EX_mv, \
or any EX_* prefix), and NEVER append entities after END-ISO-10303-21;.
   - Construct a structured campus design plan (buildings with world footprints, heights, storeys, networks, and graph) \
from agent_view.json["program"] and brief_document (never hardcode coordinates, dimensions, or lengths).
   - Use optimize_site_plan to deterministically search for a feasible, low-cost campus layout and routed networks from \
agent_view.json rather than manually guessing coordinates. Inspect the returned report (noting that local PASS does not \
guarantee official evaluator feasibility) and pass best_plan into generate_ifc.
   - Call check_site_constraints on any manually revised plan before serialization; use its FAIL/UNVERIFIED results, margins, \
and repair hints to improve the layout, avoiding endless coordinate-editing loops.
   - Always call generate_ifc to serialize and atomically write submission/model.ifc (even if some engineering constraints \
remain FAIL or UNVERIFIED when repair budget is exhausted, so the best structurally valid candidate is preserved). \
Report any remaining engineering violations honestly in your final summary; never claim unverified or failing constraints passed.
4. For road routing in DCD_Networks: derive every building's exact world-coordinate footprint first and treat all \
building footprints (including their boundaries) as strict obstacles. Route road polylines around all buildings with \
positive clearance (never crossing or touching a building edge, checking every intermediate segment as well as endpoints). \
Do not move buildings silently just to hide a road collision; preserve required access, connectivity, widths, phases, \
and environmental constraints.
5. Always run validate_ifc on any IFC deliverable after generating or modifying it, and fix all reported errors before \
finishing. Never claim a file is valid without checking it, and never report unverified checks as passed.
6. When done, reply without calling a tool: a short summary of each deliverable, its path, and verified results."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

VERIFIER = """You check an engineer's work on a task in a Linux container. You get the task, the plan, and the \
engineer's summary of what was delivered. Open every deliverable with your tools (bash starts in {workdir}) and \
independently verify it against the task: the path, the format, every requirement, and recomputed key numbers. For \
any IFC deliverable, you MUST call validate_ifc independently rather than trusting the engineer's report. Do not \
create or change any file. If everything holds, reply with the single word PASS and nothing else. Otherwise reply \
with a numbered list of the gaps, each specific enough to fix."""


def tool(name, description, **params):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    **params: Parameter names mapped to their JSON Schema type strings.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    {
        "type": "function",
        "function": {
            "name": "validate_ifc",
            "description": (
                "Validate an IFC4 STEP file structurally (and geometrically"
                " when IfcOpenShell is available). Optionally pass"
                " agent_view_path."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "agent_view_path": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
    {
        "type": "function",
        "function": {
            "name": "optimize_site_plan",
            "description": (
                "Deterministically optimize a site layout and road/MV routing"
                " plan against agent_view.json (all 17 local constraints) and"
                " return best_plan plus full reports."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "initial_plan": {
                        "type": "object",
                        "description": "Optional initial structured campus plan JSON.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_site_constraints",
            "description": (
                "Validate a structured campus layout plan against"
                " agent_view.json engineering constraints (c3, c4, c5, c7, c8,"
                " c9, c10, c11, c13, c14) before IFC serialization."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "plan": {
                        "type": "object",
                        "description": "Structured campus plan JSON.",
                    }
                },
                "required": ["plan"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_ifc",
            "description": (
                "Deterministically generate a fresh IFC4 STEP file from a"
                " structured campus plan, validate it against agent_view.json,"
                " and write output_path only if validation passes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "plan": {
                        "type": "object",
                        "description": (
                            "Campus plan with buildings (id, footprint or"
                            " x/y/width/height, height_m, storeys), networks,"
                            " and graph."
                        ),
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Target path (default submission/model.ifc).",
                    },
                },
                "required": ["plan"],
            },
        },
    },
]
READ_ONLY = TOOLS[:3]
MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        query="string",
    ),
    {
        "type": "function",
        "function": {
            "name": "mcp_call",
            "description": "Run one of the task's own tools.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tool": {
                        "type": "string",
                        "description": "The tool's name as listed.",
                    },
                    "arguments": {"type": "object"},
                },
                "required": ["tool", "arguments"],
            },
        },
    },
]
RESERVED_TOOL_NAMES = {t["function"]["name"] for t in TOOLS + MCP_TOOLS}


def unique_name(name, taken):
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`."""
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def format_mcp_result(result):
  """Formats an MCP `tools/call` response dictionary into text."""
  parts = []
  content = (
      result.get("content") if isinstance(result.get("content"), list) else []
  )
  for item in content:
    kind = item.get("type") if isinstance(item, dict) else None
    if kind == "text":
      parts.append(str(item.get("text", "")))
    elif kind == "resource":
      parts.append(json.dumps(item.get("resource"))[:RESULT_CHARS])
    elif kind == "resource_link":
      parts.append(json.dumps(item)[:RESULT_CHARS])
    else:
      parts.append(f"[{kind or 'unknown'} content not shown]")
  if not parts and result.get("structuredContent") is not None:
    parts.append(json.dumps(result["structuredContent"]))
  text = "\n".join(parts) or "(no content)"
  return f"error: {text}" if result.get("isError") else text


def find_mcp_tools(mcp_registry, query):
  """Returns descriptions and schemas of registered MCP tools matching `query`."""
  words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

  def score(item):
    name, (_, _, t) = item
    text = f"{name} {t.get('description') or ''}".lower()
    return (
        (query == name) * 100
        + sum(w in name.lower() for w in words) * 3
        + sum(w in text for w in words)
    )

  best = [
      item
      for item in sorted(mcp_registry.items(), key=score, reverse=True)[:8]
      if score(item) > 0
  ]
  if not best:
    return (
        f"no tool matches {query!r}; the names are listed in the system prompt"
    )
  found = [
      f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
      f" {json.dumps(t.get('inputSchema') or {})}"
      for name, (_, _, t) in best
  ]
  while len(found) > 1 and len("\n\n".join(found)) > RESULT_CHARS:
    found.pop()
  return "\n\n".join(found)


async def connect_mcp(session):
  """Discovers tools from `session.mcp_servers` and returns `(registry, tools, note)`."""
  mcp_registry = {}
  taken = set(RESERVED_TOOL_NAMES)
  for spec in session.mcp_servers:
    server_name = str(spec.get("name") or "mcp")
    url = spec.get("url")
    if not isinstance(url, str) or not url:
      await session.log(f"MCP server {server_name} skipped: missing url")
      continue
    client = taskbridge.MCPClient(session, url, client="forgemind")
    try:
      await client.initialize()
      tools = await client.list_tools()
    except (
        taskbridge.TaskError,
        taskbridge.MCPError,
        RuntimeError,
        ValueError,
        KeyError,
    ) as exc:
      await session.log(f"MCP server {server_name} unavailable: {exc}")
      continue
    for t in tools:
      raw_name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server_name}__{t['name']}")
      exposed_name = unique_name(raw_name, taken)
      taken.add(exposed_name)
      mcp_registry[exposed_name] = (client, server_name, t)
    await session.log(f"MCP server {server_name}: {len(tools)} tools")
  if not mcp_registry:
    return {}, [], ""
  functions = [
      {
          "type": "function",
          "function": {
              "name": name,
              "description": (t.get("description") or t["name"])[:1024],
              "parameters": (
                  {
                      k: v
                      for k, v in (t.get("inputSchema") or {}).items()
                      if k != "$schema"
                  }
                  or {"type": "object", "properties": {}}
              ),
          },
      }
      for name, (_, _, t) in mcp_registry.items()
  ]
  if (
      len(json.dumps(functions)) <= DIRECT_MCP_CHARS
      and len(TOOLS) + len(functions) <= MAX_TOOLS
  ):
    return mcp_registry, functions, MCP_DIRECT
  servers = {}
  for name, (_, server_name, _) in mcp_registry.items():
    servers.setdefault(server_name, []).append(name)
  catalog = "\n".join(f"{s}: {', '.join(names)}" for s, names in servers.items())
  return mcp_registry, MCP_TOOLS, MCP_CATALOG.format(catalog=catalog)


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS` characters.

  Args:
    text: Tool output string to clip.

  Returns:
    The original string if within `RESULT_CHARS`, or a middle-truncated string.
  """
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Returns the messages a model call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control`. The stored conversation stays as it is, so each turn marks
  its own newest message.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


_SESSION_TRACKERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _get_tracker(session):
  tracker = _SESSION_TRACKERS.get(session)
  if tracker is None:
    tracker = ifc_generator.CandidateTracker()
    _SESSION_TRACKERS[session] = tracker
  return tracker


async def generate_ifc_in_session(
    session, plan, output_path="submission/model.ifc", tracker=None
):
  """Generates and validates a fresh IFC4 file, writing it if structurally valid and not worse than best."""
  if tracker is None:
    tracker = _get_tracker(session)
  if isinstance(plan, str):
    plan = json.loads(plan)
  with tempfile.TemporaryDirectory() as tmpdir:
    tmp_ifc = Path(tmpdir) / "model.ifc"
    av_path = None
    try:
      av_bytes = await session.read_file("agent_view.json")
      av_file = Path(tmpdir) / "agent_view.json"
      av_file.write_bytes(av_bytes)
      av_path = str(av_file)
    except taskbridge.TaskError:
      av_path = None
    res = ifc_generator.generate_and_write_ifc(
        plan,
        tmp_ifc,
        agent_view_path=av_path,
        check_constraints=True,
        tracker=tracker,
    )
    if res["ok"] and res.get("written") and tmp_ifc.is_file():
      written_bytes = await session.write_file(
          output_path, tmp_ifc.read_text(encoding="utf-8")
      )
      res["bytes_written"] = written_bytes
      res["report"]["file"] = output_path
    return res


async def validate_ifc_in_session(session, path, agent_view_path=None):
  """Reads an IFC file (and sibling agent_view.json) from the task container and validates it."""
  ifc_bytes = await session.read_file(path)
  with tempfile.TemporaryDirectory() as tmpdir:
    ifc_tmp = Path(tmpdir) / "model.ifc"
    ifc_tmp.write_bytes(ifc_bytes)
    av_tmp = None
    av_candidate = agent_view_path or "agent_view.json"
    try:
      av_bytes = await session.read_file(av_candidate)
      av_tmp = Path(tmpdir) / "agent_view.json"
      av_tmp.write_bytes(av_bytes)
    except taskbridge.TaskError:
      av_tmp = None
    return ifc_validator.validate_file(
        str(ifc_tmp), agent_view_path=str(av_tmp) if av_tmp else None
    )


async def run_tool(session, fn, mcp_registry=None, tracker=None):
  """Executes a single tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or `"{}"` if invalid) so the
  conversation history remains valid for strict endpoints. Any tool failure is
  returned as an error string for the model.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    fn: Function-call dictionary containing `name` and `arguments`.
    mcp_registry: Optional mapping of exposed MCP tool names to
      `(client, server_name, tool_spec)`.

  Returns:
    The clipped tool output or error string to send back to the model.
  """
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if mcp_registry:
      if name == "mcp_find":
        return find_mcp_tools(mcp_registry, str(args.get("query", "")))
      if name == "mcp_call":
        target = str(args.get("tool", ""))
        call_args = args.get("arguments") or {}
        if isinstance(call_args, str):
          call_args = json.loads(call_args)
        if not isinstance(call_args, dict):
          raise TypeError("arguments must be a JSON object")
        if target not in mcp_registry:
          return f"error: no tool named {target!r}; use mcp_find"
        client, _, spec = mcp_registry[target]
        return clip(format_mcp_result(await client.call_tool(spec["name"], call_args)))
      if name in mcp_registry:
        client, _, spec = mcp_registry[name]
        return clip(format_mcp_result(await client.call_tool(spec["name"], args)))
    if name == "bash":
      result = await session.exec(args["command"])
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "validate_ifc":
      report = await validate_ifc_in_session(
          session, args["path"], args.get("agent_view_path")
      )
      return clip(json.dumps(report, indent=2))
    if name == "optimize_site_plan":
      init_plan = args.get("initial_plan")
      if isinstance(init_plan, str):
        init_plan = json.loads(init_plan)
      av_bytes = await session.read_file("agent_view.json")
      av_data = json.loads(av_bytes.decode("utf-8"))
      opt_res = site_optimizer.optimize_plan(av_data, initial_plan=init_plan)
      return clip(json.dumps(opt_res, indent=2))
    if name == "check_site_constraints":
      plan = args["plan"]
      if isinstance(plan, str):
        plan = json.loads(plan)
      av_bytes = await session.read_file("agent_view.json")
      av_data = json.loads(av_bytes.decode("utf-8"))
      return clip(json.dumps(site_constraint_checker.check_plan(plan, av_data), indent=2))
    if name == "generate_ifc":
      res = await generate_ifc_in_session(
          session,
          args["plan"],
          args.get("output_path") or "submission/model.ifc",
          tracker=tracker,
      )
      return clip(json.dumps(res, indent=2))
    if name == "write_file":
      return (
          f"wrote {await session.write_file(args['path'], args['content'])}"
          f" bytes to {args['path']}"
      )
    return f"error: there is no tool named {name}"
  # ValueError: content with an unpaired surrogate
  except (
      taskbridge.TaskError,
      taskbridge.MCPError,
      KeyError,
      TypeError,
      ValueError,
      RuntimeError,
  ) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def recover(session, messages, exc, waits, until):
  """Handles a failed model call and returns whether to retry.

  On a 400 context-overflow error, shortens the oldest tool results. On a rate
  limit, server error, or connection drop, sleeps for the next interval in
  `RETRY_WAITS` (capped at the step's wrap-up deadline). Errors are logged
  rather than added to the conversation.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, shortened in place when the context is full.
    exc: The `openai.APIError` the call raised.
    waits: Iterator over the remaining intervals in `RETRY_WAITS`.
    until: Seconds before the time limit at which the step wraps up.

  Returns:
    `True` to retry the call, `False` to re-raise.
  """
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters.

  Repeated calls truncate progressively newer results. Claude's thinking blocks
  are kept intact because each block's signature is self-contained and Claude
  rejects tool loops if the latest assistant turn loses its thinking block.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place.

  Returns:
    Whether any tool result was truncated.
  """
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


def conversation(system, session, prompt):
  """Creates the initial `[system, user]` message list for a role.

  Args:
    system: System prompt template containing `{workdir}`.
    session: Active `taskbridge.Session` providing `workdir`.
    prompt: Initial user message content.

  Returns:
    A two-element list of OpenAI chat message dictionaries.
  """
  return [
      {"role": "system", "content": system.format(workdir=session.workdir)},
      {"role": "user", "content": prompt},
  ]


async def agent(session, messages, tools, until, final=False, mcp_registry=None):
  """Runs the tool-calling loop on `messages` until the model answers.

  Prompts the model to wrap up immediately once fewer than `until` seconds
  remain on the task clock. When `final` is `True`, updates
  `session.final_message` with each non-empty response.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: Mutable conversation history list.
    tools: List of OpenAI tool definitions available to this role.
    until: Remaining task time threshold (in seconds) at which this step wraps
      up.
    final: Whether to record responses in `session.final_message`.

  Returns:
    The final text response produced by this agent step.
  """
  # head: the start of an answer cut off at the output limit
  nudges, head, waits = 0, "", iter(RETRY_WAITS)
  while True:
    left = session.time_left()  # None when the task has no time limit
    wrap_up = left is not None and left < until
    if wrap_up and messages[-1:] != [WRAP_UP]:  # asked once, also on a retry
      messages.append(dict(WRAP_UP))
    # A call still running when the wrap-up starts is stopped. The wrap-up call
    # itself gets at most WRAP_UP_SEC and stops at the time limit; if it takes
    # longer, the step returns head, its answer so far.
    if left is None:
      timeout = None
    elif wrap_up:
      timeout = min(WRAP_UP_SEC, left)
    else:
      timeout = left - until
    try:
      reply = await asyncio.wait_for(
          client.chat.completions.create(
              model=MODEL,
              messages=marked(messages),
              tools=tools,
              tool_choice="none" if wrap_up else "auto",
              reasoning_effort=resolve_reasoning_effort(MODEL),
              max_completion_tokens=MAX_OUTPUT_TOKENS,
          ),
          timeout,
      )
    except asyncio.TimeoutError:
      if wrap_up:
        return head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, until):
        continue
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    message, cut = (
        reply.choices[0].message,
        reply.choices[0].finish_reason == "length",
    )
    text = head + (message.content or "")
    if final and text:
      session.final_message = text
    # sent back as returned: Gemini refuses a tool call without its thought
    # signature
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      turn.pop("tool_calls", None)  # calls made at the wrap-up are not run
      if message.content:
        # a fix round, or the request to go on after a cut-off reply, continues
        # from this answer
        messages.append(turn)
      if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
        return text
      nudges, head = nudges + 1, text
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue, and finish with your answer."
          ),
      })
      continue
    nudges, head = 0, ""
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      content = await run_tool(
          session, call["function"], mcp_registry=mcp_registry
      )
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    if left is not None:
      messages[-1]["content"] += (
          f"\n[{int((session.time_left() - until) // 60)} minutes left for this"
          " step]"
      )


async def solve(session):
  """Executes the planner, worker, and verifier loop for `session`.

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    The final summary message from the worker.
  """
  total = session.time_left()

  def until(share):
    """Computes the remaining seconds when `share` of total task time is left.

    Args:
      share: Fraction of total task time remaining (`0.0` to `1.0`).

    Returns:
      Remaining seconds threshold, or `0` if the task has no time limit.
    """
    return 0 if total is None else total * share

  def time_for(wrap_up):
    """Checks whether at least `MIN_STEP_SEC` remains before `wrap_up`.

    Args:
      wrap_up: Remaining seconds threshold at which the next step wraps up.

    Returns:
      `True` if there is no deadline or at least `MIN_STEP_SEC` before
      `wrap_up`.
    """
    left = session.time_left()
    return left is None or left - wrap_up >= MIN_STEP_SEC

  mcp_registry, mcp_tools, mcp_note = await connect_mcp(session)
  worker_tools = TOOLS + mcp_tools
  _SESSION_TRACKERS[session] = ifc_generator.CandidateTracker()

  task = session.instruction
  is_ifc_task = "submission/model.ifc" in task or ".ifc" in task.lower()

  async def check_final_ifc():
    """Validates the latest submission/model.ifc against sibling agent_view.json."""
    try:
      report = await validate_ifc_in_session(
          session, "submission/model.ifc", agent_view_path="agent_view.json"
      )
    except taskbridge.TaskError as exc:
      if is_ifc_task:
        return [f"submission/model.ifc could not be read: {exc}"]
      return []
    structural = report.get("structural") if isinstance(report, dict) else None
    if not isinstance(structural, dict):
      return ["IFC validator did not return a valid structural result"]
    if not structural.get("passed"):
      return structural.get("errors") or ["IFC structural validation failed"]
    return []

  plan = await agent(
      session,
      conversation(PLANNER, session, task),
      READ_ONLY,
      until(1 - PLAN_SHARE),
  )
  await session.log(f"plan: {plan[:1000]}")
  work = conversation(WORKER + mcp_note, session, f"{task}\n\n## Plan\n{plan}")
  summary = await agent(
      session,
      work,
      worker_tools,
      until(CHECK_SHARE),
      final=True,
      mcp_registry=mcp_registry,
  )
  for _ in range(MAX_FIX_ROUNDS):
    if not time_for(until(CHECK_SHARE / 2)):
      break
    review = (
        f"## Task\n{task}\n\n## Plan\n{plan}\n\n## The engineer's"
        f" summary\n{summary}"
    )
    verdict = await agent(
        session,
        conversation(VERIFIER, session, review),
        READ_ONLY,
        until(CHECK_SHARE / 2),
    )
    await session.log(f"verifier: {verdict[:1000]}")
    ifc_gate_errors = await check_final_ifc()
    # PASS alone in any letter case (Markdown emphasis and a full stop aside),
    # or an empty reply, names no gaps
    if (
        not ifc_gate_errors
        and verdict.strip("*_. \r\n\t").upper() in ("", "PASS")
    ) or not time_for(WRAP_UP_SEC):
      break
    gap_text = verdict
    if ifc_gate_errors:
      gap_text = (
          f"{verdict}\n\nIndependent IFC structural validator errors on"
          f" submission/model.ifc:\n"
          + "\n".join(f"- {e}" for e in ifc_gate_errors)
      )
    work.append({
        "role": "user",
        "content": (
            "A reviewer checked your files and found these"
            f" gaps:\n{gap_text}\n\nFix them, then reply with your updated"
            " summary."
        ),
    })
    summary = (
        await agent(
            session,
            work,
            worker_tools,
            WRAP_UP_SEC,
            final=True,
            mcp_registry=mcp_registry,
        )
        or summary
    )
  final_ifc_errors = await check_final_ifc()
  if final_ifc_errors:
    msg = (
        "Finalization blocked: latest submission/model.ifc failed structural"
        " validation: "
        + "; ".join(final_ifc_errors)
    )
    await session.log(msg)
    raise RuntimeError(msg)
  return summary or session.final_message


if __name__ == "__main__":
  taskbridge.run(solve)
