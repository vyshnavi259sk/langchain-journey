"""
Day 51: LLM Compiler -- planning a DAG of tool calls with EXPLICIT
dependency edges (instead of Day 50's implicit, strictly-ordered list),
then dispatching every task whose dependencies are already satisfied
CONCURRENTLY via a thread-pool "Task Fetching Unit", with a Joiner that
can trigger a bounded replan when the gathered evidence isn't enough.

Day 50 (`day50_rewoo_agent.py`) built ReWOO: Planner commits to the whole
plan once, a Worker then runs every step IN ORDER with zero LLM calls,
and a Solver writes the final answer. That flattened ReWOO's LLM-call
count to exactly 2 regardless of plan length -- a real win whenever a
plan's steps are genuinely just *data*-dependent on each other. But
ReWOO's Worker never asks whether two steps are *actually* independent of
each other; it just runs the list top to bottom, one `#E<n>` resolved at
a time. Two Search calls with nothing in common still wait behind each
other, paying two round trips' worth of wall-clock time even though
nothing stops them running at the same moment. LLM Compiler (Kim, Mo,
Mishra, Ferudun Demirci, Youn, Pon, Cao, Zhang, Hooper, Sohoni, Chen,
Ahluwalia, Qiao, Chen, Sheng, Keutzer, Gholami, Mahoney, Shenker, Stoica,
2023 -- "An LLM Compiler for Parallel Function Calling") fixes exactly
this gap: the Planner now emits a directed acyclic graph of tasks, where
each task explicitly names *which other task ids* it depends on, and a
Task Fetching Unit dispatches every task whose dependencies are already
done, as soon as they're done, running every independent branch of the
DAG in parallel instead of in sequence. A Joiner then reads the gathered
evidence and decides `Finish` (answer now) or `Replan` (the evidence
wasn't enough -- go back to the Planner with what's already known), the
same bounded-escalation shape Day 31's Corrective RAG used for grading
retrieved documents, applied here to grading an entire DAG's worth of
tool evidence instead.

What the concept is: `plan -> fetch -> join -> (END | plan)`, where `plan`
is the only place an LLM decides *what tasks exist and how they depend on
each other*, `fetch` is pure concurrent, deterministic tool execution (no
LLM call, ever), and `join` is the only other place an LLM runs -- deciding
whether the evidence already gathered answers the question, or whether a
bounded number of additional planning rounds are needed. The structural
bet LLM Compiler makes on top of ReWOO's: most of a tool-heavy task's
independent sub-queries don't need to wait on each other at all, only on
whatever they actually share data with -- and a DAG, not a list, is the
structure that lets a fixed-cost executor discover that and exploit it.

Important components and how they work:

- **`Task` / `TaskDAG` (`pydantic.BaseModel`)** -- Day 19/40/50's
  structured-output pattern, now carrying an explicit `dependencies: List[int]`
  field per task (a list of other tasks' `idx` values) instead of relying,
  as Day 50's `#E<n>` substitution did, on a later step simply being
  listed after the step it needs. A later task's `tool_input` can still
  reference an earlier task's output as a plain value (`"$1 - $2"`), but
  the DAG's edges -- not the list order -- are what the Task Fetching Unit
  actually waits on.
- **`generate_dag()`** -- `PLANNER_PROMPT | llm | StrOutputParser()`,
  parsed with `PydanticOutputParser` (Day 19/37/48/49/50's model-agnostic
  path). On a parse failure it falls back to a single independent `Search`
  task over the raw question -- Day 37/49/50's "a malformed output should
  never be worse than the safe middle ground" fallback philosophy. On a
  *replan* round it is also shown every task id already resolved, so it
  only needs to add the tasks still missing, not regenerate the whole DAG.
- **`execute_dag_parallel()`, the Task Fetching Unit** -- the entire new
  idea versus Day 50's Worker. One `threading.Event` per task id; a task's
  thread blocks only on its *own* dependencies' events before running, so
  two tasks with disjoint dependency sets are free to run on different
  threads at the same moment. Every call (`_search_service()`) sleeps
  `CALL_LATENCY` seconds to simulate a real network round trip to a
  health-check endpoint, so the parallel speed-up Demo 1/2 measure is a
  genuine wall-clock effect, not an artifact of instant dict lookups. A
  task's own failure is caught and stored as an `"ERROR: ..."` evidence
  string -- Day 9/10/40/50's tool-error contract -- and, critically, does
  NOT propagate to any OTHER task's thread except one that explicitly
  depends on the failed task's id; every unrelated branch of the DAG
  finishes exactly as if the failure never happened.
- **`execute_dag_sequential()`** -- the same DAG, the same tool calls, run
  one task at a time with no concurrency at all -- kept only as Demo 2's
  measurement baseline, standing in for what Day 50's Worker would have
  cost on the identical task graph.
- **`JoinerDecision` / `generate_join_decision()`** -- a second
  `PydanticOutputParser`-backed LLM call, Day 31's bounded-escalation shape
  (`add_conditional_edges` routing to `END` or back to `"plan"`, capped by
  `MAX_REPLANS`) applied to an entire gathered-evidence set instead of one
  retrieved document: `action: Literal["Finish", "Replan"]`, with an
  `answer` field populated only when finishing.

Why it matters: a production task that fans out into several independent
lookups -- checking four microservices' health, pricing three vendors,
reading two unrelated API endpoints -- pays for that fan-out exactly once
in wall-clock time under a DAG-aware executor, instead of once per lookup
under a sequential one; the LLM-call cost stays the same shape as ReWOO's
(flat in the number of tool calls, now flat *or better* in wall-clock
time too), and the bounded Joiner/replan loop gives the system a way to
notice an incomplete first pass and fix it itself, a capability ReWOO's
Solver -- which only ever writes a final answer, never asks for more
evidence -- does not have at all.

Practical implementation completed today: `day51_llm_compiler.py`. A
`SERVICE_HEALTH` knowledge base holds five microservices' simulated p99
latency readings; `_search_service()` fuzzy-matches a query against it by
word overlap (Day 50's pattern) after a real `CALL_LATENCY` sleep, and
`Calculator` evaluates arithmetic the same `ast`-based, no-`eval()` way
Day 50 did. Demo 1 runs a 3-task DAG (two independent Search tasks feeding
one dependent Calculator) through the full `plan -> fetch -> join` graph
and proves, from the Task Fetching Unit's own recorded start/end
timestamps, that the two Search tasks' execution windows genuinely
overlap and that total wall-clock time is close to ONE `CALL_LATENCY`,
not two. Demo 2 measures `execute_dag_parallel()` against
`execute_dag_sequential()` directly (no LLM involved) on four independent-
task-count DAGs (N = 1, 2, 4, 8), tabulating real, measured speedup that
grows with N while N = 1 shows no speedup at all (nothing to parallelize).
Demo 3 exercises the bounded replan loop end to end: a deliberately
incomplete first plan (one Search task) reaches a Joiner that correctly
decides `Replan`, a second Planner call adds the missing Search task, and
the second Joiner call finishes with the right two-service comparison --
4 total LLM calls, 1 replan, confirmed. The exercise proves three things
the DAG shape specifically enables: fault isolation (one task's Search
miss reports `"ERROR: ..."` and propagates only to the ONE Calculator that
depends on it, while two sibling independent Search tasks finish
correctly and concurrently regardless); submission-order independence (a
dependent task listed BEFORE its dependency in the task list still waits
correctly, because the Task Fetching Unit waits on dependency events, not
list position); and the Planner's malformed-output fallback (a single
independent `Search` task over the raw question). Verified offline today,
fully, exit code 0, every demo and exercise assertion passed. No new
dependencies -- `langgraph`, `langchain-core`, and `pydantic` are already
in `requirements.txt` (Days 7/19/40/50); `threading` and
`concurrent.futures` are Python standard library, already used the same
way in `day34_observability_tracing.py`. No new environment variables --
`GROQ_API_KEY` is reused exactly as in every prior agent day, optional
throughout; `.env.example` is updated below to say so for this file
specifically.
"""

import ast
import operator as op
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Literal, Optional, Tuple, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

try:
    from langgraph.graph import StateGraph, END
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langgraph'. Install with: pip install langgraph"
    ) from exc

try:
    from langchain_groq import ChatGroq
except ImportError:  # pragma: no cover - optional dependency
    ChatGroq = None  # type: ignore[assignment,misc]

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def build_llm():
    """A real ChatGroq instance if a key is configured, else None -- the
    same optional-live-model switch every agent day since Day 9 has used."""
    if GROQ_API_KEY and ChatGroq is not None:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)
    return None


# ---------------------------------------------------------------------------
# A small internal "microservice health" knowledge base the Search tool
# looks up. Each call sleeps CALL_LATENCY seconds to simulate a real
# network round trip to a health-check endpoint, so Demo 1/2's wall-clock
# measurements reflect a genuinely I/O-bound workload, not instant dict
# lookups -- the exact shape of task this repo's parallel executor exists
# to speed up.
# ---------------------------------------------------------------------------
CALL_LATENCY = 0.25  # seconds per simulated Search round trip

SERVICE_HEALTH: Dict[str, str] = {
    "auth service p99 latency": "The auth service reported a p99 latency of 120ms.",
    "billing service p99 latency": "The billing service reported a p99 latency of 340ms.",
    "search service p99 latency": "The search service reported a p99 latency of 95ms.",
    "notifications service p99 latency": "The notifications service reported a p99 latency of 410ms.",
    "inventory service p99 latency": "The inventory service reported a p99 latency of 180ms.",
}


def _search_service(query: str) -> str:
    """Return the SERVICE_HEALTH entry whose distinguishing service name
    (the first word of its key -- 'auth', 'billing', 'search',
    'notifications', 'inventory') appears in `query`, after a simulated
    network round trip. Matching on just that one distinctive word (not
    every shared word) matters here specifically: every key also shares
    'service', 'p99', and 'latency' with every other key, so a plain
    word-overlap score would call ANY query asking about service latency
    a 'match', even one naming no real service at all -- exactly the
    false-positive the exercise's deliberately-unmatched query is written
    to catch. Returns an explicit miss message instead of raising, so an
    unresolved query becomes a reported observation -- Day 9/10/50's
    tool-error contract."""
    time.sleep(CALL_LATENCY)
    query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    for key, value in SERVICE_HEALTH.items():
        service_name = key.split()[0]
        if service_name in query_tokens:
            return value
    return f"ERROR: no matching service found for query: {query!r}"


_MS_NUMBER_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*ms\b")
_GENERIC_NUMBER_RE = re.compile(r"(?<![A-Za-z])-?\d+(?:\.\d+)?")


def _extract_number(text: str) -> float:
    """Pull the measured number out of a Search result sentence, so a
    Calculator task can consume it -- 'reported a p99 latency of 340ms.'
    -> 340.0. A millisecond-suffixed number is preferred first, since
    'p99' in every SERVICE_HEALTH sentence would otherwise itself look
    like a number ('99') to a naive digit search; the plain-number regex
    is tried second, guarded against matching digits glued onto a letter
    (still skipping 'p99'), so a chained Calculator evidence string like
    '220' (no 'ms' suffix at all) still extracts correctly. Raises if the
    referenced evidence has no number at all (including an upstream
    'ERROR: ...' string), so a Calculator task that depends on a failed
    task fails loudly instead of silently."""
    match = _MS_NUMBER_RE.search(text)
    if match:
        return float(match.group(1))
    match = _GENERIC_NUMBER_RE.search(text)
    if match:
        return float(match.group(0))
    raise ValueError(f"No number found in evidence text: {text!r}")


_ALLOWED_BINOPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv}
_ALLOWED_UNARYOPS = {ast.USub: op.neg}


def _safe_eval(expr: str) -> float:
    """Evaluate `expr` (numbers, + - * /, parentheses only) by walking a
    parsed ast.Expression through an explicit allow-list of node types --
    Day 50's pattern, never Python's own eval()."""
    node = ast.parse(expr, mode="eval").body

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _ALLOWED_BINOPS:
            return _ALLOWED_BINOPS[type(n.op)](_eval(n.left), _eval(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _ALLOWED_UNARYOPS:
            return _ALLOWED_UNARYOPS[type(n.op)](_eval(n.operand))
        raise ValueError(f"Unsupported expression element: {ast.dump(n)}")

    return _eval(node)


def _format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.1f}"


def run_tool(tool: str, resolved_input: str) -> str:
    """Dispatch a single task's already-reference-resolved input to the
    named tool. The only place an actual tool runs; everything above this
    line is pure lookup/arithmetic, everything below is planning,
    scheduling, or judging evidence."""
    if tool == "Search":
        return _search_service(resolved_input)
    if tool == "Calculator":
        return _format_number(_safe_eval(resolved_input))
    return f"ERROR: unknown tool {tool!r}"  # pragma: no cover - Literal rules this out


# ---------------------------------------------------------------------------
# The Planner's structured-output schema -- unlike Day 50's Plan, every
# Task names its own dependencies EXPLICITLY (a list of other tasks' idx
# values) rather than relying on list order, since the Task Fetching Unit
# below needs real dependency edges to know which tasks are free to run
# concurrently.
# ---------------------------------------------------------------------------
class Task(BaseModel):
    idx: int = Field(description="This task's unique integer id, e.g. 1, 2, 3.")
    tool: Literal["Search", "Calculator"] = Field(description="Which tool this task calls.")
    tool_input: str = Field(
        description=(
            "The tool's input. May reference an earlier task's output as "
            "$<idx> (e.g. '$1 - $2') in place of a literal number."
        )
    )
    dependencies: List[int] = Field(
        default_factory=list,
        description="idx values of tasks this one must wait for before it can run. Empty if independent.",
    )


class TaskDAG(BaseModel):
    tasks: List[Task] = Field(description="Every task needed so far, each with explicit dependencies.")


PLAN_PARSER = PydanticOutputParser(pydantic_object=TaskDAG)

PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You plan a DAG of tool calls for a question -- every task "
            "names its own dependencies EXPLICITLY so independent tasks "
            "can run at the same time. Two tools are available:\n"
            "- Search[query]: looks up one microservice's p99 latency in "
            "an internal health-check store. Returns a sentence "
            "containing a number.\n"
            "- Calculator[expression]: evaluates +, -, *, /, parentheses. "
            "May reference an earlier task's output as $<idx> instead of "
            "a literal number.\n\n"
            "Give every task the FEWEST dependencies it can truthfully "
            "have: two Search tasks that don't need each other's results "
            "must both have an empty dependencies list, even if they "
            "appear in the same plan, so they can be dispatched at the "
            "same time. Only a task that actually reads another task's "
            "output (via $<idx>) should depend on it.\n\n"
            "{already_done}\n\n{format_instructions}",
        ),
        ("human", "{question}"),
    ]
).partial(format_instructions=PLAN_PARSER.get_format_instructions())


def build_planner_chain(llm) -> Runnable:
    return PLANNER_PROMPT | llm | StrOutputParser()


def generate_dag(question: str, chain: Runnable, prior_evidence: Optional[Dict[int, str]] = None) -> TaskDAG:
    """Ask the planner for the DAG (or, on a replan round, just the tasks
    still missing). Falls back to a single independent Search task over
    the raw question -- Day 37/49/50's fallback philosophy -- if the reply
    doesn't parse into a valid TaskDAG."""
    if prior_evidence:
        already_done = (
            "Evidence already gathered (do not redo these task ids, only "
            f"add what's still missing): {prior_evidence}"
        )
    else:
        already_done = "No evidence has been gathered yet."
    raw = chain.invoke({"question": question, "already_done": already_done})
    try:
        return PLAN_PARSER.parse(raw)
    except (OutputParserException, ValidationError):
        next_idx = max((prior_evidence or {}).keys(), default=0) + 1
        return TaskDAG(tasks=[Task(idx=next_idx, tool="Search", tool_input=question, dependencies=[])])


# ---------------------------------------------------------------------------
# The Task Fetching Unit -- deterministic, NO LLM call at all, and the
# entire new idea versus Day 50's sequential Worker: a threading.Event per
# task id lets each task's thread block ONLY on its own dependencies,
# so two tasks with disjoint dependency sets run concurrently on separate
# threads instead of waiting behind each other.
# ---------------------------------------------------------------------------
_REF_RE = re.compile(r"\$(\d+)")


def _resolve_tool_input(tool: str, tool_input: str, evidence: Dict[int, str]) -> str:
    def replace(match: "re.Match[str]") -> str:
        idx = int(match.group(1))
        if idx not in evidence:
            raise KeyError(f"${idx} referenced before it was produced")
        value = evidence[idx]
        if isinstance(value, str) and value.startswith("ERROR:"):
            raise ValueError(f"upstream task ${idx} failed, cannot continue: {value}")
        return str(_extract_number(value)) if tool == "Calculator" else value

    return _REF_RE.sub(replace, tool_input)


def execute_dag_parallel(
    tasks: List[Task], prior_evidence: Optional[Dict[int, str]] = None
) -> Tuple[Dict[int, str], List[Tuple[int, float, float]]]:
    """Dispatch every task whose dependencies are already satisfied as
    soon as they're ready, running independent tasks concurrently on a
    thread pool. Returns (evidence, timeline); timeline is a list of
    (idx, start, end) tuples -- proof, not assertion, of which tasks
    actually overlapped in wall-clock time. A task's own failure is
    caught and stored as an 'ERROR: ...' evidence string instead of
    raising (Day 9/10/50's tool-error contract), and since it's caught
    INSIDE the task's own thread, it never propagates to any sibling
    task's thread -- only to a task that explicitly depends on it, via
    _resolve_tool_input() above."""
    evidence: Dict[int, str] = dict(prior_evidence or {})
    new_tasks = [t for t in tasks if t.idx not in evidence]
    events: Dict[int, threading.Event] = {idx: threading.Event() for idx in evidence}
    for idx in evidence:
        events[idx].set()
    for t in new_tasks:
        events.setdefault(t.idx, threading.Event())

    lock = threading.Lock()
    timeline: List[Tuple[int, float, float]] = []

    def run_one(task: Task) -> None:
        for dep in task.dependencies:
            events[dep].wait()  # blocks only THIS task's own thread
        start = time.monotonic()
        try:
            resolved = _resolve_tool_input(task.tool, task.tool_input, evidence)
            result = run_tool(task.tool, resolved)
        except Exception as exc:
            result = f"ERROR: {exc}"
        end = time.monotonic()
        with lock:
            evidence[task.idx] = result
            timeline.append((task.idx, start, end))
        events[task.idx].set()

    if new_tasks:
        with ThreadPoolExecutor(max_workers=len(new_tasks)) as pool:
            futures = [pool.submit(run_one, t) for t in new_tasks]
            for f in futures:
                f.result()
    return evidence, timeline


def execute_dag_sequential(tasks: List[Task]) -> Tuple[Dict[int, str], float]:
    """The same DAG, the same tool calls, one task at a time regardless of
    dependencies -- kept only as Demo 2's measurement baseline, standing
    in for what Day 50's purely-sequential Worker would cost on an
    identical task graph."""
    evidence: Dict[int, str] = {}
    start_all = time.monotonic()
    for task in tasks:
        try:
            resolved = _resolve_tool_input(task.tool, task.tool_input, evidence)
            result = run_tool(task.tool, resolved)
        except Exception as exc:
            result = f"ERROR: {exc}"
        evidence[task.idx] = result
    return evidence, time.monotonic() - start_all


# ---------------------------------------------------------------------------
# The Joiner -- a second LLM call, Day 31's bounded-escalation shape
# applied to an entire DAG's worth of evidence: decide Finish (the
# evidence already answers the question) or Replan (go back to the
# Planner with what's already known), capped at MAX_REPLANS.
# ---------------------------------------------------------------------------
class JoinerDecision(BaseModel):
    thought: str = Field(description="One short sentence: is the evidence enough to answer?")
    action: Literal["Finish", "Replan"]
    answer: Optional[str] = Field(default=None, description="Required when action is 'Finish'.")


JOIN_PARSER = PydanticOutputParser(pydantic_object=JoinerDecision)

JOINER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Decide whether the gathered evidence below fully answers the "
            "question. If yes, action='Finish' and write the final answer "
            "referencing the evidence directly. If evidence is missing or "
            "failed (an 'ERROR: ...' value) and more tasks could fix it, "
            "action='Replan' and leave answer empty.\n\n{format_instructions}",
        ),
        ("human", "Question: {question}\n\nTasks and evidence:\n{tasks_and_evidence}"),
    ]
).partial(format_instructions=JOIN_PARSER.get_format_instructions())


def build_joiner_chain(llm) -> Runnable:
    return JOINER_PROMPT | llm | StrOutputParser()


def generate_join_decision(
    question: str, tasks: List[Task], evidence: Dict[int, str], chain: Runnable
) -> JoinerDecision:
    """Ask the Joiner to Finish or Replan. Falls back to Finish with a
    plain evidence dump -- Day 37/49/50's fallback philosophy, applied
    here so a malformed Joiner reply can never strand the graph in an
    infinite loop."""
    tasks_and_evidence = "\n".join(
        f"#{t.idx} = {t.tool}[{t.tool_input}] (deps={t.dependencies}) -> {evidence.get(t.idx, '(not executed)')}"
        for t in tasks
    )
    raw = chain.invoke({"question": question, "tasks_and_evidence": tasks_and_evidence})
    try:
        return JOIN_PARSER.parse(raw)
    except (OutputParserException, ValidationError):
        return JoinerDecision(
            thought="Fallback: Joiner reply did not parse.",
            action="Finish",
            answer=f"Evidence gathered: {evidence}",
        )


# ---------------------------------------------------------------------------
# The graph: plan -> fetch -> join -> (END | plan), bounded by
# MAX_REPLANS -- Day 31's escalation-cap pattern, applied to an entire
# evidence set instead of one retrieved document.
# ---------------------------------------------------------------------------
MAX_REPLANS = 2


class CompilerState(TypedDict):
    question: str
    tasks: List[Task]
    evidence: Dict[int, str]
    timeline: List[Tuple[int, float, float]]
    result: str
    llm_calls: int
    replans: int
    decision: Optional[str]


def build_compiler_graph(planner_chain: Runnable, joiner_chain: Runnable):
    def plan_node(state: CompilerState) -> dict:
        dag = generate_dag(state["question"], planner_chain, state.get("evidence"))
        existing_idx = set(state.get("evidence", {}).keys())
        merged = list(state.get("tasks", [])) + [t for t in dag.tasks if t.idx not in existing_idx]
        return {"tasks": merged, "llm_calls": state.get("llm_calls", 0) + 1}

    def fetch_node(state: CompilerState) -> dict:
        evidence, timeline = execute_dag_parallel(state["tasks"], state.get("evidence"))
        return {"evidence": evidence, "timeline": list(state.get("timeline", [])) + timeline}

    def join_node(state: CompilerState) -> dict:
        decision = generate_join_decision(state["question"], state["tasks"], state["evidence"], joiner_chain)
        calls = state.get("llm_calls", 0) + 1
        if decision.action == "Finish":
            return {"result": decision.answer or "", "llm_calls": calls, "decision": "Finish"}
        return {"llm_calls": calls, "replans": state.get("replans", 0) + 1, "decision": "Replan"}

    def route_after_join(state: CompilerState) -> str:
        if state.get("decision") == "Finish" or state.get("replans", 0) >= MAX_REPLANS:
            return "done"
        return "plan"

    graph = StateGraph(CompilerState)
    graph.add_node("plan", plan_node)
    graph.add_node("fetch", fetch_node)
    graph.add_node("join", join_node)
    graph.set_entry_point("plan")
    graph.add_edge("plan", "fetch")
    graph.add_edge("fetch", "join")
    graph.add_conditional_edges("join", route_after_join, {"done": END, "plan": "plan"})
    return graph.compile()


def run_compiler(question: str, planner_replies: List[str], joiner_replies: List[str], use_llm=None) -> CompilerState:
    """Build a one-shot graph wired to the given canned replies, cycled in
    call order (or a real LLM, if `use_llm` is passed), and invoke it on
    `question`."""
    planner_llm = use_llm or FakeListChatModel(responses=planner_replies)
    joiner_llm = use_llm or FakeListChatModel(responses=joiner_replies)
    graph = build_compiler_graph(build_planner_chain(planner_llm), build_joiner_chain(joiner_llm))
    return graph.invoke(
        {
            "question": question,
            "tasks": [],
            "evidence": {},
            "timeline": [],
            "result": "",
            "llm_calls": 0,
            "replans": 0,
            "decision": None,
        }
    )


# ---------------------------------------------------------------------------
# Demo 1: a 3-task DAG -- two independent Search tasks feeding one
# dependent Calculator task. Proves, from recorded timestamps, that the
# two Search tasks genuinely overlap and total wall time is ~1 latency,
# not 2.
# ---------------------------------------------------------------------------
DEMO1_QUESTION = "How much higher is the billing service's p99 latency than the auth service's?"
DEMO1_PLAN_REPLY = """{"tasks": [
{"idx": 1, "tool": "Search", "tool_input": "billing service p99 latency", "dependencies": []},
{"idx": 2, "tool": "Search", "tool_input": "auth service p99 latency", "dependencies": []},
{"idx": 3, "tool": "Calculator", "tool_input": "$1 - $2", "dependencies": [1, 2]}
]}"""
DEMO1_JOIN_REPLY = (
    '{"thought": "Both services looked up and subtracted.", "action": "Finish", '
    '"answer": "The billing service (340ms) is 220ms higher than the auth service (120ms), from #3 = $1 - $2."}'
)


def run_demo_1_parallel_fan_in(use_llm=None) -> CompilerState:
    print("--- Demo 1: two independent Search tasks feeding one dependent Calculator task ---")
    state = run_compiler(DEMO1_QUESTION, [DEMO1_PLAN_REPLY], [DEMO1_JOIN_REPLY], use_llm=use_llm)

    by_idx = {idx: (start, end) for idx, start, end in state["timeline"]}
    for t in state["tasks"]:
        start, end = by_idx[t.idx]
        print(f"  #{t.idx} {t.tool}[{t.tool_input}] deps={t.dependencies} -> {state['evidence'][t.idx]}  "
              f"[{end - start:.3f}s]")
    span = max(end for _, end in by_idx.values()) - min(start for start, _ in by_idx.values())
    print(f"Final answer: {state['result']}")
    print(f"Total wall-clock span: {span:.3f}s (2 sequential Search calls would cost ~{2 * CALL_LATENCY:.2f}s)")

    search_1_start, search_1_end = by_idx[1]
    search_2_start, search_2_end = by_idx[2]
    calc_start, _ = by_idx[3]
    assert search_1_start < search_2_end and search_2_start < search_1_end, (
        "the two independent Search tasks should genuinely overlap in wall-clock time"
    )
    assert calc_start >= search_1_end and calc_start >= search_2_end, (
        "the dependent Calculator task must not start before BOTH its dependencies finish"
    )
    assert span < 1.6 * CALL_LATENCY, "total span should be close to one CALL_LATENCY, not two"
    assert state["evidence"][3] == "220"
    if use_llm is None:
        assert "220" in state["result"]
    return state


# ---------------------------------------------------------------------------
# Demo 2: execute_dag_parallel() vs execute_dag_sequential() measured
# directly (no LLM involved) across growing task-count DAGs -- real,
# measured speedup, not a predicted one.
# ---------------------------------------------------------------------------
def _build_independent_search_dag(n: int) -> List[Task]:
    keys = list(SERVICE_HEALTH.keys())
    return [Task(idx=i + 1, tool="Search", tool_input=keys[i % len(keys)], dependencies=[]) for i in range(n)]


def run_demo_2_scaling_measurement() -> None:
    print("\n--- Demo 2: measured parallel vs. sequential wall-clock time across N independent tasks ---")
    print(f"{'N tasks':>8} | {'parallel (s)':>13} | {'sequential (s)':>15} | {'speedup':>8}")
    for n in (1, 2, 4, 8):
        tasks = _build_independent_search_dag(n)
        t0 = time.monotonic()
        execute_dag_parallel(tasks)
        parallel_time = time.monotonic() - t0
        _, sequential_time = execute_dag_sequential(tasks)
        speedup = sequential_time / parallel_time if parallel_time > 0 else float("inf")
        print(f"{n:>8} | {parallel_time:>13.3f} | {sequential_time:>15.3f} | {speedup:>7.2f}x")

        assert sequential_time >= n * CALL_LATENCY * 0.9, "sequential cost should scale with N"
        if n == 1:
            assert abs(parallel_time - sequential_time) < 0.15, (
                "with only one task there's nothing to parallelize -- times should be close"
            )
        else:
            assert speedup > n * 0.5, f"speedup at N={n} should approach N, not stay flat"

    print(
        "\nMeasured directly above: sequential cost grows linearly with N, while "
        "parallel cost stays close to one CALL_LATENCY regardless of N -- the "
        "property a DAG-aware Task Fetching Unit exists to exploit."
    )


# ---------------------------------------------------------------------------
# Demo 3: the bounded replan loop -- an incomplete first plan reaches a
# Joiner that correctly asks for more, a second Planner call fills the
# gap, and the second Joiner call finishes.
# ---------------------------------------------------------------------------
DEMO3_QUESTION = "Compare the search service's and notifications service's p99 latency."
DEMO3_PLAN_REPLY_1 = """{"tasks": [
{"idx": 1, "tool": "Search", "tool_input": "search service p99 latency", "dependencies": []}
]}"""
DEMO3_JOIN_REPLY_1 = (
    '{"thought": "Only the search service was looked up; the notifications service is still missing.", '
    '"action": "Replan"}'
)
DEMO3_PLAN_REPLY_2 = """{"tasks": [
{"idx": 2, "tool": "Search", "tool_input": "notifications service p99 latency", "dependencies": []}
]}"""
DEMO3_JOIN_REPLY_2 = (
    '{"thought": "Both services are now looked up.", "action": "Finish", '
    '"answer": "The search service is 95ms and the notifications service is 410ms -- notifications is slower, from #1 and #2."}'
)


def run_demo_3_bounded_replan() -> CompilerState:
    print("\n--- Demo 3: an incomplete first plan triggers one bounded Joiner replan ---")
    state = run_compiler(
        DEMO3_QUESTION,
        [DEMO3_PLAN_REPLY_1, DEMO3_PLAN_REPLY_2],
        [DEMO3_JOIN_REPLY_1, DEMO3_JOIN_REPLY_2],
    )

    print(f"Tasks after replan: {[(t.idx, t.tool_input) for t in state['tasks']]}")
    print(f"Final answer: {state['result']}")
    print(f"LLM calls: {state['llm_calls']} (plan, join, plan, join), replans: {state['replans']}")

    assert len(state["tasks"]) == 2, "the replan should have added exactly the one missing task"
    assert state["replans"] == 1
    assert state["llm_calls"] == 4
    assert state["evidence"][1] == "The search service reported a p99 latency of 95ms."
    assert state["evidence"][2] == "The notifications service reported a p99 latency of 410ms."
    assert "95" in state["result"] and "410" in state["result"]
    return state


# ---------------------------------------------------------------------------
# Exercise: fault isolation, submission-order independence, and the
# Planner's malformed-output fallback.
# ---------------------------------------------------------------------------
def run_exercise() -> None:
    print("\n--- Exercise part A: one task's Search miss must not affect unrelated sibling tasks ---")
    tasks = [
        Task(idx=1, tool="Search", tool_input="billing service p99 latency", dependencies=[]),
        Task(idx=2, tool="Search", tool_input="a payments service nobody has heard of", dependencies=[]),
        Task(idx=3, tool="Search", tool_input="auth service p99 latency", dependencies=[]),
        Task(idx=4, tool="Calculator", tool_input="$1 - $3", dependencies=[1, 3]),  # depends on the GOOD tasks only
        Task(idx=5, tool="Calculator", tool_input="$2 - 100", dependencies=[2]),  # depends on the FAILED task
    ]
    evidence, timeline = execute_dag_parallel(tasks)
    for idx in (1, 2, 3, 4, 5):
        print(f"  #{idx} -> {evidence[idx]}")
    assert evidence[2].startswith("ERROR:"), "an unmatched Search query should be a reported miss, not a crash"
    assert evidence[4] == "220", "tasks depending only on the GOOD siblings must still resolve correctly"
    assert evidence[5].startswith("ERROR:"), "a task depending on the FAILED task should report its own error"
    assert len(timeline) == 5, "every task must still complete (as success or ERROR), none left hanging"
    print("Confirmed: one failed branch propagates only to its own dependent, never to unrelated siblings.")

    print("\n--- Exercise part B: a dependent task listed BEFORE its dependency must still wait correctly ---")
    scrambled = [
        Task(idx=2, tool="Calculator", tool_input="$1 * 2", dependencies=[1]),  # listed first, but depends on #1
        Task(idx=1, tool="Search", tool_input="inventory service p99 latency", dependencies=[]),
    ]
    evidence, _ = execute_dag_parallel(scrambled)
    print(f"  #1 -> {evidence[1]}")
    print(f"  #2 -> {evidence[2]}")
    assert evidence[1] == "The inventory service reported a p99 latency of 180ms."
    assert evidence[2] == "360", "the Task Fetching Unit must resolve by dependency EVENTS, not list position"
    print("Confirmed: correctness does not depend on the order tasks happen to be listed in.")

    print("\n--- Exercise part C: an unparseable planner reply falls back to one independent Search task ---")
    broken_chain = build_planner_chain(FakeListChatModel(responses=["this is not valid JSON at all"]))
    fallback_question = "What is the search service's p99 latency?"
    dag = generate_dag(fallback_question, broken_chain)
    print(f"  fallback tasks: {[(t.tool, t.tool_input, t.dependencies) for t in dag.tasks]}")
    assert len(dag.tasks) == 1
    assert dag.tasks[0].tool == "Search"
    assert dag.tasks[0].tool_input == fallback_question
    assert dag.tasks[0].dependencies == []
    evidence, _ = execute_dag_parallel(dag.tasks)
    print(f"  #{dag.tasks[0].idx} -> {evidence[dag.tasks[0].idx]}")
    assert evidence[dag.tasks[0].idx] == "The search service reported a p99 latency of 95ms."
    print("Confirmed: a malformed plan falls back to one independent Search task over the raw question.")


def main() -> None:
    use_llm = build_llm()
    if use_llm:
        print(
            "GROQ_API_KEY set -- Demo 1's planner and joiner are real "
            "ChatGroq calls. Demo 3 stays on canned replies so its exact "
            "replan-count and evidence assertions stay reproducible; "
            "Demo 2 never calls an LLM at all; the Search and Calculator "
            "tools are always real regardless.\n"
        )
    else:
        print(
            "GROQ_API_KEY not set -- every planner/joiner call comes from "
            "a FakeListChatModel cycling through canned, hand-written "
            "replies. The Search and Calculator tools, and every number "
            "and timestamp they produce, are always real.\n"
        )

    run_demo_1_parallel_fan_in(use_llm)
    run_demo_2_scaling_measurement()
    run_demo_3_bounded_replan()
    run_exercise()


if __name__ == "__main__":
    main()
