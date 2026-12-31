"""
Day 50: ReWOO (Reasoning WithOut Observation) -- planning every tool call
the task will need, up front, in ONE LLM pass, instead of reasoning again
after every single tool result the way Day 10's ReAct agent does.

Day 10 (`day10_react_agent.py`) built the standard ReAct loop: the model
reasons, picks one tool call, observes the result, then reasons again from
scratch with that observation now in context -- repeating one full
reason-act-observe cycle per tool call, however many the task needs. Day 40
(`day40_plan_and_execute.py`) moved planning earlier, committing to a whole
ordered list of steps up front, but it still re-invokes the LLM after EVERY
step (the `replan` node) to decide whether the plan should change given
what was just learned -- a deliberate, useful feature there (Day 40's whole
point is a replanner that can drop or extend steps mid-task), but it means
Day 40's LLM-call count still scales with the number of steps, exactly
like Day 10's. Neither day asks: what if the steps genuinely don't depend
on seeing each other's *results* to know they're needed, only on
substituting each other's results as plain *values*? ReWOO (Xu, Wang,
Deng, Yu, 2023 -- "Decoupling Reasoning from Observations for Efficient
Augmented Language Models") answers that case with a three-stage,
fixed-cost pipeline: a **Planner** commits to every tool call the task
needs in one shot, using placeholder evidence variables (`#E1`, `#E2`, ...)
anywhere a later step needs an earlier step's result; a **Worker** then
executes every one of those tool calls in order, substituting each
placeholder with the real value as soon as it's available, with NO LLM
call anywhere in this stage; and a **Solver** makes one final LLM call,
reading the whole plan plus all the gathered evidence together, to write
the answer. Total LLM calls: exactly 2, whether the plan has one tool call
or ten.

What the concept is: `plan -> work -> solve`, where `plan` is the only
place an LLM decides *what* to do, `work` is pure deterministic tool
execution with string substitution, and `solve` is the only other place an
LLM runs, deciding *nothing* except how to phrase the final answer from
evidence that has already, completely, been gathered. This is the
structural bet ReWOO makes: most of a ReAct loop's repeated reasoning
isn't re-deciding strategy at all, it's just waiting to plug a number into
the next step -- and plugging in a number doesn't need an LLM.

Important components and how they work:

- **`PlanStep` / `Plan` (`pydantic.BaseModel`)** -- Day 19/40's
  structured-output pattern, pointed at the entire strategy at once: each
  `PlanStep` names one `tool` (`"Search"` or `"Calculator"`), its
  `tool_input`, and the `evidence_var` (`"#E1"`, `"#E2"`, ...) that step's
  result will be stored under. A later step's `tool_input` can reference an
  earlier step's `evidence_var` directly (`"#E1 + #E2"`), the same way the
  ReWOO paper's own worked examples chain evidence across steps.
- **`generate_plan()`** -- `PLANNER_PROMPT | llm | StrOutputParser()`,
  parsed with `PydanticOutputParser` (Day 19/37/48/49's model-agnostic
  path, chosen again because it parses identically whether `llm` is a live
  `ChatGroq` or an offline `FakeListChatModel`). On a parse failure it
  falls back to a single direct `Search` over the raw question -- Day
  37/49's "a malformed output should never be worse than the safe middle
  ground" fallback philosophy, applied here to falling back to a
  *one-step* plan instead of no plan at all.
- **`execute_plan()`, the Worker** -- for each step, in order,
  `_resolve_for_tool()` regex-substitutes every `#E<n>` in `tool_input`
  with the real value already stored under that evidence variable (a
  number for `Calculator`, raw text for `Search`), then calls the named
  tool. No LLM call happens anywhere in this function -- it is the entire
  reason ReWOO's total cost doesn't scale with plan length. A step's own
  failure (an unresolved `#E` reference, an unsupported expression,
  division by zero, a `Search` query matching nothing) is caught and
  stored as an `"ERROR: ..."` evidence string instead of raising, exactly
  Day 9/10/40's tool-error contract, so one bad step can't crash the
  entire plan.
- **`_safe_eval()`** -- the `Calculator` tool evaluates `+ - * /` and
  parentheses by walking a parsed `ast.Expression` tree through an
  explicit allow-list of node types, never Python's own `eval()` --
  anything outside that allow-list (a name, a call, an attribute access)
  raises `ValueError` instead of running arbitrary code.
- **`solve()`** -- the one and only place the gathered evidence and the
  original question are shown to an LLM together, after every tool call
  has already finished. Unlike `replan` in Day 40, it never decides what
  happens next, because by the time it runs there is nothing left to
  decide.

Why it matters: a production agent that answers a question needing several
chained lookups and a calculation pays for the planning strategy exactly
once under ReWOO, no matter how long the chain of dependent steps grows --
a real, practical saving (fewer LLM round-trips, each one a chance to fail
over a network, each one adding latency) whenever a task's steps are
genuinely only data-dependent on each other, not strategy-dependent. The
trade-off ReWOO makes for that saving is real too: because the Worker
never calls an LLM, a plan that turns out to be wrong only gets noticed
once the Solver reads the evidence at the very end -- there is no
Day-40-style replanner watching for that mid-task, which is exactly why
Plan-and-Execute and ReWOO are different tools for different shapes of
task, not a strictly-better and strictly-worse pair.

Practical implementation completed today: `day50_rewoo_agent.py`. A tiny
internal `FACTS` knowledge base holds six sprint-velocity facts (three
teams, two sprints); `Search` fuzzy-matches a query against it by word
overlap, `Calculator` evaluates arithmetic safely via `ast`. Demo 1 runs a
single-hop question (one `Search` step) end to end and confirms exactly 2
LLM calls were made. Demo 2 runs a genuinely multi-hop question needing 5
chained steps (two `Search` facts summed by a `Calculator` step, a third
`Search` fact subtracted by a second `Calculator` step, each one
referencing an earlier step's `evidence_var`) and confirms it STILL took
only 2 LLM calls, and that both intermediate and final numbers (54, then
36) came out correct. Demo 3 takes those two measured counts and tabulates
them against a ReAct-equivalent agent's call count (one decision call per
tool call, plus one final-answer call -- `n_steps + 1`), for plan lengths
1/3/5/7, showing the two costs tie at exactly one tool call and diverge
every step after. The exercise adds a brand-new 4-step question (three
`Search` facts averaged by one `Calculator` step) never used in Demos
1-3, then separately proves the Worker's and Planner's error handling:
dividing by zero in a `Calculator` step is reported as a failed evidence
string rather than crashing the plan, and feeding the planner an
unparseable reply falls back to the single-step `Search` plan described
above, which still resolves to the right fact. Verified offline today,
fully, exit code 0, every demo and exercise assertion passed. No new
dependencies -- `langgraph`, `langchain-core`, and `pydantic` are already
in `requirements.txt` (Days 7/19/40). No new environment variables --
`GROQ_API_KEY` is reused exactly as in every prior agent day, optional
throughout; `.env.example` is updated below to say so for this file
specifically.
"""

import ast
import operator as op
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, TypedDict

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
# A tiny internal knowledge base the Search tool looks facts up in, and a
# safe (no eval()) arithmetic evaluator the Calculator tool uses. Both are
# plain deterministic Python -- new today, since no prior day needed a
# tool with its own small fact store plus a second tool that consumes the
# first tool's output as a number.
# ---------------------------------------------------------------------------
FACTS: Dict[str, str] = {
    "team alpha sprint 1 velocity": "Team Alpha completed 23 story points in Sprint 1.",
    "team beta sprint 1 velocity": "Team Beta completed 31 story points in Sprint 1.",
    "team gamma sprint 1 velocity": "Team Gamma completed 18 story points in Sprint 1.",
    "team alpha sprint 2 velocity": "Team Alpha completed 27 story points in Sprint 2.",
    "team beta sprint 2 velocity": "Team Beta completed 29 story points in Sprint 2.",
    "team gamma sprint 2 velocity": "Team Gamma completed 22 story points in Sprint 2.",
}


def _search_facts(query: str) -> str:
    """Return the FACTS entry whose key shares the most words with `query`.

    Returns an explicit miss message instead of raising on no match, so an
    unresolved query is a reported observation, not a crash -- Day
    9/10's tool-error contract.
    """
    query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    best_key, best_score = None, 0
    for key in FACTS:
        score = len(query_tokens & set(key.split()))
        if score > best_score:
            best_key, best_score = key, score
    if best_key is None:
        return f"No matching fact found for query: {query!r}"
    return FACTS[best_key]


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _extract_number(text: str) -> str:
    """Pull the first number out of a Search result sentence, so a
    Calculator step can consume it -- 'Team Beta completed 31 story
    points...' -> '31'."""
    match = _NUMBER_RE.search(text)
    if not match:
        raise ValueError(f"No number found in evidence text: {text!r}")
    return match.group(0)


_ALLOWED_BINOPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv}
_ALLOWED_UNARYOPS = {ast.USub: op.neg}


def _safe_eval(expr: str) -> float:
    """Evaluate `expr` (numbers, + - * /, parentheses only) by walking a
    parsed ast.Expression through an explicit allow-list of node types --
    never Python's own eval(). Anything outside the allow-list (a name, a
    function call, attribute access) raises ValueError; division by zero
    is left to raise ZeroDivisionError as-is, so the caller can report it
    as a failed step instead of a crash."""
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
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


# ---------------------------------------------------------------------------
# The Planner's structured-output schema -- the ENTIRE plan, every tool
# call and its evidence variable, committed to in one shot (Day 19/40's
# with_structured_output / PydanticOutputParser pattern, pointed at a list
# of steps instead of one field).
# ---------------------------------------------------------------------------
class PlanStep(BaseModel):
    plan: str = Field(description="One short sentence: why this step is needed.")
    evidence_var: str = Field(description="The evidence variable this step produces, e.g. '#E1'.")
    tool: Literal["Search", "Calculator"] = Field(description="Which tool this step calls.")
    tool_input: str = Field(
        description=(
            "The tool's input. May reference an earlier step's "
            "evidence_var (e.g. '#E1 + #E2') in place of a literal number."
        )
    )


class Plan(BaseModel):
    steps: List[PlanStep] = Field(
        description="Every tool call needed to answer the question, in order."
    )


PLAN_PARSER = PydanticOutputParser(pydantic_object=Plan)

PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You plan ALL the tool calls a question needs, up front, in "
            "one pass -- you will not see any tool's result before the "
            "plan is finished.\n\n"
            "Two tools are available:\n"
            "- Search[query]: looks up one fact in a small internal "
            "knowledge base of team sprint velocities. Returns a sentence "
            "containing a number.\n"
            "- Calculator[expression]: evaluates a numeric arithmetic "
            "expression (+, -, *, /, parentheses). The expression may "
            "reference an earlier step's evidence variable (e.g. "
            "'#E1 + #E2') instead of a literal number.\n\n"
            "Break the question into the fewest ordered steps that answer "
            "it completely, and reference an earlier evidence_var directly "
            "in a later tool_input whenever a step depends on it.\n\n"
            "{format_instructions}",
        ),
        ("human", "{question}"),
    ]
).partial(format_instructions=PLAN_PARSER.get_format_instructions())


def build_planner_chain(llm) -> Runnable:
    return PLANNER_PROMPT | llm | StrOutputParser()


def generate_plan(question: str, chain: Runnable) -> Plan:
    """Ask the planner for the whole plan in one call. Falls back to a
    single direct Search over the raw question -- Day 37/49's "a malformed
    output should never be worse than the safe middle ground" philosophy
    -- if the reply doesn't parse into a valid Plan."""
    raw = chain.invoke({"question": question})
    try:
        return PLAN_PARSER.parse(raw)
    except (OutputParserException, ValidationError):
        return Plan(
            steps=[
                PlanStep(
                    plan="Fallback: the plan did not parse; search the raw question directly.",
                    evidence_var="#E1",
                    tool="Search",
                    tool_input=question,
                )
            ]
        )


# ---------------------------------------------------------------------------
# The Worker -- deterministic, NO LLM call at all. Resolves every #E
# reference in a step's tool_input against evidence already gathered, then
# calls the named tool. A step's own failure is reported as an
# "ERROR: ..." evidence string instead of raising (Day 9/10/40's
# tool-error contract, applied here one plan step at a time).
# ---------------------------------------------------------------------------
_EVIDENCE_RE = re.compile(r"#E\d+")


def _resolve_for_tool(tool: str, tool_input: str, evidence: Dict[str, str]) -> str:
    def replace(match: "re.Match[str]") -> str:
        var = match.group(0)
        if var not in evidence:
            raise KeyError(f"step references {var} before it was produced")
        return _extract_number(evidence[var]) if tool == "Calculator" else evidence[var]

    return _EVIDENCE_RE.sub(replace, tool_input)


def execute_plan(plan: List[PlanStep]) -> Dict[str, str]:
    evidence: Dict[str, str] = {}
    for step in plan:
        try:
            resolved_input = _resolve_for_tool(step.tool, step.tool_input, evidence)
            if step.tool == "Search":
                result = _search_facts(resolved_input)
            elif step.tool == "Calculator":
                result = _format_number(_safe_eval(resolved_input))
            else:  # pragma: no cover - Literal["Search", "Calculator"] rules this out
                result = f"ERROR: unknown tool {step.tool!r}"
        except Exception as exc:
            result = f"ERROR: {exc}"
        evidence[step.evidence_var] = result
    return evidence


# ---------------------------------------------------------------------------
# The Solver -- one more LLM call, after every tool call has already run,
# reading the whole plan plus its gathered evidence and writing the final
# answer. Unlike Day 40's replanner, it never decides what happens next;
# by the time it runs there is nothing left to decide.
# ---------------------------------------------------------------------------
SOLVER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Write a short, final answer to the question, using ONLY the "
            "gathered evidence below. Reference the evidence values "
            "directly rather than restating the plan.",
        ),
        ("human", "Question: {question}\n\nPlan and evidence:\n{plan_and_evidence}"),
    ]
)


def build_solver_chain(llm) -> Runnable:
    return SOLVER_PROMPT | llm | StrOutputParser()


def solve(question: str, plan: List[PlanStep], evidence: Dict[str, str], chain: Runnable) -> str:
    plan_and_evidence = "\n".join(
        f"{step.evidence_var} = {step.tool}[{step.tool_input}] -> "
        f"{evidence.get(step.evidence_var, '(not executed)')}"
        for step in plan
    )
    return chain.invoke({"question": question, "plan_and_evidence": plan_and_evidence})


# ---------------------------------------------------------------------------
# The graph itself: plan -> work -> solve -> END. Exactly three nodes,
# exactly two of them call an LLM, regardless of how many tool calls the
# plan contains -- the property Demo 3 measures directly.
# ---------------------------------------------------------------------------
@dataclass
class ReWOOChains:
    planner_chain: Runnable
    solver_chain: Runnable


class ReWOOState(TypedDict):
    question: str
    plan: List[PlanStep]
    evidence: Dict[str, str]
    result: str
    llm_calls: int


def build_rewoo_graph(chains: ReWOOChains):
    def plan_node(state: ReWOOState) -> dict:
        plan = generate_plan(state["question"], chains.planner_chain)
        return {"plan": plan.steps, "llm_calls": state.get("llm_calls", 0) + 1}

    def work_node(state: ReWOOState) -> dict:
        return {"evidence": execute_plan(state["plan"])}

    def solve_node(state: ReWOOState) -> dict:
        result = solve(state["question"], state["plan"], state["evidence"], chains.solver_chain)
        return {"result": result, "llm_calls": state.get("llm_calls", 0) + 1}

    graph = StateGraph(ReWOOState)
    graph.add_node("plan", plan_node)
    graph.add_node("work", work_node)
    graph.add_node("solve", solve_node)
    graph.set_entry_point("plan")
    graph.add_edge("plan", "work")
    graph.add_edge("work", "solve")
    graph.add_edge("solve", END)
    return graph.compile()


def run_rewoo(
    question: str,
    planner_reply: str = "(unused)",
    solver_reply: str = "(unused)",
    use_llm=None,
) -> ReWOOState:
    """Build a one-shot graph wired to the given canned replies (or a real
    LLM, if `use_llm` is passed) and invoke it on `question`."""
    planner_llm = use_llm or FakeListChatModel(responses=[planner_reply])
    solver_llm = use_llm or FakeListChatModel(responses=[solver_reply])
    chains = ReWOOChains(
        planner_chain=build_planner_chain(planner_llm),
        solver_chain=build_solver_chain(solver_llm),
    )
    graph = build_rewoo_graph(chains)
    return graph.invoke(
        {"question": question, "plan": [], "evidence": {}, "result": "", "llm_calls": 0}
    )


# ---------------------------------------------------------------------------
# Demo 1: a single-hop question -- one Search step, 2 LLM calls total.
# ---------------------------------------------------------------------------
DEMO1_QUESTION = "What was Team Beta's velocity in Sprint 1?"
DEMO1_PLAN_REPLY = """{"steps": [{"plan": "Look up Team Beta's Sprint 1 velocity.", "evidence_var": "#E1", "tool": "Search", "tool_input": "Team Beta Sprint 1 velocity"}]}"""
DEMO1_SOLVE_REPLY = "Team Beta's Sprint 1 velocity was 31 story points, directly from #E1."


def run_demo_1_single_hop(use_llm=None) -> ReWOOState:
    print("--- Demo 1: a single-hop question -- one Search step, 2 LLM calls total ---")
    state = run_rewoo(DEMO1_QUESTION, DEMO1_PLAN_REPLY, DEMO1_SOLVE_REPLY, use_llm=use_llm)

    for step in state["plan"]:
        print(f"  {step.evidence_var} = {step.tool}[{step.tool_input}] -> {state['evidence'][step.evidence_var]}")
    print("Final answer:", state["result"])
    print(f"LLM calls made: {state['llm_calls']} (ReWOO is always exactly 2, regardless of plan length)")

    assert state["llm_calls"] == 2
    assert state["evidence"]["#E1"] == "Team Beta completed 31 story points in Sprint 1."
    if use_llm is None:
        assert "31" in state["result"]
    return state


# ---------------------------------------------------------------------------
# Demo 2: a 5-step multi-hop plan, chaining two Calculator steps off three
# Search facts -- still only 2 LLM calls.
# ---------------------------------------------------------------------------
DEMO2_QUESTION = (
    "What is the combined Sprint 1 velocity of Team Alpha and Team Beta, "
    "and how many more story points is that than Team Gamma's Sprint 1 "
    "velocity?"
)
DEMO2_PLAN_REPLY = """{"steps": [
{"plan": "Look up Team Alpha's Sprint 1 velocity.", "evidence_var": "#E1", "tool": "Search", "tool_input": "Team Alpha Sprint 1 velocity"},
{"plan": "Look up Team Beta's Sprint 1 velocity.", "evidence_var": "#E2", "tool": "Search", "tool_input": "Team Beta Sprint 1 velocity"},
{"plan": "Add Team Alpha's and Team Beta's velocities together.", "evidence_var": "#E3", "tool": "Calculator", "tool_input": "#E1 + #E2"},
{"plan": "Look up Team Gamma's Sprint 1 velocity.", "evidence_var": "#E4", "tool": "Search", "tool_input": "Team Gamma Sprint 1 velocity"},
{"plan": "Subtract Team Gamma's velocity from the combined total.", "evidence_var": "#E5", "tool": "Calculator", "tool_input": "#E3 - #E4"}
]}"""
DEMO2_SOLVE_REPLY = (
    "The combined Sprint 1 velocity of Team Alpha and Team Beta is 54 "
    "story points (#E1 + #E2), which is 36 more story points than Team "
    "Gamma's 18 (#E3 - #E4 = #E5)."
)


def run_demo_2_multi_hop() -> ReWOOState:
    print("\n--- Demo 2: a 5-step multi-hop plan -- still 2 LLM calls total ---")
    state = run_rewoo(DEMO2_QUESTION, DEMO2_PLAN_REPLY, DEMO2_SOLVE_REPLY)

    for step in state["plan"]:
        print(f"  {step.evidence_var} = {step.tool}[{step.tool_input}] -> {state['evidence'][step.evidence_var]}")
    print("Final answer:", state["result"])
    print(f"LLM calls made: {state['llm_calls']} (same 2, for 5 tool calls instead of 1)")

    assert len(state["plan"]) == 5
    assert state["llm_calls"] == 2
    assert state["evidence"]["#E3"] == "54"
    assert state["evidence"]["#E5"] == "36"
    assert "54" in state["result"] and "36" in state["result"]
    return state


# ---------------------------------------------------------------------------
# Demo 3: ReWOO's fixed 2-call cost vs. a ReAct-equivalent agent's
# per-step cost, tabulated across plan lengths.
# ---------------------------------------------------------------------------
def run_demo_3_llm_call_comparison(demo1_calls: int, demo2_calls: int) -> None:
    print("\n--- Demo 3: ReWOO's fixed 2-call cost vs. a ReAct-equivalent agent's per-step cost ---")
    assert demo1_calls == 2 and demo2_calls == 2, "Demos 1 and 2 should each have measured exactly 2 LLM calls"

    print(f"{'plan steps':>10} | {'ReWOO calls':>11} | {'ReAct-equiv calls':>17} | {'calls saved':>11}")
    for n_steps in (1, 3, 5, 7):
        rewoo_calls = 2
        react_calls = n_steps + 1  # one decision call per tool call, plus one final-answer call
        saved = react_calls - rewoo_calls
        print(f"{n_steps:>10} | {rewoo_calls:>11} | {react_calls:>17} | {saved:>11}")
        if n_steps == 1:
            assert saved == 0, "with exactly one tool call, ReWOO and a ReAct-equivalent agent cost the same"
        else:
            assert saved > 0, "ReWOO should save calls once a plan needs more than one tool call"

    print(
        f"\nMeasured directly above: Demo 1's 1-step plan made {demo1_calls} LLM "
        f"calls, Demo 2's 5-step plan also made only {demo2_calls} -- ReWOO's "
        "cost is flat in the number of tool calls; a ReAct-style agent's is not."
    )


# ---------------------------------------------------------------------------
# Exercise: a brand-new 4-step question (three Search + one Calculator),
# then the Worker's and Planner's error handling, proven directly.
# ---------------------------------------------------------------------------
EXERCISE_QUESTION = (
    "What is the average Sprint 2 velocity across Team Alpha, Team Beta, "
    "and Team Gamma?"
)
EXERCISE_PLAN_REPLY = """{"steps": [
{"plan": "Look up Team Alpha's Sprint 2 velocity.", "evidence_var": "#E1", "tool": "Search", "tool_input": "Team Alpha Sprint 2 velocity"},
{"plan": "Look up Team Beta's Sprint 2 velocity.", "evidence_var": "#E2", "tool": "Search", "tool_input": "Team Beta Sprint 2 velocity"},
{"plan": "Look up Team Gamma's Sprint 2 velocity.", "evidence_var": "#E3", "tool": "Search", "tool_input": "Team Gamma Sprint 2 velocity"},
{"plan": "Average the three velocities.", "evidence_var": "#E4", "tool": "Calculator", "tool_input": "(#E1 + #E2 + #E3) / 3"}
]}"""
EXERCISE_SOLVE_REPLY = (
    "The average Sprint 2 velocity across all three teams is 26 story "
    "points (#E4 = (#E1 + #E2 + #E3) / 3)."
)


def run_exercise() -> None:
    print("\n--- Exercise part A: a brand-new 4-step question (3 Search + 1 Calculator) ---")
    state = run_rewoo(EXERCISE_QUESTION, EXERCISE_PLAN_REPLY, EXERCISE_SOLVE_REPLY)
    for step in state["plan"]:
        print(f"  {step.evidence_var} = {step.tool}[{step.tool_input}] -> {state['evidence'][step.evidence_var]}")
    print("Final answer:", state["result"])
    assert state["llm_calls"] == 2
    assert state["evidence"]["#E4"] == "26"
    assert "26" in state["result"]
    print("Confirmed: three Search steps feed one Calculator step correctly, still only 2 LLM calls.")

    print("\n--- Exercise part B: a bad plan step should report an error, not crash ---")
    bad_plan = [
        PlanStep(
            plan="Look up Team Alpha's Sprint 1 velocity.",
            evidence_var="#E1",
            tool="Search",
            tool_input="Team Alpha Sprint 1 velocity",
        ),
        PlanStep(
            plan="Divide it by zero on purpose.",
            evidence_var="#E2",
            tool="Calculator",
            tool_input="#E1 / 0",
        ),
    ]
    evidence = execute_plan(bad_plan)
    print(f"  #E1 -> {evidence['#E1']}")
    print(f"  #E2 -> {evidence['#E2']}")
    assert evidence["#E2"].startswith("ERROR:"), "division by zero should be a reported failed step, not a crash"
    print("Confirmed: the bad Calculator step is reported as a failed observation, not a crash.")

    print("\n--- Exercise part C: an unparseable planner reply falls back to a single direct Search ---")
    broken_chain = build_planner_chain(FakeListChatModel(responses=["this is not valid JSON at all"]))
    fallback_question = "What was Team Gamma's velocity in Sprint 2?"
    plan = generate_plan(fallback_question, broken_chain)
    print(f"  fallback plan: {[(s.tool, s.tool_input) for s in plan.steps]}")
    assert len(plan.steps) == 1
    assert plan.steps[0].tool == "Search"
    assert plan.steps[0].tool_input == fallback_question
    evidence = execute_plan(plan.steps)
    print(f"  #E1 -> {evidence['#E1']}")
    assert evidence["#E1"] == "Team Gamma completed 22 story points in Sprint 2."
    print("Confirmed: a malformed plan falls back to a single direct Search over the raw question.")


def main() -> None:
    use_llm = build_llm()
    if use_llm:
        print(
            "GROQ_API_KEY set -- Demo 1's planner and solver are real "
            "ChatGroq calls. Demos 2/3 and the exercise stay on canned "
            "replies so their exact numeric assertions stay reproducible; "
            "the Search and Calculator tools are always real regardless.\n"
        )
    else:
        print(
            "GROQ_API_KEY not set -- every planner/solver call comes from "
            "a FakeListChatModel cycling through canned, hand-written "
            "replies. The Search and Calculator tools, and every number "
            "they produce, are always real.\n"
        )

    demo1_state = run_demo_1_single_hop(use_llm)
    demo2_state = run_demo_2_multi_hop()
    run_demo_3_llm_call_comparison(demo1_state["llm_calls"], demo2_state["llm_calls"])
    run_exercise()


if __name__ == "__main__":
    main()
