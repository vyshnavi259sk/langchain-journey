"""
Day 52: Reflection Agents -- a generate -> critique -> revise loop with
LangGraph, bounded by a replan-style iteration cap, so a draft keeps
improving against an explicit checklist instead of being accepted on the
first try.

Days 50-51 (`day50_rewoo_agent.py`, `day51_llm_compiler.py`) both built
agents that PLAN tool calls up front and only escalate (replan) when the
gathered evidence falls short -- a bounded-escalation shape borrowed from
Day 31's Corrective RAG. Day 39 (`day39_self_rag.py`) applied that same
"grade the output, loop back if it fails" idea to a RAG answer itself, but
only ever graded hallucination/relevance against retrieved documents.
Today's topic, the **Reflection** pattern (Shinn et al., 2023, "Reflexion:
Language Agents with Verbal Reinforcement Learning"; Madaan et al., 2023,
"Self-Refine"), generalizes that same grade-and-loop shape to ANY piece of
generated text, with no retrieval involved at all: a generator writes a
draft, a separate critic judges it against an explicit checklist, and --
if it fails -- a reviser rewrites it using the critic's own feedback,
looping until the critic is satisfied or a hard iteration cap is hit.

What the concept is: `generate -> critique -> (END | revise) -> critique
-> ...`. `generate` runs exactly once per task. `critique` is the only
place that decides whether the current draft is good enough; it never
writes prose itself, only judges. `revise` never runs unless `critique`
said the draft is NOT satisfactory, and it always sees the critic's exact
list of issues, not just the raw draft -- the same "never discard the
grader's structured feedback" discipline Day 31's CRAG and Day 51's
Joiner both relied on. The loop is capped by `MAX_ITERATIONS` (Day 31/39's
bounded-escalation safety net): a critic that never approves must not hang
the graph forever, so the graph ends anyway once the cap is hit, just with
`satisfactory=False` in the final state instead of `True`.

Important components and how they work:

- **`Critique` (`pydantic.BaseModel`)** -- Day 19/30/48's structured-output
  pattern: `satisfactory: bool` plus `issues: List[str]`. A critic that can
  only say "good" or "bad" in free text is far harder to act on than one
  whose verdict is a typed field a conditional edge can branch on directly.
- **`PydanticOutputParser(pydantic_object=Critique)`** -- the same
  model-agnostic, text-parsing path Day 19/30/46/48/49/50/51 used instead
  of `with_structured_output()`, so the identical prompt/parse code drives
  both a live `ChatGroq` call and an offline `FakeListChatModel` with no
  branching logic in the node itself. A malformed reply (not JSON, or JSON
  that fails `Critique`'s own validation) is caught and turned into a
  conservative `Critique(satisfactory=False, issues=[...])` rather than
  crashing the graph or silently treating a judgment the critic never
  actually made as an approval -- Day 50/51's "a malformed output should
  never be worse than the safe middle ground" philosophy, applied here to
  "never accept a draft the critic failed to actually evaluate."
- **`route_after_critique()`** -- the conditional edge: `"end"` if
  `satisfactory` is `True`, OR if `iteration >= MAX_ITERATIONS`; otherwise
  `"revise"`. This is the one line that turns an unbounded critique loop
  into a bounded one.
- **`score_checklist()`** -- a small, deterministic, fully offline scorer
  (no LLM call) that checks a draft against the same plain-Python
  predicates used to write today's canned critiques, so Demo 3 can put an
  actual before/after NUMBER on "reflection helped" instead of asserting
  it by eye.

Why it matters: most real generation tasks (an email reply, a product
description, a piece of code, a summary) have a handful of concrete,
checkable requirements a first draft frequently misses -- a word-count
limit, a required fact, a tone constraint. A single `generate` call has no
way to notice its own miss; a dedicated critic pass, looped with a hard
cap, is the cheapest way to catch and fix that without a human reviewing
every draft by hand -- and it composes with everything built since Day 9:
`generate`/`revise` could just as easily be an agent with tools instead of
a bare LLM call.

The practical implementation below runs three demos and an exercise:
Demo 1 shows the happy path (one revision converges to `satisfactory=True`);
Demo 2 proves the iteration cap actually stops a critic that never
approves, reading a real `call_count` (Day 25's `CountingFakeListChatModel`
pattern -- see its docstring below for why `FakeListChatModel`'s own `.i`
cannot be used for this) off every node's model to show the EXACT number
of generate/critique/revise calls made, no more; Demo 3 scores Demo 1's own
first and final draft with the
same offline checklist to show a genuine, numeric quality improvement; the
exercise proves the fast path costs nothing extra when the first draft is
already satisfactory (revise is never called), confirms a malformed critic
reply is recovered from instead of crashing the graph, and reruns the
whole graph unchanged on a second, unrelated task/checklist to show the
pattern itself is not specific to product descriptions.
"""

import os
import re
from typing import Callable, List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, ValidationError

MAX_ITERATIONS = 3  # hard cap on revision rounds, regardless of critique outcome


class CountingFakeListChatModel(FakeListChatModel):
    """FakeListChatModel, plus a real, monotonically increasing call count.

    FakeListChatModel's own `.i` is a CYCLIC INDEX into `responses` (it wraps
    back to 0 once it reaches the end of the list), not a running count of
    invocations -- confirmed by reading its `_call()` source directly in this
    environment: with a single-element `responses` list `.i` never leaves 0,
    and with a two-element list it returns to 0 on the second call. Reusing
    `.i` to assert "exactly N calls happened" is a bug waiting to happen the
    moment a demo's canned-reply list length changes. Day 25
    (`day25_semantic_caching.py`) hit this same need and solved it the same
    way: a thin subclass that adds its own `call_count`, incremented once per
    real `_call()`, independent of the cyclic reply index underneath it.
    """

    call_count: int = 0

    def _call(self, *args, **kwargs) -> str:
        self.call_count += 1
        return super()._call(*args, **kwargs)


# ---------------------------------------------------------------------------
# The critic's structured verdict (Day 19/30/48's PydanticOutputParser shape)
# ---------------------------------------------------------------------------
class Critique(BaseModel):
    satisfactory: bool = Field(
        description="True only if the draft meets every listed criterion with no exceptions."
    )
    issues: List[str] = Field(
        default_factory=list,
        description="Concrete, checkable problems with the draft. Empty only if satisfactory is true.",
    )


critique_parser = PydanticOutputParser(pydantic_object=Critique)


# ---------------------------------------------------------------------------
# Prompts -- shared, unchanged, by both the live ChatGroq path and every
# offline FakeListChatModel demo below.
# ---------------------------------------------------------------------------
DRAFT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a concise writer. Produce exactly what is asked, nothing more."),
        (
            "human",
            "Task: {task}\n\nThe final text must satisfy these criteria:\n{criteria}\n\n"
            "Write a first draft now. Output only the draft text, no preamble.",
        ),
    ]
)

CRITIQUE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict editor. Judge the draft ONLY against the listed criteria -- "
            "never on style or preference. Reply with nothing but the JSON object described "
            "below.\n{format_instructions}",
        ),
        ("human", "Task: {task}\n\nCriteria:\n{criteria}\n\nDraft to judge:\n{draft}"),
    ]
).partial(format_instructions=critique_parser.get_format_instructions())

REVISE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are the same writer revising your own draft. Fix every listed issue while "
            "keeping everything that already works. Output only the revised draft text.",
        ),
        (
            "human",
            "Task: {task}\n\nCriteria:\n{criteria}\n\nPrevious draft:\n{draft}\n\n"
            "Issues raised by the editor:\n{issues}\n\nWrite the revised draft now.",
        ),
    ]
)


# ---------------------------------------------------------------------------
# Graph state and nodes
# ---------------------------------------------------------------------------
class ReflectionState(TypedDict, total=False):
    task: str
    criteria: str
    draft: str
    issues: List[str]
    satisfactory: bool
    iteration: int
    history: List[str]  # every draft version produced, in order


def generate_node(draft_llm):
    chain = DRAFT_PROMPT | draft_llm | StrOutputParser()

    def _generate(state: ReflectionState) -> dict:
        draft = chain.invoke({"task": state["task"], "criteria": state["criteria"]}).strip()
        return {"draft": draft, "iteration": 0, "history": [draft]}

    return _generate


def critique_node(critique_llm):
    chain = CRITIQUE_PROMPT | critique_llm | StrOutputParser()

    def _critique(state: ReflectionState) -> dict:
        raw = chain.invoke(
            {"task": state["task"], "criteria": state["criteria"], "draft": state["draft"]}
        )
        try:
            verdict = critique_parser.parse(raw)
        except (OutputParserException, ValidationError) as exc:
            # The critic's reply itself is unusable -- treat that as "not yet
            # verified satisfactory" rather than crashing or silently passing
            # the draft. The loop still makes progress (another revision
            # round) instead of stalling on a single bad critic reply.
            verdict = Critique(
                satisfactory=False,
                issues=[f"editor's reply could not be parsed ({exc.__class__.__name__}); treating as unresolved"],
            )
        return {"satisfactory": verdict.satisfactory, "issues": verdict.issues}

    return _critique


def revise_node(revise_llm):
    chain = REVISE_PROMPT | revise_llm | StrOutputParser()

    def _revise(state: ReflectionState) -> dict:
        issues_text = "\n".join(f"- {issue}" for issue in state["issues"])
        revised = chain.invoke(
            {
                "task": state["task"],
                "criteria": state["criteria"],
                "draft": state["draft"],
                "issues": issues_text,
            }
        ).strip()
        return {
            "draft": revised,
            "iteration": state["iteration"] + 1,
            "history": state["history"] + [revised],
        }

    return _revise


def route_after_critique(state: ReflectionState) -> str:
    if state["satisfactory"]:
        return "end"
    if state["iteration"] >= MAX_ITERATIONS:
        return "end"  # bounded escalation: stop even though the critic never approved
    return "revise"


def build_reflection_graph(draft_llm, critique_llm, revise_llm):
    graph = StateGraph(ReflectionState)
    graph.add_node("generate", generate_node(draft_llm))
    graph.add_node("critique", critique_node(critique_llm))
    graph.add_node("revise", revise_node(revise_llm))
    graph.set_entry_point("generate")
    graph.add_edge("generate", "critique")
    graph.add_conditional_edges("critique", route_after_critique, {"revise": "revise", "end": END})
    graph.add_edge("revise", "critique")
    return graph.compile()


# ---------------------------------------------------------------------------
# A deterministic, fully offline checklist scorer -- no LLM call anywhere in
# this function. Used by Demo 3 to put a real number on "reflection helped."
# ---------------------------------------------------------------------------
def _sentence_count(text: str) -> int:
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    return len(sentences)


def score_checklist(text: str, checks: List[Callable[[str], bool]]) -> float:
    if not checks:
        raise ValueError("checks must be a non-empty list of predicates")
    passed = sum(1 for check in checks if check(text))
    return passed / len(checks)


PRODUCT_TASK = "Write a product description for the Aura X2 noise-cancelling headphones."
PRODUCT_CRITERIA = (
    "1. At most 3 sentences total.\n"
    "2. Must state the price.\n"
    "3. Must state the battery life in hours."
)
PRODUCT_CHECKS: List[Callable[[str], bool]] = [
    lambda t: "$" in t or "price" in t.lower(),
    lambda t: "battery" in t.lower(),
    lambda t: _sentence_count(t) <= 3,
]


# ---------------------------------------------------------------------------
# Canned replies. Each FakeListChatModel cycles through its own `responses`
# list as its node is invoked, in the exact order that node is called --
# the same offline-first pattern Days 30/48/49/50/51 all used to keep every
# assertion below reproducible with no network call and no API key.
# ---------------------------------------------------------------------------
DRAFT_V0 = (
    "Meet the Aura X2, our newest noise-cancelling headphones built for long flights "
    "and loud offices. They deliver crystal-clear sound and block out the world so "
    "you can focus on what matters."
)
DRAFT_V1 = (
    "Meet the Aura X2, our newest noise-cancelling headphones, priced at $249. With up "
    "to 35 hours of battery life, they deliver crystal-clear sound wherever long "
    "flights or loud offices take you."
)
CRITIQUE_BAD = """```json
{"satisfactory": false, "issues": ["Does not state the price.", "Does not state the battery life in hours."]}
```"""
CRITIQUE_GOOD = """```json
{"satisfactory": true, "issues": []}
```"""


def run_demo_1_converges() -> dict:
    print("\n--- Demo 1: one revision round converges to satisfactory=True ---")
    draft_llm = CountingFakeListChatModel(responses=[DRAFT_V0])
    critique_llm = CountingFakeListChatModel(responses=[CRITIQUE_BAD, CRITIQUE_GOOD])
    revise_llm = CountingFakeListChatModel(responses=[DRAFT_V1])

    graph = build_reflection_graph(draft_llm, critique_llm, revise_llm)
    final_state = graph.invoke({"task": PRODUCT_TASK, "criteria": PRODUCT_CRITERIA})

    for i, draft in enumerate(final_state["history"]):
        print(f"  draft v{i}: {draft}")
    print(f"  final satisfactory={final_state['satisfactory']}, iterations={final_state['iteration']}")

    assert final_state["satisfactory"] is True
    assert final_state["iteration"] == 1, "exactly one revision round should have been needed"
    assert len(final_state["history"]) == 2, "initial draft + one revision = two versions"
    assert draft_llm.call_count == 1, "generate must run exactly once per task, never re-run on revise"
    assert critique_llm.call_count == 2, "critique runs once after the draft and once after the revision"
    assert revise_llm.call_count == 1
    print("Confirmed: exactly 1 draft call, 2 critique calls, 1 revise call -- no wasted work.")
    return final_state


DRAFT_STUCK_V0 = "Meet the Aura X2 headphones. They sound great."
DRAFT_STUCK_REVISED = (
    "Meet the Aura X2 headphones, now with an even better speaker driver for richer sound."
)
CRITIQUE_STUCK = """```json
{"satisfactory": false, "issues": ["Does not state the price.", "Does not state the battery life in hours."]}
```"""


def run_demo_2_bounded_escalation() -> None:
    print("\n--- Demo 2: a critic that never approves still terminates at MAX_ITERATIONS ---")
    draft_llm = CountingFakeListChatModel(responses=[DRAFT_STUCK_V0])
    # A single-element responses list cycles forever -- this critic raises the
    # exact same two issues every single round, no matter what it's shown.
    critique_llm = CountingFakeListChatModel(responses=[CRITIQUE_STUCK])
    # This reviser never actually fixes the flagged issues -- a realistic
    # failure mode (a reviser that "improves" something irrelevant) worth
    # testing, since the cap must hold even when revise makes no progress.
    revise_llm = CountingFakeListChatModel(responses=[DRAFT_STUCK_REVISED])

    graph = build_reflection_graph(draft_llm, critique_llm, revise_llm)
    final_state = graph.invoke({"task": PRODUCT_TASK, "criteria": PRODUCT_CRITERIA})

    print(f"  final satisfactory={final_state['satisfactory']}, iterations={final_state['iteration']}")
    print(f"  final issues: {final_state['issues']}")
    print(f"  draft calls={draft_llm.call_count}, critique calls={critique_llm.call_count}, revise calls={revise_llm.call_count}")

    assert final_state["satisfactory"] is False, "the critic never approved, so this must stay False"
    assert final_state["iteration"] == MAX_ITERATIONS, "the loop must stop exactly at the cap"
    assert len(final_state["history"]) == MAX_ITERATIONS + 1, "initial draft + MAX_ITERATIONS revisions"
    assert draft_llm.call_count == 1
    assert critique_llm.call_count == MAX_ITERATIONS + 1, "one critique after the draft, one after each revision"
    assert revise_llm.call_count == MAX_ITERATIONS
    print(
        f"Confirmed: the graph ended after exactly {MAX_ITERATIONS} revision rounds "
        "instead of looping forever on a critic that never approves."
    )


def run_demo_3_checklist_improvement(demo_1_state: dict) -> None:
    print("\n--- Demo 3: scoring Demo 1's own first and final draft against an offline checklist ---")
    first_draft, final_draft = demo_1_state["history"][0], demo_1_state["history"][-1]
    before = score_checklist(first_draft, PRODUCT_CHECKS)
    after = score_checklist(final_draft, PRODUCT_CHECKS)
    print(f"  checklist coverage before reflection: {before:.2f}")
    print(f"  checklist coverage after reflection:  {after:.2f}")

    assert after > before, "reflection should raise measured checklist coverage, not just change the text"
    assert after == 1.0, "the converged draft should pass every checklist item"
    print("Confirmed: reflection produced a measurable, not just asserted, quality improvement.")


# ---------------------------------------------------------------------------
# Exercise: the zero-extra-cost fast path, recovering from a malformed critic
# reply, and generalizing the same graph builder to an unrelated task.
# ---------------------------------------------------------------------------
GOOD_FIRST_DRAFT = "The Aura X2 is $249 with 35 hours of battery life and studio-quality sound."


def exercise_fast_path_no_revision_needed() -> None:
    print("\n--- Exercise part A: an already-satisfactory first draft never reaches revise ---")
    draft_llm = CountingFakeListChatModel(responses=[GOOD_FIRST_DRAFT])
    critique_llm = CountingFakeListChatModel(responses=[CRITIQUE_GOOD])
    # Seeded with a reply that would fail loudly if it were ever actually used,
    # so an accidental revise() call would be caught by the assertion below
    # rather than silently passing.
    revise_llm = CountingFakeListChatModel(responses=["SHOULD NEVER BE CALLED"])

    graph = build_reflection_graph(draft_llm, critique_llm, revise_llm)
    final_state = graph.invoke({"task": PRODUCT_TASK, "criteria": PRODUCT_CRITERIA})

    assert final_state["satisfactory"] is True
    assert final_state["iteration"] == 0, "no revision round should have run at all"
    assert len(final_state["history"]) == 1
    assert revise_llm.call_count == 0, "the revise node must never have been invoked"
    print("Confirmed: a first draft that already passes costs exactly one draft call and one critique call.")


def exercise_malformed_critique_recovers() -> None:
    print("\n--- Exercise part B: a non-JSON critic reply is recovered from, not fatal ---")
    draft_llm = CountingFakeListChatModel(responses=[DRAFT_V0])
    critique_llm = CountingFakeListChatModel(responses=["this is not JSON at all, just prose", CRITIQUE_GOOD])
    revise_llm = CountingFakeListChatModel(responses=[DRAFT_V1])

    graph = build_reflection_graph(draft_llm, critique_llm, revise_llm)
    final_state = graph.invoke({"task": PRODUCT_TASK, "criteria": PRODUCT_CRITERIA})

    print(f"  final satisfactory={final_state['satisfactory']}, iterations={final_state['iteration']}")
    assert final_state["satisfactory"] is True, "the graph must still reach a correct final verdict"
    assert final_state["iteration"] == 1, "the malformed reply must have triggered exactly one revision round"
    assert revise_llm.call_count == 1
    print("Confirmed: an unparseable critique is treated as 'unresolved', not as a crash or a silent pass.")


SUPPORT_TASK = "Write a one-sentence apology reply to a customer whose order arrived late."
SUPPORT_CRITERIA = (
    "1. Exactly one sentence.\n"
    "2. Must apologize.\n"
    "3. Must offer a refund or a discount."
)
SUPPORT_CHECKS: List[Callable[[str], bool]] = [
    lambda t: _sentence_count(t) == 1,
    lambda t: "sorry" in t.lower() or "apolog" in t.lower(),
    lambda t: "refund" in t.lower() or "discount" in t.lower(),
]
SUPPORT_DRAFT_BAD = (
    "Thanks so much for reaching out to us about your order, we always love hearing "
    "from customers and hope you have a great day!"
)
SUPPORT_DRAFT_GOOD = (
    "We're sorry your order arrived late, and we'd like to offer you a 20% discount "
    "on your next purchase."
)
SUPPORT_CRITIQUE_BAD = """```json
{"satisfactory": false, "issues": ["Does not apologize.", "Does not offer a refund or discount."]}
```"""


def exercise_generalizes_to_another_task() -> None:
    print("\n--- Exercise part C: the same graph builder, an unrelated task and checklist ---")
    draft_llm = CountingFakeListChatModel(responses=[SUPPORT_DRAFT_BAD])
    critique_llm = CountingFakeListChatModel(responses=[SUPPORT_CRITIQUE_BAD, CRITIQUE_GOOD])
    revise_llm = CountingFakeListChatModel(responses=[SUPPORT_DRAFT_GOOD])

    graph = build_reflection_graph(draft_llm, critique_llm, revise_llm)
    final_state = graph.invoke({"task": SUPPORT_TASK, "criteria": SUPPORT_CRITERIA})

    before = score_checklist(final_state["history"][0], SUPPORT_CHECKS)
    after = score_checklist(final_state["history"][-1], SUPPORT_CHECKS)
    print(f"  checklist coverage before -> after: {before:.2f} -> {after:.2f}")

    assert final_state["satisfactory"] is True
    assert after == 1.0 and after > before
    print("Confirmed: no change to build_reflection_graph() was needed for a completely different task.")


# ---------------------------------------------------------------------------
# Optional live path
# ---------------------------------------------------------------------------
def build_llm():
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        return None
    from langchain_groq import ChatGroq

    return ChatGroq(model="llama-3.1-8b-instant", temperature=0.3)


def live_smoke_test(llm) -> None:
    print("\n--- Live smoke test: a real ChatGroq for generate/critique/revise (not assertion-checked) ---")
    graph = build_reflection_graph(llm, llm, llm)
    final_state = graph.invoke({"task": PRODUCT_TASK, "criteria": PRODUCT_CRITERIA})
    for i, draft in enumerate(final_state["history"]):
        print(f"  draft v{i}: {draft}")
    print(f"  final satisfactory={final_state['satisfactory']}, iterations={final_state['iteration']}")


def main() -> None:
    llm = build_llm()
    if llm is not None:
        print(
            "GROQ_API_KEY set -- running the offline demos below first (unchanged, "
            "for reproducible assertions), then one additional live smoke test."
        )
    else:
        print(
            "GROQ_API_KEY not set -- every generate/critique/revise call below comes "
            "from a FakeListChatModel cycling through canned, hand-written replies. "
            "The checklist scorer and every assertion are real Python, not canned."
        )

    demo_1_state = run_demo_1_converges()
    run_demo_2_bounded_escalation()
    run_demo_3_checklist_improvement(demo_1_state)
    exercise_fast_path_no_revision_needed()
    exercise_malformed_critique_recovers()
    exercise_generalizes_to_another_task()

    if llm is not None:
        live_smoke_test(llm)


if __name__ == "__main__":
    main()
