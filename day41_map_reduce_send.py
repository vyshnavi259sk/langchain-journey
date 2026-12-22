"""
Day 41: Map-Reduce Fan-Out with LangGraph's `Send` API -- parallel branches
whose *number* isn't known until the graph is actually running.

Every LangGraph graph built so far in this project has a fixed node
topology decided at `graph.compile()` time. Day 7's conversational-RAG
graph, Day 13's agent handoffs, Day 31/39's corrective/self-RAG retry
loops, and Day 40's plan-and-execute loop all route with
`add_conditional_edges()`, but the routing function in every one of those
files picks *one name* out of a small, fixed set of next nodes known in
advance ("grade_documents", "web_search_fallback", "give_up", ...). That
covers "which one of these N known paths do we take," but not "run this
same node K times in parallel, where K is the length of a list that only
exists once the graph is invoked" -- summarizing however many search
results Day 11's retriever happened to return, grading however many
documents Day 31 retrieved, scoring however many candidate rewrites Day
36 generated. Hand-rolling that today would mean a plain Python `for`
loop *outside* the graph, which throws away everything a LangGraph node
gets for free: Day 20/34's per-node tracing, Day 15's checkpointed
restartability, and -- the thing this file is actually about -- LangGraph
running the fanned-out branches concurrently instead of one at a time.

What the concept is: a conditional-edge routing function can return a
*list of `Send` objects* instead of a single node-name string. Each
`Send(node_name, branch_state)` tells LangGraph "invoke `node_name` once,
with exactly this state" -- and when the routing function builds one
`Send` per item in a runtime list, the graph fans out to exactly as many
parallel branch executions as that list has elements, a number the graph
never had to be told about when it was built. Each branch runs the
target node with *only* the small dict handed to its `Send`, not the
full parent state, and whatever partial state update that branch node
returns is merged back into the shared parent state through a reducer,
not simply overwritten -- the same `Annotated[list, operator.add]`
channel pattern this project has not needed before today, because no
earlier day had more than one writer touching the same field at once.

Important components and how they work:

- **`langgraph.types.Send(node, state)`** -- returned from a routing
  function registered via `add_conditional_edges(source, routing_fn,
  [...possible destinations])`, same registration call Day 13/31/39/40
  already use for ordinary string-returning routers; the only difference
  is the function may return a *list* of `Send` objects instead of one
  string, and each `Send`'s second argument is the exact small state
  dict that one branch invocation receives.
- **A reducer field** -- `summaries: Annotated[List[Tuple[int, str]],
  operator.add]` in the shared `OverallState`. When three parallel
  `summarize_one` branches each return `{"summaries": [(i, text)]}`,
  LangGraph concatenates all three single-item lists into one
  three-item list on the parent state (`operator.add` on lists is
  concatenation) instead of the last branch to finish clobbering the
  first two -- the exact failure a plain non-reducer field would have
  under concurrent writers.
- **A branch-local `TypedDict`** -- `SummarizeState` (`document: str,
  index: int`) is deliberately a *different*, smaller schema than
  `OverallState`. A `Send`-targeted node only ever sees what its `Send`
  explicitly carried, which is why the index has to be threaded through
  by hand instead of relying on list position -- parallel branches can
  finish in any order, so `combine_summaries` sorts the merged
  `summaries` list by that index before stitching the final digest back
  together in the original, deterministic order.

Why it matters: a production pipeline that has to summarize, grade, or
transform "every item in whatever list the previous step produced" --
exactly Day 11/31's retrieved-document lists, or Day 28's generated
query rephrasings -- needs this shape constantly, and doing it with
`Send` keeps every branch a real, traceable graph node (Day 20/34) that
runs concurrently (this file's Demo 2 times it against a sequential
equivalent to show the difference is real, not just notational) instead
of a plain Python loop bolted on beside the graph.

Practical implementation, `day41_map_reduce_send.py`: builds a tiny
map-reduce summarizer. `fan_out_to_summaries()` is the routing function:
given a runtime list of documents, it returns one `Send("summarize_one",
...)` per document; `summarize_one()` is the mapped node (one call per
document, each producing a one-sentence extractive summary offline, or a
real `ChatGroq` summary when `GROQ_API_KEY` is set); `combine_summaries()`
is the reduce node, run exactly once after every mapped branch has
finished, that sorts by the threaded-through index and stitches a single
digest. Demo 1 proves the branch count is decided at *invoke* time, not
compile time, by invoking one already-compiled graph with 2 documents and
then again with 7. Demo 2 proves the fan-out is genuinely concurrent by
giving every branch an artificial `time.sleep`, then showing wall-clock
time for N branches is much closer to one branch's delay than to N times
it. Demo 3 proves branch failures are isolated: one document is blank,
`summarize_one` catches its own `ValueError` and reports an `"ERROR: ..."`
observation for just that branch -- Day 9/10/40's "a bad call is an
observation, not a crash" contract, now one concurrent branch deep,
confirmed by checking the other branches' summaries are untouched. The
exercise is a genuine `Send` gotcha: fan out over an *empty* list, which
spawns zero branches -- and with no branch run, nothing ever reaches an
edge leading to `combine_summaries`, so the reduce node never fires at
all unless the routing function special-cases the empty case itself.

No new runtime dependencies -- `langgraph`, `pydantic`, and
`langchain-core` are already in `requirements.txt` (Days 7/19/31).
`GROQ_API_KEY` is optional exactly as in every prior agent/LLM day; every
demo and the exercise in this file run fully offline by default.
"""

import operator
import os
import time
from typing import Annotated, List, Tuple, TypedDict, Union

from dotenv import load_dotenv

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Shared graph state (reduce side) and per-branch state (map side).
# ---------------------------------------------------------------------------

class OverallState(TypedDict):
    """The parent graph's state. `summaries` is written to concurrently by
    every fanned-out `summarize_one` branch, so it must carry a reducer
    (`operator.add` = list concatenation) instead of being a plain field --
    a plain field would just keep whichever branch happened to finish and
    write last, silently dropping every other branch's result."""

    documents: List[str]
    summaries: Annotated[List[Tuple[int, str]], operator.add]
    final_summary: str
    artificial_delay_seconds: float


class SummarizeState(TypedDict):
    """What exactly one `summarize_one` branch receives -- not the parent
    `OverallState`, just the two fields its `Send(...)` call packed in.
    `index` has to be threaded through explicitly because branches may
    finish in any order; nothing about branch *position* survives into
    the merged `summaries` list on its own."""

    document: str
    index: int
    artificial_delay_seconds: float


# ---------------------------------------------------------------------------
# The summarizer itself: offline deterministic fallback, or a real ChatGroq
# call when a key is available. Both raise ValueError on a blank document,
# which summarize_one() below turns into a per-branch "ERROR: ..." string
# instead of letting the exception crash the whole map-reduce run.
# ---------------------------------------------------------------------------

def build_summarizer(use_groq: bool):
    """Return a `str -> str` function: one document in, one short summary
    out. Raises ValueError for a blank document in both modes."""

    if use_groq and GROQ_API_KEY:
        from langchain_groq import ChatGroq

        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

        def _summarize(text: str) -> str:
            if not text or not text.strip():
                raise ValueError("Cannot summarize an empty document.")
            prompt = (
                "Summarize the following document in exactly one short "
                f"sentence:\n\n{text}"
            )
            response = llm.invoke([HumanMessage(content=prompt)])
            return response.content.strip()

        return _summarize

    def _summarize_offline(text: str) -> str:
        if not text or not text.strip():
            raise ValueError("Cannot summarize an empty document.")
        words = text.split()
        first_sentence = text.split(".")[0].strip()
        return f"{first_sentence} ({len(words)} words)"

    return _summarize_offline


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph(use_groq: bool = False):
    summarize_fn = build_summarizer(use_groq)

    def summarize_one(state: SummarizeState) -> dict:
        """The mapped node: runs once per document, in parallel with every
        other invocation LangGraph fanned out to for this step."""
        delay = state.get("artificial_delay_seconds", 0.0)
        if delay:
            time.sleep(delay)
        idx = state["index"]
        try:
            summary = summarize_fn(state["document"])
        except ValueError as exc:
            # Day 9/10/40's contract: a bad call becomes an observation the
            # rest of the graph can see and route around, not a crash that
            # takes the other, perfectly fine branches down with it.
            summary = f"ERROR: {exc}"
        return {"summaries": [(idx, summary)]}

    def fan_out_to_summaries(state: OverallState) -> Union[str, List[Send]]:
        """The routing function. Returns one `Send` per document -- a
        number decided here, at invoke time, from `len(state["documents"])`,
        never fixed when the graph was built. The empty-list special case
        is this file's exercise: skip straight to "combine_summaries"
        instead of returning an empty `Send` list, because zero branches
        run means zero edges lead anywhere, and `combine_summaries` would
        otherwise never fire at all for an empty input."""
        if not state["documents"]:
            return "combine_summaries"
        delay = state.get("artificial_delay_seconds", 0.0)
        return [
            Send(
                "summarize_one",
                {"document": doc, "index": i, "artificial_delay_seconds": delay},
            )
            for i, doc in enumerate(state["documents"])
        ]

    def combine_summaries(state: OverallState) -> dict:
        """The reduce node: runs exactly once, after every fanned-out
        branch (if any) has finished. Sorts by the threaded-through index
        so the digest comes back in the original document order, no
        matter which branch actually finished first."""
        ordered = [s for _, s in sorted(state["summaries"], key=lambda pair: pair[0])]
        n = len(ordered)
        if n == 0:
            return {"final_summary": "No documents were provided -- nothing to summarize."}
        body = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(ordered))
        return {"final_summary": f"Combined digest of {n} document(s):\n{body}"}

    graph = StateGraph(OverallState)
    graph.add_node("summarize_one", summarize_one)
    graph.add_node("combine_summaries", combine_summaries)
    graph.add_conditional_edges(START, fan_out_to_summaries, ["summarize_one", "combine_summaries"])
    graph.add_edge("summarize_one", "combine_summaries")
    graph.add_edge("combine_summaries", END)
    return graph.compile()


def build_graph_auto():
    if GROQ_API_KEY:
        try:
            return build_graph(use_groq=True), "groq"
        except Exception as exc:  # pragma: no cover - network/model errors
            print(f"[warning] Falling back to offline graph: {exc}")
    return build_graph(use_groq=False), "offline"


def _initial_state(documents: List[str], artificial_delay_seconds: float = 0.0) -> OverallState:
    return {
        "documents": documents,
        "summaries": [],
        "final_summary": "",
        "artificial_delay_seconds": artificial_delay_seconds,
    }


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------

def run_demo_1_dynamic_branch_count() -> None:
    print("--- Demo 1: branch count decided at invoke time, not compile time ---")
    graph, mode = build_graph_auto()
    print(f"(mode: {mode})\n")

    docs_small = [
        "LangGraph builds stateful graphs out of nodes and edges. It tracks everything.",
        "A reducer merges concurrent writes to the same state field instead of one clobbering another.",
    ]
    docs_large = [
        "Document one covers map-reduce fan-out. It is short.",
        "Document two covers the Send API specifically. Also short.",
        "Document three covers reducers and operator.add. Still short.",
        "Document four covers branch-local state via a second TypedDict.",
        "Document five covers the empty-fan-out edge case on purpose.",
        "Document six covers concurrent execution versus a sequential loop.",
        "Document seven is the last one in this particular run.",
    ]

    result_small = graph.invoke(_initial_state(docs_small))
    result_large = graph.invoke(_initial_state(docs_large))

    print(f"Ran with {len(docs_small)} documents:\n{result_small['final_summary']}\n")
    print(f"Same compiled graph, ran again with {len(docs_large)} documents:\n{result_large['final_summary']}")

    assert len(result_small["summaries"]) == len(docs_small)
    assert len(result_large["summaries"]) == len(docs_large)
    assert f"{len(docs_small)} document(s)" in result_small["final_summary"]
    assert f"{len(docs_large)} document(s)" in result_large["final_summary"]
    print("\nConfirmed: one compiled graph handled 2 branches, then 7, with no rebuild.")


def run_demo_2_concurrent_not_sequential() -> None:
    print("\n--- Demo 2: fanned-out branches run concurrently, not one at a time ---")
    graph = build_graph(use_groq=False)

    per_branch_delay = 0.3
    doc_count = 5
    docs = [f"Document number {i}. Has some content." for i in range(doc_count)]

    started = time.perf_counter()
    result = graph.invoke(_initial_state(docs, artificial_delay_seconds=per_branch_delay))
    elapsed = time.perf_counter() - started

    sequential_estimate = per_branch_delay * doc_count
    print(f"{doc_count} branches, each sleeping {per_branch_delay}s: wall-clock time = {elapsed:.2f}s")
    print(f"A sequential for-loop doing the same work would take roughly {sequential_estimate:.2f}s")

    assert len(result["summaries"]) == doc_count
    # Concurrent branches: elapsed should be far closer to one branch's
    # delay than to the fully sequential total -- a generous threshold
    # (half the sequential estimate) keeps this robust on a loaded CI box.
    assert elapsed < sequential_estimate / 2, (
        f"Expected concurrent fan-out (~{per_branch_delay:.2f}s), "
        f"but {elapsed:.2f}s looks sequential (~{sequential_estimate:.2f}s)."
    )
    print("Confirmed: elapsed time is nowhere near the sequential estimate -- branches ran in parallel.")


def run_demo_3_branch_failure_is_isolated() -> None:
    print("\n--- Demo 3: one failing branch doesn't take down the others ---")
    graph = build_graph(use_groq=False)

    docs = [
        "The first document is perfectly normal text.",
        "   ",  # blank after stripping -- this branch's summarize_fn will raise
        "The third document is also perfectly normal text.",
    ]
    result = graph.invoke(_initial_state(docs))

    ordered = [s for _, s in sorted(result["summaries"], key=lambda pair: pair[0])]
    for i, summary in enumerate(ordered):
        print(f"  doc {i}: {summary}")

    assert len(ordered) == len(docs), "Every branch should still report something, even the failing one."
    assert ordered[1].startswith("ERROR:"), "The blank document's branch should report an ERROR observation."
    assert not ordered[0].startswith("ERROR:") and not ordered[2].startswith("ERROR:"), (
        "The two healthy branches must not be affected by the failing one."
    )
    print("Confirmed: the blank document's branch reported ERROR; the other two summarized normally.")


def run_exercise() -> None:
    """Exercise: fan out over an *empty* document list. With zero `Send`
    objects returned, zero `summarize_one` branches run -- and since
    `combine_summaries` is only reached via an edge *from*
    `summarize_one`, a routing function that naively always returned a
    `Send` list would leave the graph with nowhere to go, and
    `combine_summaries` would simply never run. This confirms the
    explicit `if not state["documents"]: return "combine_summaries"`
    special case in `fan_out_to_summaries()` is load-bearing, not
    decorative."""
    print("\n--- Exercise: the empty-fan-out edge case ---")
    graph = build_graph(use_groq=False)

    result = graph.invoke(_initial_state([]))
    print("final_summary for zero documents:", repr(result["final_summary"]))

    assert result["summaries"] == [], "Zero documents should mean zero branches ran."
    assert result["final_summary"] == "No documents were provided -- nothing to summarize.", (
        "combine_summaries must still run on an empty input -- that's only true because "
        "fan_out_to_summaries special-cases the empty list instead of returning an empty Send list."
    )
    print(
        "Confirmed: combine_summaries still ran on zero documents, because the router "
        "special-cased the empty case instead of relying on a Send fan-out that never happens."
    )


if __name__ == "__main__":
    run_demo_1_dynamic_branch_count()
    run_demo_2_concurrent_not_sequential()
    run_demo_3_branch_failure_is_isolated()
    run_exercise()
