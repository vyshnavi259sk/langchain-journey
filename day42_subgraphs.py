"""
Day 42: Subgraphs -- composing a compiled child graph as a node inside a
bigger, independently-built parent graph.

Day 7 onward, every graph in this project has been built, start to finish,
inside one function: all its nodes, all its edges, one flat `StateGraph`.
That works as long as a graph is small enough to hold in your head at once,
but Day 31's corrective-RAG grading loop, Day 39's self-RAG critique loop,
and Day 40's plan-and-execute loop are each, on their own, reusable units of
work -- "grade whether a document is relevant," say -- that a *different*
pipeline might want to reuse wholesale rather than re-implement. Today's
topic is the LangGraph primitive for exactly that: compiling one `StateGraph`
on its own, then using the compiled result as a single node inside another,
larger `StateGraph` -- a subgraph.

What the concept is: `StateGraph.compile()` returns an object
(`CompiledStateGraph`) that is itself invokable just like any other
Runnable -- `.invoke()`, `.stream()`, `.batch()` all work on it directly,
with no parent graph required at all. That compiled object can *also* be
handed to a different graph's `.add_node(name, compiled_child)` call, and
from the parent's point of view it behaves exactly like a plain Python node
function: it reads some keys out of the shared state and writes some keys
back. LangGraph supports this through two distinct patterns, chosen by
whether the child's state schema lines up with the parent's:

- **Shared schema -> add directly as a node.** If the child's `TypedDict`
  and the parent's share the field names (and types) the child actually
  reads and writes, `g.add_node("child_name", compiled_child_graph)` is
  the entire wiring step. LangGraph reads the overlapping keys out of the
  parent's state, runs the whole child graph, and merges its output back
  into the same shared state -- no translation code anywhere.
- **Different schema -> wrap it in an ordinary node.** The moment the two
  schemas don't line up -- different field names, a parent holding a list
  where the child only ever handles one item, a parent and child built by
  different people for different purposes -- there is no way to add the
  compiled child directly as a node. Instead, an ordinary parent node
  function calls `compiled_child.invoke(...)` itself, building the child's
  input dict from the parent's state and translating the child's output
  dict back into whatever shape the parent needs.

Important components and how they work:

- **`CompiledStateGraph` as a plain Runnable** -- `build_relevance_subgraph()`
  below compiles a two-node child graph (`score_relevance` ->
  `classify_relevance`) with its own four-field `GradeState` schema and
  *no* parent graph in sight; Demo 0 (inside the docstring of
  `build_relevance_subgraph`) is simply that it is a complete, independently
  testable unit before it is ever wired into anything bigger.
- **The "different schema" pattern** -- `build_translating_pipeline()`'s
  `MultiDocState` (`research_question`, `documents: List[str]`, `graded`,
  `report`) shares not one field name with `GradeState`
  (`question`, `document`, `confidence`, `verdict`), and holds a *list* of
  documents where the child only ever grades one. `grade_all_documents()`
  is an ordinary node that loops over the list and calls
  `subgraph.invoke(...)` once per document, translating the shape in and
  the shape back out by hand.
- **The "shared schema" pattern** -- `build_direct_add_pipeline()`'s
  `ParentState` is deliberately given the *exact same four field names* as
  `GradeState`, so `g.add_node("relevance_subgraph", subgraph)` is the only
  wiring code needed.
- **`stream_mode="updates", subgraphs=True`** -- by default, streaming a
  parent graph that contains a subgraph node reports that node's result as
  one opaque update, same as any other node; passing `subgraphs=True` makes
  LangGraph additionally yield the child graph's own internal per-node
  updates, each tagged with a non-empty namespace tuple identifying which
  subgraph instance it came from.
- **Checkpointer propagation** -- a subgraph added directly as a node
  (the shared-schema pattern) needs no checkpointer of its own: compiling
  only the *parent* with one (`g.compile(checkpointer=...)`) is enough for
  the subgraph's writes to land in the very same checkpoint, exactly like
  Day 15's `SqliteSaver` persisted a flat graph's state.

Why it matters: subgraphs are how a LangGraph codebase stays made of small,
independently testable, independently reusable pieces instead of one
ever-growing flat graph -- a grading loop like Day 31's or a critique loop
like Day 39's can be built and tested on its own, then dropped into any
number of larger pipelines, with the schema mismatch between "what this
piece needs" and "what the bigger pipeline tracks" handled by a thin,
explicit translation node rather than forcing every pipeline that wants to
reuse the piece to adopt its exact field names.

Practical implementation, `day42_subgraphs.py`: `build_relevance_subgraph()`
is the reusable child -- an offline, keyword-overlap relevance grader with
no LLM call and no dependency on anything else in this file. Demo 1 wires it
into `MultiDocState` via the translating pattern, grading three documents
against a research question. Demo 2 wires the *same compiled subgraph*
directly into a different, schema-matching `ParentState` with zero wrapper
code. Demo 3 streams Demo 2's pipeline twice -- once with default streaming,
once with `subgraphs=True` -- and confirms the second run surfaces the
child's two internal node updates that the first run kept opaque. The
exercise compiles Demo 2's pipeline with an `InMemorySaver` checkpointer on
the *parent only*, runs it twice on the same `thread_id`, and confirms
`get_state()` shows the subgraph's own verdict/confidence correctly
persisted and overwritten across both runs, with the un-checkpointed child
graph never needing to know a checkpointer exists.

No new runtime dependencies -- `langgraph` is already in `requirements.txt`
(Days 7/13/15/31/39/40/41). No `GROQ_API_KEY` or any other environment
variable is used anywhere in this file; the relevance grader is a fully
offline, deterministic keyword-overlap scorer so every demo and the
exercise run with no network access and no API key at all.
"""

from typing import List, Tuple, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

# ---------------------------------------------------------------------------
# The child graph: grades one (question, document) pair for relevance.
# Deliberately tiny, offline, and compiled completely on its own -- it has
# no idea a "parent graph" will ever exist.
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "the", "a", "an", "is", "are", "of", "to", "in", "on", "for", "and",
    "what", "how", "does", "do", "did", "it", "this", "that", "with", "by",
}


class GradeState(TypedDict):
    """The child's own, self-contained schema. Four fields, nothing about
    a parent pipeline, a document *list*, or a report -- just one question
    and one document in, a confidence score and a verdict out."""

    question: str
    document: str
    confidence: float
    verdict: str


def _overlap_score(question: str, document: str) -> float:
    """Fraction of the question's non-stopword terms that also appear in
    the document. Zero dependencies, zero network calls, fully
    deterministic -- so every demo below is reproducible offline."""
    q_words = {w.strip(".,?!").lower() for w in question.split()} - _STOPWORDS
    d_words = {w.strip(".,?!").lower() for w in document.split()}
    if not q_words:
        return 0.0
    return round(len(q_words & d_words) / len(q_words), 3)


def score_relevance(state: GradeState) -> dict:
    return {"confidence": _overlap_score(state["question"], state["document"])}


def classify_relevance(state: GradeState) -> dict:
    verdict = "relevant" if state["confidence"] >= 0.34 else "irrelevant"
    return {"verdict": verdict}


def build_relevance_subgraph() -> CompiledStateGraph:
    """Compile the child graph on its own. This function returns a
    complete, independently invokable pipeline -- `build_relevance_subgraph()
    .invoke({"question": ..., "document": ..., "confidence": 0.0, "verdict":
    ""})` would work right now, with no parent graph anywhere in sight.
    That independence is the entire point of a subgraph: it is built once,
    tested once, and reused as-is by every pipeline below."""
    g = StateGraph(GradeState)
    g.add_node("score_relevance", score_relevance)
    g.add_node("classify_relevance", classify_relevance)
    g.add_edge(START, "score_relevance")
    g.add_edge("score_relevance", "classify_relevance")
    g.add_edge("classify_relevance", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Pattern 1: DIFFERENT schema -- the subgraph is invoked explicitly, inside
# an ordinary parent node, translating the shapes by hand in both directions.
# ---------------------------------------------------------------------------

class MultiDocState(TypedDict):
    """Shares not one field name with `GradeState`, and holds a *list* of
    documents where the child only ever grades one -- there is no way to
    add `GradeState`'s subgraph directly as a node here."""

    research_question: str
    documents: List[str]
    graded: List[Tuple[str, str, float]]
    report: str


def build_translating_pipeline(subgraph: CompiledStateGraph) -> CompiledStateGraph:
    def grade_all_documents(state: MultiDocState) -> dict:
        """An ordinary node, not a subgraph node -- it just happens to call
        `subgraph.invoke(...)` itself, once per document, building the
        child's four-field input and reading back its two output fields
        each time."""
        graded: List[Tuple[str, str, float]] = []
        for doc in state["documents"]:
            child_result = subgraph.invoke(
                {
                    "question": state["research_question"],
                    "document": doc,
                    "confidence": 0.0,
                    "verdict": "",
                }
            )
            graded.append((doc, child_result["verdict"], child_result["confidence"]))
        return {"graded": graded}

    def build_report(state: MultiDocState) -> dict:
        relevant = [d for d, v, _ in state["graded"] if v == "relevant"]
        lines = [
            f"  - [{v}] (confidence {c:.2f}) {d}" for d, v, c in state["graded"]
        ]
        report = (
            f"Question: {state['research_question']}\n"
            f"{len(relevant)}/{len(state['graded'])} documents graded relevant.\n"
            + "\n".join(lines)
        )
        return {"report": report}

    g = StateGraph(MultiDocState)
    g.add_node("grade_all_documents", grade_all_documents)
    g.add_node("build_report", build_report)
    g.add_edge(START, "grade_all_documents")
    g.add_edge("grade_all_documents", "build_report")
    g.add_edge("build_report", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Pattern 2: SHARED schema -- the compiled subgraph is added directly as a
# node, because ParentState's field names match GradeState's exactly.
# ---------------------------------------------------------------------------

class ParentState(TypedDict):
    """Deliberately given the exact same four field names as `GradeState`
    -- that overlap is what makes the direct-add pattern below legal."""

    question: str
    document: str
    confidence: float
    verdict: str


def build_direct_add_pipeline(
    subgraph: CompiledStateGraph, checkpointer=None
) -> CompiledStateGraph:
    g = StateGraph(ParentState)
    g.add_node("relevance_subgraph", subgraph)  # the compiled child graph IS the node
    g.add_edge(START, "relevance_subgraph")
    g.add_edge("relevance_subgraph", END)
    return g.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------

def run_demo_1_translating_wrapper() -> None:
    print("\n--- Demo 1: different schemas -> explicit invoke() + translation ---")
    subgraph = build_relevance_subgraph()
    pipeline = build_translating_pipeline(subgraph)

    result = pipeline.invoke(
        {
            "research_question": "How does LangGraph persist graph state?",
            "documents": [
                "LangGraph can persist graph state using a checkpointer.",
                "The weather today is sunny with a light breeze from the northwest.",
                "A checkpointer stores graph state for later use.",
            ],
            "graded": [],
            "report": "",
        }
    )
    print(result["report"])

    verdicts = [v for _, v, _ in result["graded"]]
    assert len(result["graded"]) == 3
    assert verdicts[0] == "relevant"
    assert verdicts[1] == "irrelevant"
    assert verdicts[2] == "relevant"
    print(
        "\nConfirmed: MultiDocState's shape (documents: List[str], graded: List[tuple]) "
        "never matched GradeState's shape (document: str, verdict: str) -- "
        "grade_all_documents() translated both directions by hand."
    )


def run_demo_2_direct_add_shared_schema() -> None:
    print("\n--- Demo 2: shared schema -> subgraph added directly as a node ---")
    subgraph = build_relevance_subgraph()
    pipeline = build_direct_add_pipeline(subgraph)

    result = pipeline.invoke(
        {
            "question": "What does a vector store do?",
            "document": "A vector store indexes embeddings so a retriever can find similar vectors by distance.",
            "confidence": 0.0,
            "verdict": "",
        }
    )
    print(f"verdict={result['verdict']!r}, confidence={result['confidence']}")

    assert result["verdict"] == "relevant"
    assert result["confidence"] > 0
    print(
        'Confirmed: `g.add_node("relevance_subgraph", subgraph)` was the entire wiring '
        "step -- no translation node needed, because ParentState and GradeState share "
        "field names."
    )


def run_demo_3_streaming_reveals_internals() -> None:
    print("\n--- Demo 3: subgraphs are opaque by default, inspectable on request ---")
    subgraph = build_relevance_subgraph()
    pipeline = build_direct_add_pipeline(subgraph)

    inputs = {
        "question": "What is contextual compression?",
        "document": "Contextual compression extracts only the query-relevant excerpts from a retrieved document.",
        "confidence": 0.0,
        "verdict": "",
    }

    print("Default streaming (no subgraphs flag) -- one opaque update for the whole node:")
    top_level_updates = list(pipeline.stream(inputs, stream_mode="updates"))
    for update in top_level_updates:
        print(f"  {update}")

    print("\nWith subgraphs=True -- the child's own two internal steps become visible:")
    nested_updates = list(
        pipeline.stream(inputs, stream_mode="updates", subgraphs=True)
    )
    for namespace, update in nested_updates:
        print(f"  namespace={namespace} update={update}")

    child_updates = [(ns, upd) for ns, upd in nested_updates if ns != ()]
    child_node_names = {list(upd.keys())[0] for _, upd in child_updates}

    assert len(top_level_updates) == 1, "The subgraph node should report as one opaque update by default."
    assert len(nested_updates) == len(top_level_updates) + len(child_updates)
    assert child_node_names == {"score_relevance", "classify_relevance"}, (
        f"Expected the child's two internal nodes, got {child_node_names}"
    )
    print(
        "\nConfirmed: the exact same pipeline hid the child's internal nodes by default, "
        "and revealed exactly the two of them (score_relevance, classify_relevance) "
        "once subgraphs=True was passed -- nothing about the graph itself changed."
    )


def run_exercise_checkpointer_propagation() -> None:
    """Exercise: prove a subgraph added directly as a node needs no
    checkpointer of its own -- compiling only the parent with one is
    enough for the subgraph's writes to be captured in the same
    checkpoint, exactly like Day 15's SqliteSaver persisted a flat
    graph's state."""
    print("\n--- Exercise: the parent's checkpointer also covers the subgraph ---")
    subgraph = build_relevance_subgraph()  # compiled with NO checkpointer at all
    checkpointer = InMemorySaver()
    pipeline = build_direct_add_pipeline(subgraph, checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "research-session-1"}}

    pipeline.invoke(
        {
            "question": "How does a checkpointer persist graph state?",
            "document": "A checkpointer saves the full graph state after each superstep so a run can resume.",
            "confidence": 0.0,
            "verdict": "",
        },
        config=config,
    )
    persisted_1 = pipeline.get_state(config)
    print(
        f"Persisted state after run 1: verdict={persisted_1.values['verdict']!r}, "
        f"confidence={persisted_1.values['confidence']}"
    )
    assert persisted_1.values["verdict"] == "relevant"
    assert persisted_1.values["confidence"] > 0

    pipeline.invoke(
        {
            "question": "Tell me about the weather",
            "document": "It is sunny today with a light breeze.",
            "confidence": 0.0,
            "verdict": "",
        },
        config=config,
    )
    persisted_2 = pipeline.get_state(config)
    print(
        f"Persisted state after run 2 (same thread_id): verdict={persisted_2.values['verdict']!r}"
    )
    assert persisted_2.values["verdict"] == "irrelevant"
    assert persisted_2.values["confidence"] < persisted_1.values["confidence"]

    print(
        "\nConfirmed: the subgraph itself was compiled with no checkpointer at all -- "
        "passing checkpointer=checkpointer to only the *parent*'s .compile() was enough "
        "for the subgraph's own confidence/verdict writes to be captured, overwritten, "
        "and read back correctly across two separate invocations on the same thread_id."
    )


if __name__ == "__main__":
    run_demo_1_translating_wrapper()
    run_demo_2_direct_add_shared_schema()
    run_demo_3_streaming_reveals_internals()
    run_exercise_checkpointer_propagation()
