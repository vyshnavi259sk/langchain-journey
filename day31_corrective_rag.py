"""
Day 31: Corrective RAG (CRAG) -- grading retrieved documents with LangGraph
and only falling back to a broader search when the first pass actually
needed it.

Days 26-30 all improved *how a single retrieval call finds candidates*
(hybrid search, reranking, multi-query, parent-document chunking, self-query
filtering). None of them do anything if that one retrieval call simply comes
back empty-handed or off-topic -- a narrow index with no coverage of the
question, a mis-tokenized query, a corpus gap -- the RAG chain still stuffs
whatever it got into the prompt and the LLM is left either hallucinating an
answer from nothing or (worse) confidently answering from irrelevant
context. Today's topic is **Corrective RAG (CRAG)**: a small LangGraph state
machine that grades every retrieved document for actual relevance to the
question *before* generation ever runs, and only escalates to a broader,
secondary search when grading says the first pass wasn't good enough --
closing the loop that days 18 (evaluation) and 19 (structured output)
opened, applied to retrieval itself instead of to judging a finished answer.

What the concept is: a `langgraph.graph.StateGraph` with four nodes --
`retrieve`, `grade_documents`, `transform_query`, and `generate` -- wired so
that `grade_documents` feeds a **conditional edge** (`add_conditional_edges`)
that routes to `generate` when at least one retrieved document was graded
relevant, or to `transform_query` (which rewrites the question and retries
retrieval against a wider index) when none were. `transform_query` loops
back to `retrieve`, so the graph can revisit its own grading decision --
the same cyclic-graph capability Day 13's agent handoffs used, applied here
to retrieval instead of agent routing.

Important components and how they work:

- **`GradeDocuments(BaseModel)`** -- a one-field Pydantic schema
  (`binary_score: Literal["yes", "no"]`), the same `with_structured_output`
  pattern from Day 19 applied to a yes/no relevance judgment instead of data
  extraction. A real `ChatGroq` call binds this as a forced tool call; the
  offline stand-in (`_offline_grade`) is a deterministic TF-IDF cosine-
  similarity threshold against the question, validated through the exact
  same Pydantic model either way, so downstream code can't tell which
  produced a given grade.
- **Two FAISS indices sharing one embedding space** -- `primary_vs` only
  indexes a narrow slice of this project's own day-topic notes (fundamentals
  through Day 9); `fallback_vs` indexes that same slice *plus* five more
  advanced-topic notes (Days 18/19/22/26/30). Both are built from the same
  fitted `TfidfEmbeddings` instance, so a cosine-similarity comparison
  between what either index returns is meaningful -- this models a real
  two-tier setup (a fast/narrow primary index vs. a comprehensive fallback,
  e.g. a cache vs. the full corpus, or a private KB vs. a web-search tool)
  without needing actual internet access.
- **The cycle guard (`used_fallback`)** -- `decide_to_generate`, the
  conditional-edge function, only routes to `transform_query` when
  `state["used_fallback"]` is still `False`. Once the graph has escalated
  once, every later routing decision goes to `generate` regardless of
  grading outcome -- producing an honest "nothing relevant found" answer
  instead of hallucinating, and bounding the graph to at most one retry.
  **Demo 4 below deliberately removes this guard** and shows the exact
  real exception LangGraph raises when a cyclic graph has no termination
  condition: `langgraph.errors.GraphRecursionError`, hit against a real,
  low `recursion_limit` rather than assumed from documentation.

Why it matters: a production RAG system's failure mode is rarely "the LLM
is bad at writing" -- it's "the context it was handed was wrong, empty, or
off-topic, and the model wasn't told that." Grading retrieval *before*
generation, with a bounded, verified escalation path instead of an
open-ended retry loop, is what turns "it usually works" into a system that
degrades honestly when the corpus genuinely has no answer. This is also
the first LangGraph file in the series whose cyclic-graph termination is
tested by deliberately breaking it, not just asserting the happy path.
"""

import os
import re
from typing import List, Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, START, END
from langgraph.errors import GraphRecursionError

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

RELEVANCE_THRESHOLD = 0.15  # tuned below against this file's own corpus


# ---------------------------------------------------------------------------
# 1. The corpus: a narrow "primary" index and a wider "fallback" index that
#    shares the primary's own documents plus five more advanced-topic notes.
#    Both built from the same fitted embedding space (Day 5's TfidfEmbeddings)
#    so similarity scores from either index are directly comparable.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """Same minimal, local, offline Embeddings backend as Day 5 -- no API
    key, fits once on the corpus it first sees, reused for every later call."""

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._fitted = False

    def fit(self, corpus: List[str]) -> None:
        if not corpus:
            raise ValueError("Cannot fit TfidfEmbeddings on an empty corpus.")
        self._vectorizer.fit(corpus)
        self._fitted = True

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not self._fitted:
            self.fit(texts)
        return self._vectorizer.transform(texts).toarray().astype(float).tolist()

    def embed_query(self, text: str) -> List[float]:
        if not self._fitted:
            raise RuntimeError("TfidfEmbeddings must be fitted before embedding a query.")
        return self._vectorizer.transform([text]).toarray().astype(float)[0].tolist()


PRIMARY_NOTES = [
    ("RunnableParallel, RunnableLambda, and RunnablePassthrough let several "
     "branches of a chain run side by side and compose with the pipe "
     "operator -- the shape every later RAG chain in this project reuses.",
     "day2_lcel_runnables"),
    ("RecursiveCharacterTextSplitter breaks a long Document into overlapping "
     "chunks, trying paragraph, line, then word boundaries before resorting "
     "to a hard character cut, ahead of embedding each chunk.",
     "day4_text_splitting"),
    ("TfidfEmbeddings implements the Embeddings interface locally with no "
     "API key, and FAISS.from_documents turns those vectors into an index "
     "that similarity_search can query by nearest neighbor.",
     "day5_embeddings_vectorstore"),
    ("A RAG chain wires RunnableParallel(context=retriever, question="
     "RunnablePassthrough()) into a prompt and an LLM, so the model answers "
     "using retrieved context instead of its own unaided memory.",
     "day6_retrieval_rag"),
    ("LangGraph's StateGraph plus a checkpointer keeps conversation turns "
     "keyed by thread_id, so a follow-up question can refer back to what "
     "was said earlier in the same thread.",
     "day7_conversation_memory"),
    ("ChatGroq.bind_tools lets the model request a function call by name "
     "and arguments; the application executes it and feeds the result back "
     "as a ToolMessage for the model's next turn.",
     "day9_tool_calling"),
]

# Only present in the wider fallback index -- deliberately absent from the
# narrow primary one, so a question that needs one of these forces the
# graph to actually escalate instead of finding it on the first pass.
FALLBACK_ONLY_NOTES = [
    ("Precision@k, recall@k, and MRR give retrieval quality an actual "
     "number, and an LLM-as-judge groundedness score checks whether a "
     "generated answer stuck to its retrieved context.",
     "day18_evaluation"),
    ("with_structured_output binds a Pydantic schema as a forced tool call "
     "so a chat model's reply comes back as an already-validated typed "
     "object instead of free text that has to be parsed by hand.",
     "day19_structured_output"),
    ("Runnable.with_retry re-invokes a failed step with exponential "
     "backoff, and with_fallbacks tries an ordered list of alternatives on "
     "the same input, so a transient LLM API failure doesn't take the "
     "whole chain down with it.",
     "day22_fallbacks_retries"),
    ("EnsembleRetriever fuses BM25's sparse keyword score with a dense "
     "vector retriever's similarity score via reciprocal rank fusion, "
     "catching exact-term matches embeddings alone can miss.",
     "day26_hybrid_search"),
    ("SelfQueryRetriever asks an LLM to split a natural-language question "
     "into a semantic search string and a structured metadata filter, so "
     "a question like 'topics from after day 10' can filter on day before "
     "it ever runs a similarity search.",
     "day30_self_querying_retrieval"),
]


def _to_documents(pairs) -> List[Document]:
    return [Document(page_content=text, metadata={"source": source}) for text, source in pairs]


primary_documents = _to_documents(PRIMARY_NOTES)
fallback_documents = _to_documents(PRIMARY_NOTES + FALLBACK_ONLY_NOTES)

_shared_embeddings = TfidfEmbeddings()
_shared_embeddings.fit([d.page_content for d in fallback_documents])  # fit on the superset once

primary_vs = FAISS.from_documents(primary_documents, _shared_embeddings)
fallback_vs = FAISS.from_documents(fallback_documents, _shared_embeddings)

# A separate TF-IDF vectorizer, fit on the same superset, used only for the
# offline grader's cosine-similarity relevance check (kept distinct from the
# embedding vectorizer above on principle -- a real deployment would use an
# LLM for grading and a vector model for retrieval; these just happen to
# both be TF-IDF here for a free/local demo).
_grading_vectorizer = TfidfVectorizer(stop_words="english")
_grading_vectorizer.fit([d.page_content for d in fallback_documents])


# ---------------------------------------------------------------------------
# 2. Grading: a Pydantic schema plus a real (with_structured_output) path
#    and a deterministic offline stand-in, exactly like Day 19's two paths.
# ---------------------------------------------------------------------------
class GradeDocuments(BaseModel):
    """Binary relevance grade for one retrieved document against a question."""

    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the document is relevant to the question, 'no' otherwise"
    )


def _offline_grade(question: str, doc: Document) -> GradeDocuments:
    """Deterministic stand-in for an LLM relevance judgment: TF-IDF cosine
    similarity between the question and the document, thresholded. Returns
    through the *same* Pydantic model a real with_structured_output() grader
    would, so grade_documents() can't tell which produced a given score."""
    vectors = _grading_vectorizer.transform([question, doc.page_content])
    similarity = float(cosine_similarity(vectors[0], vectors[1])[0][0])
    return GradeDocuments.model_validate(
        {"binary_score": "yes" if similarity >= RELEVANCE_THRESHOLD else "no"}
    )


def _build_real_grader():
    """Real ChatGroq bound to GradeDocuments via with_structured_output --
    only constructed when GROQ_API_KEY is set, matching every LLM-backed
    step since Day 9."""
    from langchain_groq import ChatGroq
    from langchain_core.prompts import ChatPromptTemplate

    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    structured_llm = llm.with_structured_output(GradeDocuments)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a grader assessing the relevance of a retrieved "
                "document to a user question. Give a binary 'yes' or 'no' "
                "score for whether the document contains information "
                "relevant to answering the question. Be strict: a document "
                "on a related but different topic is 'no'.",
            ),
            ("human", "Retrieved document:\n\n{document}\n\nUser question: {question}"),
        ]
    )
    return prompt | structured_llm


def grade_document(question: str, doc: Document) -> GradeDocuments:
    if GROQ_API_KEY:
        return _build_real_grader().invoke({"document": doc.page_content, "question": question})
    return _offline_grade(question, doc)


# ---------------------------------------------------------------------------
# 3. Query rewriting for the fallback pass.
# ---------------------------------------------------------------------------
_LEADING_INTERROGATIVES = re.compile(
    r"^(what|how|why|when|where|which|who|does|do|is|are|can|could|should)\s+",
    re.IGNORECASE,
)


def _offline_rewrite(question: str) -> str:
    """Deterministic, dependency-free query rewrite: strips a leading
    interrogative/auxiliary word and the trailing '?', on the theory that a
    bag-of-words retriever does better on the content words alone than on
    the full interrogative sentence. Applied at most once per question
    (see the cycle guard below), so it never compounds."""
    rewritten = question.strip().rstrip("?").strip()
    rewritten = _LEADING_INTERROGATIVES.sub("", rewritten, count=1)
    rewritten = _LEADING_INTERROGATIVES.sub("", rewritten, count=1)  # e.g. "How can I" -> "I" -> ""
    rewritten = rewritten.strip() or question.strip().rstrip("?")
    return rewritten


def rewrite_query(question: str) -> str:
    if GROQ_API_KEY:
        from langchain_groq import ChatGroq
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Rewrite the user's question into a short search query "
                    "optimized for keyword/semantic retrieval. Keep the "
                    "core topic words, drop filler. Return only the query.",
                ),
                ("human", "{question}"),
            ]
        )
        return (prompt | llm | StrOutputParser()).invoke({"question": question}).strip()
    return _offline_rewrite(question)


# ---------------------------------------------------------------------------
# 4. The graph: state, nodes, and the conditional edge with its cycle guard.
# ---------------------------------------------------------------------------
class CRAGState(TypedDict):
    original_question: str
    question: str
    documents: List[Document]
    used_fallback: bool
    generation: str
    log: List[str]  # node-visit trace, used only to verify bounded looping


def retrieve(state: CRAGState) -> dict:
    vectorstore = fallback_vs if state["used_fallback"] else primary_vs
    docs = vectorstore.similarity_search(state["question"], k=4)
    index_name = "fallback" if state["used_fallback"] else "primary"
    return {"documents": docs, "log": state["log"] + [f"retrieve[{index_name}]"]}


def grade_documents(state: CRAGState) -> dict:
    relevant = [d for d in state["documents"] if grade_document(state["original_question"], d).binary_score == "yes"]
    return {"documents": relevant, "log": state["log"] + [f"grade->{len(relevant)}_relevant"]}


def transform_query(state: CRAGState) -> dict:
    new_question = rewrite_query(state["original_question"])
    return {
        "question": new_question,
        "used_fallback": True,
        "log": state["log"] + [f"transform_query->{new_question!r}"],
    }


def generate(state: CRAGState) -> dict:
    docs = state["documents"]
    if docs:
        sources = ", ".join(sorted({d.metadata["source"] for d in docs}))
        context = "\n".join(f"- {d.page_content}" for d in docs)
        if GROQ_API_KEY:
            from langchain_groq import ChatGroq
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_core.output_parsers import StrOutputParser

            llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", "Answer the question using only the provided context."),
                    ("human", "Context:\n{context}\n\nQuestion: {question}"),
                ]
            )
            answer = (prompt | llm | StrOutputParser()).invoke(
                {"context": context, "question": state["original_question"]}
            )
        else:
            answer = (
                f"Based on {sources}: {docs[0].page_content}"
            )
    else:
        answer = (
            "I don't have relevant information in my notes to answer "
            f"{state['original_question']!r}, even after broadening the "
            "search -- rather than guessing."
        )
    return {"generation": answer, "log": state["log"] + ["generate"]}


def decide_to_generate(state: CRAGState) -> Literal["generate", "transform_query"]:
    """The conditional-edge routing function with the cycle guard: escalate
    to transform_query only on the FIRST time grading comes back empty.
    Once used_fallback is already True, every outcome routes to generate."""
    if state["documents"]:
        return "generate"
    if not state["used_fallback"]:
        return "transform_query"
    return "generate"


def decide_to_generate_buggy(state: CRAGState) -> Literal["generate", "transform_query"]:
    """Same routing, minus the used_fallback guard -- kept only to prove
    (Demo 4) that the guard is load-bearing, not cosmetic. Always escalates
    on empty grading, so a question with zero relevant documents ANYWHERE
    loops retrieve -> grade -> transform_query forever."""
    return "generate" if state["documents"] else "transform_query"


def build_graph(guarded: bool = True):
    graph = StateGraph(CRAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("transform_query", transform_query)
    graph.add_node("generate", generate)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        decide_to_generate if guarded else decide_to_generate_buggy,
        {"generate": "generate", "transform_query": "transform_query"},
    )
    graph.add_edge("transform_query", "retrieve")
    graph.add_edge("generate", END)
    return graph.compile()


def run(question: str, guarded: bool = True, recursion_limit: int = 25) -> CRAGState:
    app = build_graph(guarded=guarded)
    initial_state: CRAGState = {
        "original_question": question,
        "question": question,
        "documents": [],
        "used_fallback": False,
        "generation": "",
        "log": [],
    }
    return app.invoke(initial_state, config={"recursion_limit": recursion_limit})


# ---------------------------------------------------------------------------
# Demo 1: a question the narrow primary index answers directly -- no
# escalation needed, used_fallback stays False.
# ---------------------------------------------------------------------------
def demo_primary_hit() -> None:
    print("\n=== Demo 1: question answerable from the primary (narrow) index ===")
    question = "How does a RAG chain combine a retriever with a prompt and an LLM?"
    result = run(question)
    print(f"Question: {question!r}")
    print(f"Node trace: {result['log']}")
    print(f"used_fallback: {result['used_fallback']}")
    print(f"Answer: {result['generation']}")

    assert result["used_fallback"] is False, "should not have needed to escalate"
    assert result["documents"], "should have found at least one relevant document"
    assert result["log"].count("retrieve[primary]") == 1, "should retrieve exactly once"
    assert "retrieve[fallback]" not in result["log"], "should never have touched the fallback index"
    print("-> confirmed: answered from the primary index in one retrieval pass, no escalation.")


# ---------------------------------------------------------------------------
# Demo 2: a question only the fallback index can answer -- the first pass
# grades empty, the graph escalates exactly once, and the second pass finds
# the right document in the wider index.
# ---------------------------------------------------------------------------
def demo_escalation_succeeds() -> None:
    print("\n=== Demo 2: question that needs the broader fallback index ===")
    question = "How can I validate that my retrieval quality is actually improving with concrete metrics?"
    result = run(question)
    print(f"Question: {question!r}")
    print(f"Node trace: {result['log']}")
    print(f"used_fallback: {result['used_fallback']}")
    print(f"Answer: {result['generation']}")

    assert result["used_fallback"] is True, "should have escalated once"
    assert result["log"].count("retrieve[primary]") == 1
    assert result["log"].count("retrieve[fallback]") == 1, "should retrieve from fallback exactly once"
    assert any(d.metadata["source"] == "day18_evaluation" for d in result["documents"]), (
        "the fallback-only evaluation note should have been found and graded relevant"
    )
    print("-> confirmed: zero relevant docs on the narrow pass triggered exactly one "
          "escalation, which found the fallback-only document that actually answers it.")


# ---------------------------------------------------------------------------
# Demo 3: a question nothing in either index can answer. The graph still
# terminates (thanks to the guard) with an honest "don't know" instead of
# hallucinating, after exactly one bounded retry.
# ---------------------------------------------------------------------------
def demo_graceful_no_answer() -> None:
    print("\n=== Demo 3: question with no relevant document anywhere ===")
    question = "What's the best recipe for sourdough bread?"
    result = run(question)
    print(f"Question: {question!r}")
    print(f"Node trace: {result['log']}")
    print(f"Answer: {result['generation']}")

    assert result["used_fallback"] is True, "should have attempted escalation"
    assert result["documents"] == [], "no document should have graded relevant anywhere"
    assert "don't have relevant information" in result["generation"]
    assert len(result["log"]) <= 7, f"graph should terminate in a small, bounded number of steps, got {result['log']}"
    print("-> confirmed: the graph still terminates with an honest non-answer "
          "(not a hallucinated one) in a bounded number of steps, instead of "
          "looping or fabricating an answer from irrelevant context.")


# ---------------------------------------------------------------------------
# Demo 4: remove the used_fallback guard and prove, against the real
# langgraph library rather than by assumption, that the same unanswerable
# question now loops until it hits GraphRecursionError.
# ---------------------------------------------------------------------------
def demo_unguarded_graph_loops_forever() -> None:
    print("\n=== Demo 4: verifying the guard is load-bearing, not cosmetic ===")
    question = "What's the best recipe for sourdough bread?"
    low_limit = 12
    try:
        run(question, guarded=False, recursion_limit=low_limit)
        raise AssertionError(
            "expected GraphRecursionError from the unguarded graph, but it returned normally"
        )
    except GraphRecursionError as e:
        print(f"Unguarded graph (recursion_limit={low_limit}): raised {type(e).__name__} as expected.")
        print("-> confirmed against the real langgraph library: a conditional edge with no "
              "termination condition (decide_to_generate_buggy always re-escalates on empty "
              "grading) keeps cycling retrieve -> grade_documents -> transform_query -> retrieve "
              "until the step budget runs out, and langgraph raises GraphRecursionError rather "
              "than hanging silently.")

    # Same question, same graph shape, only the guard restored: terminates
    # comfortably within the same low recursion_limit.
    result = run(question, guarded=True, recursion_limit=low_limit)
    assert result["generation"], "the guarded graph should still produce an honest answer"
    print(f"Guarded graph with the SAME recursion_limit={low_limit}: terminated normally "
          f"after {len(result['log'])} node visits -- the guard, not the recursion_limit, "
          "is what actually bounds this graph.")


# ---------------------------------------------------------------------------
# Exercise: relevance thresholds are a real tuning knob, not a free
# constant -- raising it can flip a previously "relevant" document to "not
# relevant" and force an escalation that a looser threshold would have
# skipped. Verified live by re-grading Demo 1's winning document at a much
# stricter threshold.
# ---------------------------------------------------------------------------
def exercise_threshold_sensitivity() -> None:
    print("\n=== Exercise: RELEVANCE_THRESHOLD is a tuning knob, verified live ===")
    question = "How does a RAG chain combine a retriever with a prompt and an LLM?"
    doc = next(d for d in primary_documents if d.metadata["source"] == "day6_retrieval_rag")
    vectors = _grading_vectorizer.transform([question, doc.page_content])
    similarity = float(cosine_similarity(vectors[0], vectors[1])[0][0])
    print(f"Cosine similarity between the question and day6_retrieval_rag: {similarity:.3f}")

    lenient_grade = GradeDocuments.model_validate(
        {"binary_score": "yes" if similarity >= 0.10 else "no"}
    )
    strict_grade = GradeDocuments.model_validate(
        {"binary_score": "yes" if similarity >= 0.60 else "no"}
    )
    print(f"  threshold=0.10 -> {lenient_grade.binary_score}")
    print(f"  threshold=0.60 -> {strict_grade.binary_score}")

    assert lenient_grade.binary_score == "yes"
    assert strict_grade.binary_score == "no", (
        "expected a strict-enough threshold to flip this same document to 'not relevant'"
    )
    print("-> confirmed: the exact same document, same question, same similarity score "
          f"({similarity:.3f}) is graded 'yes' at one threshold and 'no' at another -- "
          "this project's RELEVANCE_THRESHOLD=0.15 is a deliberate choice, not a fixed "
          "property of the grader, and a mis-tuned threshold would either escalate too "
          "eagerly (too strict) or accept off-topic context too readily (too lenient).")


def main() -> None:
    mode = "live ChatGroq grading/rewriting/generation" if GROQ_API_KEY else "offline TF-IDF grader + deterministic rewrite/generation"
    print(f"Day 31: Corrective RAG (CRAG) with LangGraph -- running in {mode} mode.\n")
    print(f"Primary index: {len(primary_documents)} documents. "
          f"Fallback index: {len(fallback_documents)} documents "
          f"({len(FALLBACK_ONLY_NOTES)} fallback-only).")

    demo_primary_hit()
    demo_escalation_succeeds()
    demo_graceful_no_answer()
    demo_unguarded_graph_loops_forever()
    exercise_threshold_sensitivity()

    print("\nAll demos and the exercise completed and were verified against the actual "
          "installed langgraph library's cyclic-graph and recursion-limit behavior, not "
          "assumed from documentation.")


if __name__ == "__main__":
    main()
