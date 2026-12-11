"""
Day 30: Self-Querying Retrieval -- letting an LLM split a question into a
semantic part and a metadata filter, verified against a real FAISS gap.

Days 26-29 all improved *semantic* matching over the same flat pile of
documents: hybrid search (26) fused sparse + dense signals, reranking (27)
reordered a shortlist with a cross-encoder, multi-query (28) retried the
same corpus with several phrasings, and the parent-document retriever (29)
separated what gets *embedded* from what gets *returned*. None of them can
answer a question like "what did I learn about RAG that needed no API key?"
precisely, because "needed no API key" is not a semantic property of the
text -- embeddings and BM25 scores can't reliably separate it from a nearby
paragraph that *does* mention an API key. That is a job for exact metadata
filtering, not similarity search. Today's topic,
`langchain_classic.retrievers.self_query.base.SelfQueryRetriever`, is the
standard way to get both: an LLM reads the natural-language question once
and splits it into (a) a semantic query string and (b) a structured filter
over metadata fields it was told exist, then only the documents actually
passing that filter are even offered to the semantic search stage.

What the concept is: `SelfQueryRetriever.from_llm(llm, vectorstore,
document_contents, metadata_field_info)` builds a small internal chain
(`load_query_constructor_runnable`) that prompts the LLM with a description
of the corpus and a list of `AttributeInfo(name, description, type)`
entries, and parses its reply -- a fenced JSON block with "query" and
"filter" keys, the filter written in a small DSL like
`and(eq("topic_area", "RAG"), eq("offline_only", true))` -- into a
`StructuredQuery`. A `Visitor` (the *translator*) then walks that
`StructuredQuery` and turns it into whatever filter syntax the underlying
vector store actually accepts, since every vector store's native filter
language is different.

Important components and how they work, verified against the actual
installed `langchain-classic==1.1.0` source rather than assumed:

- **`AttributeInfo(name, description, type)`** -- tells the query-
  constructor LLM which metadata fields exist, what they mean in plain
  English, and their Python type, so it knows "after day 10" should become
  `gt("day", 10)` and not a string comparison.
- **`StructuredQuery(query, filter)`** -- the parsed result: `query` is
  what's left over to search semantically once the filter-worthy part of
  the question has been pulled out; `filter` is a `Comparison` (one
  `attribute op value` test, e.g. `eq("topic_area", "RAG")`) or an
  `Operation` (`and`/`or`/`not` combining several `Comparison`s).
- **`_get_builtin_translator(vectorstore)`** (read directly from
  `langchain_classic/retrievers/self_query/base.py`) -- a hard-coded
  `dict[type[VectorStore], type[Visitor]]` mapping specific vector store
  *classes* to a matching translator: Chroma, Pinecone, Weaviate, Qdrant,
  Milvus, and over a dozen others each get one. **`FAISS` is not a key in
  that dict and has no special-cased branch either.** The first attempt
  below to confirm this assumed it would surface as a clean `ValueError`
  ("self query retriever with Vector Store type FAISS not supported"), the
  exact message documented elsewhere online -- but calling
  `SelfQueryRetriever.from_llm` against a real `FAISS` store with no
  translator in *this* environment's installed versions
  (`langchain-classic==1.1.0` next to `langchain-community==0.4.2`) instead
  raises `ImportError: cannot import name 'DatabricksVectorSearch' from
  'langchain_community.vectorstores'`, because `_get_builtin_translator`
  unconditionally imports every one of its ~20 optional integrations up
  front before it ever checks whether the one in hand -- FAISS -- is even
  in its dict, and this `langchain-community` release dropped that one
  class's export. A real, verified version-mismatch bug, left in and
  explained rather than quietly "fixed" by assuming the documented
  behavior: either way, the conclusion is the same (the builtin path
  cannot be used for FAISS here), but *how* it fails is itself worth
  confirming instead of guessing.
- **`structured_query_translator`** -- `from_llm`'s escape hatch for
  exactly this gap: any object implementing the three-method `Visitor`
  interface (`visit_comparison`, `visit_operation`,
  `visit_structured_query`) can be passed in directly, bypassing the
  builtin lookup entirely. Below, `FAISSTranslator` is a from-scratch
  implementation of that interface, built by reading `ChromaTranslator`'s
  source as a model and adapting it to the one filter shape `FAISS.
  similarity_search` actually accepts for a case this simple: a plain
  Python `Callable[[dict], bool]` run against each candidate's
  `metadata` (confirmed by reading `FAISS.similarity_search_with_score_by_
  vector`'s own `filter_func(doc.metadata)` line), rather than a
  store-specific query-DSL dict the way Chroma's translator builds.

Why it matters: production RAG corpora almost always carry real metadata
-- a date, a source, an access tier, a category -- and "find things like X,
but only ones from Q3" is an extremely common real request that no amount
of better embeddings or reranking can satisfy on its own, because the
constraint isn't semantic. Self-querying is also a direct, concrete example
of *structured output* (Day 19) put to work: the whole mechanism is "ask an
LLM to fill in a schema instead of free text," applied here to splitting a
query instead of answering one.
"""

import operator
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.structured_query import (
    Comparator,
    Comparison,
    Operation,
    Operator,
    StructuredQuery,
    Visitor,
)

try:
    from langchain_community.vectorstores import FAISS
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-community' and 'faiss-cpu'. Install "
        "with: pip install langchain-community faiss-cpu"
    ) from exc

try:
    # SelfQueryRetriever, AttributeInfo, and load_query_constructor_runnable
    # all now live in the standalone `langchain-classic` package (the same
    # split Day 26-29 already verified for EnsembleRetriever,
    # ContextualCompressionRetriever, MultiQueryRetriever, and
    # ParentDocumentRetriever), installed transitively via
    # langchain-community.
    from langchain_classic.chains.query_constructor.base import (
        load_query_constructor_runnable,
    )
    from langchain_classic.chains.query_constructor.schema import AttributeInfo
    from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-classic' (installed automatically "
        "alongside langchain-community). Install with: "
        "pip install langchain-classic"
    ) from exc

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Day 5/18/25-29-style TF-IDF embeddings -- rebuilt standalone here, same
# contract every prior day's dense retriever has used. No API key, no
# network call.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """A free, local, offline Embeddings backend using scikit-learn's TF-IDF."""

    def __init__(self, documents: List[str]):
        if not documents:
            raise ValueError("TfidfEmbeddings needs at least one document to fit on")
        self.vectorizer = TfidfVectorizer()
        self.vectorizer.fit(documents)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.vectorizer.transform(texts).toarray().tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.vectorizer.transform([text]).toarray()[0].tolist()


# ---------------------------------------------------------------------------
# Knowledge base: short summaries of this project's own days, each carrying
# real metadata the self-query retriever will filter on. topic_area and
# offline_only are exactly the kind of fields a natural-language question
# might smuggle in as a constraint ("...that needed no API key") instead of
# stating explicitly.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DayNote:
    day: int
    topic_area: str  # one of: "RAG", "Agents", "Production", "Memory"
    offline_only: bool  # True if that day's script needs no API key at all
    text: str


DAY_NOTES: List[DayNote] = [
    DayNote(
        6, "RAG", False,
        "Day 6 wired a FAISS retriever into an LCEL chain with "
        "RunnableParallel and RunnablePassthrough to build a grounded "
        "question-answering pipeline, preferring a real ChatGroq call when "
        "an API key is present.",
    ),
    DayNote(
        26, "RAG", True,
        "Day 26 fused a sparse BM25Retriever and a dense FAISS retriever "
        "with EnsembleRetriever's reciprocal rank fusion, entirely offline "
        "with no LLM call anywhere in the script.",
    ),
    DayNote(
        27, "RAG", True,
        "Day 27 added a CrossEncoderReranker stage on top of the Day 26 "
        "ensemble to reorder its shortlist by relevance, using a free "
        "FakeCrossEncoder stand-in with no API key needed.",
    ),
    DayNote(
        29, "RAG", True,
        "Day 29 split indexing from returning with ParentDocumentRetriever: "
        "small child chunks get embedded for precise matching, but the "
        "larger parent chunk they came from is what's returned, fully "
        "offline with no LLM call.",
    ),
    DayNote(
        9, "Agents", False,
        "Day 9 bound Python functions to ChatGroq with bind_tools and wrote "
        "the call-execute-feed-back loop by hand, falling back to a "
        "deterministic keyword router when no API key is configured.",
    ),
    DayNote(
        10, "Agents", False,
        "Day 10 rebuilt the Day 9 tool loop as an explicit LangGraph graph "
        "via create_react_agent, with a prebuilt ToolNode and a conditional "
        "edge replacing the hand-written while loop.",
    ),
    DayNote(
        12, "Agents", False,
        "Day 12 built a LangGraph supervisor that classifies each question "
        "and routes it to one of two specialist create_react_agent nodes "
        "with disjoint toolsets.",
    ),
    DayNote(
        14, "Agents", False,
        "Day 14 used LangGraph's interrupt() to pause an agent before a "
        "sensitive tool call for human approval, resuming with "
        "Command(resume=...) on the same thread_id.",
    ),
    DayNote(
        7, "Memory", False,
        "Day 7 replaced the deprecated RunnableWithMessageHistory with a "
        "one-node LangGraph StateGraph plus an InMemorySaver checkpointer "
        "keyed by thread_id, falling back to a deterministic reply when no "
        "API key is set.",
    ),
    DayNote(
        16, "Memory", True,
        "Day 16 gave an agent long-term, cross-conversation memory with "
        "LangGraph's Store, namespaced by user_id so facts survive across "
        "different thread_id conversations, with no API key required.",
    ),
    DayNote(
        20, "Production", False,
        "Day 20 wrote a BaseCallbackHandler subclass to trace every "
        "Runnable step (on_llm_start, on_tool_end, on_chain_error) and "
        "rebuild an execution tree from run_id/parent_run_id pairs.",
    ),
    DayNote(
        21, "Production", True,
        "Day 21 installed set_llm_cache with an InMemoryCache so a "
        "byte-for-byte repeated prompt never reaches the model twice, "
        "demonstrated with an artificial sleep standing in for network "
        "latency.",
    ),
    DayNote(
        22, "Production", True,
        "Day 22 used Runnable.with_retry and with_fallbacks to recover from "
        "a simulated outage, with the retry/fallback mechanics themselves "
        "needing no API key at all.",
    ),
    DayNote(
        23, "Production", True,
        "Day 23 attached an InMemoryRateLimiter token bucket to a chat "
        "model via its rate_limiter constructor argument, fully "
        "demonstrable offline.",
    ),
    DayNote(
        24, "Production", True,
        "Day 24 compared Runnable.batch and batch_as_completed for running "
        "many inputs concurrently through a thread pool, with max_concurrency "
        "capping how many run at once -- no API key needed.",
    ),
]


def build_documents() -> List[Document]:
    return [
        Document(
            page_content=note.text,
            metadata={
                "day": note.day,
                "topic_area": note.topic_area,
                "offline_only": note.offline_only,
            },
        )
        for note in DAY_NOTES
    ]


def build_vectorstore(docs: List[Document]) -> FAISS:
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    return FAISS.from_documents(docs, embeddings)


METADATA_FIELD_INFO = [
    AttributeInfo(
        name="day",
        description="The day number (1-30) of this project's learning journal",
        type="integer",
    ),
    AttributeInfo(
        name="topic_area",
        description=(
            "The broad subject of that day's lesson. One of: 'RAG', "
            "'Agents', 'Memory', 'Production'."
        ),
        type="string",
    ),
    AttributeInfo(
        name="offline_only",
        description=(
            "True if that day's script needs no GROQ_API_KEY or any other "
            "API key at all, False if it calls a real LLM when one is "
            "configured."
        ),
        type="boolean",
    ),
]
DOCUMENT_CONTENTS = (
    "A short summary of one day's lesson from a LangChain learning journal"
)


# ---------------------------------------------------------------------------
# Demo 1: confirm, rather than assume, what actually happens when
# SelfQueryRetriever.from_llm is called against a real FAISS store with no
# translator supplied -- caught broadly because, as this demo itself
# discovers, the failure mode in this environment's installed versions is
# not the ValueError the base.py source would suggest in isolation.
# ---------------------------------------------------------------------------
def demo_faiss_has_no_builtin_translator(vectorstore: FAISS) -> None:
    print("=== Demo 1: FAISS has no builtin self-query translator ===")
    llm = FakeListChatModel(responses=["unused -- fails before any LLM call"])
    try:
        SelfQueryRetriever.from_llm(
            llm=llm,
            vectorstore=vectorstore,
            document_contents=DOCUMENT_CONTENTS,
            metadata_field_info=METADATA_FIELD_INFO,
        )
        raise AssertionError(
            "expected SelfQueryRetriever.from_llm to raise an exception for "
            "a FAISS vectorstore with no translator supplied"
        )
    except (ValueError, ImportError) as exc:
        print(f"  Confirmed -- from_llm raised {type(exc).__name__}: {exc}")
        if isinstance(exc, ImportError):
            print(
                "  -> real, verified version-mismatch bug: "
                "_get_builtin_translator() unconditionally imports every "
                "one of its ~20 optional vector-store integrations before "
                "it ever checks whether FAISS is even a key in its "
                "dict, and this installed langchain-community release "
                "dropped DatabricksVectorSearch's export, so the whole "
                "lookup blows up before reaching the 'is FAISS supported' "
                "question at all. The documented behavior (a clean "
                "ValueError naming FAISS specifically) would also fail here "
                "either way -- FAISS still is not one of the dict's keys -- "
                "but it is not the exception this installed combination "
                "actually raises."
            )
        else:
            print(
                "  -> confirmed: FAISS is not one of _get_builtin_"
                "translator()'s dict keys and has no special-cased branch."
            )
        print(
            "  Either way, the fix is the same: the structured_query_"
            "translator= escape hatch demonstrated next, not a different "
            "vector store."
        )


# ---------------------------------------------------------------------------
# A from-scratch Visitor implementation for FAISS, modeled on
# ChromaTranslator's source but targeting the Callable[[dict], bool] filter
# shape FAISS.similarity_search actually accepts (confirmed by reading
# FAISS.similarity_search_with_score_by_vector's own filter_func(doc.
# metadata) line) instead of a store-specific filter-dict DSL.
# ---------------------------------------------------------------------------
_COMPARATOR_FUNCS: Dict[Comparator, Callable[[Any, Any], bool]] = {
    Comparator.EQ: operator.eq,
    Comparator.NE: operator.ne,
    Comparator.GT: operator.gt,
    Comparator.GTE: operator.ge,
    Comparator.LT: operator.lt,
    Comparator.LTE: operator.le,
    Comparator.IN: lambda value, allowed: value in allowed,
    Comparator.NIN: lambda value, allowed: value not in allowed,
}


class FAISSTranslator(Visitor):
    """Translates a StructuredQuery into a Callable[[dict], bool] predicate
    that FAISS.similarity_search's `filter` argument accepts directly --
    there is no official translator for FAISS in langchain-classic, so this
    is a minimal, from-scratch implementation of the three-method Visitor
    interface rather than an adaptation of an existing one."""

    allowed_operators = [Operator.AND, Operator.OR, Operator.NOT]
    allowed_comparators = list(_COMPARATOR_FUNCS.keys())

    def visit_comparison(self, comparison: Comparison) -> Callable[[dict], bool]:
        self._validate_func(comparison.comparator)
        attribute = comparison.attribute
        value = comparison.value
        op = _COMPARATOR_FUNCS[comparison.comparator]

        def predicate(metadata: dict) -> bool:
            if attribute not in metadata:
                return False
            try:
                return bool(op(metadata[attribute], value))
            except TypeError:
                # A mismatched type (e.g. comparing a string field with
                # a numeric operator) is a non-match, not a crash.
                return False

        return predicate

    def visit_operation(self, operation: Operation) -> Callable[[dict], bool]:
        self._validate_func(operation.operator)
        sub_predicates = [arg.accept(self) for arg in operation.arguments]
        if operation.operator == Operator.AND:
            return lambda metadata: all(p(metadata) for p in sub_predicates)
        if operation.operator == Operator.OR:
            return lambda metadata: any(p(metadata) for p in sub_predicates)
        # Operator.NOT: the grammar guarantees exactly one argument.
        (single,) = sub_predicates
        return lambda metadata: not single(metadata)

    def visit_structured_query(
        self, structured_query: StructuredQuery
    ) -> "tuple[str, dict]":
        if structured_query.filter is None:
            return structured_query.query, {}
        predicate = structured_query.filter.accept(self)
        return structured_query.query, {"filter": predicate}


# ---------------------------------------------------------------------------
# Canned, hand-crafted query-constructor LLM replies, in the exact fenced-
# JSON format StructuredQueryOutputParser.parse() expects (confirmed by
# reading its source: parse_and_check_json_markdown looking for "query" and
# "filter" keys, the filter written in the and(...)/or(...)/eq(...) DSL
# get_parser() understands) -- the same offline-first FakeListChatModel
# pattern Day 28 used for MultiQueryRetriever's query-expansion step.
# ---------------------------------------------------------------------------
DEMO_QUERIES_AND_CANNED_FILTERS = [
    (
        "What did I learn about RAG that needed no API key?",
        """```json
{
    "query": "RAG retrieval technique",
    "filter": "and(eq(\\"topic_area\\", \\"RAG\\"), eq(\\"offline_only\\", true))"
}
```""",
    ),
    (
        "Show me agent topics from after day 10",
        """```json
{
    "query": "agent",
    "filter": "and(eq(\\"topic_area\\", \\"Agents\\"), gt(\\"day\\", 10))"
}
```""",
    ),
    (
        "production reliability topics",
        """```json
{
    "query": "reliability",
    "filter": "eq(\\"topic_area\\", \\"Production\\")"
}
```""",
    ),
]


def build_query_constructor_llm(canned_reply: str):
    """Real ChatGroq when GROQ_API_KEY is set, otherwise a deterministic
    FakeListChatModel returning one hand-crafted canned reply -- same
    offline-first pattern every LLM-backed step since Day 9 has used. A
    fresh instance per call keeps each demo query matched to the reply it
    was written for."""
    if GROQ_API_KEY:
        from langchain_groq import ChatGroq

        return ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    return FakeListChatModel(responses=[canned_reply])


def build_self_query_retriever(vectorstore: FAISS, canned_reply: str, k: int = 10):
    llm = build_query_constructor_llm(canned_reply)
    return SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vectorstore,
        document_contents=DOCUMENT_CONTENTS,
        metadata_field_info=METADATA_FIELD_INFO,
        structured_query_translator=FAISSTranslator(),
        search_kwargs={"k": k},
    )


def _describe(docs: Sequence[Document]) -> List[str]:
    return [f"day{d.metadata['day']}({d.metadata['topic_area']})" for d in docs]


# ---------------------------------------------------------------------------
# Demo 2: for each natural-language question, show (a) what a plain
# semantic search returns with no filter at all -- including off-topic
# matches a keyword happens to make look similar -- against (b) what the
# self-query retriever returns once the LLM's generated filter is applied.
# ---------------------------------------------------------------------------
def run_filtering_demos(docs: List[Document], vectorstore: FAISS) -> None:
    print("\n=== Demo 2: plain semantic search vs. self-query filtering ===")
    for question, canned_reply in DEMO_QUERIES_AND_CANNED_FILTERS:
        print(f"\n--- Question: {question!r} ---")

        plain_hits = vectorstore.similarity_search(question, k=10)
        print(f"  Plain semantic search (no filter), top matches: "
              f"{_describe(plain_hits)}")

        retriever = build_self_query_retriever(vectorstore, canned_reply)
        filtered_hits = retriever.invoke(question)
        print(f"  Self-query retriever (filtered):               "
              f"{_describe(filtered_hits)}")

        # Verify every returned document actually satisfies the metadata
        # constraint implied by the question, rather than trusting that the
        # LLM's filter "should" have worked.
        if "RAG" in question:
            assert all(
                d.metadata["topic_area"] == "RAG" and d.metadata["offline_only"]
                for d in filtered_hits
            ), "a non-RAG or non-offline document leaked through the filter"
        elif "agent" in question.lower():
            assert all(
                d.metadata["topic_area"] == "Agents" and d.metadata["day"] > 10
                for d in filtered_hits
            ), "an agents-but-day<=10 document leaked through the filter"
        else:
            assert all(
                d.metadata["topic_area"] == "Production" for d in filtered_hits
            ), "a non-Production document leaked through the filter"
        print(f"  -> confirmed: every filtered result actually satisfies the "
              f"metadata constraint; nothing passed only on semantic "
              f"similarity.")


# ---------------------------------------------------------------------------
# Exercise: two edge cases verified live rather than assumed.
#   1. enable_limit=True lets the LLM also cap *how many* results come
#      back, via a "limit" key in the same JSON reply -- verified by
#      constructing a StructuredQuery with a limit directly and confirming
#      SelfQueryRetriever truncates to it.
#   2. A filter that references a metadata key no document actually has
#      doesn't error -- FAISSTranslator's predicate treats a missing key as
#      "doesn't match" (returns False), not a KeyError, so a bad or
#      hallucinated attribute name silently returns zero results instead of
#      crashing the whole chain.
# ---------------------------------------------------------------------------
def exercise_limit_and_missing_attribute(vectorstore: FAISS) -> None:
    print("\n=== Exercise: enable_limit and a missing-attribute filter ===")

    print("\n--- Part 1: enable_limit=True caps result count via the LLM reply ---")
    canned_with_limit = """```json
{
    "query": "RAG retrieval technique",
    "filter": "eq(\\"topic_area\\", \\"RAG\\")",
    "limit": 2
}
```"""
    llm = build_query_constructor_llm(canned_with_limit)
    retriever = SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vectorstore,
        document_contents=DOCUMENT_CONTENTS,
        metadata_field_info=METADATA_FIELD_INFO,
        structured_query_translator=FAISSTranslator(),
        enable_limit=True,
        search_kwargs={"k": 10},
    )
    results = retriever.invoke("any RAG topic, just give me two")
    print(f"  4 RAG documents exist in the corpus; enable_limit=True + a "
          f"\"limit\": 2 reply returned: {_describe(results)}")
    assert len(results) == 2, (
        f"expected enable_limit to cap results at 2, got {len(results)}"
    )
    print("  -> confirmed: the LLM's 'limit' field in the same JSON reply "
          "overrides search_kwargs['k'] downward (never upward) when "
          "enable_limit=True is passed to from_llm.")

    print("\n--- Part 2: a filter on a nonexistent attribute returns zero "
          "results, not a crash ---")
    translator = FAISSTranslator()
    bad_query = StructuredQuery(
        query="anything",
        filter=Comparison(
            comparator=Comparator.EQ,
            attribute="reviewed_by_human",  # no document has this key
            value=True,
        ),
    )
    search_query, search_kwargs = translator.visit_structured_query(bad_query)
    hits = vectorstore.similarity_search(search_query, k=10, **search_kwargs)
    print(f"  Filtering on a metadata key no document has returned: "
          f"{len(hits)} documents (not an exception).")
    assert hits == [], "expected a filter on a missing attribute to match nothing"
    print(
        "  -> confirmed: FAISSTranslator.visit_comparison's "
        "`if attribute not in metadata: return False` guard makes a typo'd "
        "or hallucinated attribute name fail closed (zero results) instead "
        "of raising a KeyError that would crash the whole retrieval call."
    )


def main() -> None:
    docs = build_documents()
    vectorstore = build_vectorstore(docs)

    demo_faiss_has_no_builtin_translator(vectorstore)
    run_filtering_demos(docs, vectorstore)
    exercise_limit_and_missing_attribute(vectorstore)

    print(
        "\nAll demos and the exercise completed and were verified against "
        "the actual installed langchain-classic/langchain-community source "
        "(no behavior assumed from documentation alone)."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # top-level guard so the script fails loudly, not silently
        print(f"Unexpected error while running the self-querying retrieval demo: {exc}")
        sys.exit(1)
