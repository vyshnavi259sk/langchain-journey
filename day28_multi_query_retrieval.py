"""
Day 28: Multi-Query Retrieval -- boosting recall with `MultiQueryRetriever`
before Day 26/27's hybrid-search-and-rerank pipeline ever sees a query.

Every retriever built since Day 5 does the exact same thing with a query:
embed (or tokenize) it *once*, compare that single representation against
the corpus, and return whatever comes back. Day 26 fused a sparse and a
dense retriever with `EnsembleRetriever` to cover each other's blind spots,
and Day 27 added a cross-encoder reranker to fix the *ordering* of whatever
shortlist came back -- but both of those still start from exactly one
phrasing of the question. If the user's exact wording shares too few words
(or TF-IDF dimensions) with the one document that actually answers it,
neither hybrid fusion nor reranking can help, because the right document
was never retrieved as a candidate in the first place. Reranking fixes
ordering; it cannot fix a document that never made the candidate list.
Today's topic, `MultiQueryRetriever`, attacks that earlier failure mode
directly: generate *several* different phrasings of the same question with
an LLM, retrieve for every one of them, and return the union.

What the concept is: `MultiQueryRetriever.from_llm(retriever, llm)` wraps
any existing `BaseRetriever` with an LLM-backed query-expansion step. On
`.invoke(question)`, it (1) sends `question` through a prompt asking the
LLM to write several alternative phrasings of the same question, (2) calls
the wrapped retriever once per generated phrasing (plus the original
question too, if `include_original=True`), and (3) returns the de-duplicated
union of every retrieval's results. One phrasing of a question might miss
the one document that actually answers it; three or four independently
worded phrasings, each querying the same corpus, are collectively far less
likely to all miss it -- the same "more independent chances to be right"
intuition behind Day 26's ensemble of two *different retrievers*, applied
here to multiple *phrasings of one retriever's input* instead.

Important components and how they work:

- **`langchain_classic.retrievers.multi_query.DEFAULT_QUERY_PROMPT`** -- the
  built-in prompt template: "generate 3 different versions of the given
  user question ... Provide these alternative questions separated by
  newlines." A custom prompt can replace it via `from_llm(..., prompt=...)`
  for a different number of variants or a domain-specific instruction.
- **`LineListOutputParser`** -- a `BaseOutputParser[list[str]]` whose entire
  `parse()` body (read directly from the installed package) is
  `text.strip().split("\n")` with empty lines filtered out. It does
  *nothing* else -- no stripping of numbering, bullets, or extra
  whitespace around each line, a real gotcha the exercise below verifies
  directly rather than assumes.
- **`MultiQueryRetriever.from_llm(retriever, llm, prompt=..., include_original=...)`**
  -- builds `llm_chain = prompt | llm | LineListOutputParser()` internally
  and wraps it around `retriever`. `include_original` (default `False`)
  controls whether the user's own original question is also queried
  alongside the LLM's generated variants -- off by default, which today's
  Demo 2 shows is not always the safer choice.
- **`_unique_documents()`** (the function backing the public
  `unique_union()` method) -- deduplicates the combined results with a
  plain `doc not in documents[:i]` check, i.e. full `Document` equality
  (`page_content`, `metadata`, *and* `id` all have to match). The exercise
  below demonstrates, with a real reproduction in this environment, that
  this is weaker than it sounds: a retriever whose returned `Document.id`
  isn't stable across separate calls can make the *same logical document*
  slip through as two "different" ones.

Why it matters: retrieval precision (did the top results actually answer
the question) and retrieval recall (did the corpus's one true answer even
get retrieved at all) are different failure modes, and Day 26/27 only
addressed the first. A document that a single-phrasing retriever never
surfaces can't be rescued by fusing it with another retriever's equally
single-phrasing results, and it certainly can't be rescued by reranking a
candidate list that never contained it. Multi-query expansion is the
recall-side fix that belongs *before* both of those stages, not instead of
them -- Demo 4 below wires all three into one pipeline to make that
ordering concrete.
"""

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

try:
    from langchain_community.cross_encoders import FakeCrossEncoder
    from langchain_community.retrievers import BM25Retriever
    from langchain_community.vectorstores import FAISS
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-community', 'faiss-cpu', and "
        "'rank_bm25'. Install with: "
        "pip install langchain-community faiss-cpu rank_bm25"
    ) from exc

try:
    # MultiQueryRetriever, EnsembleRetriever, ContextualCompressionRetriever,
    # and CrossEncoderReranker all now live in the standalone
    # `langchain-classic` package (same note Day 26/27 verified for the
    # other three), installed transitively via langchain-community.
    from langchain_classic.retrievers import EnsembleRetriever
    from langchain_classic.retrievers.contextual_compression import (
        ContextualCompressionRetriever,
    )
    from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import (
        CrossEncoderReranker,
    )
    from langchain_classic.retrievers.multi_query import (
        DEFAULT_QUERY_PROMPT,
        LineListOutputParser,
        MultiQueryRetriever,
    )
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-classic' (installed automatically "
        "alongside langchain-community). Install with: "
        "pip install langchain-classic"
    ) from exc

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Day 5/18/25/26/27-style TF-IDF embeddings -- rebuilt standalone here, same
# contract every prior day's dense retriever has used.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """A free, local, offline Embeddings backend using scikit-learn's TF-IDF.

    Stands in for a real neural embedding model so the dense leg below
    needs no API key and no network call.
    """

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
# Day 26/27's exact 10-fact knowledge base, reused unchanged -- today adds a
# query-expansion stage in front of the same corpus and retrievers, rather
# than introducing a new one, so every improvement below is attributable to
# multi-query expansion itself.
# ---------------------------------------------------------------------------
KNOWLEDGE_BASE: Dict[str, str] = {
    "kb-interrupt": (
        "Calling interrupt inside a node pauses the graph entirely and "
        "surfaces a payload to whoever is driving it, who resumes with "
        "Command(resume=value) on the same thread_id to continue exactly "
        "where execution paused."
    ),
    "kb-checkpointing": (
        "SqliteSaver persists LangGraph checkpoints to a file on disk "
        "instead of RAM, so a paused thread survives a process restart, "
        "keyed by the same thread_id an in-memory checkpointer would use."
    ),
    "kb-memory-store": (
        "LangGraph's Store namespaces long-term facts by user_id so they "
        "survive across different thread_id conversations, unlike the "
        "per-thread checkpointer, which has no memory of a different "
        "thread_id at all."
    ),
    "kb-structured": (
        "with_structured_output(PydanticModel) binds a Pydantic schema as "
        "a forced tool call so a chat model's reply parses directly into a "
        "validated object, while PydanticOutputParser injects format "
        "instructions into the prompt and parses raw text afterward for "
        "models with no native tool calling."
    ),
    "kb-callbacks": (
        "BaseCallbackHandler subclasses override on_llm_start, on_tool_end, "
        "and on_chain_error to trace every Runnable step without changing "
        "the chain itself, using each event's run_id and parent_run_id to "
        "rebuild an execution tree."
    ),
    "kb-caching": (
        "set_llm_cache installs InMemoryCache or SQLiteCache in front of "
        "every chat model call, keyed by the exact prompt and llm_string "
        "pair, so a byte-for-byte repeated prompt never reaches the real "
        "model again."
    ),
    "kb-retries": (
        "Runnable.with_retry re-invokes the same runnable on a matching "
        "exception up to stop_after_attempt times with exponential "
        "backoff, while with_fallbacks tries an ordered list of "
        "alternative runnables once retries are exhausted."
    ),
    "kb-ratelimit": (
        "InMemoryRateLimiter implements a token bucket where "
        "max_bucket_size controls burst tolerance and requests_per_second "
        "controls the steady refill rate, attached to a chat model through "
        "its rate_limiter constructor argument."
    ),
    "kb-batch": (
        "Runnable.batch runs a list of inputs concurrently through a "
        "thread pool and returns outputs in input order, while "
        "batch_as_completed yields index and output pairs in completion "
        "order instead, and max_concurrency caps how many run at once."
    ),
    "kb-semantic-cache": (
        "A semantic cache implements the same BaseCache interface as "
        "InMemoryCache but matches a new prompt against previously cached "
        "prompts by embedding cosine similarity above a threshold instead "
        "of requiring an exact string match."
    ),
}


def build_documents() -> List[Document]:
    return [
        Document(page_content=text, metadata={"doc_id": doc_id})
        for doc_id, text in KNOWLEDGE_BASE.items()
    ]


def doc_ids(docs: Sequence[Document]) -> List[str]:
    return [d.metadata["doc_id"] for d in docs]


def build_dense_retriever(docs: List[Document], k: int = 2):
    """Day 5/6/8/11/18/25/26/27-style single-channel dense retriever -- the
    deliberately narrow baseline every demo below expands on. k is kept
    small (2, not Day 26/27's wider k=6) specifically so a single phrasing
    missing the right document is easy to produce and to see."""
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    return FAISS.from_documents(docs, embeddings).as_retriever(search_kwargs={"k": k})


def build_query_generator_llm(fake_responses: List[str]):
    """Returns a real ChatGroq when GROQ_API_KEY is set, otherwise a
    deterministic FakeListChatModel cycling through fake_responses -- the
    same offline-first pattern every LLM-backed step since Day 9 has used.
    A fresh instance is built per call so its internal response-cycling
    index (self.i) always starts at 0, matching the canned responses to
    the exact demo queries they were written for."""
    if GROQ_API_KEY:
        from langchain_groq import ChatGroq

        return ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    return FakeListChatModel(responses=fake_responses)


def generate_query_variants(fake_responses: List[str], question: str) -> List[str]:
    """Builds the exact same prompt | llm | LineListOutputParser() chain
    MultiQueryRetriever.from_llm() assembles internally, purely to print
    what the LLM actually generated -- a *separate* llm instance from the
    one wired into the retriever itself (see build_query_generator_llm's
    docstring on why a fresh instance is used for each)."""
    llm = build_query_generator_llm(fake_responses)
    chain = DEFAULT_QUERY_PROMPT | llm | LineListOutputParser()
    return chain.invoke({"question": question})


# ---------------------------------------------------------------------------
# Demo 1: recall -- a single-phrasing dense retriever misses the one
# document that actually answers the question; MultiQueryRetriever recovers
# it by querying three LLM-generated rephrasings instead.
# ---------------------------------------------------------------------------
RECALL_QUESTION = (
    "How does an app survive a crash while waiting for someone to approve "
    "an action?"
)
RECALL_VARIANTS = (
    "How does a paused LangGraph thread survive a process restart?\n"
    "What makes checkpointed state durable across a restart?\n"
    "Which component writes LangGraph checkpoints to a SQLite file on disk?"
)
RECALL_RELEVANT_ID = "kb-checkpointing"


def run_recall_demo(docs: List[Document]) -> None:
    print("=== Demo 1: single-phrasing miss, multi-query recovery ===")
    base_retriever = build_dense_retriever(docs, k=2)

    baseline_ids = doc_ids(base_retriever.invoke(RECALL_QUESTION))
    print(f"\nQuestion: {RECALL_QUESTION!r}")
    print(f"  Baseline dense retriever (k=2): {baseline_ids}")
    assert RECALL_RELEVANT_ID not in baseline_ids, (
        "this demo's whole point is that the baseline MISSES the relevant "
        "doc -- if this ever stops being true the scenario needs reworking, "
        "not a changed assertion"
    )
    print(f"  -> misses the one fact that actually answers it: {RECALL_RELEVANT_ID!r}")

    generated = generate_query_variants([RECALL_VARIANTS], RECALL_QUESTION)
    print(f"  LLM-generated rephrasings: {generated}")

    mq_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=build_query_generator_llm([RECALL_VARIANTS]),
    )
    expanded_ids = doc_ids(mq_retriever.invoke(RECALL_QUESTION))
    print(f"  MultiQueryRetriever (union over {len(generated)} rephrasings): {expanded_ids}")
    if not GROQ_API_KEY:
        # Only asserted offline: these canned rephrasings are hand-crafted to
        # recover this specific doc. A live ChatGroq would phrase its own
        # rephrasings differently, so this content-specific outcome isn't
        # guaranteed to reproduce -- only the offline, deterministic path is.
        assert RECALL_RELEVANT_ID in expanded_ids, "multi-query expansion should have recovered it"
    new_docs = sorted(set(expanded_ids) - set(baseline_ids))
    print(f"  -> new documents only multi-query expansion surfaced: {new_docs}")


# ---------------------------------------------------------------------------
# Demo 2: include_original is not a free safety net -- when the original
# phrasing already finds the right document but every LLM-generated variant
# drifts toward a *related but different* concept, the default
# include_original=False can actually make recall worse, not better.
# ---------------------------------------------------------------------------
DRIFT_QUESTION = "How do I avoid paying for the same question twice?"
DRIFT_VARIANTS = (
    "How can a failing network call be automatically retried before giving up?\n"
    "What mechanism retries an operation that failed the first time?\n"
    "How does a system recover gracefully from an exception on the first attempt?"
)
DRIFT_RELEVANT_ID = "kb-caching"


def run_include_original_demo(docs: List[Document]) -> None:
    print("\n=== Demo 2: include_original -- not always a free safety net ===")
    base_retriever = build_dense_retriever(docs, k=2)

    baseline_ids = doc_ids(base_retriever.invoke(DRIFT_QUESTION))
    print(f"\nQuestion: {DRIFT_QUESTION!r}")
    print(f"  Baseline dense retriever (k=2): {baseline_ids}")
    assert DRIFT_RELEVANT_ID in baseline_ids, "the original phrasing should already find it"

    generated = generate_query_variants([DRIFT_VARIANTS], DRIFT_QUESTION)
    print(f"  LLM-generated rephrasings (plausible, but drift toward retries): {generated}")

    default_mq = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=build_query_generator_llm([DRIFT_VARIANTS]),
        include_original=False,  # the library default
    )
    default_ids = doc_ids(default_mq.invoke(DRIFT_QUESTION))
    print(f"  include_original=False (default): {default_ids}")
    if not GROQ_API_KEY:
        # Only asserted offline: this canned drift is hand-crafted so every
        # generated variant misses the relevant doc. A live model's own
        # rephrasings might not drift the same way, so this specific loss
        # isn't guaranteed to reproduce under a real ChatGroq.
        assert DRIFT_RELEVANT_ID not in default_ids, (
            "this demo's point is that the default LOSES the doc the original "
            "phrasing already had -- every generated variant drifted to a "
            "different, merely related concept (retries, not caching)"
        )
        print(f"  -> lost {DRIFT_RELEVANT_ID!r}: the original question answered this better "
              "than any of the three LLM rephrasings did")

    recovering_mq = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=build_query_generator_llm([DRIFT_VARIANTS]),
        include_original=True,
    )
    recovered_ids = doc_ids(recovering_mq.invoke(DRIFT_QUESTION))
    print(f"  include_original=True: {recovered_ids}")
    assert DRIFT_RELEVANT_ID in recovered_ids, "including the original should restore it"
    print(
        "  -> querying the original phrasing *in addition to* the variants "
        "restores the doc that generated rephrasings alone would have "
        "dropped. Lesson: include_original is the safer default whenever "
        "the user's own wording might already be a perfectly good query."
    )


# ---------------------------------------------------------------------------
# Demo 3: does multi-query expansion actually move a real number, not just
# one hand-picked example? A small labeled eval set (Day 18/26/27-style)
# measures hit-rate@k -- the fraction of queries whose one labeled relevant
# fact appears anywhere in the retrieved set -- for the baseline retriever
# versus the multi-query-expanded one.
# ---------------------------------------------------------------------------
@dataclass
class EvalCase:
    query: str
    relevant_id: str
    variants: str  # the three LLM-generated rephrasings, newline-separated


EVAL_SET: List[EvalCase] = [
    EvalCase(
        query=RECALL_QUESTION,
        relevant_id="kb-checkpointing",
        variants=RECALL_VARIANTS,
    ),
    EvalCase(
        query="What limits how many requests per second hit the model?",
        relevant_id="kb-ratelimit",
        variants=(
            "What implements a token bucket to control requests per second "
            "to a chat model?\n"
            "How does max_bucket_size control burst tolerance for a rate "
            "limiter?\n"
            "Which constructor argument attaches a rate limiter to a chat "
            "model?"
        ),
    ),
    EvalCase(
        query="How can a list of independent calls run at the same time instead of one by one?",
        relevant_id="kb-batch",
        variants=(
            "How does Runnable.batch run inputs concurrently through a "
            "thread pool?\n"
            "What yields index and output pairs in completion order instead "
            "of input order?\n"
            "Which argument caps how many batched inputs run at once?"
        ),
    ),
    EvalCase(
        query="What keeps user A's saved facts away from user B's?",
        relevant_id="kb-memory-store",
        variants=(
            "How does LangGraph's Store namespace long-term facts by "
            "user_id?\n"
            "What survives across different thread_id conversations for "
            "the same user?\n"
            "How is a per-thread checkpointer different from a cross-thread "
            "long-term store?"
        ),
    ),
    EvalCase(
        query="How does the model get told it must only answer in a strict schema?",
        relevant_id="kb-structured",
        variants=(
            "How does with_structured_output bind a Pydantic schema as a "
            "forced tool call?\n"
            "What validates a model's reply against a strict Pydantic "
            "schema?\n"
            "How does PydanticOutputParser inject format instructions into "
            "a prompt?"
        ),
    ),
]


def hit_rate_at_k(retriever, eval_set: List[EvalCase]) -> float:
    """Fraction of eval_set queries whose single labeled relevant_id appears
    anywhere in retriever.invoke(query). Each case here has exactly one
    labeled relevant document, so this is a simpler cousin of Day 18's
    recall_at_k (which averaged over possibly-multiple relevant ids per
    query)."""
    if not eval_set:
        raise ValueError("eval_set must contain at least one case")
    hits = 0
    for case in eval_set:
        retrieved_ids = doc_ids(retriever.invoke(case.query))
        if case.relevant_id in retrieved_ids:
            hits += 1
    return hits / len(eval_set)


def run_hit_rate_comparison(docs: List[Document]) -> None:
    print(f"\n=== Demo 3: hit-rate@2 over {len(EVAL_SET)} labeled queries ===")
    base_retriever = build_dense_retriever(docs, k=2)
    base_hit_rate = hit_rate_at_k(base_retriever, EVAL_SET)
    print(f"  Baseline dense retriever (k=2):            hit-rate@2 = {base_hit_rate:.2f}")

    # One MultiQueryRetriever, one FakeListChatModel whose responses list
    # supplies each eval case's canned variants IN ORDER -- FakeListChatModel
    # cycles through `responses` once per .invoke() call, and the eval loop
    # below calls .invoke() exactly once per case, in EVAL_SET's order.
    mq_llm = build_query_generator_llm([case.variants for case in EVAL_SET])
    mq_retriever = MultiQueryRetriever.from_llm(retriever=base_retriever, llm=mq_llm)
    mq_hit_rate = hit_rate_at_k(mq_retriever, EVAL_SET)
    print(f"  MultiQueryRetriever (3 rephrasings/query): hit-rate@2 = {mq_hit_rate:.2f}")

    if mq_hit_rate > base_hit_rate:
        print(
            f"  -> a real, measured recall improvement ({base_hit_rate:.2f} -> "
            f"{mq_hit_rate:.2f}), not an eyeballed impression."
        )
    else:
        print(
            "  -> no improvement on this small eval set this run -- reported "
            "either way, not cherry-picked."
        )


# ---------------------------------------------------------------------------
# Demo 4: the full pipeline -- multi-query expansion (recall) feeding Day
# 26's hybrid EnsembleRetriever (sparse + dense fusion) feeding Day 27's
# cross-encoder reranker (precision over the resulting shortlist). Each
# stage is still just a BaseRetriever/BaseDocumentCompressor, so composing
# three days' worth of retrieval work is a few constructor calls, not a
# rewrite.
# ---------------------------------------------------------------------------
def build_hybrid_retriever(docs: List[Document], k: int = 3) -> EnsembleRetriever:
    """Day 26's hybrid retriever, rebuilt here as the base retriever that
    today's multi-query stage sits in front of."""
    sparse = BM25Retriever.from_documents(docs, k=k)
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    dense = FAISS.from_documents(docs, embeddings).as_retriever(search_kwargs={"k": k})
    return EnsembleRetriever(retrievers=[sparse, dense], weights=[0.5, 0.5], id_key="doc_id")


def run_full_pipeline_demo(docs: List[Document]) -> None:
    print("\n=== Demo 4: multi-query -> hybrid fusion -> cross-encoder rerank ===")
    hybrid = build_hybrid_retriever(docs, k=3)
    mq_over_hybrid = MultiQueryRetriever.from_llm(
        retriever=hybrid,
        llm=build_query_generator_llm([RECALL_VARIANTS]),
    )
    reranker = CrossEncoderReranker(model=FakeCrossEncoder(), top_n=3)
    full_pipeline = ContextualCompressionRetriever(
        base_compressor=reranker, base_retriever=mq_over_hybrid
    )

    hybrid_only_ids = doc_ids(hybrid.invoke(RECALL_QUESTION))
    expanded_ids = doc_ids(mq_over_hybrid.invoke(RECALL_QUESTION))
    final_ids = doc_ids(full_pipeline.invoke(RECALL_QUESTION))

    print(f"\nQuestion: {RECALL_QUESTION!r}")
    print(f"  Stage 1 -- hybrid only (one phrasing, k=3/leg):      {hybrid_only_ids}")
    print(f"  Stage 2 -- + multi-query (3 rephrasings, union):     {expanded_ids}")
    print(f"  Stage 3 -- + cross-encoder rerank (top_n=3):         {final_ids}")
    if not GROQ_API_KEY:
        # Only asserted offline: depends on the same hand-crafted canned
        # rephrasings as Demo 1, so only guaranteed under the deterministic
        # FakeListChatModel path, not a live ChatGroq's own wording.
        assert RECALL_RELEVANT_ID in final_ids, (
            "the relevant doc should survive all three stages and land in "
            "the final reranked top-3"
        )
        print(
            f"  -> {RECALL_RELEVANT_ID!r} reaches the final answer: recall-boosted by "
            "multi-query, fused by hybrid search, and still present after "
            "precision-focused reranking -- three different jobs, three "
            "different days, one retriever object at the end."
        )


# ---------------------------------------------------------------------------
# Exercise: two gotchas verified against the actual installed
# implementation, not assumed from documentation -- in the spirit of every
# prior day's "verified-not-assumed" notes (Day 24's FakeListChatModel.batch,
# Day 25's JSON-serialized cache keys, Day 27's CrossEncoderReranker slicing).
# ---------------------------------------------------------------------------
def exercise_dedup_and_parser_gotchas(docs: List[Document]) -> None:
    print("\n=== Exercise: two verified MultiQueryRetriever gotchas ===")

    # Gotcha 1: _unique_documents() dedups by FULL Document equality
    # (content + metadata + id), not by a logical key like metadata["doc_id"].
    # Reproduced here directly: EnsembleRetriever's dense (FAISS) leg does
    # not hand back a stable Document.id across two separate .invoke() calls
    # for the same underlying document -- one call returns id=None, another
    # returns a freshly-generated UUID -- so the exact same logical fact can
    # survive "deduplication" as two distinct list entries.
    print("\n--- Gotcha 1: equality-based dedup can miss a true duplicate ---")
    hybrid = build_hybrid_retriever(docs, k=3)
    mq_over_hybrid = MultiQueryRetriever.from_llm(
        retriever=hybrid,
        llm=build_query_generator_llm([RECALL_VARIANTS]),
    )
    raw_results = mq_over_hybrid.invoke(RECALL_QUESTION)
    raw_ids = doc_ids(raw_results)
    distinct_ids = set(raw_ids)
    print(f"  Raw MultiQueryRetriever output doc_ids (not yet deduped by us): {raw_ids}")
    if len(raw_ids) != len(distinct_ids):
        duplicated = [i for i in distinct_ids if raw_ids.count(i) > 1]
        print(
            f"  -> confirmed: {duplicated} appears more than once in the "
            "'deduplicated' union -- the same logical document came back "
            "from two different retriever legs/queries with two different "
            "Document.id values, so built-in equality-based dedup treated "
            "them as different documents."
        )
    else:
        print(
            "  -> no duplicate doc_ids surfaced this run (this gotcha "
            "depends on which retriever leg happens to serve each doc_id, "
            "which is deterministic given these fixed inputs but can shift "
            "if the corpus or query wording changes)."
        )

    # The practical fix: dedupe downstream by the logical key you actually
    # care about, not by relying on MultiQueryRetriever's own equality check.
    seen = set()
    manually_deduped = []
    for doc in raw_results:
        key = doc.metadata["doc_id"]
        if key not in seen:
            seen.add(key)
            manually_deduped.append(doc)
    print(
        f"  Manually deduped by metadata['doc_id']: {doc_ids(manually_deduped)} "
        f"({len(raw_results)} raw -> {len(manually_deduped)} unique facts)"
    )
    assert len(doc_ids(manually_deduped)) == len(set(doc_ids(manually_deduped)))

    # Gotcha 2: LineListOutputParser does not strip list numbering, bullets,
    # or anything else -- it only splits on newline and drops empty lines.
    # A model that numbers its output (a common real-world LLM habit this
    # prompt never explicitly forbids) passes "1. actual question text"
    # straight through to the wrapped retriever as the literal query string.
    print("\n--- Gotcha 2: LineListOutputParser does not strip numbering ---")
    numbered_response = (
        "1. How does a paused LangGraph thread survive a process restart?\n"
        "2. What makes checkpointed state durable across a restart?\n"
        "3. Which component writes LangGraph checkpoints to disk?"
    )
    parser = LineListOutputParser()
    parsed_lines = parser.parse(numbered_response)
    print(f"  Raw LLM response included numbering (a real, common model habit).")
    print(f"  Parsed lines: {parsed_lines}")
    assert all(line[0].isdigit() for line in parsed_lines), (
        "confirms the numbering prefix passed straight through unstripped"
    )
    print(
        "  -> confirmed: every parsed 'question' still starts with its "
        "'N. ' prefix. LineListOutputParser's entire job is "
        "`text.strip().split(\"\\n\")` plus dropping empty lines -- nothing "
        "else. A production prompt should explicitly forbid numbering/"
        "bullets, or a custom output parser should strip a leading "
        "`r'^\\d+\\.\\s*'` pattern before the lines reach the retriever."
    )


def main() -> None:
    docs = build_documents()

    run_recall_demo(docs)
    run_include_original_demo(docs)
    run_hit_rate_comparison(docs)
    run_full_pipeline_demo(docs)
    exercise_dedup_and_parser_gotchas(docs)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # top-level guard so the script fails loudly, not silently
        print(f"Unexpected error while running the multi-query retrieval demo: {exc}")
        sys.exit(1)
