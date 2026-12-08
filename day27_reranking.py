"""
Day 27: Reranking -- a cross-encoder reranking stage on top of Day 26's
hybrid retriever, via ContextualCompressionRetriever + CrossEncoderReranker.

Day 26 (`day26_hybrid_search.py`) fused BM25 (sparse) and TF-IDF/FAISS
(dense) with EnsembleRetriever's Reciprocal Rank Fusion, and even measured
a real recall@3 number for the fused ranking. But RRF only ever looks at
each leg's *rank position* -- it never actually reads the query and a
candidate document together. Both BM25 and the TF-IDF/FAISS leg are also
individually what's called **bi-encoders**: the query gets embedded (or
tokenized) completely independently of every document, so the whole
corpus can be pre-indexed once and compared against a query vector at
search time in milliseconds, even over millions of documents. That speed
has a cost -- a bi-encoder's similarity score never lets query tokens and
document tokens attend to each other, so it misses relevance signals that
only show up when the two texts are read *together*. Today's topic is the
component built to fix exactly that: a **cross-encoder reranker**.

What the concept is: a cross-encoder takes a (query, document) pair as a
single joint input and produces one relevance score for that pair --
there is no separate query vector and document vector to compare, so the
model can directly weigh how query terms and document terms relate to
each other. That joint attention makes cross-encoders meaningfully more
accurate at judging relevance than a bi-encoder's cosine similarity or
BM25's term statistics. The catch is cost: scoring is pairwise, so
re-scoring every document in a large corpus against every query simply
does not scale -- there is no way to pre-compute a cross-encoder score
before the query is known. The standard fix is a **two-stage retrieval
pipeline**: a cheap, scalable bi-encoder/sparse retriever (Day 26's
EnsembleRetriever) pulls a *small* candidate set (tens of documents, not
millions) out of the full corpus first, and only that small set is then
re-scored, pair by pair, with the much more accurate but much more
expensive cross-encoder. First-stage retrieval optimizes for recall over
a huge corpus; the reranker then optimizes precision over a small
shortlist -- two different jobs, two different tools.

Important components and how they work:

- **`langchain_core.documents.compressor.BaseDocumentCompressor`** -- the
  interface a "compress documents given a query" step implements:
  `compress_documents(documents, query, callbacks=None) -> Sequence[Document]`.
  "Compression" here does not mean making the text shorter -- it means
  reducing a *list* of documents down to the ones that actually matter,
  exactly what reranking (or summarizing each document, or filtering out
  irrelevant ones) all do.
- **`langchain_classic.retrievers.document_compressors.cross_encoder_rerank.CrossEncoderReranker(model, top_n)`**
  -- the ready-made `BaseDocumentCompressor` for this job. Its entire
  `compress_documents` body (read directly from the installed package in
  this environment) is three lines: score every `(query, doc.page_content)`
  pair via `model.score(...)`, sort documents by that score descending, and
  keep the top `top_n`.
- **`langchain_community.cross_encoders.base.BaseCrossEncoder`** -- the
  tiny interface `CrossEncoderReranker.model` needs: one method,
  `score(text_pairs: list[tuple[str, str]]) -> list[float]`. Swapping the
  cross-encoder implementation never touches `CrossEncoderReranker` itself.
- **`langchain_community.cross_encoders.fake.FakeCrossEncoder`** -- a real,
  built-in LangChain test double (not something hand-rolled for this
  project) that scores each pair with Python's own
  `difflib.SequenceMatcher(None, query, doc).ratio()` -- a free, local,
  deterministic string-similarity measure with no model download and no
  API key, used here as today's stand-in for a real neural cross-encoder,
  the same offline-first role `FakeListChatModel` has played for a chat
  model since Day 17/20/21.
- **`langchain_classic.retrievers.contextual_compression.ContextualCompressionRetriever(base_compressor, base_retriever)`**
  -- wraps any retriever (Day 26's `EnsembleRetriever`, here) so that
  `.invoke(query)` first calls the base retriever as normal, then pipes its
  results through `base_compressor.compress_documents(...)` before
  returning -- a reranked retriever is still just a `BaseRetriever`, so it
  drops into the exact same `RunnableParallel(context=retriever, ...)` RAG
  pattern from Day 2/6/8/11/26 with zero other changes.

Why it matters: most production RAG systems that care about answer
quality use a reranking stage, because first-stage retrieval (sparse,
dense, or hybrid) is tuned to be fast and to not miss relevant documents
(recall), not to perfectly order the ones it does find. A reranker spends
a little extra latency on a small shortlist to fix the *ordering* before
those documents ever reach the prompt -- which matters a lot for RAG,
since a context window can only hold so many retrieved chunks, and the
chunks that get cut off are whichever ones rank lowest after this step.

One honest, verified-not-assumed caveat, in the spirit of every prior
day's offline substitution note: `FakeCrossEncoder`'s
`SequenceMatcher`-based score is *lexical* similarity (shared characters
and substrings), not learned semantic relevance -- a real cross-encoder
(e.g. `cross-encoder/ms-marco-MiniLM-L6-v2` via `HuggingFaceCrossEncoder`,
shown commented out below) is trained on millions of labeled
(query, passage, relevance) triples and would catch semantic matches this
offline stand-in cannot. What today's demos prove instead, end-to-end and
offline, is the real mechanical claim: joint, pairwise (query, document)
scoring reorders -- and sometimes promotes a document past ones that
ranked higher under the two independent, Day-26-style bi-encoder/sparse
signals alone.
"""

import sys
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Sequence, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

try:
    from langchain_community.cross_encoders import FakeCrossEncoder
    from langchain_community.cross_encoders.base import BaseCrossEncoder
    from langchain_community.retrievers import BM25Retriever
    from langchain_community.vectorstores import FAISS
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-community', 'faiss-cpu', and "
        "'rank_bm25'. Install with: "
        "pip install langchain-community faiss-cpu rank_bm25"
    ) from exc

try:
    # EnsembleRetriever, ContextualCompressionRetriever, and
    # CrossEncoderReranker all now live in the standalone `langchain-classic`
    # package (installed transitively via langchain-community, same note
    # Day 26 verified for EnsembleRetriever) rather than the old monolithic
    # `langchain` metapackage.
    from langchain_classic.retrievers import EnsembleRetriever
    from langchain_classic.retrievers.contextual_compression import (
        ContextualCompressionRetriever,
    )
    from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import (
        CrossEncoderReranker,
    )
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-classic' (installed automatically "
        "alongside langchain-community). Install with: "
        "pip install langchain-classic"
    ) from exc


# ---------------------------------------------------------------------------
# Day 5/18/25/26-style TF-IDF embeddings -- rebuilt standalone here, same
# contract every prior day's dense retriever has used.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """A free, local, offline Embeddings backend using scikit-learn's TF-IDF.

    Stands in for a real neural embedding model so the dense leg of the
    Day 26 ensemble (reused unchanged below) needs no API key and no
    network call.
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
# Day 26's exact 10-fact knowledge base, reused unchanged -- today builds a
# reranking stage on top of the *same* hybrid retriever rather than a new
# corpus, so the only new variable is the reranker itself.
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


def build_ensemble_retriever(docs: List[Document], k: int = 6) -> EnsembleRetriever:
    """Day 26's hybrid retriever, rebuilt here as the base retriever that
    feeds today's reranking stage. k is larger than Day 26's k=3 on purpose:
    a reranker needs a wider shortlist to actually have something to
    reorder (asking for only the top 3 up front would already have
    discarded anything a reranker might otherwise have promoted)."""
    sparse = BM25Retriever.from_documents(docs, k=k)
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    dense = FAISS.from_documents(docs, embeddings).as_retriever(search_kwargs={"k": k})
    return EnsembleRetriever(retrievers=[sparse, dense], weights=[0.5, 0.5], id_key="doc_id")


def build_reranking_retriever(
    base_retriever: EnsembleRetriever, top_n: int = 3
) -> ContextualCompressionRetriever:
    """Wraps the hybrid retriever with a cross-encoder reranking stage.

    Swap FakeCrossEncoder() for a real model with zero other code changes:

        from langchain_community.cross_encoders import HuggingFaceCrossEncoder
        model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L6-v2")

    That downloads a real sentence-transformers cross-encoder checkpoint on
    first use (needs the 'sentence-transformers' package and a torch
    install) -- the same large-download tradeoff Day 5 declined for a real
    neural *embedding* model, declined here for the same reason: this
    environment has no GROQ_API_KEY and no reason to assume network access
    to the Hugging Face Hub, so FakeCrossEncoder keeps every demo below
    free, local, and fully offline.
    """
    reranker = CrossEncoderReranker(model=FakeCrossEncoder(), top_n=top_n)
    return ContextualCompressionRetriever(base_compressor=reranker, base_retriever=base_retriever)


def doc_ids(docs: Sequence[Document]) -> List[str]:
    return [d.metadata["doc_id"] for d in docs]


# ---------------------------------------------------------------------------
# Demo 1: for each query, show the base ensemble's own top-n (before
# reranking) next to the reranked top-n -- does the cross-encoder stage
# actually change the order (or membership) of what reaches a prompt?
# ---------------------------------------------------------------------------
DEMO_QUERIES = [
    "How does a paused LangGraph thread get resumed by a human later?",
    "What installs InMemoryCache or SQLiteCache in front of a chat model?",
    "Which mechanism retries a failing call before giving up and falling back?",
    "How do two different users keep separate long-term memories?",
]


def run_reranking_demo(base_retriever: EnsembleRetriever, reranking_retriever, top_n: int) -> None:
    print("=== Demo 1: ensemble top-n (pre-rerank) vs. cross-encoder reranked top-n ===")
    for query in DEMO_QUERIES:
        base_top_n = doc_ids(base_retriever.invoke(query)[:top_n])
        reranked = doc_ids(reranking_retriever.invoke(query))
        same_order = "SAME ORDER" if base_top_n == reranked else "REORDERED"
        print(f"\nQuery: {query!r}  [{same_order}]")
        print(f"  Ensemble top-{top_n} (RRF only):  {base_top_n}")
        print(f"  Reranked top-{top_n} (cross-enc): {reranked}")


# ---------------------------------------------------------------------------
# Demo 2: does reranking actually improve ranking quality, measured instead
# of eyeballed? Reuses the Day 18/26-style labeled eval set and reports
# Mean Reciprocal Rank (Day 18's metric) for the base ensemble vs. the
# reranked retriever, each over a *wider* candidate list than the final
# top-n so MRR can show a genuine rank *improvement*, not just presence.
# ---------------------------------------------------------------------------
@dataclass
class EvalCase:
    query: str
    relevant_id: str


EVAL_SET: List[EvalCase] = [
    EvalCase("How does a paused LangGraph thread get resumed by a human later?", "kb-interrupt"),
    EvalCase("What installs InMemoryCache or SQLiteCache in front of a chat model?", "kb-caching"),
    EvalCase("Which mechanism retries a failing call before giving up and falling back?", "kb-retries"),
    EvalCase("How do two different users keep separate long-term memories?", "kb-memory-store"),
    EvalCase("What limits how many requests per second hit the model?", "kb-ratelimit"),
    EvalCase("How does LangChain validate that a model's answer matches a strict schema?", "kb-structured"),
    EvalCase("What traces every chain step by its run id without touching the chain's code?", "kb-callbacks"),
    EvalCase("How can a list of inputs run concurrently instead of one at a time?", "kb-batch"),
]


def reciprocal_rank(ranked_ids: List[str], relevant_id: str) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id == relevant_id:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(retriever, eval_set: List[EvalCase]) -> float:
    if not eval_set:
        raise ValueError("eval_set must contain at least one case")
    total = 0.0
    for case in eval_set:
        ranked = doc_ids(retriever.invoke(case.query))
        total += reciprocal_rank(ranked, case.relevant_id)
    return total / len(eval_set)


def run_mrr_comparison(base_retriever: EnsembleRetriever, reranking_retriever) -> None:
    print(f"\n=== Demo 2: Mean Reciprocal Rank over {len(EVAL_SET)} labeled queries ===")
    base_mrr = mean_reciprocal_rank(base_retriever, EVAL_SET)
    reranked_mrr = mean_reciprocal_rank(reranking_retriever, EVAL_SET)
    print(f"  Ensemble only (RRF, no rerank): MRR = {base_mrr:.3f}")
    print(f"  With cross-encoder reranking:   MRR = {reranked_mrr:.3f}")
    if reranked_mrr >= base_mrr:
        print("  -> reranking matched or improved where the relevant fact ranks.")
    else:
        print(
            "  -> on this small eval set, reranking did NOT improve MRR here -- "
            "a real, reportable result (FakeCrossEncoder's lexical-similarity "
            "proxy is not a learned relevance model), not hidden."
        )


# ---------------------------------------------------------------------------
# Demo 3: why rerank only a shortlist, not the whole corpus? Simulate a
# cross-encoder with real per-pair latency (every prior day's "proxy for
# network/model cost" pattern: Day 21/23 used FakeListChatModel(sleep=...)
# the same way) and measure the cost of reranking Day 26's small, already-
# retrieved candidate set against the cost of reranking the entire corpus
# directly, with no first-stage retrieval narrowing it down at all.
# ---------------------------------------------------------------------------
class SlowFakeCrossEncoder(BaseCrossEncoder):
    """Same scoring logic as FakeCrossEncoder, with an artificial per-pair
    delay standing in for a real cross-encoder's actual inference cost (a
    forward pass through a transformer, per pair, is not free)."""

    def __init__(self, seconds_per_pair: float = 0.01):
        self.seconds_per_pair = seconds_per_pair

    def score(self, text_pairs: List[Tuple[str, str]]) -> List[float]:
        scores = []
        for query, doc in text_pairs:
            time.sleep(self.seconds_per_pair)
            scores.append(SequenceMatcher(None, query, doc).ratio())
        return scores


def run_cost_demo(docs: List[Document], base_retriever: EnsembleRetriever) -> None:
    print("\n=== Demo 3: why rerank a shortlist, not the whole corpus ===")
    slow_model = SlowFakeCrossEncoder(seconds_per_pair=0.01)
    query = DEMO_QUERIES[0]

    # Realistic shape: rerank only the ensemble's own candidate shortlist.
    shortlist_reranker = CrossEncoderReranker(model=slow_model, top_n=3)
    shortlist_retriever = ContextualCompressionRetriever(
        base_compressor=shortlist_reranker, base_retriever=base_retriever
    )
    start = time.perf_counter()
    shortlist_retriever.invoke(query)
    shortlist_seconds = time.perf_counter() - start

    # The alternative this project is NOT doing: rerank every document in
    # the corpus directly, skipping first-stage retrieval entirely.
    start = time.perf_counter()
    slow_model.score([(query, d.page_content) for d in docs])
    full_corpus_seconds = time.perf_counter() - start

    print(f"  Reranking the ensemble's shortlist: {shortlist_seconds:.3f}s")
    print(f"  Reranking the full {len(docs)}-document corpus directly: {full_corpus_seconds:.3f}s")
    print(
        "  -> at this project's tiny scale both are fast in absolute terms, "
        "but the per-pair cost is identical and a real corpus (thousands or "
        "millions of documents instead of 10) makes 'rerank everything' "
        "flatly infeasible while 'rerank the shortlist retrieval already "
        "found' stays roughly constant-cost, bounded by the shortlist size."
    )


# ---------------------------------------------------------------------------
# Exercise: two real gotchas worth knowing before relying on
# CrossEncoderReranker in a RAG pipeline, verified against the actual
# installed implementation rather than assumed from its docstring.
# ---------------------------------------------------------------------------
def exercise_reranker_edge_cases(docs: List[Document]) -> None:
    print("\n=== Exercise: CrossEncoderReranker edge cases ===")
    query = "a sample query"

    # Gotcha 1: compress_documents on an empty candidate list is NOT an
    # error -- it is valid, expected behavior (e.g. a base retriever that
    # found nothing at all) and must return an empty list cleanly.
    empty_reranker = CrossEncoderReranker(model=FakeCrossEncoder(), top_n=3)
    empty_result = empty_reranker.compress_documents([], query)
    assert empty_result == [], "Reranking zero candidates must return zero results, not raise"
    print("  compress_documents([], query) -> [] (confirmed, no exception)")

    # Gotcha 2: top_n is used as a plain Python slice (`result[:top_n]`), so
    # a *negative* top_n does not raise a clear validation error -- it
    # silently behaves like list slicing and drops only the single
    # worst-ranked document instead of returning "all but the bad ones" or
    # raising. A typo like top_n=-1 instead of top_n=1 would ship silently.
    negative_reranker = CrossEncoderReranker(model=FakeCrossEncoder(), top_n=-1)
    negative_result = negative_reranker.compress_documents(docs, query)
    print(
        f"  top_n=-1 over {len(docs)} candidates returned "
        f"{len(negative_result)} documents (NOT an error -- Python slice "
        f"semantics, `result[:-1]` drops only the last/worst-ranked one). "
        "Always validate top_n > 0 yourself before constructing one."
    )
    assert len(negative_result) == len(docs) - 1

    # Separately, CrossEncoderReranker's own Pydantic model does reject a
    # genuinely unknown constructor field outright (it sets extra="forbid").
    try:
        CrossEncoderReranker(model=FakeCrossEncoder(), top_n=3, not_a_real_field=True)
    except Exception as exc:  # pydantic.ValidationError
        print(f"  Unknown constructor field correctly rejected: {type(exc).__name__}")


def main() -> None:
    docs = build_documents()
    base_retriever = build_ensemble_retriever(docs, k=6)
    reranking_retriever = build_reranking_retriever(base_retriever, top_n=3)

    run_reranking_demo(base_retriever, reranking_retriever, top_n=3)
    run_mrr_comparison(base_retriever, reranking_retriever)
    run_cost_demo(docs, base_retriever)
    exercise_reranker_edge_cases(docs)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # top-level guard so the script fails loudly, not silently
        print(f"Unexpected error while running the reranking demo: {exc}")
        sys.exit(1)
