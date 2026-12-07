"""
Day 26: Hybrid Search -- combining BM25 (sparse/keyword) and a vector
retriever (dense/semantic) with EnsembleRetriever's Reciprocal Rank Fusion.

Days 5/6/8/11/18/25 all retrieved through exactly one channel: a FAISS
vector store built on top of an Embeddings backend (TfidfEmbeddings here,
standing in for a real neural embedding model). That is a *dense* retriever
-- every document and query becomes one fixed-length vector, compared by
similarity. It is excellent at surfacing paraphrases and loosely-related
text, but a single vector representation can dilute an exact, rare, highly
specific term (a class name, a flag, an error message) among everything
else in the query. A *sparse* retriever -- classic keyword search -- has
the opposite profile: it is extremely good at exact/rare-term matches and
indifferent to anything it doesn't tokenize identically. Today's topic is
not picking one or the other, but combining both: **hybrid search** via
`EnsembleRetriever`.

What the concept is: `EnsembleRetriever` takes a list of retrievers (any mix
of `BaseRetriever` implementations) and a parallel list of `weights`. On
every query it calls *every* retriever independently, gets back their own
ranked document lists, and fuses those lists with **Reciprocal Rank Fusion
(RRF)** instead of trying to compare each retriever's raw scores directly
-- BM25 scores and cosine-similarity scores live on entirely different,
incomparable scales, so RRF throws the scores away and uses only each
document's *rank* (1st, 2nd, 3rd, ...) in each list:

    rrf_score[doc] = sum over retrievers of  weight / (rank_in_that_list + c)

(`c` defaults to 60 -- a constant from the original RRF paper that discounts
how much a low rank can still contribute, verified by reading
`langchain_classic.retrievers.ensemble.EnsembleRetriever.weighted_reciprocal_rank`
directly in this environment). Documents are de-duplicated across the
retrievers' lists (here, by a shared `doc_id` in `metadata`, via
`id_key="doc_id"`), then sorted by that summed score, descending -- so a
document that shows up (even at a middling rank) in *every* retriever's
list usually outranks one that is #1 in only one list and absent from the
rest.

Important components and how they work:

- **`langchain_community.retrievers.BM25Retriever`** -- a sparse retriever
  backed by the `rank_bm25` package's Okapi BM25 implementation. It never
  builds a vector store at all: `.from_documents(docs, k=...)` just tokenizes
  every document up front, and a query is scored by term-frequency with
  saturation (a term repeated many times in a document keeps contributing
  less and less, controlled by BM25's `k1` parameter) and inverse document
  frequency, normalized against document length. No embeddings, no FAISS,
  no API key.
- **`EnsembleRetriever(retrievers=[...], weights=[...], id_key="doc_id")`**
  -- the fusion layer described above. `weights` must sum-compatible with
  one entry per retriever (they don't strictly need to sum to 1; only their
  relative size matters to RRF) and `id_key` tells it which metadata field
  identifies "the same document" across different retriever result lists
  (page_content is the fallback key when `id_key` is omitted).
- Both individual retrievers and the ensemble itself are ordinary LangChain
  `Runnable`s (`BaseRetriever`), so `.invoke(query)` works identically on
  all three, and any of them could still sit inside the same
  `RunnableParallel(context=retriever, question=RunnablePassthrough())`
  pattern from Day 2/6/8/11 with zero other changes to a RAG chain.

Why it matters: most production RAG systems use hybrid search, not a single
retriever, because sparse and dense retrieval fail on different kinds of
queries. A user asking about an exact function name, error code, or SKU
needs sparse/BM25's exact-term precision; a user asking a loosely-phrased
question needs the dense leg's ability to match related wording. Fusing
both ranked lists with RRF -- rather than forcing every retriever onto one
shared numeric scale -- is *why* EnsembleRetriever can combine entirely
different retriever implementations (sparse, dense, or even a third kind)
without any retriever needing to know the others exist.

One honest, verified-not-assumed caveat, in the spirit of Day 25's own
caveat about its offline dense stand-in: a fully convincing "sparse vs.
dense" demo really wants a *neural* dense retriever that can match a
paraphrase sharing zero exact words with its document (e.g. "car" vs.
"automobile") -- something BM25 can never do, by construction, since it
only ever matches tokens it has seen. This project's dense leg is still
`TfidfEmbeddings` (Day 5), which is itself lexical (bag-of-words), so it
cannot demonstrate *that* specific advantage offline. What this file proves
instead, with two genuinely different, real retriever implementations run
end-to-end today, is the other true advantage of hybrid search: BM25's
term-frequency saturation and per-document length normalization rank
documents differently than TF-IDF's corpus-wide IDF-weighted cosine
similarity even over the *same* vocabulary -- so the two legs still
disagree often enough for RRF fusion to change -- and usually improve --
the final ranking, which Demo 3's recall comparison measures directly
rather than asserting.
"""

import sys
from dataclasses import dataclass
from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

try:
    from langchain_community.retrievers import BM25Retriever
    from langchain_community.vectorstores import FAISS
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-community', 'faiss-cpu', and "
        "'rank_bm25'. Install with: "
        "pip install langchain-community faiss-cpu rank_bm25"
    ) from exc

try:
    # EnsembleRetriever now lives in the standalone `langchain-classic`
    # package (installed transitively as a dependency of
    # langchain-community, verified in this environment today) rather than
    # the old monolithic `langchain` metapackage -- the current, non-
    # deprecated import path.
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-classic' (installed automatically "
        "alongside langchain-community). Install with: "
        "pip install langchain-classic"
    ) from exc


# ---------------------------------------------------------------------------
# Day 5/18/25-style TF-IDF embeddings -- rebuilt standalone here, same
# contract every prior day's dense retriever has used.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """A free, local, offline Embeddings backend using scikit-learn's TF-IDF.

    Stands in for a real neural embedding model (OpenAIEmbeddings,
    HuggingFaceEmbeddings, ...) so the dense leg of today's hybrid retriever
    needs no API key and no network call -- see the module docstring for
    the one real limitation this substitution carries.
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
# A small self-referential knowledge base -- one fact per recent project
# topic (Days 14-25), each with a stable doc_id used both as the
# EnsembleRetriever dedup key and as the ground-truth label for Demo 3's
# recall comparison below.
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


def build_sparse_retriever(docs: List[Document], k: int = 3) -> BM25Retriever:
    """The sparse/keyword leg: pure BM25, no vectors at all."""
    return BM25Retriever.from_documents(docs, k=k)


def build_dense_retriever(docs: List[Document], k: int = 3):
    """The dense leg: FAISS over TfidfEmbeddings, exactly Day 5/18/25's
    pattern, wrapped as a standard Runnable retriever via .as_retriever()."""
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": k})


def build_ensemble_retriever(
    sparse_retriever: BM25Retriever,
    dense_retriever,
    weights: List[float] = (0.5, 0.5),
) -> EnsembleRetriever:
    return EnsembleRetriever(
        retrievers=[sparse_retriever, dense_retriever],
        weights=list(weights),
        id_key="doc_id",
    )


def doc_ids(docs: List[Document]) -> List[str]:
    return [d.metadata["doc_id"] for d in docs]


# ---------------------------------------------------------------------------
# Demo 1: run the sparse and dense legs side by side (no fusion yet) so
# their disagreements are visible before Demo 2 fuses them.
# ---------------------------------------------------------------------------
DEMO_QUERIES = [
    "What installs InMemoryCache or SQLiteCache in front of a chat model?",
    "How do I keep an agent's paused state alive across a server restart?",
    "Which object lets a node pause and wait for a human to resume it later?",
    "What limits how many requests per second hit the model?",
    "What traces every chain step by its run id without touching the chain's code?",
]


def run_side_by_side_demo(sparse: BM25Retriever, dense) -> None:
    print("=== Demo 1: sparse (BM25) vs. dense (TF-IDF/FAISS), no fusion ===")
    for query in DEMO_QUERIES:
        sparse_hits = doc_ids(sparse.invoke(query))
        dense_hits = doc_ids(dense.invoke(query))
        agree = "AGREE on #1" if sparse_hits[:1] == dense_hits[:1] else "DISAGREE on #1"
        print(f"\nQuery: {query!r}  [{agree}]")
        print(f"  BM25 (sparse):     {sparse_hits}")
        print(f"  TF-IDF (dense):    {dense_hits}")


# ---------------------------------------------------------------------------
# Demo 2: fuse both legs with EnsembleRetriever, and reproduce the exact RRF
# arithmetic by hand for one query so the formula isn't just asserted.
# ---------------------------------------------------------------------------
def manual_rrf(
    sparse_hits: List[str], dense_hits: List[str], weights: List[float], c: int = 60
) -> List[tuple]:
    """Reimplements EnsembleRetriever.weighted_reciprocal_rank's formula by
    hand, over doc_ids instead of Documents, to make the arithmetic concrete."""
    scores: Dict[str, float] = {}
    for hits, weight in zip([sparse_hits, dense_hits], weights):
        for rank, doc_id in enumerate(hits, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (rank + c)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def run_fusion_demo(ensemble: EnsembleRetriever, sparse: BM25Retriever, dense) -> None:
    print("\n=== Demo 2: EnsembleRetriever fusion (equal weights) ===")
    for query in DEMO_QUERIES:
        fused_hits = doc_ids(ensemble.invoke(query))
        print(f"\nQuery: {query!r}")
        print(f"  Fused (ensemble): {fused_hits}")

    # Reproduce the RRF math by hand for one query, and assert it matches
    # EnsembleRetriever's own output order exactly.
    check_query = DEMO_QUERIES[1]
    sparse_hits = doc_ids(sparse.invoke(check_query))
    dense_hits = doc_ids(dense.invoke(check_query))
    weights = list(ensemble.weights)
    manual_ranked = [doc_id for doc_id, _score in manual_rrf(sparse_hits, dense_hits, weights)]
    ensemble_ranked = doc_ids(ensemble.invoke(check_query))

    print(f"\nManual RRF check for {check_query!r}:")
    print(f"  BM25 ranks:     {sparse_hits}")
    print(f"  TF-IDF ranks:   {dense_hits}")
    print(f"  Hand-computed:  {manual_ranked}")
    print(f"  EnsembleRetriever actually returned: {ensemble_ranked}")
    assert manual_ranked == ensemble_ranked, (
        "Hand-computed RRF order should match EnsembleRetriever's own "
        "weighted_reciprocal_rank output exactly."
    )
    print("  -> matched exactly (same c=60, same weights, same formula).")


# ---------------------------------------------------------------------------
# Demo 3: does fusion actually help? A tiny labeled eval set (Day 18-style)
# with recall@k measured for the sparse-only, dense-only, and ensemble
# retrievers -- a real number instead of an impression.
# ---------------------------------------------------------------------------
@dataclass
class EvalCase:
    query: str
    relevant_id: str


EVAL_SET: List[EvalCase] = [
    EvalCase("What installs InMemoryCache or SQLiteCache in front of a chat model?", "kb-caching"),
    EvalCase("How do I keep an agent's paused state alive across a server restart?", "kb-checkpointing"),
    EvalCase("Which object lets a node pause and wait for a human to resume it later?", "kb-interrupt"),
    EvalCase("What limits how many requests per second hit the model?", "kb-ratelimit"),
    EvalCase("How can two different users' long-term memories stay separate?", "kb-memory-store"),
    EvalCase("What two mechanisms handle an LLM call that fails -- one retries, one falls back?", "kb-retries"),
    EvalCase("How does LangChain validate that a model's answer matches a strict schema?", "kb-structured"),
    EvalCase("What traces every chain step by its run id without touching the chain's code?", "kb-callbacks"),
]


def recall_at_k(retriever, eval_set: List[EvalCase], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be a positive integer")
    hits = 0
    for case in eval_set:
        retrieved = doc_ids(retriever.invoke(case.query)[:k])
        if case.relevant_id in retrieved:
            hits += 1
    return hits / len(eval_set)


def run_recall_comparison(sparse: BM25Retriever, dense, ensemble: EnsembleRetriever, k: int = 3) -> None:
    print(f"\n=== Demo 3: recall@{k} over {len(EVAL_SET)} labeled queries ===")
    sparse_recall = recall_at_k(sparse, EVAL_SET, k)
    dense_recall = recall_at_k(dense, EVAL_SET, k)
    ensemble_recall = recall_at_k(ensemble, EVAL_SET, k)
    print(f"  BM25 only:      {sparse_recall:.2f}")
    print(f"  TF-IDF only:    {dense_recall:.2f}")
    print(f"  Ensemble (RRF): {ensemble_recall:.2f}")
    if ensemble_recall >= max(sparse_recall, dense_recall):
        print("  -> ensemble matched or beat the better of the two single legs.")
    else:
        print(
            "  -> on this small eval set, the ensemble did NOT beat the "
            "better single leg -- a real, reportable result, not hidden."
        )

    # Exercise: tune the weights and see whether leaning harder on whichever
    # leg individually scored higher changes the ensemble's recall@k.
    print("\n--- Exercise: does leaning the weights toward the stronger leg help? ---")
    if sparse_recall >= dense_recall:
        leaning_weights = [0.8, 0.2]
        leaning_toward = "BM25 (sparse)"
    else:
        leaning_weights = [0.2, 0.8]
        leaning_toward = "TF-IDF (dense)"
    leaning_ensemble = build_ensemble_retriever(sparse, dense, weights=leaning_weights)
    leaning_recall = recall_at_k(leaning_ensemble, EVAL_SET, k)
    print(f"  Weights {leaning_weights} (leaning toward {leaning_toward}): recall@{k} = {leaning_recall:.2f}")


# ---------------------------------------------------------------------------
# Error handling: EnsembleRetriever validates its own constructor inputs,
# and BM25Retriever refuses to build an index over zero documents.
# ---------------------------------------------------------------------------
def demo_error_handling(sparse: BM25Retriever, dense) -> None:
    print("\n=== Error handling ===")
    try:
        EnsembleRetriever(retrievers=[sparse, dense], weights=[0.5], id_key="doc_id")
    except Exception as exc:
        print(f"  Mismatched weights/retrievers correctly rejected: {exc}")

    try:
        EnsembleRetriever(retrievers=[sparse, dense], weights=[0.0, 0.0], id_key="doc_id")
    except Exception as exc:
        print(f"  All-zero weights correctly rejected: {exc}")

    try:
        BM25Retriever.from_documents([])
    except Exception as exc:
        print(f"  BM25Retriever over zero documents correctly rejected: {exc}")

    try:
        recall_at_k(sparse, EVAL_SET, k=0)
    except ValueError as exc:
        print(f"  recall_at_k(k=0) correctly rejected: {exc}")


def main() -> None:
    docs = build_documents()
    sparse = build_sparse_retriever(docs, k=3)
    dense = build_dense_retriever(docs, k=3)
    ensemble = build_ensemble_retriever(sparse, dense, weights=[0.5, 0.5])

    run_side_by_side_demo(sparse, dense)
    run_fusion_demo(ensemble, sparse, dense)
    run_recall_comparison(sparse, dense, ensemble, k=3)
    demo_error_handling(sparse, dense)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # top-level guard so the script fails loudly, not silently
        print(f"Unexpected error while running the hybrid search demo: {exc}")
        sys.exit(1)
