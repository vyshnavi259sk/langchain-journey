"""
Day 29: Parent Document Retriever -- indexing small chunks, returning big
context, with `ParentDocumentRetriever`.

Day 4 (day4_text_splitting.py) first named the tension at the heart of
every RAG pipeline since: chunks need to be *small* so their embeddings
stay precise (a giant chunk's vector is an average that represents
everything in it and nothing in particular), but *large* so the retrieved
text still carries enough surrounding context for an LLM -- or a person --
to actually use it. Days 5-28 all picked one chunk size and used it for
both embedding *and* returning. Today's topic, `ParentDocumentRetriever`,
is the standard fix: split documents twice, at two different sizes, index
only the small ("child") chunks for precise matching, but hand back the
larger ("parent") chunk or document each matched child came from.

What the concept is: `ParentDocumentRetriever` is a `MultiVectorRetriever`
subclass that keeps two parallel stores instead of one -- a vector store
indexing small child chunks (for matching) and a plain key-value docstore
holding the larger parent documents (for returning). Every child chunk's
`metadata["doc_id"]` points at the parent it came from. On `.invoke(query)`
it (1) runs an ordinary similarity search against the *child* vector store,
(2) reads each hit's `doc_id`, deduplicating so one parent is never
returned twice even if several of its children all matched, and (3) looks
those ids up in the docstore and returns the full parent documents instead
of the matched fragments themselves.

Important components and how they work:

- **`child_splitter`** -- the `TextSplitter` used to produce the small
  chunks that actually get embedded and searched (precision side of the
  tradeoff).
- **`parent_splitter`** (optional) -- a *second*, larger-`chunk_size`
  splitter. If given, "parent documents" are its (medium-sized) chunks of
  the original text. If omitted, the parent documents are the original,
  unsplit documents passed to `.add_documents()` -- useful when a whole
  source document is already short enough to hand back directly.
- **`vectorstore`** -- any ordinary `VectorStore` (FAISS here, same as
  Day 5/6/8/11/25-28), but it only ever stores *child* chunks.
- **`docstore`** -- any `BaseStore` (`langchain_core.stores.InMemoryStore`
  here) mapping a generated id straight to a parent `Document` -- no
  embedding involved on this side at all, just a dict-like `mset`/`mget`.
- **`id_key`** (default `"doc_id"`) -- the child metadata field carrying
  the parent's id, read back out during `_get_relevant_documents()` to
  know which parent(s) to fetch.
- **`child_metadata_fields`** -- restricts which parent metadata fields get
  copied onto every child chunk; today's exercise shows what leaks onto
  every single child chunk when this is left at its default, `None`.

Why it matters: Day 26-28 all assumed the thing being retrieved was
already the right size to both match *and* answer from. In practice a
chunk size tuned for embedding precision (small) is very often too small
to be a useful, self-contained answer, and a chunk size large enough to
read on its own is often too large and topic-diluted to match precisely.
`ParentDocumentRetriever` is the standard way production RAG systems avoid
having to compromise on one chunk size for both jobs.

Practical implementation: `day29_parent_document_retriever.py` rebuilds a
project-notes knowledge base covering Days 20-28 (callbacks/caching,
fallbacks/rate limiting, batch+async/semantic caching, hybrid search,
reranking, multi-query retrieval) as six medium-length passages, each
deliberately written so the sentence that names *which* mechanism solves a
problem sits a child-chunk's-width away from the sentence describing the
problem itself. Demo 1 shows the core problem directly: a query's
top-matching *child* chunk is a context-free fragment, while the exact
same query through `ParentDocumentRetriever` returns the full parent
passage the fragment came from. Demo 2 contrasts `parent_splitter=None`
(parents = whole original passages) against a `parent_splitter` set
(parents = medium chunks) on the same knowledge base. Demo 3 measures,
over a 6-query eval set (Day 18/26/27/28-style), how often the single
top-ranked *child* chunk alone contains the fact needed to answer, versus
how often the *parent* ParentDocumentRetriever returns does -- a real,
measured gap, not asserted. The exercise verifies three behaviors against
the actual installed `langchain_classic` implementation rather than
assumed: (1) calling `.add_documents()` twice on the same parents with no
explicit `ids` silently duplicates every parent and child, (2) a parent's
metadata fields all leak onto *every* child chunk unless
`child_metadata_fields` restricts them, and (3) deleting a parent from the
docstore while its child vectors remain indexed makes `.invoke()` quietly
return fewer documents, with no error and no warning, instead of raising.

A FAISS-specific wrinkle worth naming up front: unlike Chroma (the vector
store most LangChain tutorials pair with `ParentDocumentRetriever`), FAISS
cannot be constructed empty -- there is no `FAISS()` with zero vectors.
This file's `build_parent_document_retriever()` works around that by
pre-fitting `TfidfEmbeddings` (Day 5's custom, local, offline embedding
backend, reused unchanged) on the real child-chunk vocabulary before FAISS
ever exists, then seeding FAISS with one disposable placeholder vector and
immediately deleting it -- so the index starts genuinely empty but already
knows the real vocabulary, and every subsequent `.add_documents()` call
embeds against that same fitted vocabulary instead of silently re-fitting
(and discarding) it on whatever the first real batch happens to be.

No API key or network access is required anywhere in this file -- same as
Days 26 and 27, this is pure local retrieval/indexing machinery with no
LLM call at all.
"""

import sys
from typing import List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.stores import InMemoryStore

try:
    from langchain_community.vectorstores import FAISS
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'faiss-cpu' and 'langchain-community'. "
        "Install with: pip install faiss-cpu langchain-community"
    ) from exc

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-text-splitters'. "
        "Install with: pip install langchain-text-splitters"
    ) from exc

try:
    from langchain_classic.retrievers import ParentDocumentRetriever
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-classic' (ParentDocumentRetriever "
        "moved there out of the old 'langchain' metapackage, same as "
        "EnsembleRetriever in Day 26). Install with: pip install langchain-classic"
    ) from exc


# ---------------------------------------------------------------------------
# TfidfEmbeddings -- Day 5's custom, local, offline Embeddings backend,
# reused unchanged. Fits a scikit-learn TF-IDF vectorizer on the first
# corpus it sees (or an explicit .fit() call) and reuses that vocabulary
# for every later call, same contract every real embedding backend follows.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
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
        matrix = self._vectorizer.transform(texts)
        return matrix.toarray().astype(float).tolist()

    def embed_query(self, text: str) -> List[float]:
        if not self._fitted:
            raise RuntimeError(
                "TfidfEmbeddings must be fitted (via embed_documents or "
                ".fit()) before embedding a query."
            )
        vector = self._vectorizer.transform([text])
        return vector.toarray().astype(float)[0].tolist()


# ---------------------------------------------------------------------------
# A six-passage project-notes knowledge base covering Days 20-28. Each
# passage deliberately separates "here is a problem" from "here is the
# exact mechanism/name that solves it" by more than one child chunk's
# width, so splitting it small for embedding genuinely does lose context
# that splitting it large (or not splitting it at all) would keep.
# ---------------------------------------------------------------------------
PASSAGES = [
    (
        "callbacks-caching",
        "LangChain callbacks let code observe every step of a chain or agent "
        "run without changing its behavior -- on_llm_start, on_llm_end, "
        "on_tool_start, and similar hooks fire as events pass through. Day "
        "20 used a custom BaseCallbackHandler to log token usage and "
        "latency per call. Caching sits right next to observability "
        "because both wrap the same call boundary: Day 21 installed "
        "set_llm_cache(InMemoryCache()) so a repeated prompt skips the "
        "real network call entirely and returns the previous response "
        "instantly, at the cost of being exact-key only -- a prompt "
        "reworded by even one word is a guaranteed cache miss, the exact "
        "gap Day 25's semantic cache was built to close.",
    ),
    (
        "fallbacks-rate-limiting",
        "A production LLM call can fail for reasons that have nothing to "
        "do with the prompt itself -- a model outage, a timeout, a "
        "malformed response. Day 22 covered two different fixes for that: "
        "with_retry() re-attempts the same model after a transient "
        "failure, while with_fallbacks([...]) gives up on the primary "
        "model entirely and tries a different one instead, which only "
        "helps when the failure is specific to that one model. Day 23 "
        "covered a different problem, a provider-imposed "
        "requests-per-minute ceiling, fixed with InMemoryRateLimiter "
        "attached directly to the chat model so every call is paced below "
        "the limit instead of occasionally bursting past it and getting "
        "throttled.",
    ),
    (
        "batch-async-semantic-cache",
        "Day 24 covered Runnable.batch(), which runs a list of inputs "
        "concurrently through a thread pool and returns outputs in input "
        "order, with return_exceptions=True isolating one bad input's "
        "failure to its own slot instead of aborting the whole call; "
        "max_concurrency caps how many run at once, composing cleanly "
        "with Day 23's rate limiter. Day 25 revisited Day 21's caching "
        "with a harder requirement: a real user asks the same underlying "
        "question many different ways, so an exact-key cache barely ever "
        "pays off. SemanticCache embeds every incoming prompt and "
        "compares it by cosine similarity against previously cached "
        "prompts, serving a paraphrase from cache instead of a guaranteed "
        "miss.",
    ),
    (
        "hybrid-search",
        "Day 26 combined two different retrieval channels instead of "
        "picking one. A dense retriever compares one fixed-length "
        "embedding per query against one per document, which is "
        "excellent at paraphrases but can dilute an exact, rare term like "
        "a class name inside that single vector. BM25Retriever is the "
        "opposite: a sparse, keyword-based retriever that is excellent at "
        "exact or rare-term matches and indifferent to anything it "
        "doesn't tokenize identically. EnsembleRetriever runs both "
        "independently and fuses their ranked lists with Reciprocal Rank "
        "Fusion, which only looks at each document's rank position in "
        "each list rather than comparing raw scores directly.",
    ),
    (
        "reranking",
        "Day 27 added a stage after retrieval rather than inside it. "
        "EnsembleRetriever's fused shortlist is still produced by two "
        "bi-encoders, each of which embeds or tokenizes the query "
        "completely independently of every document -- fast enough to "
        "search a whole corpus, but blind to relevance signals that only "
        "appear once a query and a document are read jointly. "
        "CrossEncoderReranker scores each query-document pair from the "
        "shortlist as one joint input through a cross-encoder model, then "
        "keeps only the top_n highest-scoring pairs, trading the "
        "cross-encoder's higher cost for accuracy.",
    ),
    (
        "multi-query",
        "Day 28 attacked an earlier failure mode than reranking can fix. "
        "Every retriever since Day 5 starts from exactly one phrasing of "
        "the user's question; if that single wording shares too few "
        "words with the one document that actually answers it, the right "
        "document never becomes a shortlist candidate in the first "
        "place, and no amount of reranking afterward can recover it. "
        "MultiQueryRetriever.from_llm() asks an LLM to generate several "
        "alternative phrasings of the same question, retrieves "
        "separately for every phrasing, and returns the de-duplicated "
        "union, trading extra retrieval calls for a measured recall "
        "improvement.",
    ),
]


def build_parent_documents() -> List[Document]:
    return [
        Document(page_content=text, metadata={"source": source, "day_cluster": source})
        for source, text in PASSAGES
    ]


def build_parent_document_retriever(
    parent_docs: List[Document],
    *,
    child_chunk_size: int = 110,
    child_chunk_overlap: int = 15,
    parent_chunk_size: Optional[int] = 300,
    parent_chunk_overlap: int = 30,
    child_metadata_fields: Optional[List[str]] = None,
) -> tuple:
    """Build a ParentDocumentRetriever backed by FAISS (children) + an
    InMemoryStore (parents). Returns (retriever, vectorstore, docstore) so
    the demos below can also inspect the child-level vectorstore directly.

    parent_chunk_size=None means "no parent_splitter at all" -- the parent
    documents stay exactly as passed in, unsplit.
    """
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size, chunk_overlap=child_chunk_overlap
    )
    parent_splitter = (
        RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size, chunk_overlap=parent_chunk_overlap
        )
        if parent_chunk_size is not None
        else None
    )

    # Pre-fit TfidfEmbeddings on the REAL child-chunk vocabulary, computed
    # with the exact same splitters the retriever will use internally, so
    # FAISS's placeholder-seed trick below doesn't accidentally fit on a
    # throwaway string instead of the real corpus.
    pre_split_parents = (
        parent_splitter.split_documents(parent_docs) if parent_splitter else parent_docs
    )
    pre_split_children = child_splitter.split_documents(pre_split_parents)
    embeddings = TfidfEmbeddings()
    embeddings.fit([d.page_content for d in pre_split_children])

    # FAISS cannot be constructed with zero vectors, unlike Chroma (the
    # store most ParentDocumentRetriever tutorials use). Seed it with one
    # disposable placeholder, then delete that single vector immediately --
    # the embeddings object is already fitted, so this does not disturb
    # the real vocabulary.
    placeholder = Document(page_content="__faiss_init_placeholder__")
    vectorstore = FAISS.from_documents([placeholder], embeddings)
    vectorstore.delete(list(vectorstore.index_to_docstore_id.values()))
    assert vectorstore.index.ntotal == 0, "Placeholder vector should be fully removed"

    docstore = InMemoryStore()
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        child_metadata_fields=child_metadata_fields,
    )
    retriever.add_documents(parent_docs)
    return retriever, vectorstore, docstore


# ---------------------------------------------------------------------------
# Demo 1: the core problem -- a context-free child fragment vs. the full
# parent passage it came from, for the exact same query.
# ---------------------------------------------------------------------------
def run_core_problem_demo(
    retriever: ParentDocumentRetriever, vectorstore: FAISS
) -> None:
    print("\n=== Demo 1: child-chunk fragment vs. parent-returned context ===")
    query = "what solves bi-encoders being blind to relevance signals during reranking"

    raw_child_hits = vectorstore.similarity_search(query, k=1)
    parent_hits = retriever.invoke(query)[:1]

    print(f"Query: {query!r}\n")
    print(f"Raw CHILD-chunk hit ({len(raw_child_hits[0].page_content)} chars):")
    print(f"  {raw_child_hits[0].page_content!r}")
    print(f"\nParentDocumentRetriever hit ({len(parent_hits[0].page_content)} chars):")
    print(f"  {parent_hits[0].page_content!r}")

    names_the_mechanism = "CrossEncoderReranker" in parent_hits[0].page_content
    child_has_it_too = "CrossEncoderReranker" in raw_child_hits[0].page_content
    print(
        f"\n-> parent content names the mechanism "
        f"('CrossEncoderReranker' in parent text): {names_the_mechanism}"
    )
    print(
        f"-> raw child chunk alone also names it: {child_has_it_too} "
        "(expected False -- that's the whole point: the term lives one "
        "child chunk away from the fragment that best matches the query)"
    )
    assert names_the_mechanism, "Parent-level context should contain the answer"


# ---------------------------------------------------------------------------
# Demo 2: parent_splitter=None (parents = whole original passages) vs. a
# parent_splitter set (parents = medium-sized chunks of those passages).
# ---------------------------------------------------------------------------
def run_parent_splitter_comparison(parent_docs: List[Document]) -> None:
    print("\n=== Demo 2: parent_splitter=None vs. a parent_splitter ===")
    query = "what does with_fallbacks do when a failure is specific to one model"

    whole_doc_retriever, _, _ = build_parent_document_retriever(
        parent_docs, parent_chunk_size=None
    )
    chunked_parent_retriever, _, _ = build_parent_document_retriever(
        parent_docs, parent_chunk_size=300
    )

    whole_hit = whole_doc_retriever.invoke(query)[0]
    chunked_hit = chunked_parent_retriever.invoke(query)[0]

    print(f"Query: {query!r}\n")
    print(
        f"parent_splitter=None -> parent is the WHOLE original passage "
        f"({len(whole_hit.page_content)} chars, source={whole_hit.metadata['source']!r})"
    )
    print(
        f"parent_splitter set   -> parent is a MEDIUM chunk of that passage "
        f"({len(chunked_hit.page_content)} chars, source={chunked_hit.metadata['source']!r})"
    )
    assert len(whole_hit.page_content) >= len(chunked_hit.page_content)
    print(
        "-> both correctly trace back to the same source passage; the "
        "unsplit version trades a slightly larger prompt for guaranteeing "
        "the *entire* original document is always available, while the "
        "medium-chunk version keeps the returned context closer to what's "
        "actually relevant once a source document gets much longer than "
        "these six short passages."
    )


# ---------------------------------------------------------------------------
# Demo 3: a labeled eval set (Day 18/26/27/28-style) measuring how often
# the single top-ranked CHILD chunk alone contains the fact needed to
# answer, vs. how often the PARENT ParentDocumentRetriever returns does.
# ---------------------------------------------------------------------------
EVAL_CASES = [
    (
        "what gap did Day 25's semantic cache close",
        "set_llm_cache(InMemoryCache())",
    ),
    (
        "what only helps when a failure is specific to one model",
        "with_fallbacks",
    ),
    (
        "what fixes an exact-key cache barely ever paying off",
        "SemanticCache",
    ),
    (
        "what fuses ranked lists using only rank position, not raw scores",
        "EnsembleRetriever",
    ),
    (
        "what scores query-document pairs jointly after a bi-encoder shortlist",
        "CrossEncoderReranker",
    ),
    (
        "what recovers a document a single phrasing of a question would miss",
        "MultiQueryRetriever",
    ),
]


def run_eval_demo(retriever: ParentDocumentRetriever, vectorstore: FAISS) -> None:
    print("\n=== Demo 3: hit-rate@1, child fragment vs. parent context ===")
    child_hits = 0
    parent_hits = 0
    for query, must_contain in EVAL_CASES:
        child_top1 = vectorstore.similarity_search(query, k=1)[0]
        parent_top1 = retriever.invoke(query)[0]
        child_ok = must_contain in child_top1.page_content
        parent_ok = must_contain in parent_top1.page_content
        child_hits += child_ok
        parent_hits += parent_ok
        print(
            f"  {must_contain!r:28s} in child top-1: {child_ok!s:5s}  "
            f"in parent top-1: {parent_ok!s:5s}"
        )
    n = len(EVAL_CASES)
    print(f"\nchild-fragment hit-rate@1: {child_hits}/{n}")
    print(f"parent-context hit-rate@1: {parent_hits}/{n}")
    print(
        "-> both legs retrieve the semantically right passage almost every "
        "time (TF-IDF similarity is doing its job); the gap above is "
        "specifically about whether the single returned fragment actually "
        "*contains* the fact once it's found, which is the problem "
        "ParentDocumentRetriever targets -- not retrieval recall itself "
        "(that's Day 26/28's problem), but context sufficiency."
    )


# ---------------------------------------------------------------------------
# Exercise: three behaviors verified against the actual installed
# langchain_classic implementation (by reading MultiVectorRetriever's
# source and reproducing each case live here), not assumed from docs.
# ---------------------------------------------------------------------------
def exercise_edge_cases(parent_docs: List[Document]) -> None:
    print("\n=== Exercise: ParentDocumentRetriever edge cases ===")

    # Gotcha 1: calling .add_documents() twice on the same parents with no
    # explicit `ids` does NOT deduplicate -- every parent gets a brand-new
    # uuid4 id each call, so both the docstore and the child vectorstore
    # end up with two full copies.
    retriever, vectorstore, docstore = build_parent_document_retriever(parent_docs)
    vectors_after_first_add = vectorstore.index.ntotal
    parents_after_first_add = len(list(docstore.yield_keys()))
    retriever.add_documents(parent_docs)  # same docs, no ids passed
    vectors_after_second_add = vectorstore.index.ntotal
    parents_after_second_add = len(list(docstore.yield_keys()))
    print(
        f"  add_documents() called twice, no ids: child vectors "
        f"{vectors_after_first_add} -> {vectors_after_second_add}, docstore "
        f"entries {parents_after_first_add} -> {parents_after_second_add} "
        "(confirmed: silently duplicated, not deduplicated -- pass explicit "
        "`ids=` yourself if re-running ingestion should be idempotent)"
    )
    assert vectors_after_second_add == 2 * vectors_after_first_add
    assert parents_after_second_add == 2 * parents_after_first_add

    # Gotcha 2: every parent metadata field leaks onto every child chunk
    # unless child_metadata_fields restricts the list.
    tagged_docs = [
        Document(
            page_content=text,
            metadata={"source": source, "internal_note": "INTERNAL_DEBUG_FIELD"},
        )
        for source, text in PASSAGES[:1]
    ]
    default_retriever, default_vs, _ = build_parent_document_retriever(tagged_docs)
    restricted_retriever, restricted_vs, _ = build_parent_document_retriever(
        tagged_docs, child_metadata_fields=["source"]
    )
    default_child = default_vs.similarity_search("callbacks", k=1)[0]
    restricted_child = restricted_vs.similarity_search("callbacks", k=1)[0]
    print(
        f"  child_metadata_fields=None (default) -> child metadata keys: "
        f"{sorted(default_child.metadata.keys())}"
    )
    print(
        f"  child_metadata_fields=['source']     -> child metadata keys: "
        f"{sorted(restricted_child.metadata.keys())}"
    )
    assert "internal_note" in default_child.metadata
    assert "internal_note" not in restricted_child.metadata
    print(
        "  (confirmed: an internal-only parent field reaches every single "
        "embedded child chunk by default -- restrict child_metadata_fields "
        "if a parent document carries anything that shouldn't be copied "
        "that widely)"
    )

    # Gotcha 3: deleting a parent from the docstore while its child
    # vectors remain indexed makes .invoke() silently return fewer
    # documents -- MultiVectorRetriever._get_relevant_documents() does
    # `[d for d in docs if d is not None]` with no error, no warning.
    retriever2, _, docstore2 = build_parent_document_retriever(parent_docs)
    query = "what solves bi-encoders being blind to relevance signals during reranking"
    before = retriever2.invoke(query)
    docstore2.mdelete(list(docstore2.yield_keys()))
    after = retriever2.invoke(query)
    print(
        f"  docstore wiped, child vectors untouched -> .invoke() returned "
        f"{len(before)} docs before, {len(after)} docs after (no exception "
        "raised either time -- a parent missing from the docstore is "
        "dropped silently, not reported, so a docstore/vectorstore drifting "
        "out of sync fails quietly rather than loudly)"
    )
    assert len(before) > 0
    assert len(after) == 0


def main() -> None:
    parent_docs = build_parent_documents()
    # parent_chunk_size=None -> parents are the whole original passages, so
    # Demo 1 and Demo 3 compare a context-free CHILD fragment against a
    # guaranteed-complete PARENT passage, isolating "does the chunk size
    # used for matching also have enough context to answer" from "how
    # aggressively was the parent itself split" (that second question is
    # exactly what Demo 2 investigates on its own).
    retriever, vectorstore, _ = build_parent_document_retriever(
        parent_docs, parent_chunk_size=None
    )

    run_core_problem_demo(retriever, vectorstore)
    run_parent_splitter_comparison(parent_docs)
    run_eval_demo(retriever, vectorstore)
    exercise_edge_cases(parent_docs)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # top-level guard so the script fails loudly, not silently
        print(f"Unexpected error while running the parent-document-retriever demo: {exc}")
        sys.exit(1)
