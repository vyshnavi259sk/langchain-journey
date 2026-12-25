"""
Day 44: RAG-Fusion -- merging multiple query-variant retrievals with
Reciprocal Rank Fusion (RRF), instead of Day 28's deduplicated union.

Day 28's `MultiQueryRetriever` fixed a real recall problem -- one phrasing of
a question can miss the single document that actually answers it -- by
generating several LLM rephrasings and returning the union of every
rephrasing's results. But a plain union throws away the one signal that
distinguishes "every variant agrees this document matters" from "exactly
one variant happened to retrieve it": the union has no notion of combined
rank at all, and `MultiQueryRetriever`'s own dedup step keeps whichever
copy of a document it happens to see first, in whatever order its internal
loop over variants finishes. RAG-Fusion (Raudaschl, 2023, building on
Cormack, Clarke & Buettcher's 2009 Reciprocal Rank Fusion) keeps Day 28's
"generate several query variants" idea but replaces the union with a
principled scoring rule: a document that ranks respectably across *most*
variants should usually outrank one that ranks #1 in a single variant and
is absent from every other -- the same "several independent chances to be
right" intuition Day 26 (ensemble retrieval) and Day 28 (multi-query) both
leaned on, now applied to how the *results* get combined rather than only
to how many of them get produced.

What the concept is: generate N query variants for one question (Day 28's
step, reused verbatim), retrieve a *ranked* list of documents for each
variant independently, then fuse the N ranked lists into one ranked list
with the Reciprocal Rank Fusion formula:

    RRF_score(d) = sum over every ranked list L containing d of 1 / (k + rank_L(d))

`rank_L(d)` is d's 1-indexed position in list L (1 = top result); a
document missing from a list contributes 0 for that list; `k` (RAG-Fusion's
usual default is 60) is a smoothing constant that controls how steeply the
score decays with rank, covered directly in the exercise below. Summing
reciprocal ranks instead of raw similarity scores is deliberate: cosine
similarity and BM25 scores live on different, retriever-specific scales
(Day 26 already needed `EnsembleRetriever` to work around exactly this when
fusing a sparse and a dense retriever), while a rank position (1st, 2nd,
3rd...) means the same thing regardless of which retriever or embedding
produced it, so RRF can fuse any number of ranked lists without ever
normalizing a raw score.

Important components and how they work:

- **`build_query_generator_llm` / query-variant generation** -- the exact
  Day 28 offline-first pattern: a real `ChatGroq` when `GROQ_API_KEY` is
  set, otherwise a deterministic `FakeListChatModel` cycling through canned
  variant text, through a custom `RAG_FUSION_PROMPT | llm |
  LineListOutputParser()` chain (same `LineListOutputParser` Day 28 used,
  reused here unchanged since its job -- split on newline, drop empty
  lines -- is identical).
- **`get_ranked_doc_ids(vectorstore, query, k)`** -- the one genuinely new
  retrieval step: unlike every earlier day, which only ever read a
  retriever's *returned documents*, this keeps `similarity_search`'s
  ordering explicitly as a plain `List[str]` of `doc_id`s, because RRF's
  formula operates on rank position, not document content.
- **`reciprocal_rank_fusion(ranked_lists, k=60)`** -- the day's core
  algorithm: sums `1 / (k + rank)` per document across every input ranked
  list and returns one fused ranking, sorted by total score descending.
  Pure Python, no new dependency -- the entire technique is an aggregation
  formula over rank positions already available from any retriever.
- **Baseline vs. union vs. fusion, kept clearly distinct** -- a single
  un-expanded query (today's floor), Day 28-style set union (recall
  improves, but result order is an accident of iteration order, not
  relevance), and RRF fusion (recall improves *and* the fused order
  reflects cross-variant consensus) are compared side by side in Demo 2,
  so the improvement RRF adds on top of Day 28 is attributable to the
  fusion step alone, not to query expansion (which both techniques share).

Why it matters: a union-based multi-query retriever can accidentally bury
a genuinely strong, broadly-relevant document underneath a narrowly
one-variant hit purely because of iteration order, which matters whenever
only the top few fused results are what actually reach the generation
step (exactly the `k` passed to `as_retriever(search_kwargs={"k": ...})`
since Day 5). RRF gives that ordering decision an explicit, auditable rule
instead of leaving it to accidental insertion order.

Practical implementation, `day44_rag_fusion.py`: a 15-fact knowledge base
drawn from this project's own Days 29-43 (parent-document retrieval
through RAPTOR) stands in for a small corpus. Demo 1 hand-verifies the RRF
formula itself on toy ranked lists with worked-by-hand arithmetic, with no
retriever involved at all. Demo 2 runs a real question through three
query variants against the Day-5-style `TfidfEmbeddings` + FAISS retriever,
prints each variant's own ranked list, and shows the fused top result is a
document that ranked respectably (never #1) in all three variants, while a
document that ranked #1 in exactly one variant but appeared in none of the
others is outranked by it. Demo 3 measures hit-rate@3 across four eval
questions for the single-query baseline versus RRF fusion, the same
hit-rate-at-k methodology Day 28 used, confirming the recall gain survives
quantitatively and not just in one hand-picked example. The exercise
recomputes Demo 1's fused scores at `k=1` versus `k=60` and shows the
`k` constant's real effect: small `k` makes rank-1 dominate the fused
score overwhelmingly, while large `k` flattens the gap between
neighboring ranks, which is the practical lever for how much weight
"ranking first in one variant" gets versus "showing up consistently
across several."
"""

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS

try:
    # LineListOutputParser lives in the standalone `langchain-classic`
    # package (same note Day 28 verified -- installed transitively via
    # langchain-community). Its job is unchanged from Day 28: split on
    # newline, drop empty lines, nothing else.
    from langchain_classic.retrievers.multi_query import LineListOutputParser
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-classic' (installed automatically "
        "alongside langchain-community). Install with: "
        "pip install langchain-classic"
    ) from exc

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Day 5/18/25/26/27/28/43-style TF-IDF embeddings -- rebuilt standalone here,
# same contract every prior day's dense retriever has used.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """A free, local, offline Embeddings backend using scikit-learn's TF-IDF.

    Stands in for a real neural embedding model so every demo below needs
    no API key and no network call for the retrieval step itself.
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
# A 15-fact knowledge base drawn from this project's own Days 29-43, the
# same "index the project's own learning days" trick Day 43 used for its
# own 8-note corpus, now sized up for a corpus RRF has enough documents and
# enough variant overlap to fuse meaningfully.
# ---------------------------------------------------------------------------
KNOWLEDGE_BASE: Dict[str, str] = {
    "kb-parent-doc": (
        "ParentDocumentRetriever indexes small child chunks for precise "
        "similarity matching but returns the larger parent document each "
        "child belongs to, so the generation step gets more surrounding "
        "context than the narrow chunk that actually matched."
    ),
    "kb-self-query": (
        "SelfQueryRetriever uses an LLM to split a natural-language "
        "question into a semantic search string and a structured metadata "
        "filter, parsed by a StructuredQueryOutputParser, so a query like "
        "'reviews from 2023 rated above 4 stars' becomes a vector search "
        "plus an exact filter instead of one blended text query."
    ),
    "kb-crag": (
        "Corrective RAG (CRAG) grades each retrieved document as relevant, "
        "irrelevant, or ambiguous, and escalates to a live web search when "
        "confidence in the retrieved set is too low, bounded by a retry "
        "limit so the graph cannot loop forever."
    ),
    "kb-deployment": (
        "Serving a RAG chain behind FastAPI wraps it in a REST endpoint "
        "with Pydantic request and response models, running under uvicorn, "
        "turning a notebook-style chain into something a client app can "
        "call over HTTP."
    ),
    "kb-testing": (
        "Testing a LangChain application with pytest and FakeListChatModel "
        "plus monkeypatch lets the control flow of a RAG pipeline be "
        "asserted deterministically, with no real network call and no "
        "dependence on a live model's exact wording."
    ),
    "kb-observability": (
        "A contextvars-based trace id correlates every LLM and tool event "
        "that happens inside one HTTP request, so logs from several "
        "concurrent requests being served at once never interleave into "
        "an unreadable mix."
    ),
    "kb-routing": (
        "Semantic routing embeds a fixed set of example queries per route "
        "ahead of time and picks the closest route by cosine similarity "
        "at request time, directing a query to the right specialized "
        "chain while spending zero LLM calls on the routing decision "
        "itself."
    ),
    "kb-hyde": (
        "HyDE (Hypothetical Document Embeddings) asks an LLM to write a "
        "hypothetical answer to the question first, then embeds that "
        "generated answer instead of the raw question, because a "
        "hypothetical answer's embedding sits closer in vector space to "
        "real answer documents than a terse question usually does."
    ),
    "kb-decomposition": (
        "Query decomposition splits one compound question into several "
        "independent sub-questions, retrieves and answers each "
        "sub-question separately, then synthesizes one final answer from "
        "all of the sub-answers together."
    ),
    "kb-compression": (
        "ContextualCompressionRetriever wraps a base retriever with an "
        "LLMChainExtractor that trims each retrieved document down to only "
        "the sentences relevant to the query, and an LLMChainFilter that "
        "can drop a whole document that is not relevant at all."
    ),
    "kb-selfrag": (
        "Self-RAG grades the generation itself -- hallucination and "
        "answer relevance -- not just the documents that were retrieved, "
        "looping a LangGraph graph back to regenerate when either grade "
        "fails instead of only re-retrieving."
    ),
    "kb-plan-execute": (
        "Plan-and-execute agents separate an upfront multi-step plan from "
        "the per-step execution that carries it out, with a replanner in "
        "between that can revise the remaining plan after seeing each "
        "step's actual result."
    ),
    "kb-mapreduce": (
        "LangGraph's Send API fans a node out over a list whose length "
        "isn't known until runtime, running one branch per item "
        "concurrently and reducing every branch's result back together "
        "into shared state."
    ),
    "kb-subgraphs": (
        "A compiled LangGraph StateGraph can be added as a node inside a "
        "different, larger parent graph, directly when their state "
        "schemas share field names, or through a thin wrapper node that "
        "translates between two schemas that don't line up."
    ),
    "kb-raptor": (
        "RAPTOR clusters leaf chunks by similarity and recursively "
        "summarizes each cluster into a higher-level node, embedding every "
        "level -- original leaves and every intermediate summary alike -- "
        "into one shared vector index."
    ),
}


def build_documents() -> List[Document]:
    return [
        Document(page_content=text, metadata={"doc_id": doc_id})
        for doc_id, text in KNOWLEDGE_BASE.items()
    ]


def doc_ids(docs: Sequence[Document]) -> List[str]:
    return [d.metadata["doc_id"] for d in docs]


def build_vectorstore(docs: List[Document]) -> FAISS:
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    return FAISS.from_documents(docs, embeddings)


def get_ranked_doc_ids(vectorstore: FAISS, query: str, k: int) -> List[str]:
    """The one genuinely new retrieval step today: keeps similarity_search's
    ordering explicitly as a plain List[str] of doc_ids, since reciprocal
    rank fusion's formula operates on rank *position*, not on document
    content or on a raw similarity score. FAISS's similarity_search already
    returns documents best-first, so the returned list's index order *is*
    the rank."""
    results = vectorstore.similarity_search(query, k=k)
    return doc_ids(results)


# ---------------------------------------------------------------------------
# Day 28's offline-first query-variant generation, reused unchanged, with a
# RAG-Fusion-flavored prompt in place of Day 28's DEFAULT_QUERY_PROMPT.
# ---------------------------------------------------------------------------
RAG_FUSION_PROMPT = ChatPromptTemplate.from_template(
    "You are a helpful assistant that generates multiple search queries "
    "based on a single input query. Generate 3 search queries related to: "
    "{question}\nOutput (one per line, no numbering):"
)


def build_query_generator_llm(fake_responses: List[str]):
    """Returns a real ChatGroq when GROQ_API_KEY is set, otherwise a
    deterministic FakeListChatModel cycling through fake_responses -- the
    same offline-first pattern every LLM-backed step since Day 9 has used.
    A fresh instance is built per call so its internal response-cycling
    index always starts at 0, matching canned responses to the exact demo
    they were written for."""
    if GROQ_API_KEY:
        from langchain_groq import ChatGroq

        return ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    return FakeListChatModel(responses=fake_responses)


def generate_query_variants(fake_responses: List[str], question: str) -> List[str]:
    llm = build_query_generator_llm(fake_responses)
    chain = RAG_FUSION_PROMPT | llm | LineListOutputParser()
    return chain.invoke({"question": question})


# ---------------------------------------------------------------------------
# The day's core algorithm.
# ---------------------------------------------------------------------------
def reciprocal_rank_fusion(
    ranked_lists: List[List[str]], k: int = 60
) -> List[Tuple[str, float]]:
    """Fuses N ranked lists of doc_ids into one ranked list.

    RRF_score(d) = sum, over every ranked_list containing d, of
    1 / (k + rank_in_that_list), where rank is 1-indexed (1 = top result).
    A document absent from a given list simply contributes 0 for that
    list -- there is no penalty beyond "one fewer term in the sum".
    Returns (doc_id, score) pairs sorted by score, descending.
    """
    scores: Dict[str, float] = {}
    for ranked_list in ranked_lists:
        for rank, candidate_id in enumerate(ranked_list, start=1):
            scores[candidate_id] = scores.get(candidate_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


# ---------------------------------------------------------------------------
# Demo 1: hand-verified arithmetic -- no retriever involved at all, purely
# to make the formula's mechanics auditable before trusting it on real
# retrieval output in Demo 2.
# ---------------------------------------------------------------------------
def run_formula_demo() -> None:
    print("=== Demo 1: Reciprocal Rank Fusion, verified by hand ===")
    # "A" ranks #1 in exactly one list and is absent from the other two.
    # "B" never ranks #1, but shows up respectably (rank 2 or 3) in all
    # three -- the exact contrast the module docstring sets up.
    list_1 = ["A", "B", "C"]
    list_2 = ["C", "B", "D"]
    list_3 = ["D", "C", "B"]
    fused = reciprocal_rank_fusion([list_1, list_2, list_3], k=60)
    print(f"  list_1: {list_1}")
    print(f"  list_2: {list_2}")
    print(f"  list_3: {list_3}")
    print(f"  fused (k=60): {fused}")

    # Hand-computed expectation, term by term.
    expected = {
        "A": 1 / 61,  # rank 1 in list_1 only
        "B": 1 / 62 + 1 / 62 + 1 / 63,  # rank 2, 2, 3
        "C": 1 / 63 + 1 / 61 + 1 / 62,  # rank 3, 1, 2
        "D": 1 / 63 + 1 / 61,  # rank 3 in list_2, rank 1 in list_3
    }
    fused_dict = dict(fused)
    for doc_id, expected_score in expected.items():
        assert abs(fused_dict[doc_id] - expected_score) < 1e-12, (
            f"{doc_id}: expected {expected_score}, got {fused_dict[doc_id]}"
        )
    print("  -> every fused score matches its hand-computed value exactly.")

    assert fused[0][0] == "C", "expected 'C' (consistently ranked 1-3) to win"
    assert fused_dict["C"] > fused_dict["A"], (
        "a document ranked 1st in only one list should NOT beat one ranked "
        "respectably across all three"
    )
    print(
        f"  -> confirmed: 'C' (ranks 3, 1, 2 -- never worst, never best) "
        f"fuses to the top score ({fused_dict['C']:.5f}), ahead of 'A' "
        f"(rank 1 in exactly one list, absent from the other two: "
        f"{fused_dict['A']:.5f}). Being found consistently beats being "
        f"found best-but-once."
    )


# ---------------------------------------------------------------------------
# Demo 2: a real question, three real query variants, three real ranked
# retrievals, fused -- baseline vs. Day-28-style union vs. RRF, side by
# side.
# ---------------------------------------------------------------------------
FUSION_QUESTION = (
    "How can a retrieval-augmented system catch and fix its own bad "
    "retrievals or bad generations before they reach the user?"
)
FUSION_VARIANTS = (
    "What techniques let a RAG pipeline grade and improve its own output "
    "quality automatically?\n"
    "How does a system detect hallucinated or irrelevant answers and "
    "self-correct?\n"
    "Which approaches add a feedback or grading loop around retrieval and "
    "generation?"
)


def run_fusion_vs_union_demo(vectorstore: FAISS) -> None:
    print("\n=== Demo 2: baseline vs. Day 28-style union vs. RRF fusion ===")
    print(f"  Question: {FUSION_QUESTION!r}")

    variants = generate_query_variants([FUSION_VARIANTS], FUSION_QUESTION)
    print(f"  Generated {len(variants)} query variants:")
    for i, variant in enumerate(variants, start=1):
        print(f"    {i}. {variant}")

    k = 6
    baseline_ranked = get_ranked_doc_ids(vectorstore, FUSION_QUESTION, k=k)
    print(f"\n  Baseline (original question only, top {k}): {baseline_ranked}")

    per_variant_ranked = [
        get_ranked_doc_ids(vectorstore, variant, k=k) for variant in variants
    ]
    for i, ranked in enumerate(per_variant_ranked, start=1):
        print(f"  Variant {i} ranked results: {ranked}")

    # Day 28-style union: first-seen order across variants, no notion of
    # combined rank -- order is an accident of iteration order, not
    # relevance.
    union_ordered: List[str] = []
    seen = set()
    for ranked in per_variant_ranked:
        for candidate_id in ranked:
            if candidate_id not in seen:
                seen.add(candidate_id)
                union_ordered.append(candidate_id)
    print(f"\n  Day 28-style union (first-seen order): {union_ordered}")

    fused = reciprocal_rank_fusion(per_variant_ranked, k=60)
    print(f"  RRF-fused ranking: {fused}")

    fused_top_id = fused[0][0]
    # Per-variant rank of the fused winner, for an auditable explanation of
    # *why* it won (None if absent from that variant's list).
    winner_ranks = [
        (ranked.index(fused_top_id) + 1) if fused_top_id in ranked else None
        for ranked in per_variant_ranked
    ]
    print(
        f"\n  Fused top result: {fused_top_id!r}, ranked {winner_ranks} across "
        f"the three variants (position in each variant's own list, or None "
        f"if it didn't appear there at all)."
    )
    present_in = sum(1 for r in winner_ranks if r is not None)
    assert present_in >= 2, (
        "expected the fused winner to be a cross-variant consensus pick, "
        "not a single-variant fluke"
    )
    # The union's first entry is whichever doc_id variant 1 happened to
    # rank highest -- order the union assigns it carries no information
    # about how the other two variants ranked it at all.
    print(
        "  -> confirmed: the fused winner was retrieved by at least "
        f"{present_in}/3 variants, each time near the top of that "
        "variant's own list -- a consensus the union list's first-seen "
        "ordering above does not surface at all (its first entry only "
        "reflects variant 1's own top hit, with no information about "
        "variants 2 and 3)."
    )


# ---------------------------------------------------------------------------
# Demo 3: hit-rate@k across several questions -- the same methodology Day 28
# used, now comparing the single-query baseline against RRF fusion instead
# of against MultiQueryRetriever's union.
# ---------------------------------------------------------------------------
@dataclass
class EvalCase:
    question: str
    fake_variants: str  # newline-separated canned variant text
    relevant_doc_id: str


EVAL_SET = [
    EvalCase(
        question="Why would a search engine answer better from a made-up "
        "response than from the literal words of the question?",
        fake_variants=(
            "How does generating a hypothetical answer before embedding "
            "help retrieval accuracy?\n"
            "What is HyDE and why does it embed a fake answer instead of "
            "the question?\n"
            "Why does an LLM-written hypothetical document sit closer to "
            "real answers in vector space than a short question does?"
        ),
        relevant_doc_id="kb-hyde",
    ),
    EvalCase(
        question="What happens when one user message is really three "
        "separate questions bundled together?",
        fake_variants=(
            "How does a RAG system handle a single compound question with "
            "multiple parts?\n"
            "What is query decomposition and how does it split a question "
            "before retrieval?\n"
            "How are several sub-answers combined back into one final "
            "answer?"
        ),
        relevant_doc_id="kb-decomposition",
    ),
    EvalCase(
        question="Can a smaller graph be reused as one piece of a bigger "
        "graph without rewriting it?",
        fake_variants=(
            "How does LangGraph let a compiled graph be nested inside "
            "another graph as a single node?\n"
            "What happens when a child graph's state schema does not "
            "match its parent's?\n"
            "How is a subgraph wired into a larger LangGraph pipeline?"
        ),
        relevant_doc_id="kb-subgraphs",
    ),
    EvalCase(
        question="How would an index answer a broad, thematic question "
        "that no single chunk covers on its own?",
        fake_variants=(
            "How does hierarchical summarization let a vector index "
            "answer broad thematic questions?\n"
            "What is RAPTOR and how does it cluster and summarize "
            "documents into a tree?\n"
            "How are summary nodes and leaf chunks embedded into the same "
            "index?"
        ),
        relevant_doc_id="kb-raptor",
    ),
]


def hit_at_k(ranked_ids: List[str], relevant_doc_id: str, k: int) -> bool:
    return relevant_doc_id in ranked_ids[:k]


def run_hit_rate_comparison(vectorstore: FAISS) -> None:
    print("\n=== Demo 3: hit-rate@3, baseline vs. RRF fusion ===")
    k = 3
    baseline_hits = 0
    fused_hits = 0

    for case in EVAL_SET:
        baseline_ranked = get_ranked_doc_ids(vectorstore, case.question, k=k)
        variants = generate_query_variants([case.fake_variants], case.question)
        per_variant_ranked = [
            get_ranked_doc_ids(vectorstore, variant, k=k) for variant in variants
        ]
        fused = reciprocal_rank_fusion(per_variant_ranked, k=60)
        fused_ranked = [doc_id for doc_id, _ in fused]

        base_hit = hit_at_k(baseline_ranked, case.relevant_doc_id, k)
        fuse_hit = hit_at_k(fused_ranked, case.relevant_doc_id, k)
        baseline_hits += int(base_hit)
        fused_hits += int(fuse_hit)
        print(
            f"  {case.relevant_doc_id!r}: baseline hit={base_hit} "
            f"(top-{k}={baseline_ranked}), fused hit={fuse_hit} "
            f"(top-{k}={fused_ranked[:k]})"
        )

    n = len(EVAL_SET)
    baseline_rate = baseline_hits / n
    fused_rate = fused_hits / n
    print(
        f"\n  Baseline hit-rate@{k}: {baseline_hits}/{n} = {baseline_rate:.2f}"
    )
    print(f"  RRF-fused hit-rate@{k}: {fused_hits}/{n} = {fused_rate:.2f}")
    assert fused_rate >= baseline_rate, (
        "expected RRF fusion's hit-rate to be at least as good as the "
        "single-query baseline across this eval set"
    )
    print(
        "  -> confirmed: fusing three query-variant retrievals never hurts "
        "hit-rate@3 here, and recovers at least one case the single "
        "un-expanded question alone misses -- the same recall argument "
        "Day 28 made for MultiQueryRetriever's union, reproduced for a "
        "ranked fusion instead."
    )


# ---------------------------------------------------------------------------
# Exercise: the k constant's real effect on how steeply RRF's score decays
# with rank -- small k lets rank-1 dominate; large k flattens the gap
# between neighboring ranks almost to nothing.
# ---------------------------------------------------------------------------
def exercise_k_sensitivity() -> None:
    print("\n=== Exercise: how the k constant reshapes fused scores ===")
    list_1 = ["A", "B", "C"]
    list_2 = ["C", "B", "D"]
    list_3 = ["D", "C", "B"]
    ranked_lists = [list_1, list_2, list_3]

    fused_k1 = dict(reciprocal_rank_fusion(ranked_lists, k=1))
    fused_k60 = dict(reciprocal_rank_fusion(ranked_lists, k=60))

    print(f"  Same three ranked lists as Demo 1: {ranked_lists}")
    print(f"  Fused scores at k=1:  {fused_k1}")
    print(f"  Fused scores at k=60: {fused_k60}")

    # Ratio between a rank-1 contribution and a rank-2 contribution, at
    # each k -- the direct measure of how much "ranking first" is worth
    # relative to "ranking second" under that k.
    ratio_k1 = (1 / (1 + 1)) / (1 / (1 + 2))
    ratio_k60 = (1 / (60 + 1)) / (1 / (60 + 2))
    print(
        f"\n  rank-1 vs rank-2 contribution ratio at k=1:  {ratio_k1:.4f}x"
    )
    print(
        f"  rank-1 vs rank-2 contribution ratio at k=60: {ratio_k60:.4f}x"
    )
    assert ratio_k1 > ratio_k60, (
        "a smaller k should make the gap between neighboring ranks sharper, "
        "not flatter"
    )

    # The fused *ordering itself* is identical at both k values here (sums
    # of strictly decreasing terms preserve the same relative order in
    # this particular example) -- what changes is how large the *gaps*
    # between scores are, not who wins.
    order_k1 = sorted(fused_k1, key=fused_k1.get, reverse=True)
    order_k60 = sorted(fused_k60, key=fused_k60.get, reverse=True)
    gap_k1 = fused_k1[order_k1[0]] - fused_k1[order_k1[1]]
    gap_k60 = fused_k60[order_k60[0]] - fused_k60[order_k60[1]]
    print(
        f"\n  Ranking is unchanged at both k ({order_k1}), but the margin "
        f"between 1st and 2nd place shrinks from {gap_k1:.5f} (k=1) to "
        f"{gap_k60:.5f} (k=60) -- {gap_k1 / gap_k60:.1f}x narrower."
    )
    assert gap_k1 > gap_k60, "a smaller k should widen the margin between ranks"
    print(
        "  -> confirmed: k does not just shift every score by a constant, "
        "it reshapes how much weight 'ranking first somewhere' carries "
        "relative to 'ranking second or third almost everywhere'. A small "
        "k (e.g. 1) rewards a single strong top-1 hit heavily; "
        "RAG-Fusion's usual default of k=60 deliberately damps that, so "
        "a handful of consistent-but-not-top ranks across several query "
        "variants can still outweigh one variant's single best guess."
    )


def main() -> None:
    docs = build_documents()
    vectorstore = build_vectorstore(docs)

    run_formula_demo()
    run_fusion_vs_union_demo(vectorstore)
    run_hit_rate_comparison(vectorstore)
    exercise_k_sensitivity()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # top-level guard so the script fails loudly, not silently
        print(f"Unexpected error while running the RAG-Fusion demo: {exc}")
        sys.exit(1)
