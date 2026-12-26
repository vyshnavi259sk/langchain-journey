"""
Day 45: Maximal Marginal Relevance (MMR) -- trading a little relevance for
a lot less redundancy among the documents a retriever actually returns.

Every retrieval day since Day 5 has ranked candidates by one criterion:
similarity to the query, highest first. Day 26 (hybrid search) and Day 27
(reranking) both improved *what counts as similar* -- combining sparse and
dense signals, or rescoring with a cross-encoder -- but neither one asks a
different question that matters just as much in practice: are the top-k
results actually saying k *different* things, or are three of them near-
paraphrases of the same single fact because a corpus happens to repeat that
fact several times (a FAQ answered in the intro, the README, and a blog
post; a policy restated in four slightly different tickets)? Plain
similarity search has no defense against this at all -- if the top-4 most
similar documents are four rewordings of one fact, similarity search
returns exactly that, and the `k` passed to generation gets spent four
times over on one idea instead of covering four different ones. Maximal
Marginal Relevance (Carbonell & Goldstein, 1998 -- one of the older ideas
in this project's retrieval lineup, predating even BM25's common RAG usage)
is the fix: a selection rule that rewards relevance to the query but
penalizes similarity to documents *already selected*, so a redundant near-
duplicate of an already-picked document stops looking attractive the
moment that first document is in the result set.

What the concept is: build the result set one document at a time. The
first pick is just the single most relevant document (same as similarity
search's top-1 -- there is nothing to be redundant with yet). Every pick
after that is chosen by:

    MMR(d) = lambda * sim(d, query) - (1 - lambda) * max_{d' in selected} sim(d, d')

Pick whichever remaining document scores highest, add it to `selected`,
repeat until k documents are chosen. `lambda_mult` (1.0 down to 0.0) is the
dial: `lambda_mult=1.0` collapses the second term to zero, so MMR
degenerates to plain similarity search's top-k (today's floor case, and a
useful sanity check); `lambda_mult=0.0` ignores query relevance entirely
beyond the first pick and chases pure novelty, which the lambda-sweep demo
below shows can drag in documents that are diverse but no longer actually
about the query at all. The LangChain-recommended default, 0.5, balances
the two terms evenly.

Important components and how they work:

- **`langchain_community.vectorstores.utils.maximal_marginal_relevance`**
  -- the actual utility function LangChain's vector stores call internally;
  takes a query embedding, a list of candidate embeddings, `lambda_mult`,
  and `k`, and returns the selected indices in pick order. Demo 1 below
  calls it directly on tiny hand-built 2D vectors so the formula's
  arithmetic is auditable before trusting it on a real corpus.
- **`fetch_k`** -- the candidate *pool* size MMR is allowed to choose from,
  fetched by ordinary similarity search before MMR re-selects `k` of them.
  This is the parameter the exercise isolates: MMR can only diversify
  *within* whatever pool `fetch_k` hands it, so `fetch_k` too close to `k`
  starves MMR of anything to diversify with, no matter how low
  `lambda_mult` is set.
- **`VectorStore.max_marginal_relevance_search(query, k, fetch_k,
  lambda_mult)`** -- the retrieval-level entry point used throughout
  today's demos (FAISS implements it directly, reusing the same
  `TfidfEmbeddings` backend every earlier day's FAISS demo has used); a
  retriever built with `as_retriever(search_type="mmr", search_kwargs=...)`
  exposes the identical behavior through the standard `Runnable` retriever
  interface the rest of this project's chains already expect.
- **No LLM anywhere in this file** -- unlike most retrieval days since
  Day 28, MMR operates purely on embeddings already sitting in the vector
  store; there is no query-variant generation, no grading, no synthesis
  step to mock or route through a real model, so every demo and the
  exercise need no API key and no network call, full stop (the same
  "purely a retrieval-level algorithm" shape as Day 5's base vector search
  itself).

Why it matters: Day 26-28's recall work and Day 27's reranking precision
work both answer "did we find and rank the right documents at all?" -- MMR
answers a different, equally practical question that shows up constantly
once a corpus has any redundancy in it ("did we just spend our entire `k`
budget on one idea repeated four ways, starving every other relevant fact
of a slot in the context window?"). A production RAG system over a real
corpus -- support tickets, meeting notes, a wiki with restated policies --
almost always has documents that overlap substantially, and MMR is the
standard, no-new-dependency answer: reuse the same embeddings, same vector
store, just change the selection rule.

Practical implementation, `day45_maximal_marginal_relevance.py`: a 9-fact
knowledge base where four entries (`kb-hybrid-a/b/c/d`) are deliberate
near-paraphrases of Day 26's hybrid-search fact -- same core content,
reworded -- sitting alongside three genuinely distinct "combine multiple
retrieval results" techniques (`kb-rerank`, `kb-multiquery`,
`kb-ragfusion`, Days 27/28/44) and two clearly off-topic facts
(`kb-selfrag`, `kb-raptor`, Days 39/43), standing in for a corpus where one
answer happens to be restated several times. Demo 1 hand-verifies the MMR
formula on 2D toy vectors with worked angle/cosine arithmetic, confirming
`lambda_mult=1.0` reduces to plain top-k, `lambda_mult=0.5` already trades
one redundant pick for a more different one, and `lambda_mult=0.2` goes
further still. Demo 2 runs a real question through the 9-fact corpus and
shows plain `similarity_search` returning three of the four hybrid
paraphrases (two genuine techniques' worth of information, wasted on
redundancy) while `max_marginal_relevance_search` at the recommended
default (`lambda_mult=0.5`) returns one hybrid representative plus
reranking, multi-query, and RAG-Fusion -- all four distinct "combine
retrieval signals" techniques this project has covered, in the same `k=4`
budget. Demo 3 sweeps `lambda_mult` from 1.0 down to 0.2 and measures
on-topic topic coverage directly, showing coverage peaks at the
recommended default and *drops* at the lowest lambda values tested, as
pure novelty-chasing starts preferring the clearly off-topic Self-RAG and
RAPTOR facts over genuinely relevant ones -- diversity is not free past a
point. The exercise fixes `lambda_mult=0.5` and sweeps `fetch_k` instead
(4, 5, 9), showing MMR cannot diversify at all when `fetch_k` equals `k`
(there is no pool to pick a different document from) and needs a
meaningfully wider candidate pool before its selection differs from plain
similarity search.
"""

import sys
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import maximal_marginal_relevance


# ---------------------------------------------------------------------------
# Day 5/18/25/26/27/28/43/44-style TF-IDF embeddings -- rebuilt standalone
# here, same contract every prior day's dense retriever has used.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """A free, local, offline Embeddings backend using scikit-learn's TF-IDF.

    Stands in for a real neural embedding model so every demo below needs
    no API key and no network call at all.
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
# Demo 1: hand-verified toy vectors -- no vector store, no corpus, purely to
# make the MMR formula's mechanics auditable before trusting it on real
# retrieval output in Demo 2.
# ---------------------------------------------------------------------------
def _unit_vector(degrees: float) -> np.ndarray:
    """A unit 2D vector at the given angle, so cosine similarity between
    any two of today's toy vectors is just cos(angle difference) -- exact,
    hand-checkable arithmetic."""
    radians = np.radians(degrees)
    return np.array([np.cos(radians), np.sin(radians)])


def run_formula_demo() -> None:
    print("=== Demo 1: Maximal Marginal Relevance, verified by hand ===")
    # Query sits at 0 degrees. A (8 degrees) is the single most relevant
    # candidate. B (12 degrees) is a near-duplicate of A (only 4 degrees
    # apart) -- slightly less relevant than A, but almost entirely
    # redundant with it. C (-20 degrees) is less relevant than B by raw
    # query similarity, but meaningfully less redundant with A (28 degrees
    # apart). D (55 degrees) is the least relevant of all, but the most
    # different from A (47 degrees apart) -- true novelty, not just a
    # slightly worse rephrasing.
    query = _unit_vector(0)
    candidates = {
        "A": _unit_vector(8),
        "B": _unit_vector(12),
        "C": _unit_vector(-20),
        "D": _unit_vector(55),
    }
    names = list(candidates.keys())
    embedding_list = [candidates[name] for name in names]

    def picks(lambda_mult: float) -> List[str]:
        idxs = maximal_marginal_relevance(
            query, embedding_list, lambda_mult=lambda_mult, k=2
        )
        return [names[i] for i in idxs]

    pure_relevance = picks(1.0)
    balanced = picks(0.5)
    diversity_leaning = picks(0.2)

    print(f"  Candidates by angle from query: {{'A': 8, 'B': 12, 'C': -20, 'D': 55}} degrees")
    print(f"  lambda_mult=1.0 (pure relevance): {pure_relevance}")
    print(f"  lambda_mult=0.5 (balanced):       {balanced}")
    print(f"  lambda_mult=0.2 (diversity-leaning): {diversity_leaning}")

    # lambda_mult=1.0 must reduce exactly to plain top-k by query similarity:
    # A (8 deg, closest) then B (12 deg, second closest) -- the "redundancy"
    # term is multiplied by (1 - 1.0) = 0, so it cannot change anything.
    assert pure_relevance == ["A", "B"], (
        "lambda_mult=1.0 should collapse to plain top-k by query similarity"
    )
    # lambda_mult=0.5 should already prefer C over B for the second pick:
    # B is almost entirely redundant with A (4 degrees apart) despite being
    # slightly more query-relevant than C, while C is far enough from A
    # (28 degrees) that its lower redundancy outweighs its lower relevance.
    assert balanced == ["A", "C"], (
        "lambda_mult=0.5 should trade B's higher relevance for C's lower "
        "redundancy with the already-picked A"
    )
    # lambda_mult=0.2 should go further still and prefer D -- the least
    # query-relevant candidate of all, but also the most different from A,
    # once redundancy is weighted four times as heavily as relevance.
    assert diversity_leaning == ["A", "D"], (
        "lambda_mult=0.2 should favor D's near-total non-redundancy with A "
        "over B and C's higher but still partly-redundant relevance"
    )
    print(
        "  -> confirmed: raising the redundancy penalty's weight (lowering "
        "lambda_mult) changes which document wins the second slot -- from "
        "B (highest raw relevance, but 96% the same document as A) to C "
        "to D (lowest raw relevance, but the most genuinely different "
        "document available) -- with no change to the candidate pool "
        "itself, only to how relevance is traded off against redundancy."
    )


# ---------------------------------------------------------------------------
# A 9-fact knowledge base: four deliberate near-paraphrases of Day 26's
# hybrid-search fact (standing in for a corpus that restates one answer
# several times), three genuinely distinct "combine multiple retrieval
# results" techniques from Days 27/28/44, and two clearly off-topic facts
# from Days 39/43 -- the same "index the project's own learning days" trick
# Days 43/44 used for their own corpora.
# ---------------------------------------------------------------------------
KNOWLEDGE_BASE: Dict[str, str] = {
    "kb-hybrid-a": (
        "EnsembleRetriever combines BM25 sparse retrieval scores with "
        "dense vector retrieval scores using a configurable weighted "
        "combination, so keyword matches and semantic matches both "
        "combine into one ranked result."
    ),
    "kb-hybrid-b": (
        "Hybrid search combines dense vector retrieval scores with BM25 "
        "sparse retrieval scores through EnsembleRetriever, using a "
        "configurable weighted combination so semantic matches and "
        "keyword matches both combine into one ranked result."
    ),
    "kb-hybrid-c": (
        "EnsembleRetriever combines sparse BM25 retrieval scores and "
        "dense vector retrieval scores with a configurable weighted "
        "combination, letting keyword matches combine with semantic "
        "matches into one ranked result."
    ),
    "kb-hybrid-d": (
        "A weighted combination of BM25 sparse retrieval scores and dense "
        "vector retrieval scores, inside EnsembleRetriever, combines "
        "keyword matches with semantic matches into one ranked result -- "
        "this is hybrid search."
    ),
    "kb-rerank": (
        "A CrossEncoderReranker combines the query and each retrieved "
        "document together through one joint encoding pass, re-scoring "
        "and reordering the initial retrieval's ranked result."
    ),
    "kb-multiquery": (
        "MultiQueryRetriever combines several LLM-generated query "
        "rephrasings' retrieval results into one deduplicated ranked "
        "result, a union rather than a weighted combination."
    ),
    "kb-ragfusion": (
        "RAG-Fusion combines several query-variant retrieval results into "
        "one ranked result using Reciprocal Rank Fusion, summing "
        "reciprocal-rank scores instead of a weighted combination."
    ),
    "kb-selfrag": (
        "Self-RAG grades the generation itself for hallucination and "
        "answer relevance, looping a LangGraph graph back to regenerate "
        "when either grade fails."
    ),
    "kb-raptor": (
        "RAPTOR clusters leaf chunks by similarity and recursively "
        "summarizes each cluster into a higher-level node, embedding "
        "every level into one shared vector index."
    ),
}

# Which genuine technique each doc_id belongs to -- the four hybrid
# paraphrases all collapse to one topic (they are the *same* fact,
# reworded), while every other doc_id is its own distinct topic.
TOPIC_OF: Dict[str, str] = {
    "kb-hybrid-a": "hybrid",
    "kb-hybrid-b": "hybrid",
    "kb-hybrid-c": "hybrid",
    "kb-hybrid-d": "hybrid",
    "kb-rerank": "rerank",
    "kb-multiquery": "multiquery",
    "kb-ragfusion": "ragfusion",
    "kb-selfrag": "selfrag",
    "kb-raptor": "raptor",
}
# The techniques that are genuinely about today's query (combining
# multiple retrieval results into one ranking); Self-RAG and RAPTOR are
# real techniques from this project but are not about that at all.
ON_TOPIC_TECHNIQUES = {"hybrid", "rerank", "multiquery", "ragfusion"}

MMR_QUERY = (
    "Which retrieval techniques combine scores from several retrieval "
    "results into one ranked result?"
)


def build_documents() -> List[Document]:
    return [
        Document(page_content=text, metadata={"doc_id": doc_id})
        for doc_id, text in KNOWLEDGE_BASE.items()
    ]


def build_vectorstore(docs: List[Document]) -> FAISS:
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    return FAISS.from_documents(docs, embeddings)


def doc_ids(docs: List[Document]) -> List[str]:
    return [d.metadata["doc_id"] for d in docs]


# ---------------------------------------------------------------------------
# Demo 2: plain similarity search vs. MMR on the real 9-fact corpus,
# k=4 -- enough slots to cover all four genuinely distinct "combine
# retrieval results" techniques, if the selection rule is not wasting slots
# on redundant hybrid-search paraphrases.
# ---------------------------------------------------------------------------
def run_redundancy_demo(vectorstore: FAISS) -> None:
    print("\n=== Demo 2: plain similarity search vs. MMR, k=4 ===")
    print(f"  Question: {MMR_QUERY!r}")

    plain_top4 = doc_ids(vectorstore.similarity_search(MMR_QUERY, k=4))
    print(f"\n  Plain similarity_search top-4: {plain_top4}")
    plain_topics = [TOPIC_OF[i] for i in plain_top4]
    print(f"  -> topics covered: {plain_topics} ({len(set(plain_topics))} unique)")

    mmr_top4 = doc_ids(
        vectorstore.max_marginal_relevance_search(
            MMR_QUERY, k=4, fetch_k=9, lambda_mult=0.5
        )
    )
    print(f"\n  max_marginal_relevance_search top-4 (lambda_mult=0.5): {mmr_top4}")
    mmr_topics = [TOPIC_OF[i] for i in mmr_top4]
    print(f"  -> topics covered: {mmr_topics} ({len(set(mmr_topics))} unique)")

    plain_hybrid_count = sum(1 for t in plain_topics if t == "hybrid")
    mmr_hybrid_count = sum(1 for t in mmr_topics if t == "hybrid")
    assert plain_hybrid_count >= 3, (
        "expected plain similarity search to waste most of its k=4 budget "
        "on near-duplicate hybrid-search paraphrases"
    )
    assert mmr_hybrid_count == 1, (
        "expected MMR to keep exactly one hybrid-search representative, "
        "freeing the remaining slots for genuinely different techniques"
    )
    assert set(mmr_topics) == ON_TOPIC_TECHNIQUES, (
        "expected MMR's 4 picks to cover all four distinct on-topic "
        "techniques exactly once each"
    )
    print(
        f"\n  -> confirmed: plain similarity search spent {plain_hybrid_count}/4 "
        f"slots on paraphrases of the *same* hybrid-search fact, covering "
        f"only {len(set(plain_topics))} distinct technique(s); MMR spent "
        f"exactly 1 slot on that fact and used the other 3 to cover "
        f"reranking, multi-query retrieval, and RAG-Fusion as well -- all "
        f"4 of this project's 'combine multiple retrieval results' "
        f"techniques, in the same k=4 budget."
    )


# ---------------------------------------------------------------------------
# Demo 3: sweep lambda_mult and measure on-topic technique coverage
# directly, showing coverage peaks at the recommended default (0.5) rather
# than simply increasing as lambda_mult falls toward 0 -- past a point,
# novelty-chasing starts preferring genuinely off-topic facts (Self-RAG,
# RAPTOR) over the remaining on-topic techniques.
# ---------------------------------------------------------------------------
def run_lambda_sweep_demo(vectorstore: FAISS) -> None:
    print("\n=== Demo 3: lambda_mult sweep, same query, k=4, fetch_k=9 ===")
    lambda_values = [1.0, 0.8, 0.5, 0.3, 0.2]
    on_topic_coverage: Dict[float, int] = {}

    for lambda_mult in lambda_values:
        results = doc_ids(
            vectorstore.max_marginal_relevance_search(
                MMR_QUERY, k=4, fetch_k=9, lambda_mult=lambda_mult
            )
        )
        topics = [TOPIC_OF[doc_id] for doc_id in results]
        on_topic = [t for t in topics if t in ON_TOPIC_TECHNIQUES]
        off_topic = [t for t in topics if t not in ON_TOPIC_TECHNIQUES]
        on_topic_coverage[lambda_mult] = len(set(on_topic))
        print(
            f"  lambda_mult={lambda_mult}: {results} "
            f"-> {len(set(on_topic))} unique on-topic technique(s)"
            + (f", off-topic intrusions: {off_topic}" if off_topic else "")
        )

    assert on_topic_coverage[0.5] == 4, (
        "expected the recommended default to cover all 4 on-topic "
        "techniques"
    )
    assert on_topic_coverage[0.5] >= on_topic_coverage[1.0], (
        "expected some diversity weighting to beat pure relevance's "
        "redundant picks"
    )
    assert on_topic_coverage[0.2] < on_topic_coverage[0.5], (
        "expected the lowest lambda_mult tested to chase novelty past the "
        "point of staying on-topic, covering fewer genuine techniques than "
        "the balanced default despite -- or rather because of -- weighting "
        "diversity even more heavily"
    )
    print(
        "\n  -> confirmed: on-topic coverage rises from lambda_mult=1.0 "
        "(redundant hybrid paraphrases) up to a peak of all 4 techniques "
        "at lambda_mult=0.5, then *falls* at lambda_mult<=0.3 as the "
        "redundancy penalty starts outweighing relevance by enough that "
        "genuinely off-topic facts (Self-RAG, RAPTOR) look more 'novel' "
        "than the remaining on-topic techniques and get picked instead. "
        "Diversity for its own sake is not free past a point -- lambda_mult "
        "is a genuine trade-off dial, not a dial where lower is always "
        "better, which is exactly why 0.5 is LangChain's recommended "
        "starting default rather than 0.0."
    )


# ---------------------------------------------------------------------------
# Exercise: fetch_k's real effect -- MMR can only diversify within whatever
# candidate pool fetch_k hands it, so fetch_k too close to k starves it of
# anything to diversify with, no matter how low lambda_mult is set.
# ---------------------------------------------------------------------------
def exercise_fetch_k_effect(vectorstore: FAISS) -> None:
    print("\n=== Exercise: fetch_k's effect, lambda_mult fixed at 0.5 ===")
    fetch_k_values = [4, 5, 9]
    unique_topic_counts: Dict[int, int] = {}

    for fetch_k in fetch_k_values:
        results = doc_ids(
            vectorstore.max_marginal_relevance_search(
                MMR_QUERY, k=4, fetch_k=fetch_k, lambda_mult=0.5
            )
        )
        topics = [TOPIC_OF[doc_id] for doc_id in results]
        unique_topic_counts[fetch_k] = len(set(topics))
        print(
            f"  fetch_k={fetch_k} (pool size {fetch_k}, selecting 4): "
            f"{results} -> {len(set(topics))} unique topic(s)"
        )

    assert unique_topic_counts[4] < unique_topic_counts[9], (
        "expected fetch_k=k to starve MMR of any pool to diversify within, "
        "covering fewer unique topics than a meaningfully wider fetch_k"
    )
    assert unique_topic_counts[9] >= unique_topic_counts[5] >= unique_topic_counts[4], (
        "expected unique topic coverage to be non-decreasing as fetch_k "
        "widens the candidate pool MMR is allowed to choose from"
    )
    print(
        "\n  -> confirmed: at fetch_k=4 (equal to k), MMR's candidate pool "
        "*is* the plain top-4 by similarity, so even lambda_mult=0.5's "
        "redundancy penalty has nothing wider to pick from and can only "
        "reorder the same redundant hybrid paraphrases -- fetch_k=9 (the "
        "whole corpus here) gives it room to actually trade a redundant "
        "pick for a genuinely different document. In production, fetch_k "
        "is usually set to several times k (a common starting point is "
        "fetch_k=4*k) precisely so MMR is never confined to a pool as "
        "narrow as the final selection itself."
    )


def main() -> None:
    run_formula_demo()

    docs = build_documents()
    vectorstore = build_vectorstore(docs)

    run_redundancy_demo(vectorstore)
    run_lambda_sweep_demo(vectorstore)
    exercise_fetch_k_effect(vectorstore)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # top-level guard so the script fails loudly, not silently
        print(f"Unexpected error while running the MMR demo: {exc}")
        sys.exit(1)
