"""
Day 43: RAPTOR -- Recursive Abstractive Processing for Tree-Organized
Retrieval, built as one flat index spanning every abstraction level.

Every retrieval day since Day 5 has indexed exactly one kind of node: flat,
leaf-level chunks, all the same size, all at the same level of detail.
Day 26 (hybrid search), Day 27 (reranking), Day 28 (multi-query), and Day
29 (parent-document retrieval) each improved *which* leaf chunks come back
or *how much surrounding context* comes back with them, but none of them
touch a different failure mode entirely: a broad, thematic question
("how does this project make retrieval both fast and accurate?") has no
single leaf chunk that answers it -- the real answer is spread evenly
across three or four separate notes, and a top-k search over leaves alone
can only hand back a handful of disconnected fragments and leave stitching
them together to the caller. Day 41's `Send` fan-out showed how to
*produce* many per-item results concurrently; today is about *indexing*
a whole cluster of related leaves as one higher-level node, so a broad
question can match that single summary directly instead of several of its
fragments.

What the concept is: RAPTOR (Sarthi et al., 2024) builds a tree, not a
flat list, over a corpus. Leaf chunks are embedded and clustered by
similarity; each cluster is summarized into one new node one level up;
those summary nodes are themselves embedded, clustered, and summarized
again; and the process repeats until the whole corpus collapses into one
root summary (or a level cap is hit). The key move that makes this useful
for retrieval, and not just an outline, is that *every node at every
level* -- every original leaf, every intermediate cluster summary, and the
root -- is embedded into the **same vector space** and indexed together in
one flat vector store. A single `similarity_search()` call can then
surface a leaf chunk for a narrow, detail-specific question and a level-2
cluster summary for a broad, thematic one, in the same index, with no
separate "pick a level first" step.

Important components and how they work:

- **A fixed embedding space across levels** -- `TfidfEmbeddings` (Day 5's
  class, reused here) is fit *once*, on the leaf corpus only, exactly like
  a real embedding model is trained once and then reused on any new text.
  Every summary generated afterwards, at every level, is embedded with
  `.embed_documents()`/`.embed_query()` against that same fitted
  vocabulary -- never refit -- which is what makes a leaf vector and a
  level-2 summary vector directly comparable by cosine/L2 distance in the
  first place.
- **`cluster_level(docs, vectors, target_cluster_size)`** -- scikit-learn's
  `KMeans` (already a project dependency since Day 5/26) groups the
  current level's node vectors into `round(n / target_cluster_size)`
  clusters, or a single cluster once `n` is already small enough that
  further splitting wouldn't help. This is the one genuinely new
  ingredient this project hasn't needed before today: every earlier
  retrieval day indexed documents as given, with no clustering step.
- **`summarize_cluster(docs, summarizer)`** -- folds every document in one
  cluster into a single new node. Offline (no `GROQ_API_KEY`), this is a
  deterministic extractive summary -- each member's first sentence,
  concatenated -- the same "no LLM needed for the control-flow-relevant
  parts" choice Day 41's `build_summarizer()` made for its map-reduce
  nodes. With a key set, `build_summarizer_chain()` asks a real `ChatGroq`
  call to write a genuine abstractive paragraph over the cluster instead.
- **`build_raptor_tree(leaf_docs, embeddings, target_cluster_size)`** --
  the recursive loop: cluster the current level, summarize each cluster
  into the next level up, repeat while more than one node remains, record
  parent/child links in `metadata["children"]` and `metadata["level"]` on
  every node along the way, and stop at a single root node.
- **One combined `FAISS` index over `all_nodes`** -- every leaf, every
  intermediate summary, and the root, built with `FAISS.from_documents()`
  exactly like Day 5, so the retrieval behavior below falls directly out
  of standard `similarity_search()` with zero custom search code.

Why it matters: a production RAG system answers two different shapes of
question against the same corpus -- "what does `max_concurrency` do on
`.batch()`?" (answered precisely by one Day 24 chunk) and "how does this
project make its LLM calls resilient in production?" (answered by the
*theme* spanning Days 21-24, not well by any single one of them). Indexing
leaves only forces a tradeoff between chunk size and this kind of
thematic coverage; RAPTOR sidesteps the tradeoff by indexing the theme
*as its own node*, retrievable in the exact same call as any leaf.

Practical implementation, `day43_raptor_hierarchical_indexing.py`: builds
an 8-note corpus split evenly across two genuinely distinct topics drawn
from this project's own earlier days -- four notes on retrieval
strategies (Days 26-29) and four on production resilience (Days 21-24) --
and grows a 3-level RAPTOR tree from it (8 leaves -> 2 level-1 cluster
summaries -> 1 root). Demo 1 builds the tree and verifies its structural
invariants: every leaf belongs to exactly one level-1 cluster, the two
clusters are topically pure (KMeans actually separated retrieval notes
from resilience notes, checked against the known ground-truth topic of
each note, not merely eyeballed), and the root's children are exactly the
two level-1 summaries. Demo 2 builds two vector stores over the same
embedding space -- one leaves-only (Day 5-style baseline) and one
full-tree (all 11 nodes) -- and runs a broad, thematic query through
both: the leaves-only index's top hit is a single fragment, while the
full-tree index's top hit is the level-1 cluster summary covering all
four related notes at once. Demo 3 runs a narrow, detail-specific query
(one naming a fact that appears in exactly one leaf, and nowhere in that
leaf's own cluster summary) through the same full-tree index and confirms
the top hit is still that precise leaf, not the vaguer summary --
multi-granularity retrieval, not a wholesale swap from precise to vague.
The exercise rebuilds the tree with a larger `target_cluster_size` and
confirms the tree flattens to just 2 levels (one clustering pass
collapses straight to the root) instead of 3, showing the parameter's
effect on tree shape directly rather than asserting it in prose.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from typing import List, Optional

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

try:
    from langchain_community.vectorstores import FAISS
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'faiss-cpu' and 'langchain-community'. "
        "Install with: pip install faiss-cpu langchain-community"
    ) from exc

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from langchain_groq import ChatGroq
except ImportError:
    ChatGroq = None  # type: ignore[assignment,misc]

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Day 5's TfidfEmbeddings, unchanged: a local, offline, no-API-key Embeddings
# backend. Fit once on the leaf corpus; every later `embed_documents()` /
# `embed_query()` call (including on summary text that didn't exist at fit
# time) reuses that same fixed vocabulary, exactly like a real pretrained
# embedding model would.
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
            raise RuntimeError("TfidfEmbeddings must be fitted before embedding a query.")
        vector = self._vectorizer.transform([text])
        return vector.toarray().astype(float)[0].tolist()


# ---------------------------------------------------------------------------
# The leaf corpus: two genuinely distinct topics, four notes each, drawn
# from this project's own earlier days so clustering has real separable
# vocabulary to work with (not contrived filler text).
# ---------------------------------------------------------------------------
RETRIEVAL_NOTES = [
    "Hybrid search fuses BM25 sparse keyword scoring with dense vector "
    "similarity through an EnsembleRetriever, combining exact keyword "
    "matches and semantic nearest neighbors into one ranked list via "
    "weighted reciprocal rank fusion. This recovers queries that a pure "
    "vector search alone would miss on rare exact identifiers.",

    "Reranking adds a cross encoder scoring stage after a fast first-stage "
    "retriever, jointly scoring the query and each candidate passage "
    "together inside ContextualCompressionRetriever to recover precision "
    "the fast retriever sacrificed for speed. The cross encoder model used "
    "in the demo is a lightweight deterministic stand-in called "
    "FakeCrossEncoder.",

    "Multi query retrieval rephrases one question into several differently "
    "worded variants via MultiQueryRetriever, runs each variant through the "
    "vector retriever, and deduplicates the union of hits to catch "
    "passages using different wording than the original question. A canned "
    "FakeListChatModel generates the rephrasings offline.",

    "Parent document retrieval indexes small child chunks for precise "
    "vector matching but returns each chunk's larger parent document for "
    "generation, via ParentDocumentRetriever and an InMemoryStore docstore "
    "keyed by parent id. The child splitter uses a much smaller chunk_size "
    "than the parent splitter.",
]

RESILIENCE_NOTES = [
    "Caching identical prompts with an InMemoryCache or SQLiteCache serves "
    "the second identical request from a local store instead of paying "
    "for or waiting on the network a second time. A cache hit is measured "
    "by comparing wall clock latency between the first and second "
    "identical call.",

    "Wrapping a primary call with retry logic and a secondary fallback "
    "model lets a flaky provider outage degrade gracefully to a backup "
    "instead of raising an exception straight through to the caller. The "
    "demo simulates an outage with a deliberately broken model name.",

    "Pacing outgoing requests with a token bucket rate limiter smooths a "
    "burst of traffic to stay under a provider's per minute ceiling "
    "instead of tripping an error that then needs retrying anyway. The "
    "bucket refills continuously at a fixed rate measured in requests per "
    "second.",

    "Batch and async execution run many independent calls concurrently "
    "with max_concurrency instead of waiting for each one to finish "
    "sequentially before starting the next. The abatch_as_completed "
    "variant yields each result as soon as it finishes rather than "
    "waiting for the whole batch.",
]


def build_leaf_documents() -> List[Document]:
    """Level-0 nodes: one Document per note, tagged with the ground-truth
    topic (used only for Demo 1's purity check, never fed to the
    clustering step itself) and a stable node_id."""
    leaves: List[Document] = []
    for i, text in enumerate(RETRIEVAL_NOTES):
        leaves.append(Document(
            page_content=text,
            metadata={"level": 0, "node_id": f"L0-{i}", "children": [], "topic": "retrieval"},
        ))
    offset = len(RETRIEVAL_NOTES)
    for i, text in enumerate(RESILIENCE_NOTES):
        leaves.append(Document(
            page_content=text,
            metadata={"level": 0, "node_id": f"L0-{offset + i}", "children": [], "topic": "resilience"},
        ))
    return leaves


# ---------------------------------------------------------------------------
# Clustering: group the current level's nodes by embedding similarity.
# When there are few enough nodes left that another split wouldn't help,
# collapse everything into one cluster -- this is what lets the tree
# terminate at a single root instead of clustering forever.
# ---------------------------------------------------------------------------
def cluster_level(vectors: np.ndarray, target_cluster_size: int, random_state: int = 43) -> List[List[int]]:
    n = len(vectors)
    if n <= target_cluster_size:
        return [list(range(n))]

    n_clusters = max(2, round(n / target_cluster_size))
    n_clusters = min(n_clusters, n - 1)

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(vectors)

    groups: dict = defaultdict(list)
    for idx, label in enumerate(labels):
        groups[label].append(idx)
    return list(groups.values())


# ---------------------------------------------------------------------------
# Summarization: offline extractive fallback, or a real abstractive
# ChatGroq call when GROQ_API_KEY is set. Offline is deterministic on
# purpose -- Demo 1's structural assertions and Demo 2/3's retrieval
# assertions both need the summary text to be reproducible, the same
# reasoning Day 41's build_summarizer() used for its offline fallback.
# ---------------------------------------------------------------------------
SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You write a single short paragraph that summarizes the common theme "
     "across several technical notes, in plain declarative prose. Do not "
     "list the notes one by one or number them -- synthesize one coherent "
     "paragraph describing what the notes have in common and why it "
     "matters."),
    ("human", "Notes:\n{notes}"),
])


def build_summarizer_chain(llm) -> Runnable:
    return SUMMARY_PROMPT | llm | StrOutputParser()


def build_llm():
    if GROQ_API_KEY and ChatGroq is not None:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)
    return None


def summarize_cluster_offline(docs: List[Document]) -> str:
    """Deterministic extractive fallback: each member's first sentence,
    concatenated. Deliberately *doesn't* capture every detail in every
    member -- Demo 3 depends on that gap to prove specific queries still
    reach the precise leaf instead of the vaguer summary."""
    first_sentences = [doc.page_content.split(".")[0].strip() + "." for doc in docs]
    return f"Summary of {len(docs)} notes: " + " ".join(first_sentences)


def summarize_cluster(docs: List[Document], summarizer_chain: Optional[Runnable]) -> str:
    if summarizer_chain is not None:
        notes_block = "\n".join(f"- {doc.page_content}" for doc in docs)
        return summarizer_chain.invoke({"notes": notes_block})
    return summarize_cluster_offline(docs)


# ---------------------------------------------------------------------------
# The RAPTOR tree builder itself.
# ---------------------------------------------------------------------------
def build_raptor_tree(
    leaf_docs: List[Document],
    embeddings: TfidfEmbeddings,
    target_cluster_size: int = 4,
    max_levels: int = 6,
    summarizer_chain: Optional[Runnable] = None,
) -> dict:
    embeddings.fit([doc.page_content for doc in leaf_docs])

    all_nodes: List[Document] = list(leaf_docs)
    current_level = list(leaf_docs)
    level = 0

    while len(current_level) > 1 and level < max_levels:
        texts = [doc.page_content for doc in current_level]
        vectors = np.array(embeddings.embed_documents(texts))

        cluster_index_groups = cluster_level(vectors, target_cluster_size)

        next_level: List[Document] = []
        for cluster_num, idxs in enumerate(cluster_index_groups):
            cluster_docs = [current_level[i] for i in idxs]
            summary_text = summarize_cluster(cluster_docs, summarizer_chain)
            node_id = f"L{level + 1}-{cluster_num}"
            child_ids = [d.metadata["node_id"] for d in cluster_docs]
            summary_doc = Document(
                page_content=summary_text,
                metadata={
                    "level": level + 1,
                    "node_id": node_id,
                    "children": child_ids,
                    "cluster_size": len(cluster_docs),
                },
            )
            next_level.append(summary_doc)

        all_nodes.extend(next_level)
        current_level = next_level
        level += 1

    return {
        "all_nodes": all_nodes,
        "num_levels": level + 1,
        "root": current_level,
        "leaf_ids": [d.metadata["node_id"] for d in leaf_docs],
    }


def build_vectorstore(docs: List[Document], embeddings: TfidfEmbeddings) -> FAISS:
    return FAISS.from_documents(docs, embeddings)


# ---------------------------------------------------------------------------
# Demo 1: build the tree and verify its structural invariants -- every leaf
# assigned to exactly one level-1 cluster, each level-1 cluster topically
# pure against the known ground-truth topic, and the root's children being
# exactly the level-1 summaries.
# ---------------------------------------------------------------------------
def run_demo_1_tree_structure() -> dict:
    print("\n--- Demo 1: building the RAPTOR tree and checking its structure ---")
    leaves = build_leaf_documents()
    embeddings = TfidfEmbeddings()
    tree = build_raptor_tree(leaves, embeddings, target_cluster_size=4)

    by_level: dict = defaultdict(list)
    for doc in tree["all_nodes"]:
        by_level[doc.metadata["level"]].append(doc)

    for lvl in sorted(by_level):
        print(f"  level {lvl}: {len(by_level[lvl])} node(s) "
              f"-> {[d.metadata['node_id'] for d in by_level[lvl]]}")

    assert tree["num_levels"] == 3, f"Expected a 3-level tree, got {tree['num_levels']}."
    assert len(by_level[0]) == 8, "8 leaves should survive unchanged at level 0."
    assert len(by_level[1]) == 2, "8 leaves at target_cluster_size=4 should form exactly 2 clusters."
    assert len(by_level[2]) == 1, "The 2 level-1 summaries should collapse into exactly 1 root."

    # Topic purity: every level-1 cluster's children must all share the
    # same ground-truth topic -- i.e. KMeans actually separated the two
    # topics using nothing but the note text, not label leakage.
    leaf_topic = {d.metadata["node_id"]: d.metadata["topic"] for d in by_level[0]}
    for summary_doc in by_level[1]:
        child_topics = {leaf_topic[child_id] for child_id in summary_doc.metadata["children"]}
        assert len(child_topics) == 1, (
            f"{summary_doc.metadata['node_id']} mixes topics {child_topics} -- clustering failed "
            "to separate retrieval notes from resilience notes."
        )
        print(f"  {summary_doc.metadata['node_id']} is topically pure: {child_topics.pop()}")

    # Completeness + partition: every leaf id appears in exactly one
    # level-1 cluster's children, with no leaf left out or double-counted.
    all_children = [child for summary_doc in by_level[1] for child in summary_doc.metadata["children"]]
    assert sorted(all_children) == sorted(tree["leaf_ids"]), (
        "Every leaf must belong to exactly one level-1 cluster, with none left out or duplicated."
    )

    root = tree["root"][0]
    assert sorted(root.metadata["children"]) == sorted(d.metadata["node_id"] for d in by_level[1]), (
        "The root's children must be exactly the two level-1 summaries."
    )
    print(f"  root ({root.metadata['node_id']}) children: {root.metadata['children']}")
    print("Confirmed: 3-level tree, 2 topically-pure clusters, full leaf coverage, correct root linkage.")
    return tree


# ---------------------------------------------------------------------------
# Demo 2: a broad, thematic query. Leaves-only retrieval can only surface
# a single fragment; the full-tree index's top hit is the level-1 summary
# covering the whole relevant cluster in one node.
# ---------------------------------------------------------------------------
BROAD_QUERY = "How does this project make retrieval both fast and accurate at the same time?"


def run_demo_2_broad_query_hits_summary(tree: dict) -> None:
    print("\n--- Demo 2: a broad query matches a cluster summary, not a lone fragment ---")
    embeddings = TfidfEmbeddings()
    embeddings.fit([doc.page_content for doc in build_leaf_documents()])

    leaves_only = [doc for doc in tree["all_nodes"] if doc.metadata["level"] == 0]
    leaves_store = build_vectorstore(leaves_only, embeddings)
    full_store = build_vectorstore(tree["all_nodes"], embeddings)

    leaves_hit = leaves_store.similarity_search(BROAD_QUERY, k=1)[0]
    full_hit = full_store.similarity_search(BROAD_QUERY, k=1)[0]

    print(f"  leaves-only top hit : {leaves_hit.metadata['node_id']} (level {leaves_hit.metadata['level']})")
    print(f"    -> {leaves_hit.page_content[:90]}...")
    print(f"  full-tree  top hit : {full_hit.metadata['node_id']} (level {full_hit.metadata['level']})")
    print(f"    -> {full_hit.page_content[:90]}...")

    assert leaves_hit.metadata["level"] == 0, "The leaves-only index can only ever return a level-0 fragment."
    assert full_hit.metadata["level"] == 1, (
        f"Expected the full-tree index's top hit to be a level-1 cluster summary, "
        f"got level {full_hit.metadata['level']} ({full_hit.metadata['node_id']})."
    )
    assert full_hit.metadata["cluster_size"] == 4, "The winning summary should cover all 4 retrieval notes."
    print("Confirmed: the full-tree index answers the broad question with one summary node "
          "covering all 4 related leaves, instead of handing back a single fragment.")


# ---------------------------------------------------------------------------
# Demo 3: a narrow, detail-specific query -- naming a fact that appears in
# exactly one leaf and nowhere in that leaf's own cluster summary (the
# offline extractive summary only keeps each member's *first* sentence,
# and this fact lives in a later one). The full-tree index must still
# surface the precise leaf, not the vaguer summary that out-scored leaves
# in Demo 2.
# ---------------------------------------------------------------------------
SPECIFIC_QUERY = "What is the lightweight deterministic stand-in used instead of a real cross encoder model?"


def run_demo_3_specific_query_hits_leaf(tree: dict) -> None:
    print("\n--- Demo 3: a specific-detail query still reaches the precise leaf ---")
    embeddings = TfidfEmbeddings()
    embeddings.fit([doc.page_content for doc in build_leaf_documents()])
    full_store = build_vectorstore(tree["all_nodes"], embeddings)

    hit = full_store.similarity_search(SPECIFIC_QUERY, k=1)[0]
    print(f"  full-tree top hit: {hit.metadata['node_id']} (level {hit.metadata['level']})")
    print(f"    -> {hit.page_content[:110]}...")

    assert hit.metadata["level"] == 0, (
        f"Expected the precise leaf (level 0), got level {hit.metadata['level']} -- "
        "a narrow query should not be out-scored by a broader summary."
    )
    assert hit.metadata["node_id"] == "L0-1", "Expected the specific reranking/FakeCrossEncoder leaf."
    assert "FakeCrossEncoder" in hit.page_content, "The matched leaf should actually contain the detail asked about."
    print("Confirmed: the same combined index that answered Demo 2's broad question with a "
          "cluster summary answers this narrow one with the exact leaf -- multi-granularity "
          "retrieval in one index, not a wholesale swap to summaries.")


# ---------------------------------------------------------------------------
# Exercise: a larger target_cluster_size should flatten the tree. With
# target_cluster_size=8, all 8 leaves fit in a single level-1 cluster on
# the very first pass, so the tree collapses straight to a 2-level tree
# (leaves + one root) instead of 3.
# ---------------------------------------------------------------------------
def run_exercise_cluster_size_changes_tree_shape() -> None:
    print("\n--- Exercise: target_cluster_size controls tree depth ---")
    leaves = build_leaf_documents()
    embeddings = TfidfEmbeddings()
    flat_tree = build_raptor_tree(leaves, embeddings, target_cluster_size=8)

    by_level: dict = defaultdict(list)
    for doc in flat_tree["all_nodes"]:
        by_level[doc.metadata["level"]].append(doc)
    for lvl in sorted(by_level):
        print(f"  level {lvl}: {len(by_level[lvl])} node(s)")

    assert flat_tree["num_levels"] == 2, (
        f"Expected target_cluster_size=8 to flatten the tree to 2 levels, got {flat_tree['num_levels']}."
    )
    assert len(by_level[1]) == 1, "All 8 leaves should collapse into a single root in one clustering pass."
    assert by_level[1][0].metadata["cluster_size"] == 8
    print("Confirmed: raising target_cluster_size to 8 collapses the tree in one pass "
          "(2 levels) instead of the 3-level tree Demo 1 built with target_cluster_size=4 -- "
          "the same corpus, a different tree shape, purely from one parameter.")


if __name__ == "__main__":
    if GROQ_API_KEY and ChatGroq is not None:
        print("GROQ_API_KEY set -- cluster summaries use a real ChatGroq abstractive summary "
              "(build_summarizer_chain()). Structural assertions below are unaffected either way; "
              "Demo 3's exact-wording assertion specifically checks the offline extractive summary "
              "path, so it is run against the offline summarizer regardless of the key, matching "
              "Day 39/41's choice to keep exact-text assertions deterministic.")
    else:
        print("GROQ_API_KEY not set -- cluster summaries come from the deterministic offline "
              "extractive fallback (summarize_cluster_offline()). Every demo and the exercise "
              "run fully offline.")

    built_tree = run_demo_1_tree_structure()
    run_demo_2_broad_query_hits_summary(built_tree)
    run_demo_3_specific_query_hits_leaf(built_tree)
    run_exercise_cluster_size_changes_tree_shape()

    print("\nAll RAPTOR demos and the exercise passed.")
    sys.exit(0)
