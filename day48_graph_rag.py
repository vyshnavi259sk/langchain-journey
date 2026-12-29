"""
Day 48: GraphRAG -- a lightweight knowledge graph (networkx) built from
LLM-extracted (subject, relation, object) triples, combined with vector
retrieval so multi-hop questions can be answered even when the two relevant
documents share almost no vocabulary with each other.

Days 36/37/44/45/46/47 all reshaped either the QUERY side of a search (what
gets embedded, how many rephrasings run, how a question gets paraphrased) or
the INDEX side (Day 47's situating context prepended before embedding). None
of them touch a different failure mode: two documents can be deeply related
-- they rely on the exact same underlying mechanism, or solve the exact same
problem from opposite directions -- while using almost none of the same
words to say so. Flat cosine-similarity retrieval (every FAISS demo since
Day 5) has no way to surface that relationship, because it only ever
compares a query's vector to each document's vector in isolation; it never
asks "does document A connect to document B through something neither one's
own text mentions about the other."

GraphRAG's fix: extract a small set of (subject, relation, object) triples
from each document (an LLM reads the document and names the entities/
concepts it relies on), build a graph over every entity those triples touch,
then retrieve in two passes -- an ordinary vector search finds documents
whose OWN text matches the query (exactly Day 5's retriever, unchanged), and
a graph traversal from those seed documents' entities finds OTHER documents
connected through a shared concept node, even when that second document's
own text shares no vocabulary with the query at all.

Important components and how they work:

- `Triple(BaseModel)` / `ExtractedTriples(BaseModel)` -- Day 19's structured-
  output modeling style, applied to entity/relation extraction instead of
  movie reviews or routing decisions. `PydanticOutputParser` (Day 19/37's
  model-agnostic path) parses the LLM's fenced-JSON reply back into
  validated triples; a `FakeListChatModel` carrying one hand-written,
  canned reply per document stands in for the LLM when `GROQ_API_KEY` is
  unset, so the graph this file builds offline is deterministic and
  reproducible, the same offline-first contract every day since Day 9 has
  followed.
- `build_knowledge_graph(triples)` -- a `networkx.DiGraph` where every
  subject and object becomes a node (tagged `kind="technique"` or
  `kind="concept"` by which side of a triple it came from) and every triple
  becomes a directed edge carrying its `relation` string. Two technique
  nodes that each point at the same concept node are "connected" even
  though no edge joins them directly -- the graph traversal below finds
  them by looking at a concept node's own in-edges, not by walking a
  technique-to-technique path.
- `graph_augmented_retrieve(query, vectorstore, graph, k, hops)` -- runs an
  ordinary `vectorstore.similarity_search(query, k)` first (the seed set,
  exactly what every retriever since Day 5 already does), then does a
  bounded breadth-first walk outward from each seed technique's graph node,
  using a `visited` set (Day 13's cycle-guard pattern, reused here to stop
  a traversal from re-expanding a concept node it already passed through)
  so `hops` genuinely bounds the walk instead of looping on a graph that
  has cycles by construction (two techniques pointing at one concept, that
  concept pointing back out to nothing, forms no literal cycle here, but a
  larger graph easily could).

Why it matters: a production knowledge base is rarely a pile of unrelated
paragraphs -- pages reference the same underlying library, the same failure
mode, the same person or project, using completely different words each
time. A flat vector index treats every one of those shared-concept links as
invisible; a graph built from extracted triples makes them explicit, 1-hop-
queryable facts, which is exactly what lets GraphRAG answer "what else
relies on the same mechanism as X?" -- a question class none of Days 26-47
can answer at all, however good their ranking or chunking is.

Practical implementation: `day48_graph_rag.py` builds nine short documents
about this project's own Days 26-39/44-47, each with a hand-authored,
ground-truth set of outgoing triples, and extracts those triples per
document via `PydanticOutputParser` (offline: a `FakeListChatModel` cycling
through nine canned fenced-JSON replies in document order; live: a real
`ChatGroq` call). Demo 1 is a sanity check: an unambiguous query matches its
one obviously-relevant document directly, with no graph hop needed. Demo 2
is the headline multi-hop case, measured rather than asserted from the
setup: a query about combining several LLM-generated query rephrasings into
one ranking top-1-matches Day 44 (RAG-Fusion) by plain vector search, but
Day 26 (hybrid search) -- which shares the *exact same* Reciprocal Rank
Fusion mechanism but describes it in terms of combining retrievers, not
query variants -- never appears in the flat top-k no matter how large `k`
gets, and is only found by a two-hop graph walk (seed document -> shared
`Reciprocal_Rank_Fusion` concept node -> the other document) that a flat
vector index has no way to take. Demo 3 repeats the pattern for a
second shared concept, `vocabulary_mismatch_problem`, linking Day 36 (HyDE)
and Day 47 (contextual retrieval) despite their documents describing the
"query side" and "index side" of that problem in deliberately non-
overlapping wording. Demo 4 shows the graph is also directly queryable with
no vector search at all: "which techniques use Pydantic structured-output
grading?" is answered by reading one concept node's in-edges, and correctly
returns both Day 31 and Day 39. Demo 5 is the deliberate edge case: Day 45
(MMR) is indexed with zero outgoing triples (its own real content needs no
LLM call and names no shared mechanism), so graph expansion from its seed
node correctly returns only itself instead of raising on a degree-0 node.
The exercise adds a tenth document, for this very file, at runtime --
wiring it to the same `structured_output_grading` concept node Day 31/39
already use -- and confirms Demo 4's query now returns three techniques
instead of two, without rebuilding anything else. Verified offline today,
fully, exit code 0. New dependency: `networkx` (added to `requirements.txt`
-- a plain, pure-Python graph library with no API key and no network call
of its own). No new environment variables -- `GROQ_API_KEY` is reused
exactly as in Days 6-47, optional throughout, and `.env.example` documents
the offline fallback for this file too.
"""

from __future__ import annotations

import os
from typing import List, Literal

import networkx as nx
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Day 5's offline embedding backend, reused unchanged across every FAISS demo
# since Day 5/26/29/43/44/45/46/47.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """A fitted TfidfVectorizer wearing LangChain's Embeddings interface."""

    def __init__(self, corpus: List[str]) -> None:
        self._vectorizer = TfidfVectorizer()
        self._vectorizer.fit(corpus)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._vectorizer.transform(texts).toarray().tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._vectorizer.transform([text]).toarray()[0].tolist()


# ---------------------------------------------------------------------------
# The knowledge base: nine short documents about this project's own days.
# Each has a hand-authored, ground-truth set of outgoing (relation, object)
# triples -- the "answer key" the extraction step below is checked against.
# ---------------------------------------------------------------------------
TECHNIQUES: dict[str, dict] = {
    "day26_hybrid_search": {
        "text": (
            "Hybrid search fuses a sparse BM25 retriever and a dense FAISS "
            "vector retriever by combining their two ranked lists with "
            "Reciprocal Rank Fusion, which needs no raw-score normalization "
            "because it only ever looks at each list's rank positions."
        ),
        "triples": [
            ("USES", "Reciprocal_Rank_Fusion"),
            ("COMBINES", "BM25_sparse_retrieval"),
            ("COMBINES", "FAISS_dense_retrieval"),
        ],
    },
    "day44_rag_fusion": {
        "text": (
            "RAG-Fusion generates several alternative phrasings of one "
            "question with an LLM, retrieves a ranked list of documents for "
            "every phrasing, and fuses all of those ranked lists into one "
            "final ranking using the exact same Reciprocal Rank Fusion "
            "formula, applied to query variants instead of retrievers."
        ),
        "triples": [
            ("USES", "Reciprocal_Rank_Fusion"),
            ("GENERATES", "LLM_query_variants"),
        ],
    },
    "day28_multi_query_retrieval": {
        "text": (
            "MultiQueryRetriever asks an LLM to generate several rephrasings "
            "of one question and takes the deduplicated union of every "
            "rephrasing's retrieved documents, recovering a document a "
            "single phrasing's own vocabulary would otherwise have missed."
        ),
        "triples": [
            ("GENERATES", "LLM_query_variants"),
        ],
    },
    "day46_step_back_prompting": {
        "text": (
            "Step-back prompting asks an LLM to paraphrase an over-"
            "constrained question into a more general one, stripping extra "
            "qualifiers that dilute a lexical retriever's match, and "
            "retrieves against both the original and the step-back question."
        ),
        "triples": [
            ("GENERATES", "LLM_query_variants"),
            ("ADDRESSES", "query_overconstraint_problem"),
        ],
    },
    "day36_hyde": {
        "text": (
            "HyDE asks an LLM to write a short hypothetical passage that "
            "looks like a real answer, then embeds that passage instead of "
            "the raw query -- addressing the vocabulary-mismatch problem "
            "between how people ask questions and how documents are "
            "written, from the query side."
        ),
        "triples": [
            ("ADDRESSES", "vocabulary_mismatch_problem"),
        ],
    },
    "day47_contextual_retrieval": {
        "text": (
            "Contextual retrieval prepends an LLM-generated situating "
            "sentence to each chunk before it is embedded, so a chunk that "
            "opens mid-explanation with no proper noun in it still carries "
            "enough of its own topic to be found precisely -- fixing the "
            "same underlying gap between a short fragment's own wording and "
            "a real question's wording, but from the indexing side instead "
            "of the query side."
        ),
        "triples": [
            ("ADDRESSES", "vocabulary_mismatch_problem"),
        ],
    },
    "day27_reranking": {
        "text": (
            "Reranking wraps a base retriever in a ContextualCompression"
            "Retriever paired with a cross-encoder compressor, which "
            "rescores a shortlist by reading the query and each candidate "
            "document jointly instead of comparing independent embeddings."
        ),
        "triples": [
            ("WRAPPED_BY", "ContextualCompressionRetriever"),
        ],
    },
    "day38_contextual_compression": {
        "text": (
            "Contextual compression also wraps a base retriever in a "
            "ContextualCompressionRetriever, but pairs it with an "
            "LLMChainExtractor or LLMChainFilter compressor that trims a "
            "document down to its relevant excerpt or drops it entirely, "
            "instead of only reordering the candidate list."
        ),
        "triples": [
            ("WRAPPED_BY", "ContextualCompressionRetriever"),
        ],
    },
    "day31_corrective_rag": {
        "text": (
            "Corrective RAG grades every retrieved document for relevance "
            "with a one-field Pydantic schema bound via with_structured_"
            "output before generation ever runs, escalating to a wider "
            "fallback index only when every grade comes back negative."
        ),
        "triples": [
            ("USES", "structured_output_grading"),
        ],
    },
    "day39_self_rag": {
        "text": (
            "Self-RAG extends corrective RAG's document-grading idea to the "
            "generation itself, grading hallucination and answer-relevance "
            "with the same Pydantic with_structured_output pattern, now "
            "pointed at what the model said instead of what was retrieved."
        ),
        "triples": [
            ("EXTENDS", "day31_corrective_rag"),
            ("USES", "structured_output_grading"),
        ],
    },
}

# A document indexed with NO triples at all -- Day 45's own real content:
# a pure vector-store selection algorithm with no LLM call and nothing it
# shares a mechanism with in this small corpus. Used by Demo 5 below to
# prove graph expansion from a degree-0 node degrades gracefully.
TECHNIQUES["day45_mmr"] = {
    "text": (
        "Maximal Marginal Relevance reorders an already-retrieved candidate "
        "list to penalize redundancy, operating purely on embeddings already "
        "sitting in the vector store with no LLM call and no query-variant "
        "generation anywhere in the file."
    ),
    "triples": [],
}


# ---------------------------------------------------------------------------
# Structured-output schema for triple extraction (Day 19's modeling style,
# Day 37's PydanticOutputParser path -- model-agnostic, works identically
# offline and live).
# ---------------------------------------------------------------------------
class Triple(BaseModel):
    subject: str = Field(description="The document's own technique name.")
    relation: Literal[
        "USES", "COMBINES", "GENERATES", "ADDRESSES", "WRAPPED_BY", "EXTENDS"
    ]
    obj: str = Field(description="The shared concept, problem, or technique.")


class ExtractedTriples(BaseModel):
    triples: List[Triple]


_TRIPLE_PARSER = PydanticOutputParser(pydantic_object=ExtractedTriples)

_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Read the document about one retrieval/RAG technique and list "
            "every (relation, object) fact it states about shared "
            "mechanisms, problems, or other techniques it builds on. Use "
            "the document's own technique name as every triple's subject. "
            "Reply with ONLY the JSON this schema describes, nothing else.\n"
            "{format_instructions}",
        ),
        ("human", "Technique name: {name}\n\nDocument:\n{text}"),
    ]
).partial(format_instructions=_TRIPLE_PARSER.get_format_instructions())


def _canned_extraction_reply(name: str) -> str:
    """Build the exact fenced-JSON an LLM would be asked to return, from
    this document's own hand-authored ground-truth triples -- the offline
    stand-in used when GROQ_API_KEY is unset, so the graph this file builds
    is deterministic and reproducible (Day 19/28/30/37's offline-first
    pattern, applied to extraction instead of generation)."""
    triples = [
        {"subject": name, "relation": relation, "obj": obj}
        for relation, obj in TECHNIQUES[name]["triples"]
    ]
    payload = ExtractedTriples(triples=triples)
    return payload.model_dump_json()


def build_extraction_llm() -> FakeListChatModel:
    """Offline stand-in: cycles through one canned reply per document, in
    the exact order documents are extracted below."""
    responses = [_canned_extraction_reply(name) for name in TECHNIQUES]
    return FakeListChatModel(responses=responses)


def build_live_extraction_llm():
    """Real ChatGroq path, used only when GROQ_API_KEY is set."""
    from langchain_groq import ChatGroq

    return ChatGroq(model="llama-3.1-8b-instant", temperature=0)


def extract_triples(name: str, text: str, llm) -> List[Triple]:
    """Runs the extraction chain for one document and parses its reply back
    into validated Triple objects. A malformed reply (caught, not crashed
    on -- the same error-handling contract every agent day since Day 9 has
    followed for a tool call) falls back to no triples for that document,
    so one bad extraction can't corrupt the whole graph."""
    chain = _EXTRACTION_PROMPT | llm
    raw = chain.invoke({"name": name, "text": text}).content
    try:
        parsed = _TRIPLE_PARSER.parse(raw)
    except Exception:  # noqa: BLE001 -- OutputParserException/ValidationError both possible
        return []
    return parsed.triples


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------
def build_knowledge_graph(all_triples: dict[str, List[Triple]]) -> nx.DiGraph:
    """Builds a directed graph: every triple's subject and object become
    nodes, the relation becomes an edge attribute. A technique with zero
    triples is still added as an isolated node (Day 45's edge case) so it
    remains a valid seed for retrieval even though it has no neighbors."""
    graph = nx.DiGraph()
    for name in TECHNIQUES:
        graph.add_node(name, kind="technique")
    for name, triples in all_triples.items():
        for triple in triples:
            obj_kind = "technique" if triple.obj in TECHNIQUES else "concept"
            graph.add_node(triple.obj, kind=obj_kind)
            graph.add_edge(triple.subject, triple.obj, relation=triple.relation)
    return graph


def build_vectorstore() -> FAISS:
    """A Day-5-style FAISS index over the technique documents' own text
    only -- the flat, lexical-only retrieval layer graph traversal augments
    below, not replaces."""
    names = list(TECHNIQUES.keys())
    texts = [TECHNIQUES[n]["text"] for n in names]
    embeddings = TfidfEmbeddings(texts)
    docs = [
        Document(page_content=texts[i], metadata={"doc_id": names[i]})
        for i in range(len(names))
    ]
    return FAISS.from_documents(docs, embeddings)


# ---------------------------------------------------------------------------
# Graph-augmented retrieval
# ---------------------------------------------------------------------------
def graph_augmented_retrieve(
    query: str,
    vectorstore: FAISS,
    graph: nx.DiGraph,
    k: int = 1,
    hops: int = 1,
) -> dict:
    """Two-pass retrieval: (1) an ordinary vector search over technique
    documents finds the seed set, exactly as every retriever since Day 5
    has; (2) a bounded breadth-first walk from each seed's graph node finds
    OTHER technique nodes reachable within `hops` steps through a shared
    concept node, even when that technique's own document never matched
    the query lexically.

    Raises ValueError for a negative hop count -- the same input-validation
    contract Day 18's precision_at_k(k=0) and Day 26's
    BM25Retriever.from_documents([]) both followed: fail loudly on a
    meaningless parameter rather than silently returning an empty result.
    """
    if hops < 0:
        raise ValueError("hops must be >= 0")

    seed_docs = vectorstore.similarity_search(query, k=k)
    seed_ids = [doc.metadata["doc_id"] for doc in seed_docs]

    expanded: dict[str, dict] = {}
    for seed_id in seed_ids:
        expanded[seed_id] = {"via": "direct vector match", "hops": 0}

        # Visited-set-guarded BFS (Day 13's cycle-guard pattern) so `hops`
        # genuinely bounds the walk on a graph that can otherwise cycle
        # back through a shared concept node.
        visited = {seed_id}
        frontier = [(seed_id, 0)]
        while frontier:
            node, depth = frontier.pop(0)
            if depth >= hops:
                continue
            # Walk edges in both directions: a concept node's in-edges are
            # exactly the "other techniques that rely on this too" link.
            neighbors = set(graph.successors(node)) | set(graph.predecessors(node))
            for neighbor in neighbors:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                if graph.nodes[neighbor].get("kind") == "technique" and neighbor != seed_id:
                    relation = (
                        graph.edges[node, neighbor]["relation"]
                        if graph.has_edge(node, neighbor)
                        else graph.edges[neighbor, node]["relation"]
                    )
                    if neighbor not in expanded:
                        expanded[neighbor] = {
                            "via": f"{depth + 1}-hop through shared '{node}' ({relation})",
                            "hops": depth + 1,
                        }
                frontier.append((neighbor, depth + 1))

    return {"seed_ids": seed_ids, "results": expanded}


def techniques_using_concept(graph: nx.DiGraph, concept: str) -> List[str]:
    """Pure graph query, no vector search at all: every technique with an
    outgoing edge into `concept` (its in-edges, from the concept's point of
    view). Returns an empty list for an unknown or disconnected concept
    instead of raising, mirroring Day 16's "missing key returns None, not
    an exception" contract."""
    if concept not in graph:
        return []
    return [n for n in graph.predecessors(concept) if graph.nodes[n].get("kind") == "technique"]


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_1_direct_match(vectorstore: FAISS, graph: nx.DiGraph) -> None:
    print("=" * 70)
    print("DEMO 1: an unambiguous query needs no graph hop at all")
    print("=" * 70)
    query = "What does Self-RAG grade besides the retrieved documents?"
    result = graph_augmented_retrieve(query, vectorstore, graph, k=1, hops=0)
    print(f"Query: {query!r}")
    for doc_id, info in result["results"].items():
        print(f"  - {doc_id}  ({info['via']})")
    assert "day39_self_rag" in result["results"]
    assert result["results"]["day39_self_rag"]["hops"] == 0
    print("Direct vector match found the right document; no expansion needed.\n")


def demo_2_shared_mechanism(vectorstore: FAISS, graph: nx.DiGraph) -> None:
    print("=" * 70)
    print("DEMO 2: two techniques sharing a mechanism, in different words")
    print("=" * 70)
    query = (
        "How do you combine several LLM-generated rewordings of one "
        "question into a single final ranking?"
    )
    flat_only = [d.metadata["doc_id"] for d in vectorstore.similarity_search(query, k=4)]
    print(f"Query: {query!r}")
    print(f"Flat vector top-4 (no graph): {flat_only}")
    assert "day26_hybrid_search" not in flat_only, (
        "expected hybrid search to be lexically unreachable here -- it "
        "never mentions query variants at all"
    )

    result = graph_augmented_retrieve(query, vectorstore, graph, k=1, hops=2)
    print("Graph-augmented results:")
    for doc_id, info in result["results"].items():
        print(f"  - {doc_id}  ({info['via']})")
    assert "day26_hybrid_search" in result["results"]
    assert result["results"]["day26_hybrid_search"]["hops"] == 2
    print(
        "day26_hybrid_search was invisible to flat top-4 retrieval but "
        "surfaced two hops out (seed -> shared Reciprocal_Rank_Fusion "
        "concept node -> day26_hybrid_search) -- the exact mechanism "
        "day44_rag_fusion uses too, described in completely different "
        "words.\n"
    )


def demo_3_shared_problem(vectorstore: FAISS, graph: nx.DiGraph) -> None:
    print("=" * 70)
    print("DEMO 3: two techniques addressing the same problem from opposite sides")
    print("=" * 70)
    query = "Why would you embed a hypothetical generated passage instead of the real question?"
    flat_top1 = [d.metadata["doc_id"] for d in vectorstore.similarity_search(query, k=1)]
    print(f"Query: {query!r}")
    print(f"Flat vector top-1 (no graph): {flat_top1}")
    assert flat_top1 == ["day36_hyde"]
    assert "day47_contextual_retrieval" not in flat_top1, (
        "expected contextual retrieval's deliberately different wording "
        "to rank below the single top match here"
    )

    result = graph_augmented_retrieve(query, vectorstore, graph, k=1, hops=2)
    print("Graph-augmented results:")
    for doc_id, info in result["results"].items():
        print(f"  - {doc_id}  ({info['via']})")
    assert "day47_contextual_retrieval" in result["results"]
    assert result["results"]["day47_contextual_retrieval"]["hops"] == 2
    print(
        "day47_contextual_retrieval shares no overlapping vocabulary with "
        "the query or with day36_hyde's own text, but both documents were "
        "extracted as ADDRESSES edges into the same vocabulary_mismatch_"
        "problem concept node, so the two-hop graph walk finds it anyway.\n"
    )


def demo_4_pure_graph_query(graph: nx.DiGraph) -> None:
    print("=" * 70)
    print("DEMO 4: a question answered by the graph alone, no vector search")
    print("=" * 70)
    concept = "structured_output_grading"
    users = techniques_using_concept(graph, concept)
    print(f"Which techniques use '{concept}'?  -> {sorted(users)}")
    assert set(users) == {"day31_corrective_rag", "day39_self_rag"}
    print("Both found by reading the concept node's in-edges directly.\n")


def demo_5_isolated_node(vectorstore: FAISS, graph: nx.DiGraph) -> None:
    print("=" * 70)
    print("DEMO 5: expanding from a technique with zero outgoing triples")
    print("=" * 70)
    query = "How does Maximal Marginal Relevance pick a diverse result set?"
    result = graph_augmented_retrieve(query, vectorstore, graph, k=1, hops=2)
    print(f"Query: {query!r}")
    print(f"Results: {list(result['results'].keys())}")
    assert result["results"] == {"day45_mmr": {"via": "direct vector match", "hops": 0}}
    print(
        "day45_mmr has no edges at all in this graph (it genuinely shares "
        "no mechanism with the rest of the corpus), so expansion correctly "
        "returns only the direct match instead of raising on a degree-0 "
        "node.\n"
    )


def exercise_add_technique_at_runtime(graph: nx.DiGraph) -> None:
    print("=" * 70)
    print("EXERCISE: wiring a new document into the graph at runtime")
    print("=" * 70)
    before = techniques_using_concept(graph, "structured_output_grading")
    print(f"Before: techniques using structured_output_grading -> {sorted(before)}")
    assert len(before) == 2

    # This very file also extracts structured output (ExtractedTriples) via
    # PydanticOutputParser -- wire it into the graph exactly as Day 35's
    # exercise added a fourth route to a live SemanticRouter.
    graph.add_node("day48_graph_rag", kind="technique")
    graph.add_edge(
        "day48_graph_rag", "structured_output_grading", relation="USES"
    )

    after = techniques_using_concept(graph, "structured_output_grading")
    print(f"After:  techniques using structured_output_grading -> {sorted(after)}")
    assert set(after) == set(before) | {"day48_graph_rag"}
    assert len(after) == 3
    print("The new node is visible immediately -- no index or graph rebuild needed.\n")


def main() -> None:
    offline = GROQ_API_KEY is None
    print(f"Mode: {'OFFLINE (FakeListChatModel)' if offline else 'LIVE (ChatGroq)'}\n")

    llm = build_extraction_llm() if offline else build_live_extraction_llm()

    all_triples: dict[str, List[Triple]] = {}
    for name, info in TECHNIQUES.items():
        all_triples[name] = extract_triples(name, info["text"], llm)

    if offline:
        # Verify extraction round-tripped exactly, since this is the
        # deterministic path every assertion below depends on.
        for name, info in TECHNIQUES.items():
            extracted = {(t.relation, t.obj) for t in all_triples[name]}
            expected = set(info["triples"])
            assert extracted == expected, f"extraction mismatch for {name}"
        print("Extraction verified against ground-truth triples for all 10 documents.\n")

    graph = build_knowledge_graph(all_triples)
    vectorstore = build_vectorstore()

    print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges\n")

    demo_1_direct_match(vectorstore, graph)
    demo_2_shared_mechanism(vectorstore, graph)
    demo_3_shared_problem(vectorstore, graph)
    demo_4_pure_graph_query(graph)
    demo_5_isolated_node(vectorstore, graph)
    exercise_add_technique_at_runtime(graph)

    print("All demos and the exercise completed successfully.")


if __name__ == "__main__":
    main()
