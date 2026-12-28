"""
Day 47: Contextual Retrieval -- prepending a short, LLM-generated situating
context to each chunk BEFORE it is embedded, instead of embedding the bare
chunk text, so chunking no longer silently deletes the surrounding
information a chunk's own wording depends on.

Days 36, 37, 44, 45, and 46 all improve retrieval by changing something on
the QUERY side of the search (what gets embedded as the question, how many
query variants run, how a question gets paraphrased) or on the SELECTION
side (Day 45's MMR re-ranks candidates already found). None of them touch
the one place a real failure actually originates: the INDEX side, at
chunking time. Day 4's text splitter (and every retrieval day built on top
of it since) cuts a long document into fixed-size, independently-embedded
pieces. That is fine when a chunk is self-contained, but a huge share of
real chunks are not -- a chunk that opens with "It then merges the two
ranked lists..." or "It then keeps a result only when..." reads perfectly
well as a CONTINUATION of the paragraph before it, but embedded alone it has
lost the one noun phrase ("hybrid search", "contextual compression") that
would have told a retriever which topic it is actually about. Anthropic's
Contextual Retrieval technique (published September 2024) fixes this not by
changing the query or the selection rule, but by asking an LLM, once per
chunk, to generate a short piece of context that SITUATES the chunk within
its original document, prepending that context to the chunk before it is
embedded (and, for a hybrid setup, before it is indexed into BM25 too) --
while still returning the chunk's own original, uncontextualized text to
generation, so the context is a retrieval-time aid, not something that
leaks into the citation.

What the concept is: for every chunk, pass the chunk together with the
WHOLE original document it came from to an LLM, and ask for a handful of
words that situate this specific chunk within that document (which
technique/entity/section it is part of, continuing what explanation).
Prepend that generated context to the chunk's text, and embed THAT
combined string -- not the bare chunk. The chunk object returned to
generation keeps its original, uncontextualized `page_content`; only the
text that gets embedded (and, in a hybrid setup, indexed into BM25) is
different from what gets cited. This project stores both: `page_content` is
the original chunk, and `metadata["embedded_text"]` holds the exact
contextualized string the embedding was actually computed from, so Demo 3
can verify the two never get confused.

Important components and how they work: `build_context_generation_chain(llm)`
is `CONTEXTUAL_RETRIEVAL_PROMPT | llm | StrOutputParser()`, an approximation
of Anthropic's own published prompt -- give the model the whole document and
the chunk, ask for a short succinct context and nothing else. `TOPICS` holds
six two-chunk documents, one per topic, each pulled from this project's own
earlier retrieval days (26-30, 38) -- `chunk_a` names the technique
explicitly, `chunk_b` is a realistic continuation sentence that a real text
splitter would produce, deliberately written the way such a sentence
usually reads in practice: starting with a bare pronoun, naming no
technique, and reusing generic words ("keeps a result", "discarding ones
that") that several OTHER topics' own continuation sentences also use.
`build_naive_vectorstore(docs)` embeds each chunk's bare text, exactly like
every retrieval day since Day 5. `build_contextual_vectorstore(docs,
contexts)` embeds `context + "\\n\\n" + chunk` for each chunk via
`FAISS.from_embeddings`, which accepts `(text, embedding_vector)` pairs
directly -- letting the text FAISS actually stores and returns (the
original chunk) differ from the text the embedding vector was computed
from (the contextualized version).

Why it matters: Demo 1 below is not a hand-asserted toy case -- it is the
one real failure this file's own six documents happen to produce under
this project's TF-IDF embeddings, found by actually computing the
rankings: a query squarely about contextual compression's continuation
chunk fails to retrieve it in the naive index's top 2 results at all (an
unrelated topic's own generic continuation chunk outranks it instead,
because the real continuation chunk's bare text never says "contextual
compression"), while the same query, run against the contextual index,
correctly recovers it. Demo 2 confirms this is not a one-off coincidence by
measuring recall@2 for the correct continuation chunk across all six
topics' own queries: naive retrieval already gets five of six right (a
generic continuation chunk is not accidentally wrong when enough of its own
distinct vocabulary survives chunking at all), but only contextual
retrieval gets all six. The exercise is contextual retrieval's own gotcha:
prepending context only helps when the GENERATED context is actually
distinguishing -- a generic, could-apply-to-any-chunk context ("This chunk
continues the earlier note, providing more detail.") leaves the same
failure in place, because thin context adds length and vocabulary the
vectorizer has to account for without adding the one fact (the technique's
actual name) that would have fixed the ranking.

Practical implementation: `day47_contextual_retrieval.py`. Demo 1 is a full
walkthrough of the one real recall failure this corpus produces, printing
both indexes' actual top-2 results side by side. Demo 2 measures recall@2
across all six topics' queries, naive vs. contextual. Demo 3 proves the
original, uncontextualized chunk text is what actually gets returned and
would be cited, by asserting the retrieved `Document.page_content` is
exactly the hand-authored chunk text and differs from
`metadata["embedded_text"]`, the string the embedding was computed from.
The exercise rebuilds the contextual index with deliberately generic,
non-distinguishing contexts instead of the real generated ones, and
confirms the same failure Demo 1 found is still there -- contextual
retrieval's benefit comes specifically from what the context SAYS, not
merely from chunk text getting longer. No new dependencies --
`scikit-learn`, `faiss-cpu`, and `langchain-community` are already in
`requirements.txt` since Day 5/26; `langchain-groq` is optional and already
present since Day 2. No new environment variables; `.env.example` gains a
paragraph noting the file's offline-first fallback.
"""

import os
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

try:
    from langchain_community.vectorstores import FAISS
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-community' and 'faiss-cpu'. Install "
        "with: pip install langchain-community faiss-cpu"
    ) from exc

try:
    from langchain_groq import ChatGroq
except ImportError:  # pragma: no cover - optional dependency
    ChatGroq = None  # type: ignore[assignment,misc]

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Day 5/26/27/28/29/30/35/36/46-style TF-IDF embeddings, rebuilt standalone
# here. A vectorstore's vectorizer is fit ONCE, on exactly the text that
# gets embedded into THAT vectorstore, and never refit.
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
# Six two-chunk "documents", one per topic, each drawn from this project's
# own earlier retrieval days. chunk_a names the technique and its LangChain
# classes explicitly. chunk_b is a realistic continuation sentence -- the
# kind Day 4's splitter actually produces mid-paragraph -- that opens with a
# bare "It then ..." and names no technique, reusing generic
# process-description vocabulary ("keeps a result", "discarding ones that")
# that overlaps with several OTHER topics' own continuation sentences.
# ---------------------------------------------------------------------------
TOPICS: Dict[str, Tuple[str, str]] = {
    "hybrid_search": (
        "Hybrid search combines BM25 sparse lexical retrieval with a dense "
        "vector retriever using an EnsembleRetriever, assigning each one a "
        "weight.",
        "It then keeps a result even when only one of the two retrieval "
        "passes originally surfaced it, so nothing either pass already "
        "found is dropped before the final combined ranking is produced."
    ),
    "contextual_compression": (
        "Contextual compression wraps a base retriever with an "
        "LLMChainExtractor or LLMChainFilter so an LLM trims or drops "
        "documents after retrieval.",
        "It then keeps a result only when the extractor or filter judges it "
        "still worth returning, so nothing that clearly does not matter "
        "survives into the final list passed on to generation."
    ),
    "self_querying": (
        "Self-querying retrieval splits a natural-language question into a "
        "semantic part and a structured metadata filter using a "
        "SelfQueryRetriever.",
        "It then applies the extracted filter directly against document "
        "metadata before running the semantic part as a similarity search, "
        "so a constraint like a date range never has to compete with free "
        "text."
    ),
    "reranking": (
        "Reranking adds a cross-encoder stage after initial retrieval using "
        "ContextualCompressionRetriever wrapped around a CrossEncoderReranker.",
        "It then reorders the candidates by a joint query-document score "
        "and keeps only the top few, discarding ones that looked similar "
        "under the original embedding distance but score poorly once "
        "compared directly."
    ),
    "multi_query": (
        "Multi-query retrieval uses an LLM to rewrite one question into "
        "several differently phrased queries with a MultiQueryRetriever.",
        "It then runs a separate retrieval pass for each rewritten version "
        "and takes the union of every pass's results, so a single awkward "
        "phrasing no longer determines the entire result set alone."
    ),
    "parent_document": (
        "Parent document retrieval indexes small child chunks for search "
        "but returns their larger parent chunk using a "
        "ParentDocumentRetriever.",
        "It then looks up which bigger chunk a matched small chunk belongs "
        "to and returns that larger piece instead, so generation still "
        "gets enough surrounding material to make sense of the match."
    ),
}

DAY_FOR_TOPIC = {
    "hybrid_search": "day26_hybrid_search",
    "contextual_compression": "day38_contextual_compression",
    "self_querying": "day30_self_querying_retrieval",
    "reranking": "day27_reranking",
    "multi_query": "day28_multi_query_retrieval",
    "parent_document": "day29_parent_document_retriever",
}


def build_corpus_documents() -> List[Document]:
    """One Document per chunk (two per topic), in TOPICS' own order."""
    docs: List[Document] = []
    for topic, (chunk_a, chunk_b) in TOPICS.items():
        for label, text in (("a", chunk_a), ("b", chunk_b)):
            docs.append(Document(
                page_content=text,
                metadata={"topic": topic, "chunk": label, "source": DAY_FOR_TOPIC[topic]},
            ))
    return docs


def whole_document_text(topic: str) -> str:
    chunk_a, chunk_b = TOPICS[topic]
    return chunk_a + " " + chunk_b


# ---------------------------------------------------------------------------
# The context-generation prompt -- an approximation of Anthropic's own
# published Contextual Retrieval prompt: give the model the whole document
# plus the one chunk, ask for a short succinct situating context and
# nothing else.
# ---------------------------------------------------------------------------
CONTEXTUAL_RETRIEVAL_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You situate chunks of a document for better search retrieval. Given "
     "the whole document and one chunk from it, give a short, succinct "
     "context (one sentence) that identifies what the document is about "
     "and what this chunk continues or introduces, naming any specific "
     "technique or class mentioned. Answer with only that sentence."),
    ("human",
     "<document>\n{document}\n</document>\n\n"
     "Here is the chunk to situate:\n<chunk>\n{chunk}\n</chunk>"),
])


def build_context_generation_chain(llm) -> Runnable:
    return CONTEXTUAL_RETRIEVAL_PROMPT | llm | StrOutputParser()


def build_llm():
    if GROQ_API_KEY and ChatGroq is not None:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)
    return None


# One context is generated per TOPIC (not per chunk) and applied to BOTH of
# that topic's chunks -- a deliberate simplification for this file's short,
# two-chunk documents; Anthropic's own technique generates one context per
# chunk, which matters more the longer and more varied a real document's
# chunks are.
OFFLINE_CONTEXTS: List[str] = [
    # 1. hybrid_search
    "This chunk continues the hybrid search note, which introduces "
    "combining BM25 with a dense vector retriever via EnsembleRetriever.",
    # 2. contextual_compression
    "This chunk continues the contextual compression note, which "
    "introduces wrapping a retriever with LLMChainExtractor or "
    "LLMChainFilter.",
    # 3. self_querying
    "This chunk continues the self-querying retrieval note, which "
    "introduces SelfQueryRetriever splitting a question into semantic and "
    "metadata-filter parts.",
    # 4. reranking
    "This chunk continues the reranking note, which introduces a "
    "cross-encoder stage via ContextualCompressionRetriever and "
    "CrossEncoderReranker.",
    # 5. multi_query
    "This chunk continues the multi-query retrieval note, which "
    "introduces rewriting one question into several queries with a "
    "MultiQueryRetriever.",
    # 6. parent_document
    "This chunk continues the parent document retrieval note, which "
    "introduces indexing small chunks but returning larger parents with a "
    "ParentDocumentRetriever.",
]


def build_context_chain_for_run():
    """Live ChatGroq if GROQ_API_KEY is set, else FakeListChatModel cycling
    through OFFLINE_CONTEXTS in TOPICS' own order (one call per topic)."""
    llm = build_llm()
    if llm is not None:
        return build_context_generation_chain(llm), True
    fake = FakeListChatModel(responses=OFFLINE_CONTEXTS)
    return build_context_generation_chain(fake), False


def generate_contexts(chain: Runnable) -> Dict[str, str]:
    """One context per topic, in TOPICS' own iteration order -- matching
    OFFLINE_CONTEXTS' call order exactly when running offline."""
    contexts: Dict[str, str] = {}
    for topic in TOPICS:
        contexts[topic] = chain.invoke({
            "document": whole_document_text(topic),
            "chunk": TOPICS[topic][1],  # chunk_b -- the ambiguous one
        })
    return contexts


# ---------------------------------------------------------------------------
# Vectorstore builders. The naive one embeds each chunk's bare text. The
# contextual one embeds `context + "\n\n" + chunk`, but still STORES and
# RETURNS the chunk's own original text as `page_content` -- the embedding
# input and the citation text are allowed to differ, via FAISS.from_embeddings'
# (text, vector) pairs.
# ---------------------------------------------------------------------------
def build_naive_vectorstore(docs: List[Document]) -> FAISS:
    texts = [d.page_content for d in docs]
    embeddings = TfidfEmbeddings(texts)
    return FAISS.from_documents(docs, embeddings)


def build_contextual_vectorstore(docs: List[Document], contexts: Dict[str, str]) -> FAISS:
    embedded_texts = [f"{contexts[d.metadata['topic']]}\n\n{d.page_content}" for d in docs]
    embeddings = TfidfEmbeddings(embedded_texts)
    vectors = embeddings.embed_documents(embedded_texts)
    text_embeddings = list(zip([d.page_content for d in docs], vectors))
    metadatas = []
    for d, embedded_text in zip(docs, embedded_texts):
        metadata = dict(d.metadata)
        metadata["embedded_text"] = embedded_text
        metadatas.append(metadata)
    return FAISS.from_embeddings(text_embeddings, embeddings, metadatas=metadatas)


# ---------------------------------------------------------------------------
# One query per topic, each asking specifically about that topic's
# continuation chunk (chunk_b)'s own content, phrased the way a real user
# would -- naming the technique up front, then asking what happens next.
# ---------------------------------------------------------------------------
QUERIES: Dict[str, str] = {
    "hybrid_search":
        "When hybrid search combines BM25 and dense vector retrieval with "
        "an EnsembleRetriever, what happens to a document that only one of "
        "the two methods originally found?",
    "contextual_compression":
        "When contextual compression wraps a retriever with "
        "LLMChainExtractor or LLMChainFilter, what decides whether a "
        "document is kept in the final result?",
    "self_querying":
        "When self-querying retrieval uses a SelfQueryRetriever, what "
        "happens to the extracted metadata filter before the semantic "
        "search runs?",
    "reranking":
        "When reranking uses a CrossEncoderReranker, what happens to "
        "candidates that looked similar under the original embedding "
        "distance?",
    "multi_query":
        "When multi-query retrieval rewrites one question with a "
        "MultiQueryRetriever, what happens to the results of each "
        "rewritten query?",
    "parent_document":
        "When parent document retrieval uses a ParentDocumentRetriever, "
        "what happens once a small child chunk is matched during search?",
}


def top_k(vectorstore: FAISS, query: str, k: int = 2):
    return vectorstore.similarity_search_with_score(query, k=k)


def chunk_b_in_top_k(hits, topic: str) -> bool:
    return any(doc.metadata["topic"] == topic and doc.metadata["chunk"] == "b"
               for doc, _ in hits)


def run_single_failure_walkthrough_demo(naive_vs: FAISS, ctx_vs: FAISS) -> None:
    print("=== Demo 1: one real recall failure, naive vs. contextual ===")
    topic = "contextual_compression"
    query = QUERIES[topic]
    print(f"Query: {query!r}\n")

    naive_hits = top_k(naive_vs, query, k=2)
    print("Naive index, top 2:")
    for doc, dist in naive_hits:
        print(f"  [{doc.metadata['topic']}/{doc.metadata['chunk']}] dist={dist:.4f}  {doc.page_content[:70]}...")

    ctx_hits = top_k(ctx_vs, query, k=2)
    print("\nContextual index, top 2:")
    for doc, dist in ctx_hits:
        print(f"  [{doc.metadata['topic']}/{doc.metadata['chunk']}] dist={dist:.4f}  {doc.page_content[:70]}...")

    naive_found = chunk_b_in_top_k(naive_hits, topic)
    ctx_found = chunk_b_in_top_k(ctx_hits, topic)
    assert not naive_found, (
        "the naive index should MISS contextual_compression's own "
        "continuation chunk in its top 2 here -- that is this demo's point"
    )
    assert ctx_found, (
        "the contextual index should correctly recover it"
    )
    print(f"\nNaive top 2 misses contextual_compression's own continuation "
          f"chunk entirely -- an unrelated topic's generic continuation "
          f"chunk outranks it, because the real chunk's bare text never "
          f"says 'contextual compression'. The contextual index's top 2 "
          f"correctly surfaces both of contextual_compression's own chunks, "
          f"because the prepended context named the technique explicitly "
          f"before embedding.")


def run_recall_at_k_demo(naive_vs: FAISS, ctx_vs: FAISS, k: int = 2) -> None:
    print(f"\n=== Demo 2: recall@{k} for each topic's own continuation chunk ===")
    naive_hits_count = 0
    ctx_hits_count = 0
    header = f"{'topic':24} {'naive':8} {'contextual':10}"
    print(header)
    print("-" * len(header))
    for topic, query in QUERIES.items():
        naive_ok = chunk_b_in_top_k(top_k(naive_vs, query, k=k), topic)
        ctx_ok = chunk_b_in_top_k(top_k(ctx_vs, query, k=k), topic)
        naive_hits_count += int(naive_ok)
        ctx_hits_count += int(ctx_ok)
        print(f"{topic:24} {'hit' if naive_ok else 'MISS':8} {'hit' if ctx_ok else 'MISS':10}")
    print(f"\nrecall@{k}: naive = {naive_hits_count}/{len(QUERIES)}, "
          f"contextual = {ctx_hits_count}/{len(QUERIES)}")
    assert ctx_hits_count == len(QUERIES), \
        "contextual retrieval should recover every topic's own continuation chunk"
    assert naive_hits_count < ctx_hits_count, \
        "naive retrieval should measurably underperform contextual retrieval here"
    print("Naive retrieval already gets most of these right -- a generic "
          "continuation chunk is not automatically wrong once enough of its "
          "own distinct vocabulary survives chunking -- but only contextual "
          "retrieval gets every single one.")


def run_citation_integrity_demo(ctx_vs: FAISS) -> None:
    print("\n=== Demo 3: the citation text stays the ORIGINAL chunk, not the embedded text ===")
    topic = "contextual_compression"
    query = QUERIES[topic]
    hits = top_k(ctx_vs, query, k=2)
    doc = next(d for d, _ in hits if d.metadata["chunk"] == "b")
    original_chunk = TOPICS[topic][1]
    embedded_text = doc.metadata["embedded_text"]

    print(f"Returned Document.page_content:\n  {doc.page_content!r}")
    print(f"\nmetadata['embedded_text'] (what was actually embedded):\n  {embedded_text!r}")

    assert doc.page_content == original_chunk, \
        "the returned document's page_content must be the ORIGINAL, uncontextualized chunk"
    assert embedded_text != doc.page_content, \
        "the embedded text must differ from the citation text -- it has the prepended context"
    assert doc.page_content in embedded_text, \
        "the embedded text should still contain the original chunk verbatim, just with context prepended"
    print("\npage_content matches the original chunk exactly -- whatever "
          "retrieved this document would cite the clean, uncontextualized "
          "text, never the generated situating context used only to steer "
          "the embedding toward the right match.")


def exercise_thin_context(docs: List[Document]) -> None:
    print("\n=== Exercise: a thin, non-distinguishing context fixes nothing ===")
    thin_contexts = {
        topic: "This chunk continues the earlier note, providing more detail."
        for topic in TOPICS
    }
    thin_vs = build_contextual_vectorstore(docs, thin_contexts)
    topic = "contextual_compression"
    query = QUERIES[topic]
    hits = top_k(thin_vs, query, k=2)
    print("Thin-context index, top 2:")
    for doc, dist in hits:
        print(f"  [{doc.metadata['topic']}/{doc.metadata['chunk']}] dist={dist:.4f}")
    found = chunk_b_in_top_k(hits, topic)
    assert not found, (
        "a generic, could-apply-to-any-chunk context should NOT fix the "
        "recall failure Demo 1 found -- the same identical thin sentence "
        "is prepended to every chunk, so it cannot distinguish between them"
    )
    print("\nStill a miss, identical to the naive index's own failure. Every "
          "chunk got the exact same thin sentence prepended, so the "
          "vectorizer gained extra shared vocabulary but no new "
          "DISTINGUISHING information -- proving the earlier fix came "
          "specifically from what the generated context said (the "
          "technique's real name and classes), not merely from chunks "
          "getting longer.")


def main() -> None:
    docs = build_corpus_documents()
    context_chain, live = build_context_chain_for_run()
    if live:
        print("GROQ_API_KEY set -- situating contexts are generated by a "
              "live ChatGroq call.\n")
    else:
        print("GROQ_API_KEY not set -- situating contexts come from a "
              "FakeListChatModel cycling through canned, hand-written "
              "contexts instead of a live model call.\n")
    contexts = generate_contexts(context_chain)

    naive_vs = build_naive_vectorstore(docs)
    ctx_vs = build_contextual_vectorstore(docs, contexts)

    run_single_failure_walkthrough_demo(naive_vs, ctx_vs)
    run_recall_at_k_demo(naive_vs, ctx_vs)
    run_citation_integrity_demo(ctx_vs)
    exercise_thin_context(docs)


if __name__ == "__main__":
    main()
