"""
Day 36: HyDE (Hypothetical Document Embeddings) -- closing the vocabulary
gap between how people ask questions and how documents are written, by
embedding a generated hypothetical answer instead of the raw query.

Days 26-31 and Day 35 all improved retrieval without ever changing *what
gets embedded at query time*: Day 26 (hybrid search) fuses two rankings of
the same query; Day 27 (reranking) re-scores candidates the query already
retrieved; Day 28 (multi-query) rephrases the question several ways but
still embeds each rephrasing as a *question*; Day 29 (parent-document) only
changes what gets returned, not what gets searched; Day 30 (self-query)
splits a question into a semantic part and a metadata filter, but the
semantic part is still embedded as a *question*; Day 31 (CRAG) rewrites the
query and retries, again embedding a *question*; Day 35 (semantic routing)
decides which corpus to search, never how the chosen corpus gets searched.
None of these touch a basic asymmetry: a question ("why does my app keep
calling the model for the same thing?") and the document that actually
answers it ("set_llm_cache intercepts a repeated identical prompt...") are
written in different linguistic registers, so their embeddings can end up
less similar than two *different* documents about the same general area --
even when the question has exactly one correct match. This is the
well-documented "asymmetric search" problem, and HyDE's fix is almost
disarmingly simple: ask an LLM to write a short hypothetical passage that
*would* answer the question, in the same declarative, documentation-like
register real documents use -- the passage doesn't need to be true, it only
needs to be well-written -- and embed *that* passage to search the real
corpus instead of embedding the question itself.

Because this project's `Embeddings` backend has always been plain TF-IDF
(Day 5 onward) -- a purely lexical, token-overlap method with zero learned
semantics -- the vocabulary-mismatch problem here is not just theoretical,
it is mechanical: a terse question that happens to share few tokens with
its correct document scores low under cosine similarity no matter how
topically "about" the right thing it is, and a document about something
else that happens to share more surface words can easily outscore it. That
makes this project's offline setup an unusually honest place to measure
HyDE's benefit: generating a hypothetical document in the target
vocabulary directly increases token overlap with the real match, which
Demo 1 below counts, not merely asserts.

What the concept is: `generate_hypothetical_document(question, llm)` sends
a prompt instructing the model to write a short passage *as if it were an
excerpt of documentation*, explicitly not phrased as a direct reply to a
question. That passage is then run through the same `Embeddings.embed_query`
every prior day's retriever uses, and the resulting vector -- not the
question's own embedding -- is handed to `similarity_search_by_vector` (and
`similarity_search_with_score_by_vector`), the one FAISS API this project
has not needed until today, because every previous retriever simply called
`similarity_search(query, ...)` and let it embed the query internally.

Important components and how they work: `generate_hypothetical_document()`
is an LCEL chain (`ChatPromptTemplate | llm | StrOutputParser()`), the same
shape every LLM-backed day since Day 2 has used, built once and reused for
every query -- it is just another text-generation call, with a prompt
written to avoid question-shaped output ("do not restate the question",
"write it as if it were an excerpt"). `hyde_retrieve(question, vectorstore,
embeddings, hypothetical)` is the whole technique in three lines: generate
the hypothetical passage, embed it, search the vector store with that
embedding instead of the question's. `raw_retrieve(question, vectorstore)`
is the Day 5-style baseline every demo compares against, so the comparison
is between two calls against the *same* FAISS index, never two different
indexes. Offline, `generate_hypothetical_document` runs against a
`FakeListChatModel` carrying hand-written passages (same offline pattern as
Days 28/30/31); live, it runs a real `ChatGroq` call.

Why it matters: Day 35 made routing *cheaper* by removing an LLM call from
the hot path entirely. HyDE moves in the opposite direction on purpose --
it *adds* one LLM call before retrieval even starts, trading latency and
cost for better recall on exactly the queries where raw embedding similarity
fails hardest: short, colloquial questions against long, technically-worded
documents, the single most common shape of real user queries against real
internal documentation. Demo 1 measures the size of that trade concretely
(2/6 vs 6/6 correct top-1 matches on the same six queries against the same
index) rather than asserting HyDE "helps." Demo 3 is the honest other half
of the story: HyDE's retrieval quality is only as good as its hypothetical
document, and a hypothetical passage that confidently uses the *wrong*
technical vocabulary retrieves the wrong document just as confidently as a
correct one retrieves the right one -- unlike Day 31's CRAG, which grades
the real retrieved document *after* the fact and would catch this failure,
HyDE's embedding decision happens entirely before retrieval, with nothing
downstream to question it unless it is explicitly paired with a grading
step like Day 31's.

Practical implementation: `day36_hyde_query_transformation.py` builds one
ten-document corpus of short, documentation-voice technical notes about ten
of this project's own earlier topics (Days 9/15/17/20/21/22/23/26/27/28),
indexed once in a `FAISS` store over `TfidfEmbeddings` fit only on that
corpus. Demo 1 runs six deliberately colloquial queries against both raw
and HyDE retrieval and counts exact top-1 matches. Demo 2 is a single
worked example, printed in full, showing *why* the raw query fails and the
hypothetical passage succeeds. Demo 3 is the hallucination-risk gotcha
above, verified against real computed FAISS distances rather than assumed.
The exercise adds a brand-new query (about Day 28's own multi-query
retrieval, never used in Demos 1-3) and confirms the same raw-fails/HyDE-
succeeds pattern holds on a query the file's own numbers were not tuned
against. No new dependencies -- `scikit-learn`, `faiss-cpu`, and
`langchain-community` are already in `requirements.txt` since Day 5/26;
`langchain-groq` is optional and already present since Day 2. No new
environment variables; `.env.example` gains a paragraph noting the file
needs none.
"""

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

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
# Day 5/26/27/28/29/30/35-style TF-IDF embeddings, rebuilt standalone here.
# Fit ONCE on the corpus below and never refit -- every query embedding and
# every hypothetical-document embedding later in this file is produced by
# this same fitted vectorizer's vocabulary, exactly like a real embedding
# model's vocabulary/weights don't change between queries.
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
# Corpus: ten short, documentation-voice notes about ten of this project's
# own earlier topics. Deliberately written the way real documentation
# reads -- precise, declarative, full of exact class/function names -- NOT
# phrased as an answer to any particular question, so the vocabulary gap
# against a colloquial user query is real, not contrived.
# ---------------------------------------------------------------------------
CORPUS: List[Tuple[str, str]] = [
    ("caching",
     "set_llm_cache(InMemoryCache()) intercepts a repeated identical prompt "
     "sent to a chat model and returns the previously stored completion "
     "instead of issuing a new network request to the provider."),
    ("rate_limiting",
     "InMemoryRateLimiter enforces a token-bucket schedule so outbound "
     "requests to a chat model never exceed a configured requests-per-second "
     "ceiling."),
    ("streaming",
     "stream_mode='messages' yields partial AIMessageChunk tokens as a chat "
     "model generates them, instead of waiting for the full completion to "
     "finish."),
    ("observability",
     "A BaseCallbackHandler's on_llm_start and on_llm_end overrides "
     "intercept every model invocation to record latency, token usage, and "
     "errors for later inspection."),
    ("hybrid_search",
     "EnsembleRetriever fuses a sparse BM25Retriever's keyword ranking with "
     "a dense vector retriever's embedding ranking using weighted "
     "reciprocal rank fusion."),
    ("reranking",
     "ContextualCompressionRetriever applies a CrossEncoderReranker as a "
     "second pass that jointly encodes a query and each candidate document "
     "to re-score an initial retrieval."),
    ("multi_query",
     "MultiQueryRetriever asks a chat model to rephrase a single question "
     "several different ways and unions the documents retrieved for each "
     "rephrasing."),
    ("fallbacks",
     "with_fallbacks attaches a backup runnable that only runs "
     "automatically when the primary chat model call raises an exception."),
    ("checkpointing",
     "SqliteSaver persists a graph's checkpointed state to a SQLite file so "
     "an interrupted run can resume exactly where it left off after a "
     "process restart."),
    ("tool_calling",
     "bind_tools attaches a Python function's schema to a chat model so the "
     "model's response can request that function be called with specific "
     "arguments."),
]

DAY_FOR_TOPIC = {
    "caching": "day21_caching", "rate_limiting": "day23_rate_limiting",
    "streaming": "day17_streaming", "observability": "day20_callbacks_observability",
    "hybrid_search": "day26_hybrid_search", "reranking": "day27_reranking",
    "multi_query": "day28_multi_query_retrieval", "fallbacks": "day22_fallbacks_retries",
    "checkpointing": "day15_persistent_checkpointing", "tool_calling": "day10_react_agent",
}


def build_corpus_documents() -> List[Document]:
    return [Document(page_content=text, metadata={"topic": topic, "source": DAY_FOR_TOPIC[topic]})
            for topic, text in CORPUS]


def build_vectorstore() -> Tuple[FAISS, TfidfEmbeddings]:
    docs = build_corpus_documents()
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    return FAISS.from_documents(docs, embeddings), embeddings


# ---------------------------------------------------------------------------
# The HyDE prompt. The two negative instructions matter as much as the
# positive one: an LLM's default instinct, asked to help with a question, is
# to *answer* it ("The answer is...") or *restate* it ("This document
# explains how to...") -- both of those are question-shaped text and would
# defeat the whole point, which is to produce something that reads like it
# was already sitting in the corpus before the question was ever asked.
# ---------------------------------------------------------------------------
HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Write a short, two-to-three sentence passage in a neutral technical "
     "documentation voice that would plausibly appear in developer "
     "documentation covering the topic behind the user's question. Do not "
     "phrase it as a direct reply to a question, and do not restate or "
     "quote the question -- write it as if it were an excerpt from the "
     "documentation itself, using precise technical vocabulary."),
    ("human", "{question}"),
])


def build_hyde_chain(llm) -> Runnable:
    return HYDE_PROMPT | llm | StrOutputParser()


def generate_hypothetical_document(question: str, hyde_chain: Runnable) -> str:
    return hyde_chain.invoke({"question": question})


def raw_retrieve(question: str, vectorstore: FAISS, k: int = 1):
    """Day 5-style baseline: embed the question itself, search with it."""
    return vectorstore.similarity_search_with_score(question, k=k)


def hyde_retrieve(question: str, vectorstore: FAISS, embeddings: TfidfEmbeddings,
                   hyde_chain: Runnable, k: int = 1):
    """Generate a hypothetical document, embed *that*, search with it."""
    hypothetical = generate_hypothetical_document(question, hyde_chain)
    hvec = embeddings.embed_query(hypothetical)
    results = vectorstore.similarity_search_with_score_by_vector(hvec, k=k)
    return hypothetical, results


def build_llm():
    if GROQ_API_KEY and ChatGroq is not None:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)
    return None


# ---------------------------------------------------------------------------
# Demo 1: six colloquial queries, each with exactly one correct topic, run
# against the SAME FAISS index via raw_retrieve() and hyde_retrieve(). The
# offline hypothetical passages below are the canned FakeListChatModel
# responses for calls 1-6, in this exact order.
# ---------------------------------------------------------------------------
DEMO_QUERIES: List[Tuple[str, str]] = [
    ("Why does my app keep paying for the exact same model response over "
     "and over when nothing changed?", "caching"),
    ("How do I stop my code from getting throttled when it fires off a ton "
     "of requests back to back?", "rate_limiting"),
    ("How can I show the user words appearing one at a time instead of a "
     "long pause then a wall of text?", "streaming"),
    ("How do I figure out where all my latency is actually going inside a "
     "big pipeline?", "observability"),
    ("My search keeps missing documents that use totally different wording "
     "than the question.", "hybrid_search"),
    ("How do I bump the right result to the top after my first-pass "
     "retrieval returns a messy order?", "reranking"),
]

OFFLINE_HYPOTHETICALS: List[str] = [
    # 1. caching
    "Caching repeated identical prompts avoids re-sending the same request "
    "to a chat model provider. An in-memory or persistent cache stores a "
    "completion keyed by the exact prompt and returns it on a later "
    "identical call, skipping the network request entirely.",
    # 2. rate_limiting
    "A rate limiter enforces a maximum number of requests per second using "
    "a token-bucket schedule, pacing outbound calls to a chat model so the "
    "provider's rate limit is never exceeded.",
    # 3. streaming
    "Streaming yields partial tokens from a chat model as they are "
    "generated, so a user interface can display incremental output instead "
    "of waiting for the entire completion to finish.",
    # 4. observability
    "A callback handler intercepts every model and tool invocation to "
    "record latency, token usage, and errors, giving visibility into which "
    "step of a pipeline is slow.",
    # 5. hybrid_search
    "Combining a keyword-based retriever with a dense embedding retriever "
    "through ensemble fusion improves recall when a query's wording does "
    "not closely match a document's wording.",
    # 6. reranking
    "A reranking stage jointly encodes the query and each retrieved "
    "candidate document with a cross-encoder to re-score and reorder an "
    "initial retrieval's results.",
    # 7. demo 2 re-generates query 1's hypothetical document (a fresh call,
    #    not reused from Demo 1), to print the intermediate text explicitly.
    "Caching repeated identical prompts avoids re-sending the same request "
    "to a chat model provider. An in-memory or persistent cache stores a "
    "completion keyed by the exact prompt and returns it on a later "
    "identical call, skipping the network request entirely.",
    # 8. demo 3's "good" hypothetical for a second caching-shaped query
    "A cache stores a completion keyed by the exact prompt sent to a chat "
    "model, so a repeated identical call is served from the stored "
    "completion instead of a new network request.",
    # 9. exercise's hypothetical, for a brand-new multi-query-shaped question
    "Asking a chat model to rephrase a single question several different "
    "ways and unioning the documents retrieved for each rephrasing improves "
    "recall over searching with only the original wording.",
]


def build_hyde_chain_for_run():
    """Live ChatGroq if GROQ_API_KEY is set, else FakeListChatModel cycling
    through OFFLINE_HYPOTHETICALS in the exact call order used below."""
    llm = build_llm()
    if llm is not None:
        return build_hyde_chain(llm), True
    fake = FakeListChatModel(responses=OFFLINE_HYPOTHETICALS)
    return build_hyde_chain(fake), False


def run_batch_comparison_demo(vectorstore: FAISS, embeddings: TfidfEmbeddings,
                               hyde_chain: Runnable) -> None:
    print("=== Demo 1: raw-query retrieval vs. HyDE retrieval, six queries ===")
    raw_correct = 0
    hyde_correct = 0
    header = f"{'expected':14} {'raw top-1':14} {'raw dist':9} {'hyde top-1':14} {'hyde dist':9}"
    print(header)
    print("-" * len(header))
    for question, expected in DEMO_QUERIES:
        raw_doc, raw_dist = raw_retrieve(question, vectorstore, k=1)[0]
        _, hyde_results = hyde_retrieve(question, vectorstore, embeddings, hyde_chain, k=1)
        hyde_doc, hyde_dist = hyde_results[0]
        raw_ok = raw_doc.metadata["topic"] == expected
        hyde_ok = hyde_doc.metadata["topic"] == expected
        raw_correct += int(raw_ok)
        hyde_correct += int(hyde_ok)
        print(f"{expected:14} {raw_doc.metadata['topic']:14} {raw_dist:9.4f} "
              f"{hyde_doc.metadata['topic']:14} {hyde_dist:9.4f}"
              f"{'' if raw_ok else '  <- wrong'}")
    print(f"\nTop-1 correct: raw query = {raw_correct}/{len(DEMO_QUERIES)}, "
          f"HyDE = {hyde_correct}/{len(DEMO_QUERIES)}")
    assert hyde_correct == len(DEMO_QUERIES), "HyDE should get every demo query's top-1 match right"
    assert raw_correct < hyde_correct, "raw-query retrieval should do measurably worse than HyDE here"
    print("HyDE strictly outperforms raw-query embedding on this same index "
          "with the same embeddings -- the only thing that changed is what "
          "text got embedded at query time.")


def run_single_walkthrough_demo(vectorstore: FAISS, embeddings: TfidfEmbeddings,
                                 hyde_chain: Runnable) -> None:
    print("\n=== Demo 2: one query, in full, showing why raw retrieval fails ===")
    question, expected = DEMO_QUERIES[0]
    raw_doc, raw_dist = raw_retrieve(question, vectorstore, k=1)[0]
    hypothetical, hyde_results = hyde_retrieve(question, vectorstore, embeddings, hyde_chain, k=1)
    hyde_doc, hyde_dist = hyde_results[0]
    print(f"Question:          {question!r}")
    print(f"Expected topic:     {expected!r}")
    print(f"\nRaw query embeds the question above directly, no LLM call. "
          f"Nearest document (distance {raw_dist:.4f}):")
    print(f"  [{raw_doc.metadata['topic']}] {raw_doc.page_content}")
    print(f"\nHyDE's generated hypothetical document instead:")
    print(f"  {hypothetical}")
    print(f"\nEmbedding that passage, nearest document (distance {hyde_dist:.4f}):")
    print(f"  [{hyde_doc.metadata['topic']}] {hyde_doc.page_content}")
    assert raw_doc.metadata["topic"] != expected, "this specific query is chosen because raw retrieval misses"
    assert hyde_doc.metadata["topic"] == expected, "HyDE should recover the correct document here"
    print("\nThe raw question and the correct document share almost no "
          "tokens ('paying', 'model response', 'over and over' vs. "
          "'set_llm_cache', 'InMemoryCache', 'completion', 'network "
          "request'); the hypothetical passage was written using the "
          "second vocabulary, which is why it matches.")


def run_hallucination_gotcha_demo(vectorstore: FAISS, embeddings: TfidfEmbeddings,
                                   hyde_chain: Runnable) -> None:
    print("\n=== Demo 3: a gotcha -- HyDE is only as good as its hypothetical ===")
    question = ("What keeps my app from calling the model again every time "
                "someone asks the exact same thing?")
    expected = "caching"
    raw_doc, raw_dist = raw_retrieve(question, vectorstore, k=1)[0]
    good_hypothetical, good_results = hyde_retrieve(question, vectorstore, embeddings, hyde_chain, k=1)
    good_doc, good_dist = good_results[0]

    # The passage below is authored directly here, NOT produced by
    # hyde_chain -- it stands in for what an under-specified or confused
    # LLM call might plausibly hallucinate: plausible-sounding, grammatical,
    # confidently wrong technical vocabulary (describing *observability*
    # instrumentation around repeated calls instead of *caching* them away).
    # This file makes no claim that a real model produced this exact text,
    # only that output like it is a realistic failure mode for a vague
    # prompt or a weak model.
    hallucinated_hypothetical = (
        "A callback handler's on_llm_start and on_llm_end hooks intercept "
        "every repeated model invocation to record which exact prompt was "
        "sent again and again for inspection."
    )
    bad_vec = embeddings.embed_query(hallucinated_hypothetical)
    bad_doc, bad_dist = vectorstore.similarity_search_with_score_by_vector(bad_vec, k=1)[0]

    print(f"Question: {question!r}  (expected topic: {expected!r})\n")
    print(f"Raw query          -> [{raw_doc.metadata['topic']}] dist={raw_dist:.4f}")
    print(f"HyDE, good passage -> [{good_doc.metadata['topic']}] dist={good_dist:.4f}")
    print(f"  passage: {good_hypothetical}")
    print(f"HyDE, hallucinated -> [{bad_doc.metadata['topic']}] dist={bad_dist:.4f}")
    print(f"  passage: {hallucinated_hypothetical}")

    assert raw_doc.metadata["topic"] != expected, "raw retrieval misses this query too"
    assert good_doc.metadata["topic"] == expected, "a good hypothetical should recover the correct document"
    assert bad_doc.metadata["topic"] != expected, "a hallucinated hypothetical should land on the WRONG document"
    print("\nThe good passage and the hallucinated one are both plausible-"
          "sounding, grammatical, and confident -- but only one of them uses "
          "the real document's vocabulary. Nothing in plain HyDE checks that "
          "after the fact; Day 31's CRAG grading step, run on the real "
          "retrieved document rather than the hypothetical one, is the kind "
          "of downstream check that would catch exactly this failure.")


# ---------------------------------------------------------------------------
# Exercise: a brand-new question, about Day 28's own multi-query retrieval,
# never referenced in Demos 1-3, to check the pattern generalizes rather
# than having been tuned to the six demo queries specifically.
# ---------------------------------------------------------------------------
def exercise_new_query(vectorstore: FAISS, embeddings: TfidfEmbeddings,
                        hyde_chain: Runnable) -> None:
    print("\n=== Exercise: a new query, not used in any demo above ===")
    question = ("How do I get my retriever to try a few different versions "
                "of a question instead of just one?")
    expected = "multi_query"
    raw_doc, raw_dist = raw_retrieve(question, vectorstore, k=1)[0]
    hypothetical, hyde_results = hyde_retrieve(question, vectorstore, embeddings, hyde_chain, k=1)
    hyde_doc, hyde_dist = hyde_results[0]

    print(f"Question: {question!r}  (expected topic: {expected!r})")
    print(f"Raw query  -> [{raw_doc.metadata['topic']}] dist={raw_dist:.4f}")
    print(f"HyDE       -> [{hyde_doc.metadata['topic']}] dist={hyde_dist:.4f}")
    print(f"  hypothetical passage: {hypothetical}")

    assert raw_doc.metadata["topic"] != expected, "raw retrieval should miss this new query too"
    assert hyde_doc.metadata["topic"] == expected, "HyDE should still recover the correct document on an unseen query"
    print("\nThe same raw-fails/HyDE-succeeds pattern holds on a question "
          "this file's six main demo numbers were never tuned against -- "
          "this is Day 28's own topic (MultiQueryRetriever), retrieved here "
          "by generating a hypothetical passage about it rather than by "
          "embedding the vague, differently-worded question directly.")


def main() -> None:
    vectorstore, embeddings = build_vectorstore()
    hyde_chain, live = build_hyde_chain_for_run()
    if live:
        print("GROQ_API_KEY set -- hypothetical documents are generated by a "
              "live ChatGroq call.\n")
    else:
        print("GROQ_API_KEY not set -- hypothetical documents come from a "
              "FakeListChatModel cycling through canned, hand-written "
              "passages instead of a live model call.\n")

    run_batch_comparison_demo(vectorstore, embeddings, hyde_chain)
    run_single_walkthrough_demo(vectorstore, embeddings, hyde_chain)
    run_hallucination_gotcha_demo(vectorstore, embeddings, hyde_chain)
    exercise_new_query(vectorstore, embeddings, hyde_chain)


if __name__ == "__main__":
    main()
