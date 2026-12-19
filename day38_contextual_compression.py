"""
Day 38: Contextual Compression -- shrinking what a retriever hands to the
generation LLM, with LLMChainExtractor (rewrite each document down to only
its query-relevant excerpt) and LLMChainFilter (drop whole documents that
aren't relevant, without touching the ones that are), both wrapped in Day
27's exact same ContextualCompressionRetriever.

Day 27 (`day27_reranking.py`) introduced `BaseDocumentCompressor` and
`ContextualCompressionRetriever`, but its compressor -- `CrossEncoderReranker`
-- only ever RE-SCORES and RE-ORDERS a candidate list; every surviving
document's `page_content` passes through completely untouched, byte for
byte. That solves "which few documents are most relevant," not "how much
of each relevant document's text is actually relevant." Day 29's
`ParentDocumentRetriever` made that second problem concrete on purpose: it
deliberately returns big parent chunks for generous context, which means a
production RAG chain built on it is now paying to feed an LLM a lot of
surrounding text that never answers the question at all. Today's two
compressors attack exactly that: `LLMChainExtractor` asks an LLM to copy
out, *verbatim*, only the parts of a retrieved document that answer the
query (shrinking a long chunk down to one sentence, or dropping it
entirely if nothing in it is relevant), and `LLMChainFilter` asks a
cheaper yes/no question per document and keeps or drops it *whole* --
unlike the extractor, a kept document's content is never edited at all.
Both are ordinary `BaseDocumentCompressor` implementations, so both plug
into the identical `ContextualCompressionRetriever` wrapper Day 27 already
built; the wrapper never cared whether its compressor reorders (Day 27),
extracts (today), or just keeps-or-drops (today) -- that is the entire
point of the interface.

What the concept is: `LLMChainExtractor.from_llm(llm)` builds an LCEL
chain -- a `PromptTemplate` asking the model to "extract any part of the
context *AS IS* that is relevant... If none of the context is relevant
return NO_OUTPUT", piped through the LLM and a `NoOutputParser` that maps
the literal sentinel string `"NO_OUTPUT"` to an empty string. Its
`compress_documents(documents, query)` calls that chain once per document
and returns a *new* `Document` whose `page_content` is the extracted
text, silently dropping any document whose output came back empty.
`LLMChainFilter.from_llm(llm)` builds a different chain -- a prompt asking
only "is this context relevant to this question, YES or NO" piped through
a `BooleanOutputParser` -- and its `compress_documents` batches that
yes/no judgment over every candidate document at once, returning the
*original, unmodified* `Document` objects for every "YES" and nothing at
all for every "NO". `DocumentCompressorPipeline` chains compressors
together in sequence (today: `LLMChainFilter` first, `LLMChainExtractor`
second), feeding one compressor's surviving documents into the next.

Why it matters: every retrieved document an LLM never needed to read is
pure cost -- more input tokens, more latency, more opportunity for
irrelevant text to distract or mislead the final generation step, the
exact failure Day 31's corrective-RAG grading step was built to catch
*after* generation; contextual compression intervenes earlier, before
generation ever runs. `LLMChainFilter` is the cheap, coarse pass: one
short YES/NO judgment per document, costing a small, bounded output no
matter how long the document is. `LLMChainExtractor` is the expensive,
precise pass: it has to read the *entire* document and reproduce the
relevant span, so its output (and therefore its cost) scales with however
much of the document the model echoes back. Running the expensive
extractor on every candidate, including ones a cheap filter could already
tell you are irrelevant, wastes exactly the calls that cost the most --
which is why Demo 3 below chains filter-then-extract and measures the
expensive calls saved directly, and why the gain only gets more lopsided
as the candidate set grows (a first-stage retriever handing over 20
candidates to find 2 relevant ones pays for 20 expensive extractions
without a filter pass, or 20 cheap filters plus 2 expensive extractions
with one).

Practical implementation: `day38_contextual_compression.py` builds a six-
document corpus (topics from Days 18-25) where every document is wrapped
in identical generic wiki-page boilerplate around one topic-specific
sentence, so that extraction has an obvious, measurable needle to find.
Demo 1 compresses a single retrieved document with `LLMChainExtractor`
through `ContextualCompressionRetriever` and confirms the extracted text
is strictly shorter than, and a verbatim substring of, the original.
Demo 2 runs `LLMChainFilter` over four retrieved candidates (one relevant,
three not) and confirms the single survivor's content is *identical* to
the original -- the direct contrast with Demo 1's edited content. Demo 3
chains `LLMChainFilter` into `LLMChainExtractor` with
`DocumentCompressorPipeline` and, using a call-counting `FakeListChatModel`
subclass, measures that the pipeline pays for only 1 expensive extraction
call versus 4 when extraction alone runs on every candidate. Demo 4 is
the error-handling gotcha, found directly in `LLMChainFilter`'s own
source: `BooleanOutputParser` raises `ValueError` on an ambiguous or
missing YES/NO reply, uncaught anywhere inside `compress_documents`, which
means ONE malformed judgment anywhere in a batch aborts the *entire*
filtering step -- confirmed live against the real installed library, then
worked around with a `safe_llm_chain_filter()` wrapper that judges
documents one at a time and defaults to keeping a document whenever its
own judgment call fails, rather than losing the whole candidate set to
one bad reply. The exercise runs a brand-new query (about Day 25's
semantic caching, never used in Demos 1-3) through the full filter-then-
extract pipeline end to end. No new dependencies --
`langchain-classic` (already in `requirements.txt` since Day 26) supplies
`ContextualCompressionRetriever`, `LLMChainExtractor`, `LLMChainFilter`,
and `DocumentCompressorPipeline` directly.
"""

import os
from typing import List, Tuple

from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

try:
    from langchain_community.vectorstores import FAISS
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-community' and 'faiss-cpu'. Install "
        "with: pip install langchain-community faiss-cpu"
    ) from exc

try:
    # ContextualCompressionRetriever (Day 27) and the document-compressors
    # package both live in the standalone `langchain-classic` package, same
    # as Day 26/27 already noted for EnsembleRetriever/CrossEncoderReranker.
    from langchain_classic.retrievers.contextual_compression import (
        ContextualCompressionRetriever,
    )
    from langchain_classic.retrievers.document_compressors import (
        DocumentCompressorPipeline,
        LLMChainExtractor,
        LLMChainFilter,
    )
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langchain-classic'. Install with: "
        "pip install langchain-classic"
    ) from exc

try:
    from langchain_groq import ChatGroq
except ImportError:  # pragma: no cover - optional dependency
    ChatGroq = None  # type: ignore[assignment,misc]

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Day 5/26-37-style TF-IDF embeddings, rebuilt standalone here. Fit ONCE on
# the corpus below and never refit.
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
# Corpus: six documents, each one topic-specific sentence wrapped in
# IDENTICAL generic boilerplate, standing in for a realistically long
# retrieved chunk (Day 29's ParentDocumentRetriever problem) where only a
# small fraction of the text actually answers any one question.
# ---------------------------------------------------------------------------
INTRO = (
    "This note is one entry on a longer internal engineering wiki page that "
    "indexes several unrelated reliability topics together for convenience. "
)
OUTRO = (
    " The rest of this wiki page goes on to cover unrelated on-call rotation "
    "schedules and deployment-checklist boilerplate that answers no single "
    "technical question on its own."
)

CORPUS: List[Tuple[str, str, str]] = [
    ("rate_limiting", "day23_rate_limiting",
     "InMemoryRateLimiter paces outgoing requests with a token-bucket "
     "algorithm: tokens refill at a steady rate and every request consumes "
     "one, smoothing a burst of calls into a steady stream instead of a "
     "single spike against the provider."),
    ("fallbacks_retries", "day22_fallbacks_retries",
     "with_retry() wraps a Runnable so a failed call is automatically "
     "retried with exponential backoff, and with_fallbacks() lets a list "
     "of alternate Runnables be tried in order whenever the primary one "
     "raises, with no change to calling code."),
    ("callbacks_observability", "day20_callbacks_observability",
     "A custom BaseCallbackHandler's on_llm_start/on_llm_end/on_tool_start "
     "hooks trace every LLM, tool, and chain event for a single invocation "
     "without modifying the chain itself."),
    ("evaluation", "day18_evaluation",
     "Grading a RAG pipeline's groundedness means checking whether its "
     "generated answer is actually supported by the retrieved context, "
     "rather than eyeballing whether the answer merely sounds plausible."),
    ("structured_output", "day19_structured_output",
     "with_structured_output(Schema) asks a chat model to return a "
     "Pydantic object directly, validated against the schema's own "
     "fields, instead of free-form text a separate parser has to "
     "interpret afterward."),
    ("semantic_caching", "day25_semantic_caching",
     "A semantic cache keys a stored completion by its prompt's embedding "
     "instead of its exact text, so a later paraphrased prompt can still "
     "hit the cache instead of paying for a fresh LLM call."),
]

NO_OUTPUT_SENTINEL = "NO_OUTPUT"  # NoOutputParser's default no_output_str


def sentence_for(topic: str) -> str:
    return next(sent for t, _src, sent in CORPUS if t == topic)


def build_corpus_documents() -> List[Document]:
    return [
        Document(page_content=INTRO + sent + OUTRO, metadata={"topic": topic, "source": source})
        for topic, source, sent in CORPUS
    ]


def build_vectorstore() -> FAISS:
    docs = build_corpus_documents()
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    return FAISS.from_documents(docs, embeddings)


def topics_of(docs) -> List[str]:
    return [d.metadata["topic"] for d in docs]


# ---------------------------------------------------------------------------
# A FakeListChatModel subclass that counts every call it actually serves.
# Plain FakeListChatModel's own `.i` field CYCLES back to 0 once it reaches
# the end of `responses` (and never advances past 0 at all if there is only
# one response), so it cannot be read afterward as a total call count --
# Demo 3 needs a real, monotonically-increasing counter to measure exactly
# how many (expensive) extraction calls each approach actually made.
# ---------------------------------------------------------------------------
class CountingFakeListChatModel(FakeListChatModel):
    call_count: int = 0

    def _call(self, *args, **kwargs) -> str:
        self.call_count += 1
        return super()._call(*args, **kwargs)


def build_llm():
    if GROQ_API_KEY and ChatGroq is not None:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)
    return None


def build_extractor(llm) -> LLMChainExtractor:
    return LLMChainExtractor.from_llm(llm)


def build_filter(llm) -> LLMChainFilter:
    return LLMChainFilter.from_llm(llm)


# ---------------------------------------------------------------------------
# Demo 1: LLMChainExtractor through ContextualCompressionRetriever --
# confirm the compressed document is strictly shorter than, and a verbatim
# substring of, the original (the "AS IS, do not edit" contract the
# extractor's own prompt asks for).
# ---------------------------------------------------------------------------
DEMO1_QUESTION = "How does with_retry() make a LangChain call resilient to transient failures?"


def run_extraction_demo(vectorstore: FAISS, offline: bool) -> None:
    print("=== Demo 1: LLMChainExtractor -- shrink a retrieved document down to its relevant excerpt ===")
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 1})

    original_docs = base_retriever.invoke(DEMO1_QUESTION)
    original = original_docs[0]
    assert original.metadata["topic"] == "fallbacks_retries", \
        "the base retriever should surface the fallbacks_retries document first for this question"

    relevant_sentence = sentence_for("fallbacks_retries")
    extractor_llm = FakeListChatModel(responses=[relevant_sentence]) if offline else build_llm()
    extractor = build_extractor(extractor_llm)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=extractor, base_retriever=base_retriever
    )

    compressed_docs = compression_retriever.invoke(DEMO1_QUESTION)

    print(f"Question: {DEMO1_QUESTION!r}")
    print(f"\nOriginal retrieved document ({len(original.page_content)} chars):")
    print(f"  {original.page_content!r}")
    print(f"\nCompressed document(s): {len(compressed_docs)} returned")
    for doc in compressed_docs:
        print(f"  ({len(doc.page_content)} chars) {doc.page_content!r}")

    assert len(compressed_docs) == 1, "the one relevant document should survive extraction"
    compressed = compressed_docs[0]
    assert len(compressed.page_content) < len(original.page_content), \
        "the extracted excerpt should be strictly shorter than the padded original"
    if offline:
        # Offline the canned response IS the exact relevant sentence, so the
        # "AS IS, do not edit" contract can be checked exactly.
        assert compressed.page_content == relevant_sentence
        assert compressed.page_content in original.page_content, \
            "the extracted text should be a verbatim substring of the original document"
        reduction = 100 * (1 - len(compressed.page_content) / len(original.page_content))
        print(f"\nExtraction kept the verbatim relevant sentence and dropped the rest "
              f"of the boilerplate: {reduction:.0f}% shorter.")
    else:
        print("\n(Live ChatGroq call -- wording may paraphrase slightly despite the "
              "extractor's own 'AS IS' instruction, so only the length-reduction "
              "invariant is asserted here, not an exact substring match.)")


# ---------------------------------------------------------------------------
# Demo 2: LLMChainFilter through ContextualCompressionRetriever -- confirm
# the single survivor's content is IDENTICAL to the original (unedited),
# the direct contrast with Demo 1's rewritten content.
# ---------------------------------------------------------------------------
DEMO2_QUESTION = "How do with_retry() and with_fallbacks() make LLM calls resilient to failures?"
DEMO2_EXPECTED_SURVIVOR = "fallbacks_retries"


def run_filter_demo(vectorstore: FAISS, offline: bool) -> None:
    print("\n=== Demo 2: LLMChainFilter -- keep or drop whole documents, never edit them ===")
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    candidates = base_retriever.invoke(DEMO2_QUESTION)
    candidate_topics = topics_of(candidates)
    print(f"Question: {DEMO2_QUESTION!r}")
    print(f"4 retrieved candidates (1 relevant, 3 not): {candidate_topics}")

    # One YES/NO judgment per candidate, in the exact order the retriever
    # returned them.
    verdicts = ["YES" if t == DEMO2_EXPECTED_SURVIVOR else "NO" for t in candidate_topics]
    filter_llm = FakeListChatModel(responses=verdicts) if offline else build_llm()
    doc_filter = build_filter(filter_llm)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=doc_filter, base_retriever=base_retriever
    )

    filtered_docs = compression_retriever.invoke(DEMO2_QUESTION)
    print(f"\nSurvivors after filtering: {topics_of(filtered_docs)}")

    if offline:
        assert topics_of(filtered_docs) == [DEMO2_EXPECTED_SURVIVOR], \
            "only the genuinely relevant candidate should survive the filter"
        survivor = filtered_docs[0]
        original = next(d for d in candidates if d.metadata["topic"] == DEMO2_EXPECTED_SURVIVOR)
        assert survivor.page_content == original.page_content, \
            "LLMChainFilter must return the ORIGINAL document untouched -- unlike " \
            "LLMChainExtractor in Demo 1, it never rewrites page_content"
        print("Survivor's content is byte-for-byte identical to the original "
              "retrieved document -- LLMChainFilter only ever keeps or drops, "
              "it never edits, which is exactly what makes it the cheaper of "
              "the two compressors.")
    else:
        print("(Live ChatGroq call -- the filter's YES/NO judgments may not "
              "reproduce this exact survivor list, so only printed here.)")


# ---------------------------------------------------------------------------
# Demo 3: the cost argument, measured -- DocumentCompressorPipeline([filter,
# extractor]) versus running the extractor alone on every candidate. Two
# independent CountingFakeListChatModel instances isolate exactly how many
# of the EXPENSIVE extraction calls each approach actually makes.
# ---------------------------------------------------------------------------
def run_pipeline_cost_demo(vectorstore: FAISS) -> None:
    print("\n=== Demo 3: filter-then-extract pipeline -- counting the expensive calls saved ===")
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    candidates = base_retriever.invoke(DEMO2_QUESTION)
    candidate_topics = topics_of(candidates)
    verdicts = ["YES" if t == DEMO2_EXPECTED_SURVIVOR else "NO" for t in candidate_topics]
    relevant_sentence = sentence_for(DEMO2_EXPECTED_SURVIVOR)

    # --- Baseline: LLMChainExtractor alone on all 4 candidates. Every
    # candidate pays for a full (expensive) extraction call, whether or
    # not it turns out to contain anything relevant. ---
    baseline_extractor_llm = CountingFakeListChatModel(
        responses=[relevant_sentence, NO_OUTPUT_SENTINEL, NO_OUTPUT_SENTINEL, NO_OUTPUT_SENTINEL]
    )
    baseline_extractor = build_extractor(baseline_extractor_llm)
    baseline_result = baseline_extractor.compress_documents(candidates, DEMO2_QUESTION)

    # --- Pipeline: LLMChainFilter (cheap) first, LLMChainExtractor
    # (expensive) only on whoever the filter lets through. ---
    pipeline_filter_llm = CountingFakeListChatModel(responses=verdicts)
    pipeline_extractor_llm = CountingFakeListChatModel(responses=[relevant_sentence])
    pipeline = DocumentCompressorPipeline(
        transformers=[build_filter(pipeline_filter_llm), build_extractor(pipeline_extractor_llm)]
    )
    pipeline_result = pipeline.compress_documents(candidates, DEMO2_QUESTION)

    print(f"Candidates: {candidate_topics}")
    print(f"\nExtractor alone -- extraction calls made: {baseline_extractor_llm.call_count} "
          f"(one per candidate, regardless of relevance)")
    print(f"  surviving topics: {topics_of(baseline_result)}")
    print(f"\nFilter-then-extract pipeline -- filter calls: {pipeline_filter_llm.call_count}, "
          f"extraction calls: {pipeline_extractor_llm.call_count}")
    print(f"  surviving topics: {topics_of(pipeline_result)}")

    assert topics_of(baseline_result) == [DEMO2_EXPECTED_SURVIVOR]
    assert topics_of(pipeline_result) == [DEMO2_EXPECTED_SURVIVOR]
    assert baseline_extractor_llm.call_count == 4, "extractor-alone pays for 4 extraction calls"
    assert pipeline_filter_llm.call_count == 4, "the filter still judges all 4 candidates"
    assert pipeline_extractor_llm.call_count == 1, \
        "the pipeline should only run the expensive extractor on the 1 survivor the filter kept"
    assert pipeline_extractor_llm.call_count < baseline_extractor_llm.call_count, \
        "the pipeline must make strictly fewer expensive extraction calls than extraction alone"

    print(f"\nBoth approaches land on the identical, correctly-compressed result, but the "
          f"pipeline pays for only {pipeline_extractor_llm.call_count} expensive extraction "
          f"call instead of {baseline_extractor_llm.call_count} -- here the pipeline's total "
          f"call count ({pipeline_filter_llm.call_count + pipeline_extractor_llm.call_count}) "
          f"is actually higher than extraction alone's ({baseline_extractor_llm.call_count}) "
          f"because the filter's cheap calls still count as calls; the win only shows up at "
          f"realistic scale, where a first-stage retriever hands over far more candidates than "
          f"survive, and a short YES/NO judgment is far cheaper per call than reproducing an "
          f"entire relevant excerpt.")


# ---------------------------------------------------------------------------
# Demo 4: the gotcha, confirmed against the real installed library --
# BooleanOutputParser raises ValueError on an ambiguous/missing YES-or-NO
# reply, and LLMChainFilter.compress_documents never catches it, so ONE bad
# judgment anywhere in the batch aborts the WHOLE filtering step. A safe
# wrapper judges documents one at a time and defaults to KEEPING a document
# whenever its own judgment call fails, instead of losing every document
# -- including ones already judged relevant -- to one malformed reply.
# ---------------------------------------------------------------------------
def safe_llm_chain_filter(
    doc_filter: LLMChainFilter, documents: List[Document], query: str, default_keep: bool = True
) -> List[Document]:
    """Like LLMChainFilter.compress_documents, but judges one document at a
    time and never lets one malformed verdict discard the rest of the
    batch. A document whose own judgment call raises is kept or dropped
    according to `default_keep` instead of propagating the exception."""
    kept = []
    for doc in documents:
        chain_input = doc_filter.get_input(query, doc)
        try:
            include_doc = doc_filter.llm_chain.invoke(chain_input)
        except ValueError as e:
            print(f"  [safe_llm_chain_filter] judgment failed for topic "
                  f"{doc.metadata.get('topic')!r} ({e}); defaulting to "
                  f"default_keep={default_keep}")
            include_doc = default_keep
        if include_doc:
            kept.append(doc)
    return kept


def run_error_handling_demo(vectorstore: FAISS) -> None:
    print("\n=== Demo 4: one ambiguous reply aborts the whole filter batch -- confirmed, then worked around ===")
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    candidates = base_retriever.invoke(DEMO2_QUESTION)
    candidate_topics = topics_of(candidates)
    print(f"3 candidates: {candidate_topics}")

    # fallbacks_retries -> clearly YES, the next candidate -> deliberately
    # ambiguous (neither YES nor NO appears), last candidate -> clearly NO.
    malformed_verdicts = ["YES", "Maybe, hard to say", "NO"]
    broken_llm = FakeListChatModel(responses=malformed_verdicts)
    broken_filter = build_filter(broken_llm)

    try:
        broken_filter.compress_documents(candidates, DEMO2_QUESTION)
        raise AssertionError("expected a ValueError from the ambiguous verdict, got none")
    except ValueError as e:
        print(f"\nLLMChainFilter.compress_documents() raised: {type(e).__name__}: {e}")
        print("Note this means even the FIRST candidate's clear 'YES' is lost -- "
              "the whole batch call failed before any survivors could be returned.")

    recovery_llm = FakeListChatModel(responses=malformed_verdicts)
    recovery_filter = build_filter(recovery_llm)
    recovered = safe_llm_chain_filter(recovery_filter, candidates, DEMO2_QUESTION, default_keep=True)
    print(f"\nsafe_llm_chain_filter() recovered: {topics_of(recovered)}")

    assert topics_of(recovered) == candidate_topics[:2], \
        "the safe wrapper should keep the clear YES, default-keep the ambiguous one, and drop the clear NO"
    print("The clear 'YES' survives, the ambiguous reply is kept under the "
          "safe default rather than silently discarded, and the clear 'NO' "
          "is still dropped -- no document is lost to a parsing error.")


# ---------------------------------------------------------------------------
# Exercise: a brand-new query (Day 25's semantic caching), never referenced
# in Demos 1-3, run through the full filter-then-extract pipeline end to
# end.
# ---------------------------------------------------------------------------
EXERCISE_QUESTION = (
    "How does a semantic cache decide a paraphrased prompt should still "
    "count as a cache hit?"
)
EXERCISE_EXPECTED_SURVIVOR = "semantic_caching"


def run_exercise(vectorstore: FAISS, offline: bool) -> None:
    print("\n=== Exercise: a new question, through the full filter-then-extract pipeline ===")
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    candidates = base_retriever.invoke(EXERCISE_QUESTION)
    candidate_topics = topics_of(candidates)
    print(f"Question: {EXERCISE_QUESTION!r}")
    print(f"4 retrieved candidates: {candidate_topics}")

    verdicts = ["YES" if t == EXERCISE_EXPECTED_SURVIVOR else "NO" for t in candidate_topics]
    relevant_sentence = sentence_for(EXERCISE_EXPECTED_SURVIVOR)

    if offline:
        filter_llm = FakeListChatModel(responses=verdicts)
        extractor_llm = FakeListChatModel(responses=[relevant_sentence])
    else:
        filter_llm = extractor_llm = build_llm()

    pipeline = DocumentCompressorPipeline(
        transformers=[build_filter(filter_llm), build_extractor(extractor_llm)]
    )
    result = pipeline.compress_documents(candidates, EXERCISE_QUESTION)

    print(f"\nPipeline result: {len(result)} document(s) survived")
    for doc in result:
        print(f"  topic={doc.metadata['topic']!r} ({len(doc.page_content)} chars): {doc.page_content!r}")

    assert topics_of(result) == [EXERCISE_EXPECTED_SURVIVOR], \
        "the filter stage should let through only the semantic_caching candidate"
    if offline:
        assert result[0].page_content == relevant_sentence
        assert result[0].page_content in candidates[candidate_topics.index(EXERCISE_EXPECTED_SURVIVOR)].page_content
        print("\nThe pipeline both (a) correctly dropped every irrelevant "
              "candidate and (b) shrank the surviving document down to its "
              "verbatim relevant sentence -- the same two-stage pattern as "
              "Demo 3, generalized to a brand-new query.")
    else:
        print("\n(Live ChatGroq call -- printed above; exact wording not asserted.)")


def main() -> None:
    vectorstore = build_vectorstore()
    offline = not (GROQ_API_KEY and ChatGroq is not None)
    if offline:
        print("GROQ_API_KEY not set -- every extraction and filter judgment "
              "comes from FakeListChatModel instances cycling through "
              "canned, hand-written replies instead of a live model call.\n")
    else:
        print("GROQ_API_KEY set -- extraction and filtering use real "
              "ChatGroq calls (Demo 3's call-counting comparison always "
              "runs offline, since it measures call counts, not wording).\n")

    run_extraction_demo(vectorstore, offline)
    run_filter_demo(vectorstore, offline)
    run_pipeline_cost_demo(vectorstore)
    run_error_handling_demo(vectorstore)
    run_exercise(vectorstore, offline)


if __name__ == "__main__":
    main()
