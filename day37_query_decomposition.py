"""
Day 37: Query Decomposition -- splitting ONE compound question into several
independent sub-questions, retrieving and answering each separately, then
synthesizing the sub-answers into a single final answer.

Several earlier days already reshape a query before it hits the retriever,
but every one of them still treats the question as carrying exactly ONE
information need. Day 28 (MultiQueryRetriever) rephrases a single question
several different ways and unions the results -- more phrasings of the SAME
underlying need. Day 30 (self-querying) splits a question into a semantic
part and a structured metadata filter, but the semantic part stays one
question. Day 35 (semantic routing) decides which of several corpora to
search, never splits the question itself. Day 36 (HyDE) changes WHAT gets
embedded (a hypothetical passage instead of the raw question) but still
embeds one thing, once. None of them handle a question like "how do I pause
a graph for human approval, and separately, how do I run several LLM calls
concurrently?" -- a single sentence that actually asks for two unrelated
facts. Fed to any single-shot retriever as one string, a compound question
like that is dominated by whichever sub-topic's vocabulary happens to
overlap more with the corpus; this project's TF-IDF embeddings (Day 5
onward) make that failure mechanical rather than theoretical, the same
vocabulary-overlap mechanism Day 36 exploited in the opposite direction.

Query decomposition's fix: ask an LLM to split the compound question into a
small list of independent, self-contained sub-questions, retrieve and
answer each one separately against the SAME corpus and retriever, then ask
the LLM to synthesize the sub-answers into one coherent final answer. This
costs more LLM calls than a single-shot query (one call to decompose, one
per sub-question, one to synthesize) in exchange for actually covering every
part of what was asked -- the opposite trade from Day 35 (which removes an
LLM call from the hot path) and the same-shaped trade as Day 36 (spend more
up front for better coverage), but spent on BREADTH across sub-topics
instead of vocabulary matching within one.

What the concept is: `SubQuestions(BaseModel)` is a small Pydantic schema
(`questions: list[str]`, Day 19's modeling style) parsed out of the LLM's
raw text reply with a `PydanticOutputParser`, the same model-agnostic,
prompt-based approach Day 19 used for its second (non-tool-calling) path --
chosen here on purpose because it works identically against a live
`ChatGroq` call or an offline `FakeListChatModel`, neither of which needs
native tool-calling support for this.

Important components and how they work: `build_decomposition_chain(llm)` is
`prompt | llm | StrOutputParser()`, where the prompt's system message
embeds `parser.get_format_instructions()` (Day 19's exact pattern) asking
for a JSON object with one `questions` list. `decompose_question(question,
chain, parser)` runs that chain and feeds the raw string straight into
`parser.parse(...)`; if the reply isn't valid JSON, or the parsed object
fails `SubQuestions`'s own `min_length=1` validation, a caught
`(OutputParserException, ValidationError)` falls back to treating the
*original* question as a single sub-question of itself -- decomposition
degrades to Day 5-style single-shot retrieval instead of raising, which
matters because a malformed decomposition should never be worse than not
decomposing at all. `answer_subquestion(sub_q, vectorstore, chain, k)`
retrieves top-`k` documents for ONE sub-question and asks the LLM to answer
using only that context (Day 6's retrieval-augmented-generation shape,
repeated once per sub-question). `synthesize(question, sub_answers, chain)`
is the final LLM call, combining every sub-answer into one response to the
*original* compound question.

Why it matters: a user's real question is very often compound ("what's X,
and how is it different from Y, and when would I use Z instead") even when
it reads as one grammatical sentence, and a RAG pipeline tuned only for
single-topic recall (Days 26-30) silently answers the easiest third of it
while looking like it answered the whole thing -- a correctness gap that
produces no error, just an incomplete answer, which is why Demo 1 below
counts topic coverage directly rather than asserting an improvement.

Practical implementation: `day37_query_decomposition.py` builds an eight-
document corpus covering eight of this project's own earlier topics (Days
7/14/15/16/24/25/30/31). Demo 1 compares a naive single-shot retrieval
against decomposition on one two-part compound question and counts how
many of the two expected topics each approach actually surfaces. Demo 2 is
a full worked example: decompose, retrieve-and-answer each sub-question,
and print the synthesized final answer. Demo 3 measures the latency/cost
trade directly (number of LLM calls, timed with an artificial per-call
`FakeListChatModel(sleep=...)`, Day 21/23/35's pattern) between the naive
one-call path and the decomposition path's one-plus-per-sub-question-plus-
one calls. Demo 4 is the error-handling gotcha: a genuinely malformed
decomposition reply is fed to the parser directly, confirmed to raise, and
`decompose_question`'s own fallback is confirmed to recover the original
question as a single sub-question rather than propagating the exception.
The exercise runs a brand-new three-part compound question (Days 24 +
25 + 31, never used in Demos 1-3) end to end and confirms all three topics
are covered. No new dependencies -- `pydantic` and `langchain-core` are
already in `requirements.txt` since Day 19; `langchain-community` and
`faiss-cpu` since Day 5/26. No new environment variables; `.env.example`
gains a paragraph noting the file needs none.
"""

import os
import time
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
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
# Day 5/26-36-style TF-IDF embeddings, rebuilt standalone here. Fit ONCE on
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
# Corpus: eight short, documentation-voice notes on eight of this project's
# own earlier topics, chosen so each pair used in a compound demo question
# shares little surface vocabulary with its partner.
# ---------------------------------------------------------------------------
CORPUS: List[Tuple[str, str, str]] = [
    ("conversation_memory", "day7_conversation_memory",
     "RunnableWithMessageHistory attaches a chat history store keyed by "
     "session id, so a chain automatically sees every prior message from "
     "the same ongoing conversation on its next call."),
    ("human_in_the_loop", "day14_human_in_the_loop",
     "An interrupt() call inside a LangGraph node pauses the graph's "
     "execution mid-run so a human reviewer can inspect or edit the "
     "current state before the graph is resumed."),
    ("persistent_checkpointing", "day15_persistent_checkpointing",
     "SqliteSaver writes a graph's checkpointed state to a SQLite file "
     "after every step, so an interrupted run can resume exactly where it "
     "left off even after the process restarts."),
    ("long_term_memory", "day16_long_term_memory",
     "A long-term memory store keyed by user id, separate from any single "
     "session's chat history, persists facts about a user across "
     "completely different conversations held on different days."),
    ("batch_async", "day24_batch_async",
     "Calling abatch() or gathering several ainvoke() coroutines runs "
     "multiple independent chat model requests concurrently over asyncio, "
     "instead of waiting for each one to finish before starting the next."),
    ("semantic_caching", "day25_semantic_caching",
     "A semantic cache stores a prior completion keyed by its prompt's "
     "embedding, so a later prompt that is merely a paraphrase, not an "
     "exact string match, can still be served from the cached result."),
    ("self_querying", "day30_self_querying_retrieval",
     "SelfQueryRetriever splits one question into a semantic search string "
     "plus a structured metadata filter, translating the filter into each "
     "vector store's own native filter syntax."),
    ("corrective_rag", "day31_corrective_rag",
     "A grading step scores each retrieved document's relevance and "
     "triggers a query rewrite or a web-search fallback whenever every "
     "retrieved document is judged irrelevant to the question."),
]


def build_corpus_documents() -> List[Document]:
    return [
        Document(page_content=text, metadata={"topic": topic, "source": source})
        for topic, source, text in CORPUS
    ]


def build_vectorstore() -> Tuple[FAISS, TfidfEmbeddings]:
    docs = build_corpus_documents()
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    return FAISS.from_documents(docs, embeddings), embeddings


def topics_of(docs: List[Document]) -> List[str]:
    return [d.metadata["topic"] for d in docs]


# ---------------------------------------------------------------------------
# Decomposition: a small Pydantic schema, parsed out of raw LLM text with
# PydanticOutputParser -- Day 19's model-agnostic path, chosen because it
# works identically against a live ChatGroq call and an offline
# FakeListChatModel, neither of which needs native tool-calling for this.
# ---------------------------------------------------------------------------
class SubQuestions(BaseModel):
    questions: List[str] = Field(
        ...,
        min_length=1,
        max_length=4,
        description="Independent, self-contained sub-questions that together cover everything the original question asked.",
    )


DECOMPOSITION_PARSER = PydanticOutputParser(pydantic_object=SubQuestions)

DECOMPOSITION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "The user's question may ask for more than one distinct piece of "
     "information in a single sentence. Split it into the smallest number "
     "of independent, self-contained sub-questions that together cover "
     "everything asked -- do not add sub-questions for things that were "
     "not asked, and do not split a single-topic question unnecessarily. "
     "Each sub-question must stand on its own, with no pronouns referring "
     "back to the original sentence.\n{format_instructions}"),
    ("human", "{question}"),
]).partial(format_instructions=DECOMPOSITION_PARSER.get_format_instructions())


def build_decomposition_chain(llm) -> Runnable:
    return DECOMPOSITION_PROMPT | llm | StrOutputParser()


def decompose_question(question: str, chain: Runnable, parser: PydanticOutputParser = DECOMPOSITION_PARSER) -> List[str]:
    """Decompose `question` into sub-questions. Falls back to treating the
    original question as its own single sub-question if the LLM's reply
    doesn't parse into a valid SubQuestions object -- a malformed
    decomposition should never be worse than skipping decomposition."""
    raw = chain.invoke({"question": question})
    try:
        parsed = parser.parse(raw)
        return parsed.questions
    except (OutputParserException, ValidationError):
        return [question]


# ---------------------------------------------------------------------------
# Per-sub-question retrieval + answering, and final synthesis.
# ---------------------------------------------------------------------------
SUBANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question in one concise sentence, using ONLY the "
     "provided context. If the context does not contain the answer, say "
     "so plainly instead of guessing."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def build_subanswer_chain(llm) -> Runnable:
    return SUBANSWER_PROMPT | llm | StrOutputParser()


def answer_subquestion(sub_q: str, vectorstore: FAISS, chain: Runnable, k: int = 1) -> Tuple[str, List[str], List[str]]:
    docs = vectorstore.similarity_search(sub_q, k=k)
    context = "\n".join(d.page_content for d in docs)
    answer = chain.invoke({"context": context, "question": sub_q})
    return answer, topics_of(docs), [d.metadata["source"] for d in docs]


SYNTHESIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Combine the following independently-answered sub-answers into one "
     "coherent, complete answer to the user's original question. Do not "
     "mention that the question was split up."),
    ("human", "Original question: {question}\n\nSub-answers:\n{sub_answers}"),
])


def build_synthesis_chain(llm) -> Runnable:
    return SYNTHESIS_PROMPT | llm | StrOutputParser()


def synthesize(question: str, sub_answers: List[str], chain: Runnable) -> str:
    sub_answers_text = "\n".join(f"- {a}" for a in sub_answers)
    return chain.invoke({"question": question, "sub_answers": sub_answers_text})


def decomposed_answer(
    question: str,
    vectorstore: FAISS,
    decompose_chain: Runnable,
    subanswer_chain: Runnable,
    synth_chain: Runnable,
    k: int = 1,
) -> Tuple[List[str], List[Tuple[str, str, List[str], List[str]]], str]:
    """Full pipeline: decompose -> retrieve+answer each sub-question ->
    synthesize. Returns (sub_questions, per-sub-question results, final)."""
    sub_questions = decompose_question(question, decompose_chain)
    results = []
    for sq in sub_questions:
        answer, topics, sources = answer_subquestion(sq, vectorstore, subanswer_chain, k=k)
        results.append((sq, answer, topics, sources))
    final = synthesize(question, [r[1] for r in results], synth_chain)
    return sub_questions, results, final


def build_llm():
    if GROQ_API_KEY and ChatGroq is not None:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)
    return None


# ---------------------------------------------------------------------------
# Demo 1: one two-part compound question, naive single-shot retrieval vs
# decomposition, counting topic coverage rather than asserting it.
# ---------------------------------------------------------------------------
DEMO1_QUESTION = (
    "How do I pause a LangGraph graph so a person can approve a step "
    "before it continues, and separately, how do I run several "
    "independent LLM calls concurrently instead of one at a time?"
)
DEMO1_EXPECTED_TOPICS = {"human_in_the_loop", "batch_async"}

DEMO1_DECOMPOSITION_REPLY = (
    '{"questions": '
    '["How do I pause a LangGraph graph so a person can approve a step '
    'before it continues?", '
    '"How do I run several independent LLM calls concurrently instead of '
    'one at a time?"]}'
)


def run_coverage_demo(vectorstore: FAISS, offline: bool) -> None:
    print("=== Demo 1: naive single-shot retrieval vs. decomposition -- topic coverage ===")
    # k=1 here stands in for a retriever tuned for ordinary, single-topic
    # questions (this project's own Day 6/26/27 retrievers all default to a
    # small fixed k) -- a realistic baseline, since nothing about a compound
    # question tells a fixed-k retriever it secretly needs twice the k.
    naive_docs = vectorstore.similarity_search(DEMO1_QUESTION, k=1)
    naive_topics = set(topics_of(naive_docs))

    decompose_llm = FakeListChatModel(responses=[DEMO1_DECOMPOSITION_REPLY]) if offline else build_llm()
    decompose_chain = build_decomposition_chain(decompose_llm)
    sub_questions = decompose_question(DEMO1_QUESTION, decompose_chain)
    decomposed_topics = set()
    for sq in sub_questions:
        docs = vectorstore.similarity_search(sq, k=1)
        decomposed_topics |= set(topics_of(docs))

    print(f"Compound question: {DEMO1_QUESTION!r}")
    print(f"Expected topics:    {sorted(DEMO1_EXPECTED_TOPICS)}")
    print(f"\nNaive single-shot retrieval (k=1 on the whole question):")
    print(f"  retrieved topics -> {sorted(naive_topics)}")
    print(f"\nDecomposition ({len(sub_questions)} sub-questions, k=1 each):")
    for sq in sub_questions:
        print(f"  sub-question: {sq!r}")
    print(f"  retrieved topics -> {sorted(decomposed_topics)}")

    assert decomposed_topics == DEMO1_EXPECTED_TOPICS, "decomposition should cover both expected topics exactly"
    missing = DEMO1_EXPECTED_TOPICS - naive_topics
    assert missing, "this demo question is chosen because naive single-shot retrieval should miss at least one expected topic"
    print(f"\nNaive retrieval missed: {sorted(missing)}")
    print("Decomposition covers every part of the compound question because "
          "each sub-question is retrieved on its own, instead of competing "
          "for the same top-k slots inside one combined query.")


# ---------------------------------------------------------------------------
# Demo 2: one full worked example, printed in full.
# ---------------------------------------------------------------------------
DEMO2_QUESTION = (
    "What's the difference between remembering the current conversation "
    "and remembering things about a user long-term, and separately, how "
    "does checkpointing let an interrupted graph resume after a restart?"
)

DEMO2_DECOMPOSITION_REPLY = (
    '{"questions": '
    '["What does conversation memory remember and how does it work?", '
    '"What does long-term memory remember and how is it different from '
    'conversation memory?", '
    '"How does checkpointing let a graph resume after a restart?"]}'
)
DEMO2_SUBANSWERS = [
    "Conversation memory, via RunnableWithMessageHistory, keeps every "
    "prior message from the current session, keyed by session id, so the "
    "chain automatically sees earlier turns of the SAME ongoing conversation.",
    "Long-term memory is keyed by user id instead of session id, and "
    "persists facts about a user across entirely separate conversations, "
    "unlike conversation memory which only covers one ongoing session.",
    "Persistent checkpointing (SqliteSaver) writes a graph's state to disk "
    "after every step so execution can resume exactly where it left off "
    "after a process restart -- a different concern from either memory "
    "mechanism, since it preserves in-progress graph state, not "
    "conversation content.",
]
DEMO2_SYNTHESIS = (
    "Conversation memory and long-term memory both let a chain recall "
    "information, but at different scopes: conversation memory (keyed by "
    "session id) remembers the current conversation's own turns, while "
    "long-term memory (keyed by user id) remembers facts about a user "
    "across separate sessions entirely. Checkpointing is a related but "
    "distinct mechanism -- it persists a graph's execution state to disk "
    "so an interrupted run can resume after a restart, rather than "
    "persisting conversation content."
)


def run_full_walkthrough_demo(vectorstore: FAISS, offline: bool) -> None:
    print("\n=== Demo 2: one compound question, decomposed, answered, and synthesized ===")
    if offline:
        decompose_llm = FakeListChatModel(responses=[DEMO2_DECOMPOSITION_REPLY])
        subanswer_llm = FakeListChatModel(responses=DEMO2_SUBANSWERS)
        synth_llm = FakeListChatModel(responses=[DEMO2_SYNTHESIS])
    else:
        decompose_llm = subanswer_llm = synth_llm = build_llm()

    decompose_chain = build_decomposition_chain(decompose_llm)
    subanswer_chain = build_subanswer_chain(subanswer_llm)
    synth_chain = build_synthesis_chain(synth_llm)

    sub_questions, results, final = decomposed_answer(
        DEMO2_QUESTION, vectorstore, decompose_chain, subanswer_chain, synth_chain, k=1
    )

    print(f"Original question: {DEMO2_QUESTION!r}\n")
    print(f"Decomposed into {len(sub_questions)} sub-questions:")
    for sq, answer, topics, sources in results:
        print(f"  Q: {sq}")
        print(f"     retrieved: {topics} ({sources})")
        print(f"     A: {answer}\n")
    print(f"Synthesized final answer:\n  {final}")

    assert len(sub_questions) >= 2, "this compound question should decompose into at least two sub-questions"
    all_topics = {t for _, _, topics, _ in results for t in topics}
    assert {"conversation_memory", "long_term_memory", "persistent_checkpointing"} <= all_topics, \
        "all three sub-topics asked about should be retrieved somewhere across the sub-questions"


# ---------------------------------------------------------------------------
# Demo 3: the cost side of the trade -- decomposition spends more LLM calls
# than a single-shot query, measured with artificial per-call latency
# (FakeListChatModel(sleep=...), Day 21/23/35's pattern) rather than
# asserted from the call count alone.
# ---------------------------------------------------------------------------
def run_cost_tradeoff_demo() -> None:
    print("\n=== Demo 3: decomposition's cost -- more LLM calls, measured ===")
    per_call_latency = 0.05

    naive_llm = FakeListChatModel(responses=["(a single-shot answer)"], sleep=per_call_latency)
    naive_chain = SUBANSWER_PROMPT | naive_llm | StrOutputParser()
    start = time.perf_counter()
    naive_chain.invoke({"context": "(whole corpus)", "question": DEMO1_QUESTION})
    naive_elapsed = time.perf_counter() - start

    decompose_llm = FakeListChatModel(responses=[DEMO1_DECOMPOSITION_REPLY], sleep=per_call_latency)
    subanswer_llm = FakeListChatModel(responses=["(sub-answer 1)", "(sub-answer 2)"], sleep=per_call_latency)
    synth_llm = FakeListChatModel(responses=["(final synthesized answer)"], sleep=per_call_latency)
    decompose_chain = build_decomposition_chain(decompose_llm)
    subanswer_chain = build_subanswer_chain(subanswer_llm)
    synth_chain = build_synthesis_chain(synth_llm)

    start = time.perf_counter()
    sub_questions = decompose_question(DEMO1_QUESTION, decompose_chain)
    for sq in sub_questions:
        subanswer_chain.invoke({"context": "(retrieved doc)", "question": sq})
    synth_chain.invoke({"question": DEMO1_QUESTION, "sub_answers": "- a\n- b"})
    decomposed_elapsed = time.perf_counter() - start

    naive_calls = 1
    decomposed_calls = 1 + len(sub_questions) + 1

    print(f"Simulated per-LLM-call latency: {per_call_latency:.3f}s")
    print(f"Naive single-shot path:  {naive_calls} LLM call,  {naive_elapsed:.3f}s")
    print(f"Decomposition path:      {decomposed_calls} LLM calls, {decomposed_elapsed:.3f}s "
          f"(1 decompose + {len(sub_questions)} sub-answers + 1 synthesize)")

    assert decomposed_calls > naive_calls, "decomposition should cost strictly more LLM calls than a single-shot query"
    assert decomposed_elapsed > naive_elapsed, "the extra calls should show up as measured extra wall-clock time"
    print("\nThis is the opposite trade from Day 35 (semantic routing removes "
          "an LLM call entirely) and the same-shaped trade as Day 36 (spend "
          "more up front) -- but spent on covering every sub-topic of a "
          "compound question, not on vocabulary matching within one.")


# ---------------------------------------------------------------------------
# Demo 4: error handling -- a malformed decomposition reply is confirmed to
# raise from the parser directly, and decompose_question()'s own fallback
# is confirmed to recover instead of propagating the exception.
# ---------------------------------------------------------------------------
def run_error_handling_demo() -> None:
    print("\n=== Demo 4: a malformed decomposition reply falls back safely ===")
    not_json_at_all = "Sure, here are some questions you might want answered!"
    try:
        DECOMPOSITION_PARSER.parse(not_json_at_all)
        raise AssertionError("expected OutputParserException, got no error")
    except OutputParserException as e:
        print(f"Direct parser.parse() on malformed text raised: {type(e).__name__}")

    empty_list_json = '{"questions": []}'
    try:
        DECOMPOSITION_PARSER.parse(empty_list_json)
        raise AssertionError("expected a validation failure for an empty questions list, got no error")
    except (OutputParserException, ValidationError) as e:
        print(f"Direct parser.parse() on an empty questions list raised: {type(e).__name__}")

    broken_llm = FakeListChatModel(responses=[not_json_at_all])
    broken_chain = build_decomposition_chain(broken_llm)
    recovered = decompose_question(DEMO1_QUESTION, broken_chain)
    print(f"\ndecompose_question() against that same broken reply recovered: {recovered!r}")
    assert recovered == [DEMO1_QUESTION], \
        "a malformed decomposition should fall back to the original question as its own single sub-question"
    print("A malformed decomposition degrades to Day 5-style single-shot "
          "retrieval instead of raising -- never worse than skipping "
          "decomposition entirely.")


# ---------------------------------------------------------------------------
# Exercise: a brand-new three-part compound question, never referenced in
# Demos 1-3, to check the pattern generalizes rather than having been tuned
# to the two-part demo question specifically.
# ---------------------------------------------------------------------------
EXERCISE_QUESTION = (
    "How do I run several LLM calls concurrently, how is a semantic cache "
    "different from an exact-match cache, and when does corrective RAG "
    "decide to fall back to a web search?"
)
EXERCISE_EXPECTED_TOPICS = {"batch_async", "semantic_caching", "corrective_rag"}
EXERCISE_DECOMPOSITION_REPLY = (
    '{"questions": '
    '["How do I run several LLM calls concurrently instead of one at a '
    'time?", '
    '"How is a semantic cache different from an exact-match cache?", '
    '"When does corrective RAG decide to fall back to a web search?"]}'
)
EXERCISE_SUBANSWERS = [
    "abatch() or gathering several ainvoke() coroutines over asyncio runs "
    "multiple independent chat model requests concurrently, instead of "
    "waiting for each to finish before starting the next.",
    "A semantic cache keys stored completions by prompt embedding, so a "
    "paraphrased repeat question can still hit the cache, unlike an "
    "exact-match cache which requires the identical prompt string.",
    "Corrective RAG's grading step falls back to a web search when every "
    "retrieved document is judged irrelevant to the question.",
]
EXERCISE_SYNTHESIS = (
    "Running several LLM calls concurrently (via abatch()/ainvoke()) is a "
    "performance technique, unrelated to caching. A semantic cache differs "
    "from an exact-match cache by keying on prompt embedding rather than "
    "exact text, so paraphrases still hit it. Corrective RAG specifically "
    "falls back to a web search only when every retrieved document is "
    "judged irrelevant to the question."
)


def run_exercise(vectorstore: FAISS, offline: bool) -> None:
    print("\n=== Exercise: a new three-part compound question ===")
    if offline:
        decompose_llm = FakeListChatModel(responses=[EXERCISE_DECOMPOSITION_REPLY])
        subanswer_llm = FakeListChatModel(responses=EXERCISE_SUBANSWERS)
        synth_llm = FakeListChatModel(responses=[EXERCISE_SYNTHESIS])
    else:
        decompose_llm = subanswer_llm = synth_llm = build_llm()

    decompose_chain = build_decomposition_chain(decompose_llm)
    subanswer_chain = build_subanswer_chain(subanswer_llm)
    synth_chain = build_synthesis_chain(synth_llm)

    sub_questions, results, final = decomposed_answer(
        EXERCISE_QUESTION, vectorstore, decompose_chain, subanswer_chain, synth_chain, k=1
    )
    all_topics = {t for _, _, topics, _ in results for t in topics}

    print(f"Question: {EXERCISE_QUESTION!r}")
    print(f"Decomposed into {len(sub_questions)} sub-questions:")
    for sq, answer, topics, sources in results:
        print(f"  Q: {sq}\n     retrieved: {topics}\n     A: {answer}\n")
    print(f"Synthesized final answer:\n  {final}")
    print(f"\nTopics covered: {sorted(all_topics)} (expected: {sorted(EXERCISE_EXPECTED_TOPICS)})")

    assert all_topics == EXERCISE_EXPECTED_TOPICS, \
        "decomposition should cover all three expected topics on a brand-new compound question"
    print("The same decompose/retrieve/synthesize pattern generalizes to a "
          "three-part question never used while building Demos 1-3.")


def main() -> None:
    vectorstore, _ = build_vectorstore()
    offline = not (GROQ_API_KEY and ChatGroq is not None)
    if offline:
        print("GROQ_API_KEY not set -- decomposition, sub-answers, and "
              "synthesis all come from FakeListChatModel instances cycling "
              "through canned, hand-written text instead of a live model "
              "call.\n")
    else:
        print("GROQ_API_KEY set -- decomposition, sub-answers, and "
              "synthesis are all real ChatGroq calls.\n")

    run_coverage_demo(vectorstore, offline)
    run_full_walkthrough_demo(vectorstore, offline)
    run_cost_tradeoff_demo()
    run_error_handling_demo()
    run_exercise(vectorstore, offline)


if __name__ == "__main__":
    main()
