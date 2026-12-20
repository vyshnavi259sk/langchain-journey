"""
Day 39: Self-RAG -- grading the GENERATION itself (not the retrieved
documents) and letting that grade drive a LangGraph cycle: regenerate when
the answer isn't grounded, broaden retrieval when it's grounded but doesn't
actually address the question, and give up honestly rather than loop
forever.

Day 31 (`day31_corrective_rag.py`) built a LangGraph state machine that
grades every retrieved DOCUMENT for relevance *before* generation ever
runs, escalating to a wider index when the first pass's documents graded
irrelevant. That closes one gap: a RAG chain stuffing empty-handed or
off-topic context into the prompt. It does not close a different one --
documents can grade "relevant" and the LLM can still (a) say something
the documents never actually support (a hallucination dropped in on top
of real context), or (b) answer some other, related question instead of
the one that was asked, even while staying perfectly grounded in what it
retrieved. Day 18 (`day18_evaluation.py`) already built a `score_
groundedness_lexical()` function that turns "is this answer supported by
its context" into a number -- but that file only ever *reports* the
number; nothing reads it back and decides what to do next. Self-RAG is
what happens when a grading step like Day 18's groundedness score, and a
second step asking "does this actually answer the question," are each
turned into a binary routing decision (Day 31's `GradeDocuments`-style
Pydantic schema) that feeds `add_conditional_edges` (Day 13's cyclic-graph
mechanism) -- the same shape Day 31 used for grading retrieval, pointed
instead at grading what the model just said.

What the concept is: after `generate` produces an answer from the
currently-retrieved documents, a `grade` node asks two separate binary
questions -- `GradeHallucination` ("is this generation supported by the
documents it was given?") and `GradeAnswer` ("does this generation
actually address the original question?") -- and a conditional edge reads
both grades to pick one of three next moves: loop back to `generate` with
the *same* documents (the generation was unsupported -- try again, bounded
by `generation_retries`), loop back through `transform_query` and
`retrieve` against a wider index (the generation was grounded but
off-topic -- the documents themselves were the problem, bounded by a
single-escalation `used_broader_retrieval` guard exactly like Day 31's
`used_fallback`), or stop (either the generation passed both grades, or
every guard has been exhausted and the graph gives an honest "I can't
answer this reliably" response instead of looping forever or guessing).

Important components and how they work:

- **`GradeHallucination(BaseModel)` / `GradeAnswer(BaseModel)`** -- two
  one-field Pydantic schemas (`binary_score: Literal["yes", "no"]`), the
  same shape as Day 31's `GradeDocuments`, now scoring the *generation*
  instead of a retrieved document. A real `ChatGroq` call binds each as a
  forced tool call via `with_structured_output` (Day 19's pattern); the
  offline stand-ins reuse Day 18's own metrics directly -- `score_
  groundedness_lexical(generation, context)` thresholded for hallucination,
  and a TF-IDF cosine similarity between the generation and the *original
  question* (Day 31's `_grading_vectorizer`, reused here) thresholded for
  answer relevance -- so both graders are the same Day 18/31 numbers this
  project already trusts, just read back as routing decisions instead of
  printed as a report.
- **Two guards, not one** -- `generation_retries` (an int, reset to 0
  every time retrieval changes) bounds how many times the SAME documents
  get a second generation attempt; `used_broader_retrieval` (a one-shot
  bool, Day 31's `used_fallback` exactly) bounds how many times the graph
  is allowed to decide the documents themselves were the problem and go
  back for more. Demo 4 below removes the first guard and reproduces Day
  31 Demo 4's result against the real installed `langgraph` library:
  `langgraph.errors.GraphRecursionError`, not a graceful stop.
- **`give_up` node** -- when every guard is exhausted, this node
  overwrites `generation` with an honest fallback message instead of
  letting a still-ungrounded or still-off-topic answer reach the state's
  final output, mirroring Day 31's "I don't have relevant information"
  fallback, now triggered by a different kind of grading failure.

Why it matters: a RAG pipeline that only grades retrieval (Day 31) is
blind to the single most common production failure of a RAG system --
the documents were fine, but the LLM generation still invented a detail,
answered a nearby question instead of the one asked, or both. Day 18
showed this is measurable; Self-RAG is what it looks like to actually act
on the measurement inside the same request, rather than only in a
post-hoc eval report.

Practical implementation: `day39_self_rag.py` builds a narrow primary
index (Days 6/9/20/24/31) and a wider fallback index that adds two more
notes (Days 18/38) only the fallback can find, the same two-tier design
as Day 31. Demo 1 is the happy path: a grounded, on-topic generation
passes both grades on the first try and the graph terminates in three
node visits. Demo 2 crafts a FakeListChatModel that returns a hallucinated
generation first and a grounded one second, and confirms the graph
regenerates exactly once and that the hallucinated text never reaches the
final state. Demo 3 crafts a generation that is grounded in the WRONG
retrieved document (so hallucination grading passes) but does not answer
the question, and confirms the graph escalates to the wider index via
`transform_query`, finds the right document, and regenerates a second
answer that passes both grades. Demo 4 proves both guards are load-
bearing: with the retry cap removed and a generator that always
hallucinates the same text, the graph raises `GraphRecursionError`;
restored, it terminates via `give_up` with an honest answer instead. The
exercise re-grades Demo 2's hallucinated generation at a lenient and a
strict `HALLUCINATION_THRESHOLD` and confirms the binary grade actually
flips, the same tuning-knob point Day 31's exercise made for
`RELEVANCE_THRESHOLD`. Demos 2 and 4 always use FakeListChatModel
regardless of `GROQ_API_KEY`, the same choice Day 38 made for its own
call-counting and parser-gotcha demos -- they test the graph's control
flow, which has to be deterministic to assert, not generation quality.
A separate `live_smoke_test()` exercises the real `with_structured_output`
graders and a real `ChatGroq` generation end to end, but only runs when
`GROQ_API_KEY` is set. No new dependencies -- `langgraph` is already in
`requirements.txt` since Day 31; `pydantic`, `scikit-learn`,
`langchain-community`, and `faiss-cpu` since Days 5/19/26. No new
environment variables; `.env.example` gains a paragraph noting the file
needs none for its core demos.
"""

import os
import re
from typing import List, Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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
    from langgraph.graph import StateGraph, START, END
    from langgraph.errors import GraphRecursionError
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "This script needs 'langgraph'. Install with: pip install langgraph"
    ) from exc

try:
    from langchain_groq import ChatGroq
except ImportError:  # pragma: no cover - optional dependency
    ChatGroq = None  # type: ignore[assignment,misc]

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

HALLUCINATION_THRESHOLD = 0.5  # content-word overlap, Day 18's lexical scorer
ANSWER_RELEVANCE_THRESHOLD = 0.12  # TF-IDF cosine similarity, Day 31's scale
MAX_GENERATION_RETRIES = 2  # total generate() calls allowed per retrieval pass


# ---------------------------------------------------------------------------
# 1. Two-tier corpus, exactly Day 31's design: a narrow primary index and a
#    wider fallback index sharing one fitted embedding space.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """Same minimal, local, offline Embeddings backend as Days 5/26/31 --
    no API key, fits once on the corpus it first sees."""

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
        return self._vectorizer.transform(texts).toarray().astype(float).tolist()

    def embed_query(self, text: str) -> List[float]:
        if not self._fitted:
            raise RuntimeError("TfidfEmbeddings must be fitted before embedding a query.")
        return self._vectorizer.transform([text]).toarray().astype(float)[0].tolist()


PRIMARY_NOTES = [
    ("A RAG chain wires RunnableParallel(context=retriever, question="
     "RunnablePassthrough()) into a prompt and an LLM, so the model answers "
     "using retrieved context instead of its own unaided memory.",
     "day6_retrieval_rag"),
    ("ChatGroq.bind_tools lets the model request a function call by name "
     "and arguments; the application executes it and feeds the result back "
     "as a ToolMessage for the model's next turn.",
     "day9_tool_calling"),
    ("A custom BaseCallbackHandler records every chain, LLM, and tool "
     "lifecycle event, giving a running pipeline structured visibility "
     "into what it actually did on a single invocation.",
     "day20_callbacks_observability"),
    ("ainvoke and batch() run several independent LLM calls concurrently "
     "instead of one at a time, cutting total wall-clock time for "
     "embarrassingly parallel work.",
     "day24_batch_async"),
    ("A LangGraph state machine can grade every retrieved document for "
     "relevance before generation ever runs, escalating to a broader "
     "fallback index only when the first pass's grading came back empty.",
     "day31_corrective_rag"),
]

# Only present in the wider fallback index -- deliberately absent from the
# narrow primary one, so Demo 3 below has to actually escalate to find them.
FALLBACK_ONLY_NOTES = [
    ("Precision@k, recall@k, and MRR give retrieval quality an actual "
     "number, and a lexical content-word-overlap score checks whether a "
     "generated answer stuck to what it was actually given as context.",
     "day18_evaluation"),
    ("LLMChainExtractor copies out only the query-relevant excerpts of a "
     "retrieved document and LLMChainFilter drops whole irrelevant "
     "documents, both wrapped by the same ContextualCompressionRetriever.",
     "day38_contextual_compression"),
]


def _to_documents(pairs) -> List[Document]:
    return [Document(page_content=text, metadata={"source": source}) for text, source in pairs]


primary_documents = _to_documents(PRIMARY_NOTES)
fallback_documents = _to_documents(PRIMARY_NOTES + FALLBACK_ONLY_NOTES)

_shared_embeddings = TfidfEmbeddings()
_shared_embeddings.fit([d.page_content for d in fallback_documents])  # fit on the superset once

primary_vs = FAISS.from_documents(primary_documents, _shared_embeddings)
fallback_vs = FAISS.from_documents(fallback_documents, _shared_embeddings)

# A separate TF-IDF vectorizer, fit on the same superset, used only for the
# offline graders below -- Day 31's exact split between the embedding space
# used for retrieval and the one used for grading.
_grading_vectorizer = TfidfVectorizer(stop_words="english")
_grading_vectorizer.fit([d.page_content for d in fallback_documents])


# ---------------------------------------------------------------------------
# 2. Day 18's lexical groundedness scorer, rebuilt standalone here so this
#    file has no import-time dependency on day18_evaluation.py, plus the
#    answer-relevance scorer built from Day 31's grading vectorizer.
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "and", "or", "but", "with", "by",
    "it", "its", "this", "that", "these", "those", "as", "from", "into",
    "about", "what", "which", "who", "does", "do", "did", "has", "have",
    "had", "not", "no", "so", "than", "then", "can", "will", "would",
}


def _content_words(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def score_groundedness_lexical(generation: str, context: str) -> float:
    """Day 18's groundedness proxy, verbatim: fraction of the generation's
    content words that also appear somewhere in the retrieved context."""
    generation_words = set(_content_words(generation))
    if not generation_words:
        return 0.0
    context_words = set(_content_words(context))
    grounded = generation_words & context_words
    return len(grounded) / len(generation_words)


def score_answer_relevance(generation: str, question: str) -> float:
    """TF-IDF cosine similarity between the generation and the ORIGINAL
    question -- Day 31's `_grading_vectorizer`, pointed at a generation
    instead of a candidate document. A generation can score high on
    groundedness (it only repeats words from its context) while scoring
    low here (that context answered a different question)."""
    vectors = _grading_vectorizer.transform([question, generation])
    return float(cosine_similarity(vectors[0], vectors[1])[0][0])


def context_text(documents: List[Document]) -> str:
    return "\n".join(d.page_content for d in documents)


# ---------------------------------------------------------------------------
# 3. Grading schemas: real (with_structured_output) path and offline
#    deterministic stand-ins, exactly Day 31's two-path contract.
# ---------------------------------------------------------------------------
class GradeHallucination(BaseModel):
    """'yes' if the generation is grounded in / supported by the documents
    it was given, 'no' if it contains claims the documents don't support."""

    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the generation is supported by the documents, 'no' otherwise"
    )


class GradeAnswer(BaseModel):
    """'yes' if the generation actually addresses the user's question,
    'no' if it is grounded in context but off-topic for what was asked."""

    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the generation addresses the question, 'no' otherwise"
    )


def _offline_grade_hallucination(generation: str, context: str) -> GradeHallucination:
    score = score_groundedness_lexical(generation, context)
    return GradeHallucination.model_validate(
        {"binary_score": "yes" if score >= HALLUCINATION_THRESHOLD else "no"}
    )


def _offline_grade_answer(generation: str, question: str) -> GradeAnswer:
    score = score_answer_relevance(generation, question)
    return GradeAnswer.model_validate(
        {"binary_score": "yes" if score >= ANSWER_RELEVANCE_THRESHOLD else "no"}
    )


def _real_hallucination_grader():
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    structured_llm = llm.with_structured_output(GradeHallucination)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a grader checking whether a generated answer is "
                "supported by the given documents. Give a binary 'yes' or "
                "'no': 'no' if the generation states any fact the documents "
                "do not contain.",
            ),
            ("human", "Documents:\n{context}\n\nGeneration:\n{generation}"),
        ]
    )
    return prompt | structured_llm


def _real_answer_grader():
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    structured_llm = llm.with_structured_output(GradeAnswer)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a grader checking whether a generated answer "
                "actually addresses the user's question (not merely a "
                "related topic). Give a binary 'yes' or 'no'.",
            ),
            ("human", "Question: {question}\n\nGeneration:\n{generation}"),
        ]
    )
    return prompt | structured_llm


def grade_hallucination(generation: str, context: str) -> GradeHallucination:
    if GROQ_API_KEY:
        return _real_hallucination_grader().invoke({"context": context, "generation": generation})
    return _offline_grade_hallucination(generation, context)


def grade_answer(generation: str, question: str) -> GradeAnswer:
    if GROQ_API_KEY:
        return _real_answer_grader().invoke({"question": question, "generation": generation})
    return _offline_grade_answer(generation, question)


# ---------------------------------------------------------------------------
# 4. Query rewriting for the single retrieval escalation -- Day 31's
#    offline-first rewrite, reused as-is.
# ---------------------------------------------------------------------------
_LEADING_INTERROGATIVES = re.compile(
    r"^(what|how|why|when|where|which|who|does|do|is|are|can|could|should)\s+",
    re.IGNORECASE,
)


def rewrite_query(question: str) -> str:
    if GROQ_API_KEY:
        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Rewrite the user's question into a short search query "
                    "optimized for keyword/semantic retrieval. Keep the "
                    "core topic words, drop filler. Return only the query.",
                ),
                ("human", "{question}"),
            ]
        )
        return (prompt | llm | StrOutputParser()).invoke({"question": question}).strip()
    rewritten = question.strip().rstrip("?").strip()
    rewritten = _LEADING_INTERROGATIVES.sub("", rewritten, count=1)
    rewritten = _LEADING_INTERROGATIVES.sub("", rewritten, count=1)
    return rewritten.strip() or question.strip().rstrip("?")


def build_llm():
    if GROQ_API_KEY and ChatGroq is not None:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)
    return None


# ---------------------------------------------------------------------------
# 5. The graph: state, nodes, and the two independent guards.
# ---------------------------------------------------------------------------
class SelfRAGState(TypedDict):
    original_question: str
    question: str
    documents: List[Document]
    used_broader_retrieval: bool
    generation: str
    generation_retries: int
    hallucination_grade: str
    answer_grade: str
    log: List[str]


def make_generate_chain(llm) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Answer the question using only the provided context."),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def build_graph(generate_llm, guarded: bool = True):
    generate_chain = make_generate_chain(generate_llm)

    def retrieve(state: SelfRAGState) -> dict:
        vectorstore = fallback_vs if state["used_broader_retrieval"] else primary_vs
        docs = vectorstore.similarity_search(state["question"], k=2)
        index_name = "fallback" if state["used_broader_retrieval"] else "primary"
        return {"documents": docs, "log": state["log"] + [f"retrieve[{index_name}]"]}

    def generate(state: SelfRAGState) -> dict:
        context = context_text(state["documents"])
        generation = generate_chain.invoke({"context": context, "question": state["original_question"]})
        retries = state["generation_retries"] + 1
        return {
            "generation": generation,
            "generation_retries": retries,
            "log": state["log"] + [f"generate#{retries}"],
        }

    def grade(state: SelfRAGState) -> dict:
        context = context_text(state["documents"])
        h_grade = grade_hallucination(state["generation"], context).binary_score
        a_grade = (
            grade_answer(state["generation"], state["original_question"]).binary_score
            if h_grade == "yes"
            else "no"  # no point asking "does it answer the question" if it's fabricated
        )
        return {
            "hallucination_grade": h_grade,
            "answer_grade": a_grade,
            "log": state["log"] + [f"grade[hallucination={h_grade},answer={a_grade}]"],
        }

    def transform_query(state: SelfRAGState) -> dict:
        new_question = rewrite_query(state["original_question"])
        return {
            "question": new_question,
            "used_broader_retrieval": True,
            "generation_retries": 0,  # fresh documents deserve a fresh generation budget
            "log": state["log"] + [f"transform_query->{new_question!r}"],
        }

    def give_up(state: SelfRAGState) -> dict:
        if state["hallucination_grade"] == "no":
            reason = f"after {state['generation_retries']} generation attempt(s) the answer still isn't grounded in my notes"
        else:
            reason = "even after broadening retrieval, I couldn't find notes that address this question"
        fallback = f"I can't give a reliable answer to {state['original_question']!r} -- {reason}, rather than guessing."
        return {"generation": fallback, "log": state["log"] + ["give_up"]}

    def route_after_grading(state: SelfRAGState) -> Literal["generate", "transform_query", "give_up", "end"]:
        if state["hallucination_grade"] == "no":
            if guarded and state["generation_retries"] >= MAX_GENERATION_RETRIES:
                return "give_up"
            return "generate"
        if state["answer_grade"] == "no":
            if state["used_broader_retrieval"]:
                return "give_up"
            return "transform_query"
        return "end"

    graph = StateGraph(SelfRAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("grade", grade)
    graph.add_node("transform_query", transform_query)
    graph.add_node("give_up", give_up)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grading,
        {"generate": "generate", "transform_query": "transform_query", "give_up": "give_up", "end": END},
    )
    graph.add_edge("transform_query", "retrieve")
    graph.add_edge("give_up", END)
    return graph.compile()


def run(question: str, generate_llm, guarded: bool = True, recursion_limit: int = 25) -> SelfRAGState:
    app = build_graph(generate_llm, guarded=guarded)
    initial_state: SelfRAGState = {
        "original_question": question,
        "question": question,
        "documents": [],
        "used_broader_retrieval": False,
        "generation": "",
        "generation_retries": 0,
        "hallucination_grade": "",
        "answer_grade": "",
        "log": [],
    }
    return app.invoke(initial_state, config={"recursion_limit": recursion_limit})


# ---------------------------------------------------------------------------
# Demo 1: happy path -- a grounded, on-topic generation passes both grades
# on the first try. No regeneration, no escalation.
# ---------------------------------------------------------------------------
def demo_happy_path() -> None:
    print("\n=== Demo 1: grounded + on-topic generation passes both grades first try ===")
    question = "How does a RAG chain combine a retriever with a prompt and an LLM?"
    generation = (
        "A RAG chain wires RunnableParallel(context=retriever, question="
        "RunnablePassthrough()) into a prompt and an LLM, so the model "
        "answers using retrieved context instead of its own unaided memory."
    )
    llm = FakeListChatModel(responses=[generation])
    result = run(question, llm)

    print(f"Question: {question!r}")
    print(f"Node trace: {result['log']}")
    print(f"Final generation: {result['generation']}")

    assert result["hallucination_grade"] == "yes", "a generation that only repeats context should be grounded"
    assert result["answer_grade"] == "yes", "a generation about the asked topic should pass answer grading"
    assert result["generation_retries"] == 1, "happy path should need exactly one generate() call"
    assert result["used_broader_retrieval"] is False, "happy path should not need to escalate retrieval"
    print("-> both grades passed on attempt 1, exactly the number of generate() calls the "
          "graph should need when nothing is wrong with the first answer.")


# ---------------------------------------------------------------------------
# Demo 2: a hallucinated generation gets caught and corrected by looping
# back to generate() with the SAME documents. Always uses FakeListChatModel
# (Day 38's reasoning for its own Demos 3/4): this tests exact control-flow
# mechanics, which has to be deterministic to assert.
# ---------------------------------------------------------------------------
def demo_hallucination_corrected() -> None:
    print("\n=== Demo 2: hallucination caught, regenerated once, corrected answer wins ===")
    question = "How does ChatGroq let a model call a function/tool?"
    hallucinated = (
        "ChatGroq supports GraphQL subscriptions that push webhook "
        "notifications whenever a database row changes, independent of "
        "any tool-calling API."
    )
    grounded = (
        "ChatGroq.bind_tools lets the model request a function call by "
        "name and arguments; the application executes it and feeds the "
        "result back as a ToolMessage for the model's next turn."
    )
    llm = FakeListChatModel(responses=[hallucinated, grounded])
    result = run(question, llm)

    print(f"Question: {question!r}")
    print(f"Node trace: {result['log']}")
    print(f"Final generation: {result['generation']}")

    assert result["generation_retries"] == 2, "should regenerate exactly once after the first hallucination"
    assert result["generation"] == grounded, "the final state should carry the CORRECTED generation"
    assert hallucinated not in result["generation"], "the hallucinated text must not survive into the final answer"
    assert result["hallucination_grade"] == "yes", "second attempt should grade as grounded"
    assert result["answer_grade"] == "yes", "second attempt should also address the question"
    print(f"-> attempt 1 was hallucinated and discarded; attempt 2 passed both grades and is "
          "the only generation the graph's final state actually carries.")


# ---------------------------------------------------------------------------
# Demo 3: a generation that is grounded in the WRONG document (so
# hallucination grading passes) but does not address the question --
# triggers transform_query + escalation to the wider index, then a second,
# correctly-grounded and on-topic generation.
# ---------------------------------------------------------------------------
def demo_offtopic_triggers_broader_retrieval() -> None:
    print("\n=== Demo 3: grounded-but-off-topic answer escalates retrieval, not regeneration ===")
    question = "What precision and recall numbers tell you about a retriever's quality?"

    # The primary (narrow) index has no note about evaluation metrics at
    # all, so it returns its nearest-but-wrong match: day6 (a RAG chain's
    # shape) and day9 (tool calling) -- neither mentions precision or
    # recall, but nothing in the primary index does either.
    wrong_pass_docs = primary_vs.similarity_search(question, k=2)
    print(f"Primary-index documents retrieved: {[d.metadata['source'] for d in wrong_pass_docs]}")

    # Grounded in day9's own note (word-for-word), so hallucination grading
    # passes -- but day9 is about tool calling, not evaluation metrics, so
    # it never actually answers what was asked.
    offtopic_generation = (
        "ChatGroq.bind_tools lets the model request a function call by "
        "name and arguments; the application executes it and feeds the "
        "result back as a ToolMessage for the model's next turn."
    )
    ontopic_generation = (
        "Precision@k, recall@k, and MRR give retrieval quality an actual "
        "number, and a lexical content-word-overlap score checks whether a "
        "generated answer stuck to what it was actually given as context."
    )
    llm = FakeListChatModel(responses=[offtopic_generation, ontopic_generation])
    result = run(question, llm)

    print(f"Node trace: {result['log']}")
    print(f"Final generation: {result['generation']}")

    assert result["used_broader_retrieval"] is True, "an off-topic-but-grounded answer must escalate retrieval"
    assert any("transform_query" in step for step in result["log"]), "the graph must visibly rewrite the query"
    assert {d.metadata["source"] for d in result["documents"]} & {"day18_evaluation"}, (
        "the escalated retrieval pass should find the fallback-only evaluation note"
    )
    assert result["generation"] == ontopic_generation, "the final answer should be the on-topic one"
    assert result["hallucination_grade"] == "yes" and result["answer_grade"] == "yes"
    print("-> the first generation was grounded in a genuinely retrieved document (day9), so "
          "hallucination grading could not catch it -- only answer grading could, and only "
          "escalating RETRIEVAL (not regenerating against the same wrong documents) actually "
          "fixed it.")


# ---------------------------------------------------------------------------
# Demo 4: both guards are load-bearing. A generator that hallucinates the
# SAME text every time, with the retry cap removed, loops generate<->grade
# forever; restored, the graph stops via give_up with an honest answer.
# ---------------------------------------------------------------------------
def demo_guards_are_load_bearing() -> None:
    print("\n=== Demo 4: verifying both guards are load-bearing, not cosmetic ===")
    question = "How does ainvoke/batch() speed up independent LLM calls?"
    always_hallucinates = (
        "It speeds things up by renegotiating the TCP connection's TLS "
        "handshake in parallel with DNS resolution, which has nothing to "
        "do with how the LLM calls themselves are scheduled."
    )
    low_limit = 12

    broken_llm = FakeListChatModel(responses=[always_hallucinates] * 50)
    try:
        run(question, broken_llm, guarded=False, recursion_limit=low_limit)
        raise AssertionError("expected GraphRecursionError from the unguarded graph, but it returned normally")
    except GraphRecursionError as e:
        print(f"Unguarded graph (recursion_limit={low_limit}): raised {type(e).__name__} as expected.")
        print("-> confirmed against the real installed langgraph library: with no retry cap, "
              "route_after_grading always sends an ungrounded generation back to 'generate', "
              "and generate<->grade cycles until the step budget runs out.")

    guarded_llm = FakeListChatModel(responses=[always_hallucinates] * 50)
    result = run(question, guarded_llm, guarded=True, recursion_limit=low_limit)
    assert result["log"][-1] == "give_up", "the guarded graph should stop via give_up, not loop or crash"
    assert result["generation_retries"] == MAX_GENERATION_RETRIES, (
        "should have attempted exactly MAX_GENERATION_RETRIES generations before giving up"
    )
    assert always_hallucinates not in result["generation"], "give_up's honest message must replace the hallucination"
    print(f"Guarded graph with the SAME recursion_limit={low_limit}: terminated normally after "
          f"{len(result['log'])} node visits via give_up: {result['generation']!r}")


# ---------------------------------------------------------------------------
# Exercise: HALLUCINATION_THRESHOLD is a tuning knob, not a fixed property
# of the grader -- re-grade Demo 2's hallucinated generation at a lenient
# and a strict threshold and confirm the binary grade actually flips.
# ---------------------------------------------------------------------------
def exercise_threshold_sensitivity() -> None:
    print("\n=== Exercise: HALLUCINATION_THRESHOLD is a tuning knob, verified live ===")
    context = context_text(primary_vs.similarity_search(
        "How does ChatGroq let a model call a function/tool?", k=2
    ))
    hallucinated = (
        "ChatGroq supports GraphQL subscriptions that push webhook "
        "notifications whenever a database row changes, independent of "
        "any tool-calling API."
    )
    score = score_groundedness_lexical(hallucinated, context)
    print(f"Lexical groundedness score for the hallucinated generation: {score:.2f}")

    lenient = GradeHallucination.model_validate({"binary_score": "yes" if score >= 0.05 else "no"})
    strict = GradeHallucination.model_validate({"binary_score": "yes" if score >= 0.40 else "no"})
    print(f"  threshold=0.05 -> {lenient.binary_score}")
    print(f"  threshold=0.40 -> {strict.binary_score}")

    assert lenient.binary_score == "yes", "a lenient-enough threshold should accept even a weak overlap"
    assert strict.binary_score == "no", "a strict-enough threshold should reject this generation"
    print(f"-> the exact same generation, same context, same overlap score ({score:.2f}) is graded "
          "'yes' at one threshold and 'no' at another -- this project's HALLUCINATION_THRESHOLD=0.5 "
          "is a deliberate choice, not a fixed property of the grader. Too lenient and real "
          "hallucinations slip through as 'grounded'; too strict and honest paraphrases of the "
          "context get rejected and trigger needless regeneration.")


# ---------------------------------------------------------------------------
# Live smoke test: only runs with a real GROQ_API_KEY set, to confirm the
# real with_structured_output graders and a real ChatGroq generation work
# end to end -- kept separate from the deterministic demos above.
# ---------------------------------------------------------------------------
def live_smoke_test() -> None:
    if not GROQ_API_KEY:
        print("\n=== Live smoke test skipped: GROQ_API_KEY not set (all demos above ran offline) ===")
        return
    print("\n=== Live smoke test: real ChatGroq generation + real structured-output graders ===")
    question = "How does a RAG chain combine a retriever with a prompt and an LLM?"
    result = run(question, build_llm())
    print(f"Node trace: {result['log']}")
    print(f"Hallucination grade: {result['hallucination_grade']}, answer grade: {result['answer_grade']}")
    print(f"Generation: {result['generation']}")


def main() -> None:
    mode = "live ChatGroq grading/generation available" if GROQ_API_KEY else "offline TF-IDF/lexical grading"
    print(f"Day 39: Self-RAG with LangGraph -- graders running in {mode} mode.")
    print("(Demos 1-4 and the exercise always use FakeListChatModel for deterministic control-flow "
          "assertions, the same choice Day 38 made for its own exact-mechanics demos.)\n")
    print(f"Primary index: {len(primary_documents)} documents. "
          f"Fallback index: {len(fallback_documents)} documents "
          f"({len(FALLBACK_ONLY_NOTES)} fallback-only).")

    demo_happy_path()
    demo_hallucination_corrected()
    demo_offtopic_triggers_broader_retrieval()
    demo_guards_are_load_bearing()
    exercise_threshold_sensitivity()
    live_smoke_test()

    print("\nAll demos and the exercise completed and were verified against the actual "
          "installed langgraph library's cyclic-graph and recursion-limit behavior, not "
          "assumed from documentation.")


if __name__ == "__main__":
    main()
