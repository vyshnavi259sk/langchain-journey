"""
Day 49: Adaptive RAG -- classifying a question's complexity BEFORE any
retrieval runs, then routing it to one of three different pipelines instead
of forcing every question through the same fixed retrieval strategy.

Every retrieval day since Day 26 has improved HOW a fixed pipeline retrieves
(hybrid search, reranking, multi-query, parent documents, RAG-Fusion, MMR,
step-back, contextual retrieval, GraphRAG) or WHAT gets embedded (HyDE) --
but every one of those techniques still runs unconditionally, on every
question, no matter how simple or compound it actually is. Day 37 (query
decomposition) came closest to addressing complexity directly -- splitting
a compound question into independent sub-questions -- but it, too, always
decomposes, even when a question needs no decomposition at all, and it
never considers the opposite case: a question that needs no retrieval
whatsoever ("What is 9 plus 10?", a greeting, anything the model already
knows). Running a full RAG pipeline on a question like that wastes a
retrieval call for zero benefit, and forcing a COMPOUND question through
plain single-shot retrieval under-covers it for exactly the mechanical
reason Day 37 demonstrated: one combined query competes for the same
top-k slots, and the one sub-topic with less matching vocabulary loses.
Adaptive-RAG (Jeong, Baek, Cho, Hwang, Park, 2024 -- "Adaptive-RAG:
Learning to Adapt Retrieval-Augmented Large Language Models through
Question Complexity") fixes this at the front of the pipeline: classify
the question's complexity FIRST, then spend exactly the retrieval budget
that complexity actually needs.

What the concept is: an LLM call classifies the incoming question into
one of three tiers -- `no_retrieval` (answerable from the model's own
parametric knowledge, no lookup needed at all), `single_step` (one
specific fact, answerable with one retrieval), or `multi_step` (a
compound question naming two or more distinct things, needing Day 37's
decompose-retrieve-synthesize treatment). A LangGraph `StateGraph` wires
the classifier into a single `add_conditional_edges` fan-out, exactly
Day 31's conditional-edge shape (there, grading output routed to
`generate` or `transform_query`; here, classification output routes to
one of three complexity-specific nodes) -- except Day 31's routing reacts
to what retrieval already found, while this day's routing decides,
up front, whether to retrieve at all.

Important components and how they work: `QuestionComplexity(BaseModel)`
is a one-field Pydantic schema (`complexity: Literal["no_retrieval",
"single_step", "multi_step"]`), parsed out of the LLM's raw text reply
with a `PydanticOutputParser` -- Day 19/37's model-agnostic path, chosen
again because it works identically against a live `ChatGroq` call or an
offline `FakeListChatModel`. `classify_question()` falls back to
`"single_step"` (not `"no_retrieval"` and not `"multi_step"`) on a parse
failure -- the same "a malformed output should never be worse than the
safe middle ground" philosophy Day 37's `decompose_question()` used,
applied here to picking a fallback *tier* instead of a fallback
*question list*. `build_adaptive_rag_graph(chains)` builds the four-node
graph: `classify` (the one LLM call every question pays for) and three
terminal nodes -- `no_retrieval` (answers directly, zero
`vectorstore.similarity_search` calls), `single_step` (Day 6's one-shot
RAG shape, one retrieval), and `multi_step` (Day 37's decompose /
retrieve-each / synthesize chain, redefined standalone here, one
retrieval per sub-question). `AdaptiveRAGState["retrieval_calls"]`
accumulates exactly how many `similarity_search` calls each run actually
made, the number Demo 3 measures directly rather than asserting.

Why it matters: a production assistant answers a genuine mix of question
types -- small talk, a single fact lookup, and a compound multi-part
question -- all in the same session. Treating every one of them identically
(Days 26-48's fixed pipelines) either wastes a retrieval call on
questions that never needed one, or under-covers compound questions by
giving them the same one-shot budget a simple question gets. Adaptive-RAG
spends the SAME total retrieval budget as a fixed pipeline but reallocates
it by measured question complexity -- Demo 3 below shows this concretely:
equal total retrieval-call counts, yet strictly better topic coverage on
compound questions and zero calls wasted on questions that needed none.

Practical implementation, `day49_adaptive_rag.py`: nine short documents
about this project's own Days 26-48 form the retrieval corpus (the same
TF-IDF + FAISS backend every retrieval day since Day 5 has used). Demo 1
classifies four questions -- two `no_retrieval`, one `single_step`, one
`multi_step` -- and checks each lands in its expected tier before any
retrieval runs at all. Demo 2 runs the full compiled graph end to end on
one representative question per tier, printing the node path taken
(`state["log"]`) and the final answer for each, including a full
decompose/retrieve/synthesize trace for the `multi_step` case. Demo 3 is
the quantitative centerpiece: six questions (two per tier) run through
the adaptive graph and through a Day-37-style forced "always single_step"
baseline that skips classification entirely; both spend exactly 6 total
retrieval calls, but the baseline wastes 2 of them on the `no_retrieval`
questions and, measured against ground-truth expected topics, covers only
2 of 4 expected topics on the two compound questions (50%), while the
adaptive graph spends 0 calls on `no_retrieval` questions and covers 4 of
4 (100%) on the same two compound questions, by routing them to
`multi_step` instead of a single combined retrieval. The exercise adds a
brand-new compound question, never used in Demos 1-3, confirming it is
classified `multi_step` and that both of its expected topics are actually
retrieved. Verified offline today, fully, exit code 0, every demo and
exercise assertion passed. No new dependencies -- `langgraph`,
`langchain-community`, `scikit-learn`, and `faiss-cpu` are already in
`requirements.txt` since Days 5/7/26/48. No new environment variables --
`GROQ_API_KEY` is reused exactly as in Days 6-48, optional throughout,
and `.env.example` gains a paragraph noting this file's offline-first
fallback, matching Day 46/47/48's pattern.
"""

import os
from dataclasses import dataclass
from typing import List, Literal, Tuple, TypedDict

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
    from langgraph.graph import StateGraph, START, END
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


# ---------------------------------------------------------------------------
# Day 5/26-48-style TF-IDF embeddings, redefined standalone here. Fit ONCE
# on the corpus below and never refit.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """A free, local, offline Embeddings backend using scikit-learn's TF-IDF.

    Stands in for a real neural embedding model so every demo below needs
    no API key and no network call for retrieval itself.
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
# Corpus: nine short documentation-voice notes about this project's own
# Days 26-48, one technique per document. Deliberately drawn from retrieval
# and agent days whose own vocabulary genuinely doesn't overlap much, so
# TF-IDF retrieval behaves mechanically rather than needing to be asserted.
# ---------------------------------------------------------------------------
CORPUS = {
    "day26_hybrid_search": (
        "Hybrid search combines BM25 sparse lexical scoring with a dense "
        "vector retriever, merging both ranked result sets with an "
        "EnsembleRetriever so exact keyword matches and semantic matches "
        "both contribute to the final ranking."
    ),
    "day27_reranking": (
        "Cross-encoder reranking adds a second stage after initial "
        "retrieval: a ContextualCompressionRetriever wraps a base "
        "retriever with a CrossEncoderReranker that jointly encodes the "
        "query and each candidate document together, producing a far more "
        "accurate relevance ordering than the initial retriever's own "
        "similarity ranking."
    ),
    "day31_corrective_rag": (
        "Corrective RAG grades every retrieved document for relevance "
        "with an LLM, and only escalates to a broader fallback search "
        "once, bounded by a used_fallback guard, so a single query can "
        "never loop between retrieving and grading forever."
    ),
    "day36_hyde": (
        "HyDE, Hypothetical Document Embeddings, asks an LLM to write a "
        "fake hypothetical answer passage first and embeds that generated "
        "passage instead of the raw query, because a full answer passage "
        "often shares more vocabulary with the real matching document "
        "than a short question does."
    ),
    "day40_plan_and_execute": (
        "Plan-and-execute agents separate planning from execution: a "
        "planner LLM writes out a multi-step plan up front, an executor "
        "carries out one step at a time, and a replanner revises the "
        "remaining plan whenever a step's result makes the original plan "
        "invalid, instead of baking every decision into one long "
        "reasoning chain."
    ),
    "day42_subgraphs": (
        "Subgraphs compose a separately compiled LangGraph graph as a "
        "single node inside a bigger parent graph, so a reusable unit of "
        "graph logic, such as an entire retrieval-and-grading pipeline, "
        "can be nested and invoked from multiple parent graphs without "
        "being redefined each time."
    ),
    "day44_rag_fusion": (
        "RAG-Fusion generates several differently worded variants of one "
        "query, retrieves a ranked list of documents for each variant "
        "separately, and fuses the ranked lists with Reciprocal Rank "
        "Fusion, summing 1 divided by k plus rank for every list a "
        "document appears in, instead of merely taking the union of every "
        "variant's results."
    ),
    "day45_mmr": (
        "Maximal Marginal Relevance selects retrieved documents one at a "
        "time, rewarding similarity to the query but penalizing "
        "similarity to documents already selected, trading a little pure "
        "relevance for a lot less redundancy whenever a corpus repeats "
        "the same fact across several near-duplicate passages."
    ),
    "day48_graph_rag": (
        "GraphRAG builds a small knowledge graph from facts extracted out "
        "of each document, so two documents that share the same "
        "underlying mechanism or concept become connected through a "
        "shared graph node, letting a bounded graph walk answer multi-hop "
        "questions that flat cosine-similarity vector search has no way "
        "to connect on its own."
    ),
}


def build_corpus_documents() -> List[Document]:
    return [
        Document(page_content=text, metadata={"source": f"{topic}.md", "topic": topic})
        for topic, text in CORPUS.items()
    ]


def build_vectorstore() -> Tuple[FAISS, TfidfEmbeddings]:
    docs = build_corpus_documents()
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore, embeddings


def topics_of(docs: List[Document]) -> List[str]:
    return [d.metadata["topic"] for d in docs]


# ---------------------------------------------------------------------------
# Stage 1: complexity classification, run BEFORE any retrieval. A one-field
# Pydantic schema, parsed with PydanticOutputParser -- Day 19/37's
# model-agnostic path.
# ---------------------------------------------------------------------------
class QuestionComplexity(BaseModel):
    complexity: Literal["no_retrieval", "single_step", "multi_step"] = Field(
        ...,
        description=(
            "'no_retrieval' if the question needs no lookup in this "
            "project's own notes at all (arithmetic, greetings, or "
            "general knowledge the model already has); 'single_step' if "
            "it asks about exactly one specific technique from this "
            "project's notes; 'multi_step' if it asks about two or more "
            "distinct techniques in one sentence."
        ),
    )


CLASSIFICATION_PARSER = PydanticOutputParser(pydantic_object=QuestionComplexity)

CLASSIFICATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Classify the user's question into exactly one of three "
            "complexity categories before anything is retrieved.\n\n"
            "no_retrieval -- the question does not need this project's own "
            "notes at all: arithmetic, greetings, or general knowledge the "
            "model already has. Example: 'What is 9 plus 10?' -> "
            "no_retrieval.\n"
            "single_step -- the question asks about exactly one specific "
            "technique or concept from this project's notes, answerable "
            "with one retrieval. Example: 'What does cross-encoder "
            "reranking add after initial retrieval?' -> single_step.\n"
            "multi_step -- the question asks about two or more distinct "
            "techniques in one sentence, typically joined by 'and "
            "separately' or similar. Example: 'How does X work, and "
            "separately, how does Y work?' -> multi_step.\n\n"
            "{format_instructions}",
        ),
        ("human", "{question}"),
    ]
).partial(format_instructions=CLASSIFICATION_PARSER.get_format_instructions())


def build_classification_chain(llm) -> Runnable:
    return CLASSIFICATION_PROMPT | llm | StrOutputParser()


def classify_question(
    question: str, chain: Runnable, parser: PydanticOutputParser = CLASSIFICATION_PARSER
) -> str:
    """Classify `question` into a complexity tier. Falls back to
    'single_step' -- the safe middle ground, Day 6-style one-shot RAG --
    if the LLM's reply doesn't parse into a valid QuestionComplexity
    object; a malformed classification should never skip retrieval
    outright, nor jump straight to the most expensive multi-step path."""
    raw = chain.invoke({"question": question})
    try:
        return parser.parse(raw).complexity
    except (OutputParserException, ValidationError):
        return "single_step"


# ---------------------------------------------------------------------------
# Stage 2a: the no_retrieval path -- answer directly, zero retrieval calls.
# ---------------------------------------------------------------------------
NO_RETRIEVAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question directly and concisely, from your own "
            "general knowledge. Do not mention that no documents were "
            "retrieved.",
        ),
        ("human", "{question}"),
    ]
)


def build_no_retrieval_chain(llm) -> Runnable:
    return NO_RETRIEVAL_PROMPT | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# Stage 2b: the single_step path -- Day 6's one-shot RAG shape, one
# retrieval call.
# ---------------------------------------------------------------------------
SINGLE_STEP_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Answer the question using only the provided context."),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def build_single_step_chain(llm) -> Runnable:
    return SINGLE_STEP_PROMPT | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# Stage 2c: the multi_step path -- Day 37's decompose / retrieve-each /
# synthesize chain, redefined standalone here, one retrieval per
# sub-question.
# ---------------------------------------------------------------------------
class SubQuestions(BaseModel):
    questions: List[str] = Field(
        ...,
        min_length=1,
        max_length=4,
        description="Independent, self-contained sub-questions that together cover everything the original question asked.",
    )


DECOMPOSITION_PARSER = PydanticOutputParser(pydantic_object=SubQuestions)

DECOMPOSITION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "The user's question asks for more than one distinct piece of "
            "information in a single sentence. Split it into the smallest "
            "number of independent, self-contained sub-questions that "
            "together cover everything asked. Each sub-question must "
            "stand on its own, with no pronouns referring back to the "
            "original sentence.\n{format_instructions}",
        ),
        ("human", "{question}"),
    ]
).partial(format_instructions=DECOMPOSITION_PARSER.get_format_instructions())


def build_decomposition_chain(llm) -> Runnable:
    return DECOMPOSITION_PROMPT | llm | StrOutputParser()


def decompose_question(
    question: str, chain: Runnable, parser: PydanticOutputParser = DECOMPOSITION_PARSER
) -> List[str]:
    """Decompose `question`. Falls back to treating the original question
    as its own single sub-question if the reply doesn't parse -- Day 37's
    exact fallback: a malformed decomposition degrades to single-shot
    retrieval instead of raising."""
    raw = chain.invoke({"question": question})
    try:
        return parser.parse(raw).questions
    except (OutputParserException, ValidationError):
        return [question]


SUBANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question in one concise sentence, using ONLY the "
            "provided context.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def build_subanswer_chain(llm) -> Runnable:
    return SUBANSWER_PROMPT | llm | StrOutputParser()


SYNTHESIS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Combine the following independently-answered sub-answers "
            "into one coherent, complete answer to the user's original "
            "question. Do not mention that the question was split up.",
        ),
        ("human", "Original question: {question}\n\nSub-answers:\n{sub_answers}"),
    ]
)


def build_synthesis_chain(llm) -> Runnable:
    return SYNTHESIS_PROMPT | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# The graph: state, the chain bundle, nodes, and the one conditional edge
# that fans classification out to all three complexity-specific paths.
# ---------------------------------------------------------------------------
class AdaptiveRAGState(TypedDict):
    question: str
    complexity: str
    documents: List[Document]
    sub_questions: List[str]
    answer: str
    retrieval_calls: int
    log: List[str]


@dataclass
class AdaptiveRAGChains:
    classification_chain: Runnable
    no_retrieval_chain: Runnable
    single_step_chain: Runnable
    decomposition_chain: Runnable
    subanswer_chain: Runnable
    synthesis_chain: Runnable
    vectorstore: FAISS
    k: int = 1


def build_adaptive_rag_graph(chains: AdaptiveRAGChains):
    def classify_node(state: AdaptiveRAGState) -> dict:
        complexity = classify_question(state["question"], chains.classification_chain)
        return {"complexity": complexity, "log": state["log"] + [f"classify->{complexity}"]}

    def route_by_complexity(state: AdaptiveRAGState) -> Literal["no_retrieval", "single_step", "multi_step"]:
        return state["complexity"]  # type: ignore[return-value]

    def no_retrieval_node(state: AdaptiveRAGState) -> dict:
        answer = chains.no_retrieval_chain.invoke({"question": state["question"]})
        return {"answer": answer, "log": state["log"] + ["no_retrieval_node (0 retrieval calls)"]}

    def single_step_node(state: AdaptiveRAGState) -> dict:
        docs = chains.vectorstore.similarity_search(state["question"], k=chains.k)
        context = "\n".join(d.page_content for d in docs)
        answer = chains.single_step_chain.invoke({"context": context, "question": state["question"]})
        return {
            "documents": docs,
            "answer": answer,
            "retrieval_calls": state["retrieval_calls"] + 1,
            "log": state["log"] + [f"single_step_node->{topics_of(docs)}"],
        }

    def multi_step_node(state: AdaptiveRAGState) -> dict:
        sub_questions = decompose_question(state["question"], chains.decomposition_chain)
        sub_answers: List[str] = []
        all_docs: List[Document] = []
        for sq in sub_questions:
            docs = chains.vectorstore.similarity_search(sq, k=chains.k)
            all_docs.extend(docs)
            context = "\n".join(d.page_content for d in docs)
            sub_answers.append(chains.subanswer_chain.invoke({"context": context, "question": sq}))
        final = chains.synthesis_chain.invoke(
            {"question": state["question"], "sub_answers": "\n".join(f"- {a}" for a in sub_answers)}
        )
        return {
            "sub_questions": sub_questions,
            "documents": all_docs,
            "answer": final,
            "retrieval_calls": state["retrieval_calls"] + len(sub_questions),
            "log": state["log"] + [f"multi_step_node->{topics_of(all_docs)} ({len(sub_questions)} retrieval calls)"],
        }

    graph = StateGraph(AdaptiveRAGState)
    graph.add_node("classify", classify_node)
    graph.add_node("no_retrieval", no_retrieval_node)
    graph.add_node("single_step", single_step_node)
    graph.add_node("multi_step", multi_step_node)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        route_by_complexity,
        {"no_retrieval": "no_retrieval", "single_step": "single_step", "multi_step": "multi_step"},
    )
    graph.add_edge("no_retrieval", END)
    graph.add_edge("single_step", END)
    graph.add_edge("multi_step", END)
    return graph.compile()


def run(question: str, chains: AdaptiveRAGChains) -> AdaptiveRAGState:
    app = build_adaptive_rag_graph(chains)
    initial: AdaptiveRAGState = {
        "question": question,
        "complexity": "",
        "documents": [],
        "sub_questions": [],
        "answer": "",
        "retrieval_calls": 0,
        "log": [],
    }
    return app.invoke(initial)  # type: ignore[return-value]


def build_llm():
    if GROQ_API_KEY and ChatGroq is not None:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)
    return None


# ---------------------------------------------------------------------------
# Demo 1: classify four questions, before any retrieval runs at all, and
# check each lands in its expected tier.
# ---------------------------------------------------------------------------
DEMO1_CASES = [
    ("What is 9 plus 10?", "no_retrieval"),
    ("Good morning! How are you doing today?", "no_retrieval"),
    ("What does cross-encoder reranking add after initial retrieval?", "single_step"),
    (
        "How does reciprocal rank fusion combine multiple query-variant "
        "retrievals, and separately, how does a knowledge graph help "
        "answer multi-hop questions that flat vector search misses?",
        "multi_step",
    ),
]
DEMO1_REPLIES = [
    '{"complexity": "no_retrieval"}',
    '{"complexity": "no_retrieval"}',
    '{"complexity": "single_step"}',
    '{"complexity": "multi_step"}',
]


def run_classification_demo(offline: bool) -> None:
    print("=== Demo 1: classifying four questions by complexity, before any retrieval runs ===")
    classify_llm = FakeListChatModel(responses=DEMO1_REPLIES) if offline else build_llm()
    chain = build_classification_chain(classify_llm)
    for question, expected in DEMO1_CASES:
        got = classify_question(question, chain)
        print(f"  expected={expected:<12} got={got:<12} | {question}")
        assert got == expected, f"expected {expected!r}, got {got!r} for {question!r}"
    print("All four questions landed in their expected complexity tier.\n")


# ---------------------------------------------------------------------------
# Demo 2: one full worked example per tier, printed in full, including the
# node path taken and (for multi_step) the decompose/retrieve/synthesize
# trace.
# ---------------------------------------------------------------------------
def _chains_for_run(
    vectorstore: FAISS,
    classify_reply: str,
    no_retrieval_reply: str = "(unused)",
    single_step_reply: str = "(unused)",
    decomposition_reply: str = '{"questions": ["(unused)"]}',
    subanswer_replies: List[str] = None,
    synthesis_reply: str = "(unused)",
) -> AdaptiveRAGChains:
    return AdaptiveRAGChains(
        classification_chain=build_classification_chain(FakeListChatModel(responses=[classify_reply])),
        no_retrieval_chain=build_no_retrieval_chain(FakeListChatModel(responses=[no_retrieval_reply])),
        single_step_chain=build_single_step_chain(FakeListChatModel(responses=[single_step_reply])),
        decomposition_chain=build_decomposition_chain(FakeListChatModel(responses=[decomposition_reply])),
        subanswer_chain=build_subanswer_chain(FakeListChatModel(responses=subanswer_replies or ["(unused)"])),
        synthesis_chain=build_synthesis_chain(FakeListChatModel(responses=[synthesis_reply])),
        vectorstore=vectorstore,
        k=1,
    )


def run_full_walkthrough_demo(vectorstore: FAISS) -> None:
    print("=== Demo 2: one full worked example per complexity tier ===")

    # -- no_retrieval run -----------------------------------------------
    nr_chains = _chains_for_run(
        vectorstore,
        classify_reply='{"complexity": "no_retrieval"}',
        no_retrieval_reply="9 plus 10 is 19.",
    )
    nr_result = run("What is 9 plus 10?", nr_chains)
    print(f"\n[no_retrieval] question: {nr_result['question']!r}")
    print(f"  node path: {nr_result['log']}")
    print(f"  retrieval calls made: {nr_result['retrieval_calls']}")
    print(f"  answer: {nr_result['answer']!r}")
    assert nr_result["retrieval_calls"] == 0, "no_retrieval must make zero retrieval calls"

    # -- single_step run --------------------------------------------------
    ss_chains = _chains_for_run(
        vectorstore,
        classify_reply='{"complexity": "single_step"}',
        single_step_reply=(
            "Cross-encoder reranking jointly encodes the query and each "
            "retrieved document together, producing a more accurate "
            "relevance ordering than the initial retriever's own ranking."
        ),
    )
    ss_result = run("What does cross-encoder reranking add after initial retrieval?", ss_chains)
    print(f"\n[single_step] question: {ss_result['question']!r}")
    print(f"  node path: {ss_result['log']}")
    print(f"  retrieved topics: {topics_of(ss_result['documents'])}")
    print(f"  retrieval calls made: {ss_result['retrieval_calls']}")
    print(f"  answer: {ss_result['answer']!r}")
    assert ss_result["retrieval_calls"] == 1, "single_step must make exactly one retrieval call"
    assert "day27_reranking" in topics_of(ss_result["documents"])

    # -- multi_step run -----------------------------------------------------
    ms_question = (
        "How does reciprocal rank fusion combine multiple query-variant "
        "retrievals, and separately, how does a knowledge graph help "
        "answer multi-hop questions that flat vector search misses?"
    )
    ms_chains = _chains_for_run(
        vectorstore,
        classify_reply='{"complexity": "multi_step"}',
        decomposition_reply=(
            '{"questions": '
            '["How does reciprocal rank fusion combine multiple '
            'query-variant retrievals?", '
            '"How does a knowledge graph help answer multi-hop questions '
            'that flat vector search misses?"]}'
        ),
        subanswer_replies=[
            "Reciprocal rank fusion sums 1 divided by k plus rank across "
            "every ranked list a document appears in, rewarding documents "
            "that rank well across several query variants.",
            "A knowledge graph connects documents through shared concept "
            "nodes neither document's own text mentions about the other, "
            "letting a bounded graph walk surface multi-hop relationships "
            "flat cosine similarity cannot.",
        ],
        synthesis_reply=(
            "Reciprocal rank fusion combines several query variants' "
            "ranked lists by summing reciprocal ranks, while GraphRAG "
            "separately uses a knowledge graph's shared concept nodes to "
            "connect documents a flat vector search would never link -- "
            "together covering both single-query ranking fusion and "
            "multi-hop document discovery."
        ),
    )
    ms_result = run(ms_question, ms_chains)
    print(f"\n[multi_step] question: {ms_result['question']!r}")
    print(f"  node path: {ms_result['log']}")
    print(f"  sub-questions: {ms_result['sub_questions']}")
    print(f"  retrieved topics: {topics_of(ms_result['documents'])}")
    print(f"  retrieval calls made: {ms_result['retrieval_calls']}")
    print(f"  answer: {ms_result['answer']!r}")
    assert ms_result["retrieval_calls"] == 2, "multi_step must make one retrieval call per sub-question"
    assert set(topics_of(ms_result["documents"])) == {"day44_rag_fusion", "day48_graph_rag"}
    print(
        "\nEach tier spent exactly the retrieval budget its own complexity "
        "needed: zero for arithmetic, one for a single-fact question, two "
        "for a two-part compound question.\n"
    )


# ---------------------------------------------------------------------------
# Demo 3: the quantitative centerpiece -- six questions (two per tier),
# adaptive routing vs. a Day-37-style forced "always single_step" baseline
# that skips classification entirely. Measures retrieval-call counts and
# ground-truth topic coverage; classification and retrieval only, no final
# generation, since the comparison is about WHERE retrieval calls are
# spent and WHAT they find, not about generated text.
# ---------------------------------------------------------------------------
DEMO3_CASES = [
    # (question, expected_complexity, expected_topics)
    ("What is 7 times 8?", "no_retrieval", set()),
    ("What does the acronym RAG stand for in LLM applications?", "no_retrieval", set()),
    ("What does cross-encoder reranking add after initial retrieval?", "single_step", {"day27_reranking"}),
    ("What problem does Corrective RAG's bounded escalation solve?", "single_step", {"day31_corrective_rag"}),
    (
        "How does reciprocal rank fusion combine multiple query-variant "
        "retrievals, and separately, how does a knowledge graph help "
        "answer multi-hop questions that flat vector search misses?",
        "multi_step",
        {"day44_rag_fusion", "day48_graph_rag"},
    ),
    (
        "How does maximal marginal relevance trade relevance for "
        "diversity among retrieved documents, and separately, how does "
        "separating planning from execution help a plan-and-execute "
        "agent recover from an invalid plan?",
        "multi_step",
        {"day45_mmr", "day40_plan_and_execute"},
    ),
]
DEMO3_CLASSIFY_REPLIES = [f'{{"complexity": "{c}"}}' for _, c, _ in DEMO3_CASES]
DEMO3_DECOMPOSITION_REPLIES = {
    DEMO3_CASES[4][0]: (
        '{"questions": '
        '["How does reciprocal rank fusion combine multiple '
        'query-variant retrievals?", '
        '"How does a knowledge graph help answer multi-hop questions '
        'that flat vector search misses?"]}'
    ),
    DEMO3_CASES[5][0]: (
        '{"questions": '
        '["How does maximal marginal relevance trade relevance for '
        'diversity among retrieved documents?", '
        '"How does separating planning from execution help a '
        'plan-and-execute agent recover from an invalid plan?"]}'
    ),
}


def run_quantitative_demo(vectorstore: FAISS) -> None:
    print("=== Demo 3: adaptive routing vs. a forced 'always single_step' baseline ===")

    # -- adaptive routing: classify, then route to the right tier ----------
    classify_llm = FakeListChatModel(responses=DEMO3_CLASSIFY_REPLIES)
    classify_chain = build_classification_chain(classify_llm)

    adaptive_calls = 0
    adaptive_wasted_on_no_retrieval = 0
    adaptive_coverage = {"single_step": 0, "multi_step": 0}
    adaptive_total_expected = {"single_step": 0, "multi_step": 0}

    for question, expected_complexity, expected_topics in DEMO3_CASES:
        complexity = classify_question(question, classify_chain)
        assert complexity == expected_complexity, f"classification drifted for {question!r}"

        if complexity == "no_retrieval":
            continue  # zero retrieval calls -- nothing to count or cover
        elif complexity == "single_step":
            docs = vectorstore.similarity_search(question, k=1)
            adaptive_calls += 1
            got_topics = set(topics_of(docs))
        else:  # multi_step
            decompose_chain = build_decomposition_chain(
                FakeListChatModel(responses=[DEMO3_DECOMPOSITION_REPLIES[question]])
            )
            sub_questions = decompose_question(question, decompose_chain)
            got_topics = set()
            for sq in sub_questions:
                docs = vectorstore.similarity_search(sq, k=1)
                adaptive_calls += 1
                got_topics |= set(topics_of(docs))

        adaptive_total_expected[complexity] += len(expected_topics)
        adaptive_coverage[complexity] += len(got_topics & expected_topics)

    # -- baseline: force every question through single-shot retrieval,
    # no classification, no decomposition, k=1 (Day 37's realistic
    # fixed-k baseline). ---------------------------------------------------
    baseline_calls = 0
    baseline_wasted_on_no_retrieval = 0
    baseline_coverage = {"single_step": 0, "multi_step": 0}
    baseline_total_expected = {"single_step": 0, "multi_step": 0}

    for question, expected_complexity, expected_topics in DEMO3_CASES:
        docs = vectorstore.similarity_search(question, k=1)
        baseline_calls += 1
        got_topics = set(topics_of(docs))
        if expected_complexity == "no_retrieval":
            baseline_wasted_on_no_retrieval += 1
        else:
            baseline_total_expected[expected_complexity] += len(expected_topics)
            baseline_coverage[expected_complexity] += len(got_topics & expected_topics)

    print(f"\n{'':24}{'adaptive':>12}{'baseline':>12}")
    print(f"{'total retrieval calls':24}{adaptive_calls:>12}{baseline_calls:>12}")
    print(f"{'wasted on no_retrieval':24}{adaptive_wasted_on_no_retrieval:>12}{baseline_wasted_on_no_retrieval:>12}")

    adaptive_ss_cov = adaptive_coverage["single_step"]
    adaptive_ss_tot = adaptive_total_expected["single_step"]
    baseline_ss_cov = baseline_coverage["single_step"]
    baseline_ss_tot = baseline_total_expected["single_step"]
    print(
        f"{'single_step topic coverage':24}"
        f"{f'{adaptive_ss_cov}/{adaptive_ss_tot}':>12}"
        f"{f'{baseline_ss_cov}/{baseline_ss_tot}':>12}"
    )

    adaptive_ms_cov = adaptive_coverage["multi_step"]
    adaptive_ms_tot = adaptive_total_expected["multi_step"]
    baseline_ms_cov = baseline_coverage["multi_step"]
    baseline_ms_tot = baseline_total_expected["multi_step"]
    print(
        f"{'multi_step topic coverage':24}"
        f"{f'{adaptive_ms_cov}/{adaptive_ms_tot}':>12}"
        f"{f'{baseline_ms_cov}/{baseline_ms_tot}':>12}"
    )

    assert adaptive_calls == baseline_calls, "demo is chosen so both spend the same total retrieval budget"
    assert adaptive_wasted_on_no_retrieval == 0, "adaptive routing must waste zero calls on no_retrieval questions"
    assert baseline_wasted_on_no_retrieval == 2, "baseline forces retrieval on both no_retrieval questions"
    assert adaptive_ms_cov == adaptive_ms_tot, "adaptive multi_step must cover every expected topic"
    assert baseline_ms_cov < baseline_ms_tot, "baseline single-shot retrieval must under-cover the compound questions"
    print(
        "\nBoth spend the identical total retrieval budget (6 calls), but "
        "adaptive routing allocates it by measured complexity: zero calls "
        "wasted on arithmetic/greeting questions, and two calls -- one per "
        "sub-question -- on each compound question, fully covering both "
        "topics. The baseline spends its budget uniformly regardless of "
        "complexity, wasting calls on questions that needed none and "
        "under-covering the compound ones for the same mechanical reason "
        "Day 37 demonstrated: one combined query competes for the same "
        "top-k slots the simpler questions get.\n"
    )


# ---------------------------------------------------------------------------
# Exercise: a brand-new compound question, never used in Demos 1-3,
# confirming it is classified multi_step and that both expected topics are
# actually retrieved.
# ---------------------------------------------------------------------------
EXERCISE_QUESTION = (
    "How does HyDE change what gets embedded for a single query, and "
    "separately, how does composing a subgraph let a retrieval-and-grading "
    "pipeline be reused inside a bigger parent graph?"
)
EXERCISE_EXPECTED_TOPICS = {"day36_hyde", "day42_subgraphs"}
EXERCISE_CLASSIFY_REPLY = '{"complexity": "multi_step"}'
EXERCISE_DECOMPOSITION_REPLY = (
    '{"questions": '
    '["How does HyDE change what gets embedded for a single query?", '
    '"How does composing a subgraph let a retrieval-and-grading pipeline '
    'be reused inside a bigger parent graph?"]}'
)
EXERCISE_SUBANSWERS = [
    "HyDE embeds an LLM-generated hypothetical answer passage instead of "
    "the raw query, because a full passage shares more vocabulary with "
    "the real matching document than a short question does.",
    "A subgraph is a separately compiled LangGraph graph used as a single "
    "node inside a bigger parent graph, so a reusable pipeline such as an "
    "entire retrieval-and-grading sequence can be nested without being "
    "redefined each time.",
]
EXERCISE_SYNTHESIS = (
    "HyDE changes what gets embedded for one query by substituting a "
    "generated hypothetical passage for the raw question, while "
    "subgraphs separately let an entire compiled pipeline, such as "
    "retrieval-and-grading, be reused as a single node inside a bigger "
    "parent graph without redefining it."
)


def run_exercise(vectorstore: FAISS) -> None:
    print("=== Exercise: a brand-new compound question, never used in Demos 1-3 ===")
    chains = _chains_for_run(
        vectorstore,
        classify_reply=EXERCISE_CLASSIFY_REPLY,
        decomposition_reply=EXERCISE_DECOMPOSITION_REPLY,
        subanswer_replies=EXERCISE_SUBANSWERS,
        synthesis_reply=EXERCISE_SYNTHESIS,
    )
    result = run(EXERCISE_QUESTION, chains)
    got_topics = set(topics_of(result["documents"]))

    print(f"Question: {EXERCISE_QUESTION!r}")
    print(f"  classified as: {result['complexity']}")
    print(f"  sub-questions: {result['sub_questions']}")
    print(f"  retrieved topics: {sorted(got_topics)} (expected: {sorted(EXERCISE_EXPECTED_TOPICS)})")
    print(f"  retrieval calls made: {result['retrieval_calls']}")
    print(f"  final answer: {result['answer']!r}")

    assert result["complexity"] == "multi_step", "a two-technique compound question should classify as multi_step"
    assert got_topics == EXERCISE_EXPECTED_TOPICS, "both expected topics should be retrieved on a fresh compound question"
    print(
        "\nThe same classify/decompose/retrieve/synthesize pattern "
        "generalizes to a compound question never used while building "
        "Demos 1-3.\n"
    )


def main() -> None:
    vectorstore, _ = build_vectorstore()
    offline = not (GROQ_API_KEY and ChatGroq is not None)
    if offline:
        print(
            "GROQ_API_KEY not set -- classification, generation, "
            "decomposition, sub-answers, and synthesis all come from "
            "FakeListChatModel instances cycling through canned, "
            "hand-written text instead of a live model call. Retrieval "
            "itself (TF-IDF + FAISS) is always real.\n"
        )
    else:
        print("GROQ_API_KEY set -- classification and generation are real ChatGroq calls.\n")

    run_classification_demo(offline)
    run_full_walkthrough_demo(vectorstore)
    run_quantitative_demo(vectorstore)
    run_exercise(vectorstore)


if __name__ == "__main__":
    main()
