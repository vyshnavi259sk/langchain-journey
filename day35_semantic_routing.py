"""
Day 35: Semantic Routing -- sending a query to the right specialized chain by
comparing embeddings, with zero LLM calls spent on the routing decision
itself.

Two earlier days already "route" a question somewhere, and today's topic is
deliberately a third, different thing:

- Day 12's supervisor is *agentic*: a ChatGroq call reads the question, picks
  a specialist by name via tool-calling, that specialist runs, and control
  can bounce back to the supervisor again -- a multi-turn loop that costs at
  least one LLM round-trip (often several) before an answer even starts.
- Day 30's `SelfQueryRetriever` routes *within one corpus*: it splits a
  question into a semantic part and a metadata filter so the same vector
  store returns a narrower slice of itself.
- Today's `SemanticRouter` routes *across several entirely separate chains*
  (different retrievers, different corpora, potentially different prompts
  downstream) using nothing but cosine similarity between the query's
  embedding and a precomputed centroid per route -- no LLM call, no tool
  loop, just vector arithmetic. That is the whole point: in a production
  service (Day 32's FastAPI app, rate-limited by Day 23) a coarse "which
  specialist handles this" decision happens on *every single request*, and
  paying for an LLM call just to find out which retriever to use adds
  latency and cost to every request before any real work has even started.
  Demo 4 below measures that difference directly rather than asserting it.

What the concept is: build a small set of `Route`s, each carrying a handful
of example utterances that are representative of the kinds of questions it
should handle. Embed every utterance once, average each route's utterance
embeddings into a single unit-normalized centroid vector, and at query time
embed only the incoming question and compare it against every centroid with
a cosine dot product. The route with the highest similarity wins -- *unless*
the top score is too low in absolute terms (the question doesn't look like
any known route) or too close to the runner-up (the question plausibly
belongs to two routes at once), in which case the router reports "ambiguous"
instead of guessing.

Important components and how they work:

- **`Route(name, utterances)`** -- a route is defined by *examples*, not a
  single description string. Averaging several differently-worded
  utterances into one centroid is more robust than embedding one sentence,
  the same "several independent signals beat one" idea Day 26's ensemble
  retriever and Day 28's multi-query expansion both leaned on, applied here
  to defining a route instead of answering a question.
- **`SemanticRouter.score(query)`** -- the actual routing math: unit-
  normalize the query embedding, take its dot product against every
  route's unit-normalized centroid (dot product of two unit vectors *is*
  cosine similarity -- no separate division needed), return a `{route:
  score}` dict.
- **`min_score` / `min_margin`** -- two independent confidence gates.
  `min_score` catches a query that doesn't resemble *any* route (every
  score is low); `min_margin` catches a query that resembles *two* routes
  almost equally (the top score could be high, but so is the runner-up).
  Demo 2 and Demo 3 trigger each gate separately to show they are not the
  same check.
- **Routing as a custom LCEL function** -- rather than the older
  `RunnableBranch((condition, runnable), ...)` list-of-conditions API, this
  file uses the pattern LangChain's own routing guide currently recommends:
  a plain Python function that inspects a classification result and
  *returns a different `Runnable`* to run next. `RunnableParallel` (the
  `{...}` dict shorthand) computes the routing decision and passes the
  original question through side by side; the function that follows picks
  which domain chain's `.invoke()` to call. `RunnableBranch` still exists
  and still works (confirmed against the installed `langchain-core==1.7.2`
  below), but a function is more flexible here because the dispatch logic
  needs to also carry the similarity scores and margin back out for
  display, not just select a branch.

Why it matters: a production RAG service rarely has just one corpus. A
support bot might need to decide between a billing FAQ, a technical-docs
retriever, and an escalate-to-human path; an internal tool might split
between this project's own RAG notes, its agent notes, and its production
notes, the way the demos below do. Picking the wrong specialist is a
correctness bug no amount of prompt engineering inside the wrong chain can
fix, and an LLM call on every request to make that pick is often the single
most avoidable cost in the whole pipeline.
"""

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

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

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Day 5/26/27/28/29/30-style TF-IDF embeddings -- rebuilt standalone here,
# same Embeddings contract every prior day's offline dense retriever has
# used. One instance is shared below by *both* the router's centroids and
# every domain's FAISS store, so routing decision and retrieval live in the
# same vector space.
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
# Routes: each one defined by example utterances, not a single sentence.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Route:
    name: str
    utterances: List[str]


ROUTES: List[Route] = [
    Route(
        name="rag",
        utterances=[
            "How do I combine a sparse retriever with a dense retriever?",
            "What's a good way to rerank search results with a cross-encoder?",
            "How can I split documents into small chunks but still return big context?",
            "How do I filter retrieved documents by metadata instead of just similarity?",
            "What improves recall when one phrasing of a question misses the right document?",
        ],
    ),
    Route(
        name="agents",
        utterances=[
            "How do I let an LLM decide which tool to call?",
            "What's the difference between a ReAct agent and a manual tool loop?",
            "How do I build a supervisor that routes between specialist agents?",
            "How can a human approve an agent's action before it runs?",
            "How do I hand off a conversation from one agent directly to another?",
        ],
    ),
    Route(
        name="production",
        utterances=[
            "How do I serve a chain behind a REST API?",
            "How do I test a LangChain app without calling a real LLM?",
            "How can I trace which internal events belong to the same HTTP request?",
            "What's a good way to cache repeated LLM calls?",
            "How do I avoid exceeding an LLM provider's rate limit?",
        ],
    ),
]


@dataclass(frozen=True)
class RouteDecision:
    route: Optional[str]  # None means "ambiguous / low-confidence"
    scores: Dict[str, float]
    margin: float


class SemanticRouter:
    """Cosine-similarity routing against a centroid embedding per route.

    No LLM call happens anywhere in this class -- `score()` and `route()`
    are pure vector arithmetic over embeddings computed once at
    construction time (the centroids) and once per query (the query
    embedding).
    """

    def __init__(
        self,
        routes: List[Route],
        embeddings: Embeddings,
        min_score: float = 0.10,
        min_margin: float = 0.05,
    ):
        self.routes = {r.name: r for r in routes}
        self.embeddings = embeddings
        self.min_score = min_score
        self.min_margin = min_margin
        self._centroids: Dict[str, np.ndarray] = {}
        for route in routes:
            vecs = np.array(self.embeddings.embed_documents(route.utterances))
            unit = _normalize_rows(vecs)
            centroid = unit.mean(axis=0)
            self._centroids[route.name] = _normalize_vector(centroid)

    def score(self, query: str) -> Dict[str, float]:
        qvec = _normalize_vector(np.array(self.embeddings.embed_query(query)))
        return {name: float(np.dot(qvec, centroid)) for name, centroid in self._centroids.items()}

    def route(self, query: str) -> RouteDecision:
        scores = self.score(query)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_name, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -1.0
        margin = top_score - second_score
        if top_score < self.min_score or margin < self.min_margin:
            return RouteDecision(route=None, scores=scores, margin=margin)
        return RouteDecision(route=top_name, scores=scores, margin=margin)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _normalize_vector(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


# ---------------------------------------------------------------------------
# Domain corpora: short notes about this project's own days, grouped the
# same way the routes above are. Each group becomes its own FAISS store, so
# "routing" really does mean picking between three separate retrievers, not
# three slices of one.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DayNote:
    day: int
    text: str


RAG_NOTES: List[DayNote] = [
    DayNote(26, "Day 26 fused a sparse BM25Retriever and a dense FAISS retriever with EnsembleRetriever's reciprocal rank fusion."),
    DayNote(27, "Day 27 added a CrossEncoderReranker stage on top of the Day 26 ensemble to reorder its shortlist by relevance."),
    DayNote(28, "Day 28 used MultiQueryRetriever to generate several phrasings of one question and retrieve for all of them, boosting recall."),
    DayNote(29, "Day 29 used ParentDocumentRetriever to embed small child chunks for precision but return the larger parent chunk for context."),
    DayNote(30, "Day 30 used SelfQueryRetriever to split a question into a semantic part and a structured metadata filter."),
]

AGENT_NOTES: List[DayNote] = [
    DayNote(9, "Day 9 bound Python functions to an LLM with bind_tools and wrote the call-execute-feed-back loop by hand."),
    DayNote(10, "Day 10 replaced the manual tool loop with a graph-based ReAct agent built by create_react_agent."),
    DayNote(12, "Day 12 built a LangGraph supervisor that routes between specialist agents by calling each one as a tool."),
    DayNote(13, "Day 13 let specialist agents hand off directly to one another with LangGraph's Command, bypassing the supervisor."),
    DayNote(14, "Day 14 used LangGraph's interrupt() to pause an agent mid-run for a human approval before a sensitive action."),
]

PRODUCTION_NOTES: List[DayNote] = [
    DayNote(21, "Day 21 cached repeated LLM calls with set_llm_cache() using InMemoryCache and SQLiteCache."),
    DayNote(23, "Day 23 used InMemoryRateLimiter's token-bucket algorithm to keep requests under a provider's rate limit."),
    DayNote(32, "Day 32 served a RAG chain behind a REST API with FastAPI so it's reachable over HTTP."),
    DayNote(33, "Day 33 tested a LangChain app with pytest, monkeypatch, and a FakeListChatModel standing in for the real LLM."),
    DayNote(34, "Day 34 tagged every HTTP request with a trace id via contextvars so a shared callback handler's events could be correlated."),
]

DOMAIN_NOTES: Dict[str, List[DayNote]] = {
    "rag": RAG_NOTES,
    "agents": AGENT_NOTES,
    "production": PRODUCTION_NOTES,
}


def notes_to_docs(notes: List[DayNote]) -> List[Document]:
    return [Document(page_content=n.text, metadata={"day": n.day}) for n in notes]


def build_shared_embeddings(routes: List[Route], domain_notes: Dict[str, List[DayNote]]) -> TfidfEmbeddings:
    """One TF-IDF vocabulary fit over every route utterance *and* every
    domain note, so the router's centroids and each domain's FAISS store
    live in the exact same vector space."""
    all_texts: List[str] = []
    for route in routes:
        all_texts.extend(route.utterances)
    for notes in domain_notes.values():
        all_texts.extend(note.text for note in notes)
    return TfidfEmbeddings(all_texts)


# ---------------------------------------------------------------------------
# One LCEL chain per domain: retrieve, then synthesize a short answer. A
# real ChatGroq call synthesizes the answer when GROQ_API_KEY is set;
# otherwise a deterministic offline fallback just surfaces the top note
# directly, so every demo below runs with no API key at all.
# ---------------------------------------------------------------------------
def build_llm() -> Optional[object]:
    if GROQ_API_KEY and ChatGroq is not None:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    return None


SYNTHESIS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question in one short sentence using only the "
            "provided notes. Mention the day number(s) you used.",
        ),
        ("human", "Notes:\n{context}\n\nQuestion: {question}"),
    ]
)


def build_domain_chain(domain: str, retriever, llm: Optional[object]) -> Runnable:
    def synthesize(inputs: Dict) -> str:
        docs: List[Document] = inputs["docs"]
        question: str = inputs["question"]
        context = "\n".join(f"(Day {d.metadata['day']}) {d.page_content}" for d in docs)
        if llm is not None:
            chain = SYNTHESIS_PROMPT | llm | StrOutputParser()
            return chain.invoke({"context": context, "question": question})
        # Offline fallback: no LLM available, so just surface the single
        # most-similar note verbatim instead of fabricating a summary.
        top = docs[0]
        return f"[{domain}, offline] Closest match is Day {top.metadata['day']}: {top.page_content}"

    return (
        {"docs": retriever, "question": RunnablePassthrough()}
        | RunnableLambda(synthesize)
    )


def build_domain_chains(
    domain_notes: Dict[str, List[DayNote]], embeddings: TfidfEmbeddings, llm: Optional[object]
) -> Dict[str, Runnable]:
    chains: Dict[str, Runnable] = {}
    for domain, notes in domain_notes.items():
        docs = notes_to_docs(notes)
        store = FAISS.from_documents(docs, embeddings)
        retriever = store.as_retriever(search_kwargs={"k": 2})
        chains[domain] = build_domain_chain(domain, retriever, llm)
    return chains


# ---------------------------------------------------------------------------
# Top-level router chain: a RunnableParallel dict computes the routing
# decision alongside the original question, and a plain function dispatches
# to whichever domain chain won -- the custom-routing-function pattern
# LangChain's own "route between multiple runnables" guide recommends in
# place of a list of (condition, runnable) branches.
# ---------------------------------------------------------------------------
def build_full_chain(router: SemanticRouter, chains: Dict[str, Runnable]) -> Runnable:
    def dispatch(inputs: Dict) -> Dict:
        decision: RouteDecision = inputs["decision"]
        question: str = inputs["question"]
        if decision.route is None:
            return {
                "route": None,
                "scores": decision.scores,
                "margin": decision.margin,
                "answer": (
                    "Not confident which specialty this belongs to "
                    f"(margin {decision.margin:.3f} < {router.min_margin}); "
                    "please narrow the question to retrieval, agents, or production."
                ),
            }
        answer = chains[decision.route].invoke(question)
        return {
            "route": decision.route,
            "scores": decision.scores,
            "margin": decision.margin,
            "answer": answer,
        }

    return (
        {"decision": RunnableLambda(router.route), "question": RunnablePassthrough()}
        | RunnableLambda(dispatch)
    )


# ---------------------------------------------------------------------------
# Demo 1: three unambiguous queries, each clearly aimed at one domain.
# ---------------------------------------------------------------------------
def run_unambiguous_demo(full_chain: Runnable) -> None:
    print("=== Demo 1: unambiguous queries route confidently ===")
    cases = [
        ("How do I rerank search results with a cross-encoder?", "rag"),
        ("How do I let a human approve an agent's action first?", "agents"),
        ("How do I keep an LLM app under a provider's rate limit?", "production"),
    ]
    for question, expected in cases:
        result = full_chain.invoke(question)
        print(f"\nQuestion: {question!r}")
        print(f"  Scores: {{ {', '.join(f'{k}: {v:.3f}' for k, v in result['scores'].items())} }}")
        print(f"  -> routed to {result['route']!r} (margin {result['margin']:.3f})")
        print(f"  Answer: {result['answer']}")
        assert result["route"] == expected, f"expected {expected!r}, got {result['route']!r}"
    print("\n  All three queries routed to their expected domain.")


# ---------------------------------------------------------------------------
# Demo 2: a query that plausibly straddles two routes -- the margin gate,
# not the absolute-score gate, is what should catch this one.
# ---------------------------------------------------------------------------
def run_ambiguous_margin_demo(router: SemanticRouter) -> None:
    print("\n=== Demo 2: a straddling query trips the margin gate ===")
    question = "How does an agent choose a retriever and then rerank the results?"
    decision = router.route(question)
    print(f"Question: {question!r}")
    print(f"  Scores: {{ {', '.join(f'{k}: {v:.3f}' for k, v in decision.scores.items())} }}")
    print(f"  Margin between top two: {decision.margin:.3f} (gate: {router.min_margin})")
    print(f"  -> decision.route = {decision.route!r}")
    assert decision.route is None, (
        "this question is written to mention both an agent decision and "
        "retriever choice on purpose -- if it stops being ambiguous here, "
        "the example question needs reworking, not a changed assertion"
    )
    print("  Correctly reported as ambiguous instead of guessing between rag/agents.")


# ---------------------------------------------------------------------------
# Demo 3: a genuinely out-of-scope query -- the absolute-score gate, not the
# margin gate, is what should catch this one (TF-IDF shares almost no
# vocabulary with any route, so every score is low even though one of them
# is technically "the highest").
# ---------------------------------------------------------------------------
def run_out_of_scope_demo(router: SemanticRouter) -> None:
    print("\n=== Demo 3: an out-of-scope query trips the absolute-score gate ===")
    question = "Who won the football game last night?"
    decision = router.route(question)
    print(f"Question: {question!r}")
    print(f"  Scores: {{ {', '.join(f'{k}: {v:.3f}' for k, v in decision.scores.items())} }}")
    top_score = max(decision.scores.values())
    print(f"  Top score: {top_score:.3f} (gate: {router.min_score})")
    print(f"  -> decision.route = {decision.route!r}")
    assert decision.route is None, "an off-topic question should not be confidently routed anywhere"
    assert top_score < router.min_score, "this demo's point is specifically the absolute-score gate firing"
    print("  Correctly reported as ambiguous via the absolute-score gate, not the margin gate.")


# ---------------------------------------------------------------------------
# Demo 4: the production angle -- measure the latency semantic routing
# avoids by *not* making an LLM call per request, against a simulated
# LLM-based router (a FakeListChatModel with the same artificial per-call
# delay Day 21's caching demo used to stand in for real network latency).
# ---------------------------------------------------------------------------
def simulate_llm_routing_latency(n_requests: int, per_call_seconds: float) -> float:
    fake_router_llm = FakeListChatModel(responses=["rag"] * n_requests)
    start = time.perf_counter()
    for _ in range(n_requests):
        time.sleep(per_call_seconds)  # stands in for a real network round-trip
        fake_router_llm.invoke("Which specialist should handle this question?")
    return time.perf_counter() - start


def run_latency_comparison_demo(router: SemanticRouter) -> None:
    print("\n=== Demo 4: semantic routing avoids an LLM call per request ===")
    n_requests = 20
    per_call_seconds = 0.05  # a deliberately generous stand-in for real network latency

    start = time.perf_counter()
    for i in range(n_requests):
        router.route(f"How do I rerank results for request {i}?")
    semantic_elapsed = time.perf_counter() - start

    llm_elapsed = simulate_llm_routing_latency(n_requests, per_call_seconds)

    print(f"{n_requests} routing decisions:")
    print(f"  Semantic routing (cosine similarity only): {semantic_elapsed:.4f}s total")
    print(f"  Simulated LLM-based routing (~{per_call_seconds * 1000:.0f}ms/call): {llm_elapsed:.4f}s total")
    speedup = llm_elapsed / semantic_elapsed if semantic_elapsed > 0 else float("inf")
    print(f"  -> semantic routing was ~{speedup:.0f}x faster for routing alone")
    assert semantic_elapsed < llm_elapsed, "semantic routing should avoid the simulated per-call delay entirely"
    print(
        "  In production this delay is paid on *every* request before any "
        "real retrieval or generation even starts -- Day 32's FastAPI app "
        "would add this to its response time for every single call."
    )


# ---------------------------------------------------------------------------
# Exercise: add a fourth route (and matching corpus) for this project's
# memory/persistence days, rebuild the router and chains, and check that
# (a) a memory-shaped question now goes to the new route, (b) the three
# original routes still work, and (c) an out-of-scope question still gets
# caught rather than falling into the new route by accident.
# ---------------------------------------------------------------------------
MEMORY_NOTES: List[DayNote] = [
    DayNote(7, "Day 7 used LangGraph's StateGraph and a checkpointer to remember chat history within one conversation thread."),
    DayNote(15, "Day 15 swapped in SqliteSaver so a graph's checkpointed state survives a process restart."),
    DayNote(16, "Day 16 used LangGraph's Store to remember facts about a user across separate conversation threads."),
]


def exercise_add_memory_route() -> None:
    print("\n=== Exercise: adding a fourth route without breaking the first three ===")
    memory_route = Route(
        name="memory",
        utterances=[
            "How do I remember chat history within one conversation?",
            "How does a graph's state survive a process restart?",
            "How do I remember facts about a user across different conversations?",
            "What's the difference between short-term and long-term memory in LangGraph?",
        ],
    )
    routes = ROUTES + [memory_route]
    domain_notes = dict(DOMAIN_NOTES)
    domain_notes["memory"] = MEMORY_NOTES

    embeddings = build_shared_embeddings(routes, domain_notes)
    router = SemanticRouter(routes, embeddings)
    chains = build_domain_chains(domain_notes, embeddings, llm=None)
    full_chain = build_full_chain(router, chains)

    memory_question = "How can a user's preferences persist across separate conversations?"
    result = full_chain.invoke(memory_question)
    print(f"New route's question: {memory_question!r}")
    print(f"  -> routed to {result['route']!r}")
    print(f"  Answer: {result['answer']}")
    assert result["route"] == "memory", "the new route should win for a clearly memory-shaped question"

    print("\nRe-checking the three original routes still work after adding a fourth:")
    for question, expected in [
        ("How do I rerank search results with a cross-encoder?", "rag"),
        ("How do I let a human approve an agent's action first?", "agents"),
        ("How do I keep an LLM app under a provider's rate limit?", "production"),
    ]:
        decision = router.route(question)
        print(f"  {question!r} -> {decision.route!r}")
        assert decision.route == expected, f"adding a route should not break existing routing for {expected!r}"

    off_topic = router.route("Who won the football game last night?")
    print(f"\nOff-topic question still ambiguous: {off_topic.route!r} (top score {max(off_topic.scores.values()):.3f})")
    assert off_topic.route is None, "a new route should not accidentally absorb an unrelated off-topic question"
    print("  Adding a route did not break the existing ones or swallow an off-topic question.")


def main() -> None:
    embeddings = build_shared_embeddings(ROUTES, DOMAIN_NOTES)
    router = SemanticRouter(ROUTES, embeddings)
    llm = build_llm()
    if llm is None:
        print("GROQ_API_KEY not set -- domain chains will use the offline, "
              "deterministic top-match fallback instead of live synthesis.\n")
    chains = build_domain_chains(DOMAIN_NOTES, embeddings, llm)
    full_chain = build_full_chain(router, chains)

    run_unambiguous_demo(full_chain)
    run_ambiguous_margin_demo(router)
    run_out_of_scope_demo(router)
    run_latency_comparison_demo(router)
    exercise_add_memory_route()


if __name__ == "__main__":
    main()
