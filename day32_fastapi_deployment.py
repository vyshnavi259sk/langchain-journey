"""
Day 32: Deploying a RAG Chain as a REST API with FastAPI

Days 1-31 all ran as a standalone script: `python dayXX.py`, read top to
bottom, done. Nothing in this project has ever been reachable by anything
*other* than this same Python process -- a real product needs its chain (or,
as of Day 31, its LangGraph graph) sitting behind a stable HTTP interface
that a frontend, a mobile app, another backend service, or a curl command can
call, long after the script that built it has returned. Today's topic is
**deployment**: wrapping a LangChain `Runnable` chain inside a FastAPI app,
the current, actively-maintained way to do this (the old `langserve` package
is unmaintained and does not install cleanly against this project's installed
`langchain-core==1.7.2`/`pydantic==2.x`, confirmed by checking PyPI today --
plain FastAPI plus `Runnable.invoke()`/`.stream()` is the straightforward,
dependency-light replacement most current LangChain deployment guides point
to instead).

What the concept is: a web API has two very different lifetimes in play --
the *process* lifetime (start once, keep running, maybe for weeks) and the
*request* lifetime (milliseconds to seconds, happens thousands of times).
Anything expensive to build (an embedding model, a fitted vectorizer, a FAISS
index, an LLM client) belongs on the *process* side, built exactly once; only
the actual question-answering belongs on the *request* side. Getting this
backwards -- rebuilding the vector store on every incoming request -- is a
real, common deployment mistake, and the one this file is built to avoid
structurally rather than warn about in prose.

Important components and how they work:

- **FastAPI's `lifespan` context manager** (`@asynccontextmanager`, passed to
  `FastAPI(lifespan=...)`) -- code before the `yield` runs once, when the
  server process starts (here: fit `TfidfEmbeddings`, build the FAISS index,
  assemble the retrieval chain); code after the `yield` runs once, on
  shutdown. The built chain is stashed on `app.state.engine`, so every
  request reuses the same object instead of rebuilding it -- this is the
  direct fix for the mistake described above.
- **Pydantic request/response models** (`QueryRequest`, `QueryResponse`) --
  FastAPI uses the exact same `pydantic.BaseModel` every other day in this
  project has already used for structured output (Day 19) or graph state
  (Day 31's `GradeDocuments`), just now describing the shape of an HTTP
  request body and response body instead. A `Field(min_length=1)` on
  `question` rejects an empty string *before* any application code runs, via
  FastAPI's built-in request validation -- a 422 response the route handler
  never has to write by hand.
- **`StreamingResponse`** -- the HTTP-layer counterpart to Day 17's
  `chain.stream()`: instead of waiting for the full answer and returning one
  JSON body, the server opens the connection and writes chunks as they
  become available, which is how every real chat-UI "typing" effect is
  implemented end to end.
- **A custom `@app.exception_handler`** -- turns an unexpected exception
  raised deep inside the chain into a clean, structured JSON error response
  (`{"error": "..."}`, HTTP 500) instead of either crashing the worker
  process or leaking a raw Python traceback to the caller -- the same
  "fail safely instead of silently or catastrophically" instinct Day 9's
  `safe_divide` and Day 22's retries/fallbacks have followed all along,
  applied at the outermost layer of the stack this time.
- **`fastapi.testclient.TestClient`** -- a synchronous test client (built on
  `httpx`, already installed here) that drives the *exact* ASGI app object,
  lifespan included, without actually binding a TCP port or starting a
  background server process. This is what lets every demo below run inside
  one offline, deterministic script (no `uvicorn` process left dangling) and
  still prove the real HTTP behavior -- status codes, response bodies,
  streamed chunks -- end to end.

Why it matters: an LLM pipeline that only works when called from inside the
same Python file that defines it isn't a product yet. FastAPI plus a
`lifespan`-managed chain is the current, minimal-dependency way to cross that
line -- and it is the natural place this project's roadmap arrives after 31
days of building retrieval and agent logic: Day 31's CRAG graph (or Day
6/8/11's simpler RAG chains) could sit behind this exact same API shape with
no changes to the route handlers at all, only to what `build_engine()`
constructs.

To actually serve this for real (not run via this file's own offline demos):

    uvicorn day32_fastapi_deployment:app --host 0.0.0.0 --port 8000

Practical implementation: this file builds a small FAISS + `TfidfEmbeddings`
retriever over a knowledge base of this project's own Day 26-31 topics (same
offline-first pattern as every retrieval day since Day 5), wraps it in a
`RunnableParallel(context=..., question=...) | prompt | llm | StrOutputParser()`
chain (Day 6's shape, reused unchanged), and serves it through `GET /health`,
`POST /query`, and `GET /query/stream` on a `FastAPI` app whose `lifespan`
builds that chain exactly once. All demos below exercise the real app object
through `TestClient`, with no network port ever opened.
"""

import json
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_community.vectorstores import FAISS

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# 1. The retrieval + generation engine -- built once per process, not once
#    per request. Same TfidfEmbeddings pattern as Day 5/6/8/11/26-31: local,
#    offline, no API key needed to fit or query.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """Minimal local/offline Embeddings backend -- same shape as every prior
    day since Day 5. Fits once on whatever corpus it first sees."""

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


KNOWLEDGE_BASE = [
    ("EnsembleRetriever fuses a sparse BM25Retriever and a dense FAISS "
     "retriever with Reciprocal Rank Fusion, scoring each document by rank "
     "position rather than raw, incomparable similarity scores.",
     "day26_hybrid_search"),
    ("CrossEncoderReranker rescores a short candidate shortlist by reading "
     "the query and each document jointly, fixing relevance mistakes that "
     "a bi-encoder retriever's independent embeddings cannot see.",
     "day27_reranking"),
    ("MultiQueryRetriever asks an LLM to generate several rephrasings of a "
     "question and unions the retrieved results, fixing recall failures "
     "caused by one single, narrow phrasing of the question.",
     "day28_multi_query_retrieval"),
    ("ParentDocumentRetriever indexes small child chunks for precise "
     "matching but returns the larger parent chunk or document each child "
     "came from, so a retrieved result keeps enough surrounding context.",
     "day29_parent_document_retriever"),
    ("SelfQueryRetriever asks an LLM to split a question into a semantic "
     "query string plus a structured metadata filter, so an exact "
     "constraint like 'needs no API key' doesn't have to be found by "
     "similarity search alone.",
     "day30_self_querying_retrieval"),
    ("Corrective RAG (CRAG) grades every retrieved document for relevance "
     "before generation and only escalates to a wider fallback search when "
     "grading says the first pass found nothing relevant.",
     "day31_corrective_rag"),
    ("FastAPI's lifespan context manager builds expensive, process-lifetime "
     "state such as a fitted vectorizer or FAISS index exactly once at "
     "startup, so individual HTTP requests only ever run the cheap, "
     "request-lifetime retrieval and generation step.",
     "day32_fastapi_deployment"),
]


def build_engine():
    """Build the retrieval chain exactly once. Called from the FastAPI
    lifespan at process startup, never from inside a route handler."""
    embeddings = TfidfEmbeddings()
    docs = [Document(page_content=text, metadata={"source": src}) for text, src in KNOWLEDGE_BASE]
    embeddings.fit([d.page_content for d in docs])
    vectorstore = FAISS.from_documents(docs, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    def format_docs(retrieved: List[Document]) -> str:
        return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in retrieved)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Answer the question using ONLY the context below. If the context "
         "doesn't contain the answer, say so plainly instead of guessing.\n\n"
         "Context:\n{context}"),
        ("human", "{question}"),
    ])

    if GROQ_API_KEY:
        from langchain_groq import ChatGroq
        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
        chain = (
            RunnableParallel(
                context=retriever | RunnableLambda(format_docs),
                question=RunnablePassthrough(),
            )
            | prompt
            | llm
            | StrOutputParser()
        )
        model_name = "groq:llama-3.1-8b-instant"
    else:
        # Offline fallback, same spirit as every prior day: no network call,
        # but the retrieval half of the pipeline is real, not mocked.
        def offline_answer(question: str) -> str:
            retrieved = retriever.invoke(question)
            if not retrieved:
                return "I don't have relevant information to answer that."
            top = retrieved[0]
            return f"Based on [{top.metadata['source']}]: {top.page_content}"

        chain = RunnableLambda(offline_answer)
        model_name = "offline-retrieval-only"

    return {"chain": chain, "retriever": retriever, "model_name": model_name}


# ---------------------------------------------------------------------------
# 2. Pydantic request/response models -- the HTTP-layer twin of Day 19's
#    structured output and Day 31's graph-state schemas.
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    model: str


# ---------------------------------------------------------------------------
# 3. The FastAPI app. `lifespan` builds the engine once per process and
#    stashes it on `app.state`; route handlers only ever *read* it.
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = build_engine()
    yield
    app.state.engine = None  # nothing to close for FAISS/TF-IDF, but this is
    # where a real deployment would close a DB pool or HTTP client session.


app = FastAPI(title="LangChain Journey RAG API", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    # Converts ANY unexpected exception into a clean JSON error instead of a
    # raw traceback leaking to the caller or the worker process crashing --
    # the deployment-layer version of Day 9/22's "fail safely" pattern.
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=500, content={"error": f"internal error: {exc}"})


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
async def query(payload: QueryRequest):
    engine = app.state.engine
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not ready")
    retrieved = engine["retriever"].invoke(payload.question)
    answer = engine["chain"].invoke(payload.question)
    return QueryResponse(
        answer=answer,
        sources=[d.metadata["source"] for d in retrieved],
        model=engine["model_name"],
    )


@app.get("/query/stream")
async def query_stream(question: str):
    if not question.strip():
        raise HTTPException(status_code=422, detail="question must not be empty")
    engine = app.state.engine

    async def token_generator() -> AsyncIterator[str]:
        if GROQ_API_KEY:
            # Real token-by-token streaming straight from the LCEL chain,
            # same .stream() interface Day 17 covered generically.
            for chunk in engine["chain"].stream(question):
                yield chunk
        else:
            # No live model to stream tokens from -- stream the offline
            # answer word by word instead, so the HTTP/StreamingResponse
            # mechanics are still demonstrated end to end with no network.
            answer = engine["chain"].invoke(question)
            for word in answer.split(" "):
                yield word + " "

    return StreamingResponse(token_generator(), media_type="text/plain")


# ---------------------------------------------------------------------------
# 4. Offline, deterministic demos -- every one drives the real `app` object
#    through TestClient (built on httpx), never opening an actual TCP port.
# ---------------------------------------------------------------------------
def demo_health_check(client: TestClient) -> None:
    print("=" * 70)
    print("DEMO 1: GET /health")
    print("=" * 70)
    response = client.get("/health")
    print(f"status={response.status_code} body={response.json()}")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def demo_successful_query(client: TestClient) -> None:
    print("\n" + "=" * 70)
    print("DEMO 2: POST /query -- a question the knowledge base can answer")
    print("=" * 70)
    response = client.post("/query", json={"question": "What does CrossEncoderReranker do?"})
    print(f"status={response.status_code}")
    body = response.json()
    print(f"model={body['model']}")
    print(f"sources={body['sources']}")
    print(f"answer={body['answer'][:200]}")
    assert response.status_code == 200
    assert "day27_reranking" in body["sources"]


def demo_validation_error(client: TestClient) -> None:
    print("\n" + "=" * 70)
    print("DEMO 3: POST /query with an empty question -- FastAPI's own "
          "request validation rejects it before any route code runs")
    print("=" * 70)
    response = client.post("/query", json={"question": ""})
    print(f"status={response.status_code}")
    print(f"body={response.json()}")
    assert response.status_code == 422  # Field(min_length=1) violation


def demo_streaming(client: TestClient) -> None:
    print("\n" + "=" * 70)
    print("DEMO 4: GET /query/stream -- StreamingResponse, chunk by chunk")
    print("=" * 70)
    with client.stream("GET", "/query/stream", params={"question": "What is ParentDocumentRetriever?"}) as response:
        assert response.status_code == 200
        chunks = list(response.iter_text())
    full_text = "".join(chunks)
    print(f"received {len(chunks)} chunk(s), {len(full_text)} chars total")
    print(f"assembled answer: {full_text[:200]}")
    assert len(chunks) >= 1
    assert len(full_text) > 0


def demo_streaming_empty_question(client: TestClient) -> None:
    print("\n" + "=" * 70)
    print("DEMO 5: GET /query/stream with a blank question -- handled "
          "explicitly in the route (query params can't use Field(min_length=1))")
    print("=" * 70)
    response = client.get("/query/stream", params={"question": "   "})
    print(f"status={response.status_code} body={response.json()}")
    assert response.status_code == 422


def exercise_unhandled_exception_is_caught(client: TestClient) -> None:
    """Exercise: deliberately break the engine mid-request (simulating a real
    failure -- a downstream API outage, a corrupted index) and confirm the
    custom exception handler turns it into a clean 500 JSON body instead of
    the TestClient re-raising the exception or the process crashing."""
    print("\n" + "=" * 70)
    print("EXERCISE: a route handler raising an unexpected exception is "
          "caught by the custom exception_handler, not left to crash")
    print("=" * 70)

    class _BrokenRetriever:
        def invoke(self, question: str):
            raise RuntimeError("simulated vector store outage")

    real_retriever = app.state.engine["retriever"]
    app.state.engine["retriever"] = _BrokenRetriever()
    try:
        response = client.post("/query", json={"question": "anything"})
        print(f"status={response.status_code}")
        print(f"body={response.json()}")
        assert response.status_code == 500
        assert "simulated vector store outage" in response.json()["error"]
    finally:
        app.state.engine["retriever"] = real_retriever  # restore for any later use


if __name__ == "__main__":
    print(f"GROQ_API_KEY set: {bool(GROQ_API_KEY)}")
    # TestClient(app) drives the ASGI app's lifespan (startup/shutdown)
    # exactly like a real server would, but entirely in-process -- no port,
    # no background uvicorn process to clean up afterwards.
    # raise_server_exceptions=False is required to actually exercise the
    # custom Exception handler below -- TestClient's default (True) is a
    # debugging aid that re-raises an unhandled exception in the test
    # process instead of letting it become the 500 response a real deployed
    # server would return, which would otherwise make the exercise's
    # "caught, not crashed" assertion impossible to verify here.
    with TestClient(app, raise_server_exceptions=False) as test_client:
        demo_health_check(test_client)
        demo_successful_query(test_client)
        demo_validation_error(test_client)
        demo_streaming(test_client)
        demo_streaming_empty_question(test_client)
        exercise_unhandled_exception_is_caught(test_client)

    print("\n" + "=" * 70)
    print("All demos and the exercise passed. To actually serve this app:")
    print("  uvicorn day32_fastapi_deployment:app --host 0.0.0.0 --port 8000")
    print("=" * 70)
