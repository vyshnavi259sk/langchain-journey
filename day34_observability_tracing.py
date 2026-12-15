"""
Day 34: Production Observability -- correlating one HTTP request's internal
LLM/tool events with a trace id, using `contextvars` and structured JSON logs

Day 20 (`day20_callbacks_observability.py`) built `TracingCallbackHandler`, a
custom `BaseCallbackHandler` that records every chain/LLM/tool lifecycle
event for one `.invoke()` call -- but that file only ever ran as a single
script, so "which events belong to which call" was obvious: there was only
ever one call in flight. Day 32 (`day32_fastapi_deployment.py`) put a chain
behind a FastAPI app -- and a real deployed service has *many* HTTP requests
in flight at once, each one triggering its own chain/LLM/tool calls deep
inside route-handler code that never sees "which request am I" as an
explicit argument. Today's topic combines both: a FastAPI middleware that
tags every incoming request with a trace id, a callback handler (Day 20's
idea) that stamps every nested LLM/tool event with that same trace id
*without it being passed down as a parameter anywhere*, and structured JSON
logging so a real log-aggregation tool (what this project's own
`TracingCallbackHandler` stood in for on Day 20) could filter one request's
entire execution by a single field.

What the concept is: `contextvars.ContextVar` is a per-asyncio-task (and,
within one task, call-stack-wide) variable -- set it once near the top of a
request's handling and every function called afterwards, however deeply
nested, can read the same value back with zero changes to its own signature.
This is different from a plain global variable (which would leak between
concurrent requests on a shared event loop) and different from a function
parameter (which would have to be threaded through every chain, tool, and
helper function in the codebase). A middleware sets one `ContextVar` per
request; a single, request-agnostic `StructuredLoggingCallbackHandler`
instance (built once, shared across every request, exactly like Day 32's
`build_engine()` is built once per process) reads that `ContextVar` every
time it logs an event -- so one shared object still produces correctly
separated, per-request log lines.

Important components and how they work:

- **`contextvars.ContextVar[str]`** (`trace_id_var`) -- holds the current
  request's trace id. `.set(value)` returns a `Token` used to `.reset(token)`
  it back afterwards, so one request's trace id never leaks into whatever
  runs next on a reused thread or task.
- **`@app.middleware("http")`** -- runs once per incoming request, before
  and after the route handler. It generates a trace id (`uuid.uuid4()`),
  sets `trace_id_var`, times the request, and -- critically -- sets it
  *before* calling `await call_next(request)`, because Starlette's
  `BaseHTTPMiddleware` runs the downstream route handler as a **new asyncio
  Task**, and asyncio tasks copy the *current* contextvars context at the
  moment they are created (`asyncio.create_task` calls
  `contextvars.copy_context()` internally) -- so the trace id set here is
  what the route handler's task inherits.
- **`StructuredLoggingCallbackHandler(BaseCallbackHandler)`** -- Day 20's
  idea, reused: it overrides `on_chain_start`/`on_chain_end`,
  `on_chat_model_start`/`on_llm_end`/`on_llm_error`, and
  `on_tool_start`/`on_tool_end`/`on_tool_error`, logging one structured line
  per event with whatever `trace_id_var.get()` returns *at that moment* --
  not a value handed to it when it was constructed, since it is constructed
  exactly once at process startup, long before any particular request
  exists.
- **`JsonFormatter(logging.Formatter)`** -- turns every `logging.LogRecord`
  into one JSON object per line (the "structured logging" / JSON-lines
  convention most log-aggregation platforms, including a hosted tracing
  product, expect), picking up whatever extra fields were passed via
  `logger.info(event, extra={...})` and leaving out `logging`'s own internal
  bookkeeping attributes.
- **`CapturingHandler(logging.Handler)`** -- in addition to printing JSON
  lines to the console (what a real deployment would ship to a log
  aggregator), this test-only handler also keeps every formatted record as a
  parsed `dict` in a Python list, which is what lets the demos below prove
  "these log lines really do all share one trace id" by filtering, instead
  of just eyeballing console output.

Why it matters: "it worked when I tested it" is a different claim from "it
is traceable in production," and the gap between them is almost always this
exact mechanism -- correlating scattered log lines (one HTTP request, one
LLM call, one tool call, one error) back into a single request's story
without threading an id through every function signature in the codebase.
This is also, concretely, what a hosted tracing product such as LangSmith
does for you automatically (Day 20's closing note); building the request-id
+ contextvar + callback-handler version by hand once is what makes clear
exactly what such a product is doing on your behalf.

Practical implementation: `day34_observability_tracing.py` builds a tiny
FastAPI app (Day 32's shape) around one `ChatPromptTemplate | FakeListChatModel
| StrOutputParser()` chain and one `@tool`-decorated `word_count` function
(Day 9's pattern), wired with the tracing middleware and callback handler
above. Every demo uses `FakeListChatModel` unconditionally, even if
`GROQ_API_KEY` happens to be set -- this file is about the *observability
mechanics* working correctly, which needs deterministic, assertable event
sequences, not generation quality. Demo 1 proves trace correlation works
with no HTTP layer at all (two manually-scoped `ContextVar` sections).
Demo 2 drives the real FastAPI app through `fastapi.testclient.TestClient`
and shows one HTTP request's `request_start` -> `chat_model_start` ->
`llm_end` -> `tool_start` -> `tool_end` -> `request_end` event sequence, all
sharing the trace id from the response's `X-Trace-Id` header. Demo 3 fires
several requests concurrently (a `ThreadPoolExecutor` driving the same
`TestClient`, which serializes them onto one shared background event loop as
separate asyncio tasks) and proves no two requests' log lines cross-
contaminate. Demo 4 is a deliberately engineered, verified-not-assumed
gotcha: a raw `threading.Thread` does **not** inherit the calling thread's
current `contextvars` context (it starts a fresh, empty one), so code
running inside it reads the `ContextVar`'s *default* instead of whatever the
caller had just set -- `contextvars.copy_context().run(...)` is what
actually carries it across the thread boundary. A second, independent
gotcha surfaced the same way -- by running the file and reading the actual
failure, not by assumption -- while building the exercise below: the first
version of `tracing_middleware` reset `trace_id_var` in a blanket `finally`
around `call_next(request)`, which silently broke the error path, since
FastAPI's `@app.exception_handler(Exception)` runs after that `finally` had
already reverted the var back to its default, so every error response
reported `trace_id="-"` instead of the real id. The fix (and the full
explanation) lives in `tracing_middleware`'s own comment. The exercise sends
a question that reaches the API, passes Pydantic validation, but makes
`word_count` raise (whitespace-only input), and confirms the error is both
logged (an `ERROR`-level, trace-id-tagged line) and reported to the caller
as a clean `500` JSON body carrying that same real trace id -- tracing and
graceful failure handling (Day 9/22/32's instinct) composing correctly
together, on the exact path that silently broke before the fix above.
Verified end-to-end today, fully offline, exit code 0, no API key
needed anywhere in the file. No new dependencies -- `contextvars`, `logging`,
`uuid`, `threading`, and `concurrent.futures` are all in the Python standard
library; `fastapi`, `pydantic`, and `langchain-core` are already in
`requirements.txt` since Day 2/19/32. No new environment variables.
"""

import contextvars
import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# 1. The per-request trace id, carried via contextvars instead of a function
#    parameter or a plain global (which would leak across concurrent
#    requests sharing one event loop).
# ---------------------------------------------------------------------------
trace_id_var: "contextvars.ContextVar[str]" = contextvars.ContextVar("trace_id", default="-")


# ---------------------------------------------------------------------------
# 2. Structured (JSON-lines) logging: one JSON object per log line, the
#    convention almost every log-aggregation / tracing backend expects.
# ---------------------------------------------------------------------------
# Build the set of attribute names a *bare* LogRecord already carries, so the
# formatter below can tell "logging's own bookkeeping" apart from whatever
# extra fields a call site passed in via `extra={...}`.
_BASE_RECORD_ATTRS = set(vars(logging.LogRecord("x", logging.INFO, "", 0, "", None, None)).keys())
_BASE_RECORD_ATTRS |= {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Formats a LogRecord as one JSON line, keeping every extra field a
    call site passed via `logger.info(event, extra={...})`."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _BASE_RECORD_ATTRS:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class CapturingHandler(logging.Handler):
    """Prints each formatted JSON line (what a real deployment would ship to
    a log aggregator) AND keeps a parsed copy in `self.records`, so the
    demos below can prove trace-id correlation by filtering instead of
    eyeballing console output."""

    def __init__(self, formatter: JsonFormatter) -> None:
        super().__init__()
        self.setFormatter(formatter)
        self.records: List[Dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
            print(line)
            self.records.append(json.loads(line))
        except Exception:
            self.handleError(record)


def configure_logging() -> CapturingHandler:
    logger = logging.getLogger("day34_observability")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    capturing_handler = CapturingHandler(JsonFormatter())
    logger.addHandler(capturing_handler)
    return capturing_handler


LOGGER = logging.getLogger("day34_observability")
CAPTURED = configure_logging()


# ---------------------------------------------------------------------------
# 3. Day 20's idea, reused: a BaseCallbackHandler that logs every
#    chain/LLM/tool lifecycle event -- except the trace id now comes from
#    ambient per-request context instead of being baked into the handler.
# ---------------------------------------------------------------------------
class StructuredLoggingCallbackHandler(BaseCallbackHandler):
    """One shared instance, built once at process startup, used by every
    request. Correctness depends entirely on `trace_id_var` being set
    correctly by whatever called into the traced code -- the handler itself
    holds no per-request state."""

    def _log(self, level: int, event: str, run_id: Any, parent_run_id: Any = None, **extra: Any) -> None:
        LOGGER.log(
            level,
            event,
            extra={
                "trace_id": trace_id_var.get(),
                "run_id": str(run_id),
                "parent_run_id": str(parent_run_id) if parent_run_id else None,
                **extra,
            },
        )

    def on_chain_start(self, serialized: Optional[dict], inputs: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        name = (serialized or {}).get("name", "chain")
        self._log(logging.INFO, "chain_start", run_id, parent_run_id, component=name)

    def on_chain_end(self, outputs: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        self._log(logging.INFO, "chain_end", run_id, parent_run_id)

    def on_chain_error(self, error: BaseException, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        self._log(logging.ERROR, "chain_error", run_id, parent_run_id, error=str(error))

    def on_chat_model_start(self, serialized: Optional[dict], messages: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        self._log(logging.INFO, "chat_model_start", run_id, parent_run_id, message_batches=len(messages))

    def on_llm_start(self, serialized: Optional[dict], prompts: List[str], *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        self._log(logging.INFO, "llm_start", run_id, parent_run_id, prompt_count=len(prompts))

    def on_llm_end(self, response: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        self._log(logging.INFO, "llm_end", run_id, parent_run_id)

    def on_llm_error(self, error: BaseException, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        self._log(logging.ERROR, "llm_error", run_id, parent_run_id, error=str(error))

    def on_tool_start(self, serialized: Optional[dict], input_str: str, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        name = (serialized or {}).get("name", "tool")
        self._log(logging.INFO, "tool_start", run_id, parent_run_id, component=name, input=input_str)

    def on_tool_end(self, output: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        self._log(logging.INFO, "tool_end", run_id, parent_run_id, output=str(output))

    def on_tool_error(self, error: BaseException, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        self._log(logging.ERROR, "tool_error", run_id, parent_run_id, error=str(error))


CALLBACK_HANDLER = StructuredLoggingCallbackHandler()


# ---------------------------------------------------------------------------
# 4. A tiny chain + tool to actually generate traced events. Deliberately
#    uses FakeListChatModel unconditionally -- see module docstring.
# ---------------------------------------------------------------------------
@tool
def word_count(text: str) -> int:
    """Count the words in the given text. Raises ValueError on blank input."""
    if not text.strip():
        raise ValueError("word_count: input text must not be blank")
    return len(text.split())


def build_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a terse assistant answering questions about this LangChain learning project."),
        ("human", "{question}"),
    ])
    llm = FakeListChatModel(responses=[
        "LangGraph's StateGraph plus a checkpointer is what powers conversational memory (Day 7).",
        "FastAPI's lifespan context manager builds expensive state exactly once per process (Day 32).",
        "A trace id threaded through contextvars lets scattered log lines be correlated back to one request.",
    ])
    return prompt | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# 5. The FastAPI app: tracing middleware, a callback-instrumented route, and
#    an exception handler that reports the trace id back to the caller too.
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=300)


class QueryResponse(BaseModel):
    answer: str
    word_count: int
    trace_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.chain = build_chain()
    yield


app = FastAPI(title="Day 34 Observability Demo", lifespan=lifespan)


@app.middleware("http")
async def tracing_middleware(request: Request, call_next):
    # A second gotcha, found the same way as Demo 4's threading one: by
    # actually running this file and reading the failure. The first version
    # of this middleware reset `trace_id_var` in a blanket `finally` block
    # around `call_next(request)`. That is correct on the SUCCESS path, but
    # wrong on the FAILURE path: when the route raises, FastAPI's
    # `@app.exception_handler(Exception)` is invoked by Starlette's
    # `ExceptionMiddleware`, which sits *outside* this function and calls it
    # in the same task, only after this `except`/`finally` has already run
    # and returned control (by re-raising). A `finally`-reset had already
    # reverted `trace_id_var` back to its default ("-") by the time the
    # exception handler ran `trace_id_var.get()` -- so every error response
    # reported trace_id="-" instead of the real id, verified live before this
    # was fixed. The corrected version below only resets on the success
    # path, right after the trace id has been written into the outgoing
    # response; on the failure path it deliberately leaves the var set so
    # the exception handler (still executing in this same request's task)
    # can read the real value, and relies on the task itself being torn down
    # afterwards instead of an explicit reset to clean it up.
    trace_id = uuid.uuid4().hex[:12]
    token = trace_id_var.set(trace_id)
    start = time.perf_counter()
    LOGGER.info(
        "request_start",
        extra={"trace_id": trace_id, "path": request.url.path, "method": request.method},
    )
    try:
        response = await call_next(request)
    except Exception as exc:
        LOGGER.error("request_error", extra={"trace_id": trace_id, "error": str(exc)})
        raise
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    LOGGER.info(
        "request_end",
        extra={"trace_id": trace_id, "status_code": response.status_code, "latency_ms": latency_ms},
    )
    response.headers["X-Trace-Id"] = trace_id
    trace_id_var.reset(token)
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    # Same "fail safely" instinct as Day 32's exception handler, extended to
    # also report the trace id -- so a caller who gets a 500 can hand that
    # id straight to whoever is debugging it, instead of a raw traceback.
    # Reads trace_id_var here, in the same task the middleware set it in,
    # BEFORE the middleware ever gets a chance to reset it (see the comment
    # on tracing_middleware above for the bug this sidesteps).
    trace_id = trace_id_var.get()
    LOGGER.error(
        "request_end",
        extra={"trace_id": trace_id, "status_code": 500},
    )
    response = JSONResponse(status_code=500, content={"error": str(exc), "trace_id": trace_id})
    response.headers["X-Trace-Id"] = trace_id
    return response


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
async def query(payload: QueryRequest):
    config = {"callbacks": [CALLBACK_HANDLER]}
    answer = app.state.chain.invoke({"question": payload.question}, config=config)
    count = word_count.invoke({"text": payload.question}, config=config)
    return QueryResponse(answer=answer, word_count=count, trace_id=trace_id_var.get())


# ---------------------------------------------------------------------------
# 6. Offline, deterministic demos.
# ---------------------------------------------------------------------------
def demo_trace_correlation_without_http() -> None:
    print("=" * 70)
    print("DEMO 1: correlating events by trace_id with no HTTP layer at all")
    print("=" * 70)
    chain = build_chain()
    config = {"callbacks": [CALLBACK_HANDLER]}

    def run_one(trace_id: str, question: str) -> None:
        token = trace_id_var.set(trace_id)
        try:
            chain.invoke({"question": question}, config=config)
            word_count.invoke({"text": question}, config=config)
        finally:
            trace_id_var.reset(token)

    run_one("trace-A", "How does conversational memory work in this project?")
    run_one("trace-B", "What does FastAPI's lifespan do?")

    events_a = [r for r in CAPTURED.records if r.get("trace_id") == "trace-A"]
    events_b = [r for r in CAPTURED.records if r.get("trace_id") == "trace-B"]
    print(f"trace-A event sequence: {[e['event'] for e in events_a]}")
    print(f"trace-B event sequence: {[e['event'] for e in events_b]}")
    assert events_a and all(e["trace_id"] == "trace-A" for e in events_a)
    assert events_b and all(e["trace_id"] == "trace-B" for e in events_b)
    assert {id(e) for e in events_a}.isdisjoint({id(e) for e in events_b})


def demo_http_request_tracing() -> None:
    print("\n" + "=" * 70)
    print("DEMO 2: one HTTP request's full event sequence, correlated by trace_id")
    print("=" * 70)
    with TestClient(app) as client:
        response = client.post("/query", json={"question": "What is Day 32 about?"})
    assert response.status_code == 200
    trace_id = response.headers["X-Trace-Id"]
    body = response.json()
    assert body["trace_id"] == trace_id

    matching = [r for r in CAPTURED.records if r.get("trace_id") == trace_id]
    event_sequence = [r["event"] for r in matching]
    print(f"trace_id={trace_id}")
    print(f"event sequence: {event_sequence}")
    assert event_sequence[0] == "request_start"
    assert event_sequence[-1] == "request_end"
    assert "chat_model_start" in event_sequence
    assert "llm_end" in event_sequence
    assert "tool_start" in event_sequence and "tool_end" in event_sequence
    assert matching[-1]["status_code"] == 200


def demo_concurrent_requests_are_isolated() -> None:
    print("\n" + "=" * 70)
    print("DEMO 3: concurrent requests never cross-contaminate each other's logs")
    print("=" * 70)
    questions = [
        "How does conversational memory work in this project?",
        "What does FastAPI's lifespan do?",
        "Why does structured logging use a trace id?",
        "Summarize this project's RAG pipeline.",
    ]
    with TestClient(app) as client:
        with ThreadPoolExecutor(max_workers=len(questions)) as pool:
            responses = list(pool.map(lambda q: client.post("/query", json={"question": q}), questions))

    trace_ids = [r.headers["X-Trace-Id"] for r in responses]
    print(f"trace ids: {trace_ids}")
    assert all(r.status_code == 200 for r in responses)
    assert len(set(trace_ids)) == len(trace_ids), "every concurrent request must get its own trace id"

    for trace_id in trace_ids:
        matching = [r for r in CAPTURED.records if r.get("trace_id") == trace_id]
        assert matching, f"no log lines found for {trace_id}"
        assert matching[0]["event"] == "request_start"
        assert matching[-1]["event"] == "request_end"
        assert all(r["trace_id"] == trace_id for r in matching), (
            f"trace {trace_id} has a log line stamped with a different trace_id -- "
            "contextvars isolation broke"
        )
    print(f"{len(trace_ids)} concurrent requests, all trace ids distinct, zero cross-contamination")


def demo_threading_contextvar_gotcha() -> None:
    print("\n" + "=" * 70)
    print("DEMO 4 (gotcha, verified live): a raw threading.Thread does NOT "
          "inherit the calling thread's current contextvars context")
    print("=" * 70)
    token = trace_id_var.set("main-trace")
    results: Dict[str, str] = {}

    def read_trace_id(key: str) -> None:
        results[key] = trace_id_var.get()

    try:
        naive_thread = threading.Thread(target=read_trace_id, args=("naive",))
        naive_thread.start()
        naive_thread.join()

        ctx = contextvars.copy_context()
        copied_thread = threading.Thread(target=lambda: ctx.run(read_trace_id, "copied"))
        copied_thread.start()
        copied_thread.join()

        print(f"naive threading.Thread saw trace_id = {results['naive']!r}")
        print(f"contextvars.copy_context().run(...) saw trace_id = {results['copied']!r}")
        assert results["naive"] == "-", "a raw Thread should NOT see the main thread's contextvar value"
        assert results["copied"] == "main-trace", "copy_context().run(...) should carry the value across"
    finally:
        trace_id_var.reset(token)


def exercise_error_is_traced_and_reported() -> None:
    print("\n" + "=" * 70)
    print("EXERCISE: a tool error mid-request is logged AND reported to the "
          "caller with the same trace_id, instead of a bare 500")
    print("=" * 70)
    with TestClient(app, raise_server_exceptions=False) as client:
        # Passes QueryRequest's min_length=1 validation (3 whitespace chars)
        # but fails word_count's own "must not be blank" check -- a
        # validation gap Pydantic's length check alone can't catch.
        response = client.post("/query", json={"question": "   "})

    trace_id = response.headers.get("X-Trace-Id")
    body = response.json()
    print(f"status={response.status_code} body={body}")
    assert response.status_code == 500
    assert trace_id is not None
    assert body["trace_id"] == trace_id
    assert "blank" in body["error"]

    matching = [r for r in CAPTURED.records if r.get("trace_id") == trace_id]
    event_sequence = [r["event"] for r in matching]
    print(f"event sequence: {event_sequence}")
    assert any(r["level"] == "ERROR" for r in matching), "the error must be logged, not just returned"
    assert event_sequence[-1] == "request_end"
    assert matching[-1]["status_code"] == 500


if __name__ == "__main__":
    demo_trace_correlation_without_http()
    demo_http_request_tracing()
    demo_concurrent_requests_are_isolated()
    demo_threading_contextvar_gotcha()
    exercise_error_is_traced_and_reported()

    print("\n" + "=" * 70)
    print("All demos and the exercise passed.")
    print("=" * 70)
