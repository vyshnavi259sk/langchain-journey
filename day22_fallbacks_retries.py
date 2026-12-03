"""
Day 22: Fallbacks and Retries -- ``with_retry()`` and ``with_fallbacks()``
for resilient LLM calls.

Day 21 made repeat calls *cheap* with ``set_llm_cache()``, but caching only
helps once an answer already exists -- it says nothing about what happens
when a call simply fails. Every chain and agent built since Day 6 assumes
every ``.invoke()`` either succeeds or the whole program should crash. Real
LLM providers (and the network between here and them) occasionally return a
transient error -- a rate limit, a timeout, a `503` -- that would very
likely succeed if retried a moment later, and providers occasionally have a
genuine outage where no amount of retrying helps and the only way through is
a *different* provider or a cheaper offline fallback. Today's topic is
``Runnable``'s two built-in primitives for exactly that: ``with_retry()``
and ``with_fallbacks()``.

What the concepts are:

  * ``Runnable.with_retry(...)`` (``langchain_core.runnables.retry``) wraps
    any runnable so that an exception matching ``retry_if_exception_type``
    re-invokes the *same* runnable with the *same* input, up to
    ``stop_after_attempt`` times, sleeping between attempts according to
    ``wait_exponential_jitter`` / ``exponential_jitter_params`` (an
    exponential backoff with random jitter, so many clients retrying at
    once don't all hammer the server in lockstep). An exception type that
    does **not** match ``retry_if_exception_type`` is never retried -- it
    propagates on the very first attempt, which matters for the next
    paragraph.
  * ``Runnable.with_fallbacks([...])`` (``langchain_core.runnables.fallbacks``,
    returning a ``RunnableWithFallbacks``) wraps a primary runnable with an
    ordered list of alternatives. On an exception matching
    ``exceptions_to_handle``, it moves to the next runnable in the list with
    the *same original input*, and returns the first one that succeeds. If
    every runnable raises, it re-raises the **first** error (not the last),
    since that is usually the one that explains what actually went wrong.
    Passing ``exception_key="error"`` additionally writes the previous
    runnable's exception into ``input["error"]`` before trying the next one
    (so the input must then be a ``dict``), letting a fallback inspect *why*
    it was reached.

Why it matters: retries and fallbacks solve two *different* failure modes,
and conflating them wastes time or masks real bugs. A **transient** error
(rate limit, timeout) should be retried a few times with backoff, because
the same call will very likely work shortly -- that's ``with_retry()``. A
**permanent** error (a malformed request, a bad API key, a genuine content
policy rejection) should never be retried -- doing so just delays the
inevitable failure -- but it's exactly the case where *falling back* to a
different model or an offline response is appropriate -- that's
``with_fallbacks()``. Scoping ``retry_if_exception_type`` /
``exceptions_to_handle`` narrowly (today's demos use two custom exception
classes, ``TransientAPIError`` vs ``InvalidRequestError``, to make the
distinction concrete instead of catching bare ``Exception``) is what keeps
retries from burning three attempts' worth of latency on a bug that was
never going to succeed. The two compose in series --
``primary.with_retry(...).with_fallbacks([backup])`` retries the primary a
few times first, and only falls back once retries are exhausted -- which is
exactly today's Demo 3 and the realistic shape of a production LLM call.

Offline-first, like every day since Day 9: Demos 1 and 2 use a hand-rolled
"flaky service" (a plain Python callable wrapped in ``RunnableLambda``) that
needs no API key at all and makes the retry/fallback *mechanics* fully
deterministic and inspectable via its own call counter. Demo 3 then applies
the same two primitives to an actual chat-model chain: with no
``GROQ_API_KEY`` set (this environment, verified today, fully offline), the
"primary" is a ``FakeListChatModel`` engineered to always raise, and the
fallback is a second, healthy ``FakeListChatModel`` -- with a key set, the
primary is swapped for a live ``ChatGroq`` instead, and the same fallback
chain protects a real outage exactly the way it protects the simulated one.
"""

import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# A tight, near-zero backoff so the demos run in well under a second instead
# of the multi-second waits a production exponential backoff would use.
_FAST_BACKOFF = {"initial": 0.02, "max": 0.1, "exp_base": 2.0, "jitter": 0.0}


# ---------------------------------------------------------------------------
# Two exception types standing in for the two failure modes described above:
# one worth retrying, one that never is.
# ---------------------------------------------------------------------------
class TransientAPIError(Exception):
    """Simulates a retryable failure: a rate limit, timeout, or 503."""


class InvalidRequestError(Exception):
    """Simulates a non-retryable failure: bad input, a 400, a bad API key."""


@dataclass
class FlakyService:
    """A callable that fails with `TransientAPIError` for its first
    `fail_times` calls, then succeeds -- with `calls` tracked so a demo can
    prove, by counting, exactly how many attempts really happened."""

    fail_times: int
    calls: int = 0

    def __call__(self, payload: dict) -> str:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise TransientAPIError(
                f"attempt {self.calls}: simulated 503 Service Unavailable"
            )
        return f"OK on attempt {self.calls}: processed {payload['question']!r}"


@dataclass
class AlwaysBrokenService:
    """A callable that always fails -- standing in for a genuine, ongoing
    provider outage that retrying can never fix."""

    exception_cls: type
    calls: int = 0

    def __call__(self, payload: dict) -> str:
        self.calls += 1
        raise self.exception_cls(f"attempt {self.calls}: permanently broken")


# ---------------------------------------------------------------------------
# 1. Demo 1: with_retry() -- a transient error IS retried and eventually
#    succeeds; a permanent error, scoped out of retry_if_exception_type, is
#    NOT retried and propagates on the first attempt.
# ---------------------------------------------------------------------------
def demo_with_retry() -> None:
    print(f"\n{' Demo 1: with_retry() -- transient vs. permanent errors ':-^72}")

    # 1a. Transient error: fails twice, succeeds on the 3rd attempt.
    flaky = FlakyService(fail_times=2)
    resilient = RunnableLambda(flaky).with_retry(
        retry_if_exception_type=(TransientAPIError,),
        stop_after_attempt=4,
        wait_exponential_jitter=True,
        exponential_jitter_params=_FAST_BACKOFF,
    )
    t0 = time.perf_counter()
    result = resilient.invoke({"question": "is the flaky service healthy?"})
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"Transient failure x2 then success -> {result!r} ({elapsed_ms:.1f}ms, {flaky.calls} real calls)")
    assert flaky.calls == 3, "expected exactly 2 failures + 1 success = 3 real invocations"
    assert "OK on attempt 3" in result

    # 1b. Same retry wrapper, but the service NEVER recovers -- retries are
    # exhausted and the (first/last, same thing here) error still propagates.
    always_down = AlwaysBrokenService(exception_cls=TransientAPIError)
    gives_up = RunnableLambda(always_down).with_retry(
        retry_if_exception_type=(TransientAPIError,),
        stop_after_attempt=3,
        wait_exponential_jitter=True,
        exponential_jitter_params=_FAST_BACKOFF,
    )
    try:
        gives_up.invoke({"question": "will this ever work?"})
        raise AssertionError("expected with_retry to exhaust attempts and raise")
    except TransientAPIError as e:
        print(f"Transient failure every time -> gave up after {always_down.calls} attempts: {e}")
    assert always_down.calls == 3, "stop_after_attempt=3 should mean exactly 3 real invocations"

    # 1c. A permanent error, deliberately NOT in retry_if_exception_type --
    # it must propagate immediately, with zero wasted retries.
    bad_request = AlwaysBrokenService(exception_cls=InvalidRequestError)
    scoped_retry = RunnableLambda(bad_request).with_retry(
        retry_if_exception_type=(TransientAPIError,),  # InvalidRequestError is NOT in this tuple
        stop_after_attempt=5,
        wait_exponential_jitter=True,
        exponential_jitter_params=_FAST_BACKOFF,
    )
    try:
        scoped_retry.invoke({"question": "malformed request"})
        raise AssertionError("expected the unmatched exception type to propagate immediately")
    except InvalidRequestError as e:
        print(f"Permanent/unmatched error -> propagated immediately: {e}")
    assert bad_request.calls == 1, (
        "a permanent error outside retry_if_exception_type must not be retried at all "
        f"(saw {bad_request.calls} attempts)"
    )


# ---------------------------------------------------------------------------
# 2. Demo 2: with_fallbacks() -- a primary that's down is skipped in favor
#    of a healthy fallback; an exception outside exceptions_to_handle still
#    propagates even with a fallback configured.
# ---------------------------------------------------------------------------
def demo_with_fallbacks() -> None:
    print(f"\n{' Demo 2: with_fallbacks() -- skipping a down primary ':-^72}")

    primary = AlwaysBrokenService(exception_cls=TransientAPIError)
    backup_calls = {"n": 0}

    def backup(payload: dict) -> str:
        backup_calls["n"] += 1
        return f"[fallback] offline answer for {payload['question']!r}"

    protected = RunnableLambda(primary).with_fallbacks(
        [RunnableLambda(backup)],
        exceptions_to_handle=(TransientAPIError,),
    )
    result = protected.invoke({"question": "what is 2 + 2?"})
    print(f"Primary down -> fallback served: {result!r}")
    assert primary.calls == 1, "the primary should still be *tried* exactly once"
    assert backup_calls["n"] == 1, "the fallback should run exactly once after the primary fails"
    assert result.startswith("[fallback]")

    # An exception type outside exceptions_to_handle is NOT a reason to fall
    # back -- it propagates straight through, same as an uncaught bug should.
    buggy_primary = AlwaysBrokenService(exception_cls=InvalidRequestError)
    unprotected_for_this_error = RunnableLambda(buggy_primary).with_fallbacks(
        [RunnableLambda(backup)],
        exceptions_to_handle=(TransientAPIError,),  # InvalidRequestError is NOT in this tuple
    )
    try:
        unprotected_for_this_error.invoke({"question": "malformed again"})
        raise AssertionError("expected an unhandled exception type to skip the fallback and propagate")
    except InvalidRequestError as e:
        print(f"Unhandled exception type -> fallback skipped, error propagated: {e}")

    # exception_key: the fallback can see *why* the primary failed, as long
    # as the input is a dict (required whenever exception_key is set).
    def backup_that_logs_why(payload: dict) -> str:
        reason = payload.get("why")
        return f"[fallback] recovered after: {reason!r}"

    diagnostic = RunnableLambda(AlwaysBrokenService(exception_cls=TransientAPIError)).with_fallbacks(
        [RunnableLambda(backup_that_logs_why)],
        exceptions_to_handle=(TransientAPIError,),
        exception_key="why",
    )
    diag_result = diagnostic.invoke({"question": "diagnostic run"})
    print(f"exception_key='why' -> fallback saw the original error: {diag_result}")
    assert "attempt 1: permanently broken" in diag_result


# ---------------------------------------------------------------------------
# 3. Demo 3: the realistic shape -- a chat-model chain where the primary
#    model is retried a few times for transient errors, and only falls back
#    to a second, healthy model once retries are exhausted.
# ---------------------------------------------------------------------------
def demo_resilient_llm_chain() -> None:
    print(f"\n{' Demo 3: retry-then-fallback on a chat-model chain ':-^72}")

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Answer in one short sentence."),
            ("human", "{question}"),
        ]
    )
    fallback_llm = FakeListChatModel(
        responses=["[offline fallback] I can still answer from a local, always-on model."]
    )

    if GROQ_API_KEY:
        from langchain_groq import ChatGroq

        # A deliberately-unreachable model name simulates a live outage/
        # misconfiguration without needing to actually take Groq down.
        primary_llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
        broken_llm = ChatGroq(model="definitely-not-a-real-model-xyz", temperature=0)
        print("Model: live ChatGroq primary, with a deliberately-broken model name "
              "standing in for an outage, falling back to an offline FakeListChatModel.")
        llm_for_outage_demo = broken_llm
    else:
        # Offline: the "primary" always raises TransientAPIError, so every
        # call demonstrates the retry-then-fallback path without a network
        # at all. (FakeListChatModel's own `error_on_chunk_number` only
        # fires during streaming, not a plain .invoke(), so a minimal
        # RunnableLambda is the more direct way to simulate an LLM call
        # that always fails.)
        def _simulated_outage(_prompt_value) -> None:
            raise TransientAPIError("simulated LLM provider outage")

        llm_for_outage_demo = RunnableLambda(_simulated_outage)
        print("Model: offline -- a RunnableLambda engineered to always raise "
              "stands in for the primary LLM, falling back to a healthy "
              "FakeListChatModel (set GROQ_API_KEY for a live-model version).")

    resilient_chain = (
        prompt
        | llm_for_outage_demo.with_retry(stop_after_attempt=2, wait_exponential_jitter=True,
                                          exponential_jitter_params=_FAST_BACKOFF)
        | StrOutputParser()
    ).with_fallbacks([prompt | fallback_llm | StrOutputParser()])

    answer = resilient_chain.invoke({"question": "Is this chain still working during an outage?"})
    print(f"Answer despite the outage: {answer}")
    assert "offline fallback" in answer, "expected the chain to recover via the fallback LLM"


# ---------------------------------------------------------------------------
# 4. Exercise: stack 3 fallbacks (2 broken, 1 healthy) and confirm
#    with_fallbacks tries them *in order* and stops at the first success --
#    plus that when every runnable fails, the *first* error is the one that
#    surfaces, since it's usually the one that explains the root cause.
# ---------------------------------------------------------------------------
def exercise_ordered_fallback_chain() -> None:
    print(f"\n{' Exercise: ordered fallback chain, first-error-wins on total failure ':-^72}")

    order_of_attempts = []

    def make_broken(name: str, exc_cls):
        def _run(payload: dict) -> str:
            order_of_attempts.append(name)
            raise exc_cls(f"{name} is down")
        return _run

    def healthy(payload: dict) -> str:
        order_of_attempts.append("tertiary")
        return f"tertiary handled: {payload['question']!r}"

    chain = RunnableLambda(make_broken("primary", TransientAPIError)).with_fallbacks(
        [
            RunnableLambda(make_broken("secondary", TransientAPIError)),
            RunnableLambda(healthy),
        ],
        exceptions_to_handle=(TransientAPIError,),
    )
    result = chain.invoke({"question": "ordered fallback test"})
    print(f"Attempt order: {order_of_attempts} -> {result!r}")
    assert order_of_attempts == ["primary", "secondary", "tertiary"], (
        "fallbacks must be tried strictly in the order they were listed, "
        "stopping at the first one that succeeds"
    )

    # Now make ALL three fail, with *different* exception messages, and
    # confirm the error that propagates is the FIRST one encountered.
    order_of_attempts.clear()
    all_broken = RunnableLambda(make_broken("primary-2", TransientAPIError)).with_fallbacks(
        [
            RunnableLambda(make_broken("secondary-2", TransientAPIError)),
            RunnableLambda(make_broken("tertiary-2", TransientAPIError)),
        ],
        exceptions_to_handle=(TransientAPIError,),
    )
    try:
        all_broken.invoke({"question": "everything is down"})
        raise AssertionError("expected every fallback to fail and the first error to propagate")
    except TransientAPIError as e:
        print(f"All three failed, in order {order_of_attempts} -> surfaced error: {e}")
        assert "primary-2 is down" in str(e), "with_fallbacks should re-raise the FIRST error, not the last"


def main() -> None:
    demo_with_retry()
    demo_with_fallbacks()
    demo_resilient_llm_chain()
    exercise_ordered_fallback_chain()

    print(f"\n{' Summary ':-^72}")
    print(
        "All assertions passed: with_retry() recovered from transient "
        "failures and left permanent ones untouched; with_fallbacks() "
        "skipped a down primary for a healthy backup while still letting "
        "out-of-scope exceptions propagate; the two composed in series on "
        "a real chat-model chain; and an ordered, multi-stage fallback "
        "chain tried every runnable in order, surfacing the first error "
        "only when all of them failed."
    )


if __name__ == "__main__":
    main()
