"""
Day 23: Rate Limiting -- ``InMemoryRateLimiter`` and the token-bucket
algorithm for staying under a provider's requests-per-second budget.

Day 22 made a chain resilient to a model that occasionally *fails*
(``with_retry()``) or is *down entirely* (``with_fallbacks()``). Today's
failure mode is different: the model is perfectly healthy, but calling it
too fast trips the provider's own rate limit (a `429 Too Many Requests`)
before a single token comes back. Retrying that error with backoff "works"
eventually, but it wastes the exact round trips a *rate limiter* exists to
avoid in the first place -- the fix belongs *before* the call, not after it
fails. Today's topic is LangChain's built-in client-side rate limiter:
``langchain_core.rate_limiters.InMemoryRateLimiter``.

What the concept is:

  * ``InMemoryRateLimiter`` implements a **token-bucket** algorithm. A bucket
    holds up to ``max_bucket_size`` tokens and refills continuously at
    ``requests_per_second`` tokens/second (not in discrete per-second
    chunks -- the fill is smooth). Every call that wants to go through must
    first take one token out of the bucket; if the bucket is empty, the
    caller blocks (sleeping and re-checking every ``check_every_n_seconds``)
    until a new token has accumulated.
  * ``max_bucket_size`` controls **burst** tolerance, independent of the
    steady-state rate: a bucket that starts full allows a short burst of up
    to that many requests back-to-back before the steady ``requests_per_second``
    ceiling takes over -- set it to ``1`` for perfectly even spacing between
    every single call, or higher to allow an occasional burst.
  * Any ``BaseChatModel`` accepts a ``rate_limiter=`` constructor argument
    (e.g. ``ChatGroq(model=..., rate_limiter=limiter)``); every ``.invoke()``
    on that model then calls the limiter's ``.acquire()`` automatically,
    before the request is sent, with zero other code changes. The same
    limiter instance can be shared across *several* model objects (or
    several chains) to cap their **combined** call rate against one shared
    account-level quota -- which is the common real case, since a provider's
    rate limit applies to the API key, not to any one Python object.
  * The limiter also works completely standalone, outside any chat model, by
    calling ``limiter.acquire()`` (or the async ``aacquire()``) directly --
    useful for rate-limiting a plain function, a tool call, or any other
    ``Runnable`` wrapped in a ``RunnableLambda``, not just an LLM.
  * One implementation detail worth knowing, straight from the library's own
    source: a fresh ``InMemoryRateLimiter`` starts its bucket at 0 tokens and
    only starts its internal fill clock on the very *first* ``acquire()``
    call ("initialize on first call to avoid a burst"), so a brand-new
    limiter's first call always waits for at least one token to accumulate
    -- it is never pre-loaded with a free burst just from being constructed.

Why it matters: a provider-side `429` is the one failure in this whole
resilience series (Days 20-23) that is entirely self-inflicted and entirely
avoidable -- the caller already knows its own call rate, so there is no
reason to find out it was too fast by paying for a failed round trip and a
retry's backoff delay. Pre-emptive, client-side pacing is strictly cheaper
than reactive retrying for this one failure mode, and composes cleanly with
everything from Day 22: a rate limiter controls *when* a call is allowed to
start, ``with_retry()``/``with_fallbacks()`` still handle whatever happens
*after* it starts (a timeout, a genuine outage) exactly as before.

Offline-first, like every day since Day 9: every demo and the exercise use
``FakeListChatModel`` (no network, no API key) wired up with a real
``InMemoryRateLimiter`` -- the limiter's pacing is identical whether the
model underneath is fake or live, since the limiter never looks at the
request or response at all. ``main()`` additionally builds one real
``ChatGroq(rate_limiter=...)`` instance whenever ``GROQ_API_KEY`` is set, to
show the identical one-line constructor change against a live provider.
"""

import os
import time

from dotenv import load_dotenv

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import RunnableLambda

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# 1. Demo 1: requests_per_second controls steady-state spacing. With
#    max_bucket_size=1 every call must wait for its own fresh token, so N
#    calls take roughly (N-1) / requests_per_second seconds in total.
# ---------------------------------------------------------------------------
def demo_steady_state_pacing() -> None:
    print(f"\n{' Demo 1: requests_per_second paces back-to-back calls ':-^72}")

    rate = 4.0  # 4 requests/second -> ~250ms between calls
    limiter = InMemoryRateLimiter(
        requests_per_second=rate,
        check_every_n_seconds=0.02,
        max_bucket_size=1,  # no burst allowance: every call waits its turn
    )
    llm = FakeListChatModel(responses=[f"reply {i}" for i in range(5)], rate_limiter=limiter)

    n_calls = 5
    t0 = time.perf_counter()
    timestamps = []
    for i in range(n_calls):
        llm.invoke(f"message {i}")
        timestamps.append(time.perf_counter() - t0)
    total_elapsed = timestamps[-1]

    expected_min = (n_calls - 1) / rate  # the floor imposed by the limiter
    print(f"{n_calls} calls at {rate} req/s -> timestamps (s): {[f'{t:.2f}' for t in timestamps]}")
    print(f"Total elapsed: {total_elapsed:.2f}s (expected floor: {expected_min:.2f}s)")
    assert total_elapsed >= expected_min * 0.9, (
        "the rate limiter should have forced the calls to span at least "
        f"~{expected_min:.2f}s, but they finished in {total_elapsed:.2f}s"
    )

    # Gaps between consecutive calls should each be close to 1/rate, not 0 --
    # proof the limiter is actually spacing individual calls, not just
    # imposing a slow start.
    gaps = [timestamps[i] - timestamps[i - 1] for i in range(1, len(timestamps))]
    print(f"Per-call gaps (s): {[f'{g:.2f}' for g in gaps]}")
    assert all(g >= (1 / rate) * 0.7 for g in gaps), (
        f"expected every consecutive gap to be close to {1 / rate:.2f}s, got {gaps}"
    )


# ---------------------------------------------------------------------------
# 2. Demo 2: max_bucket_size controls burst tolerance. A bucket that starts
#    full allows that many calls through immediately, and only THEN falls
#    back to the steady requests_per_second ceiling.
# ---------------------------------------------------------------------------
def demo_burst_allowance() -> None:
    print(f"\n{' Demo 2: max_bucket_size allows an initial burst ':-^72}")

    rate = 2.0
    burst = 3
    limiter = InMemoryRateLimiter(
        requests_per_second=rate,
        check_every_n_seconds=0.02,
        max_bucket_size=burst,
    )
    # InMemoryRateLimiter starts its bucket at 0 tokens and only starts the
    # fill clock on its FIRST acquire() call ("initialize on first call to
    # avoid a burst" -- straight from the library's own source), so a single
    # non-blocking acquire() here starts that clock without spending a real
    # token (the bucket is still empty, so it simply returns False). Only
    # *after* that can sleeping actually accumulate tokens, up to
    # max_bucket_size, for the timed part of the demo below to spend as a
    # burst.
    limiter.acquire(blocking=False)
    time.sleep(burst / rate + 0.1)

    llm = FakeListChatModel(responses=[f"reply {i}" for i in range(5)], rate_limiter=limiter)

    t0 = time.perf_counter()
    timestamps = []
    for i in range(5):
        llm.invoke(f"message {i}")
        timestamps.append(time.perf_counter() - t0)

    print(f"Timestamps after a pre-filled bucket of {burst} (s): {[f'{t:.2f}' for t in timestamps]}")
    # The first `burst` calls should fire almost immediately (spending saved-up
    # tokens); calls after that must fall back to the steady 1/rate spacing.
    assert timestamps[burst - 1] < 0.3, (
        f"expected the first {burst} calls to spend the pre-filled bucket "
        f"and return almost immediately, but call {burst} landed at "
        f"{timestamps[burst - 1]:.2f}s"
    )
    post_burst_gap = timestamps[burst] - timestamps[burst - 1]
    print(f"Gap right after the burst is exhausted: {post_burst_gap:.2f}s (steady rate: {1 / rate:.2f}s)")
    assert post_burst_gap >= (1 / rate) * 0.7, (
        "once the burst is spent, the next call should wait roughly "
        f"1/requests_per_second = {1 / rate:.2f}s, got {post_burst_gap:.2f}s"
    )


# ---------------------------------------------------------------------------
# 3. Demo 3: one shared limiter capping the COMBINED rate of two independent
#    chat-model instances -- the realistic shape of "my whole process must
#    not exceed account_quota requests/second", not just one object's calls.
# ---------------------------------------------------------------------------
def demo_shared_limiter_across_models() -> None:
    print(f"\n{' Demo 3: one rate limiter shared by two model instances ':-^72}")

    shared_rate = 4.0
    shared_limiter = InMemoryRateLimiter(
        requests_per_second=shared_rate,
        check_every_n_seconds=0.02,
        max_bucket_size=1,
    )
    model_a = FakeListChatModel(responses=["from A"] * 10, rate_limiter=shared_limiter)
    model_b = FakeListChatModel(responses=["from B"] * 10, rate_limiter=shared_limiter)

    n_each = 4
    t0 = time.perf_counter()
    for i in range(n_each):
        # Alternate between the two "models" -- think of these as two
        # endpoints or two chains that both call the same underlying
        # provider account and must respect ONE combined quota.
        model_a.invoke(f"a-{i}")
        model_b.invoke(f"b-{i}")
    total_elapsed = time.perf_counter() - t0

    total_calls = n_each * 2
    expected_min = (total_calls - 1) / shared_rate
    print(f"{total_calls} calls split across 2 model instances, 1 shared limiter "
          f"at {shared_rate} req/s -> {total_elapsed:.2f}s (expected floor: {expected_min:.2f}s)")
    assert total_elapsed >= expected_min * 0.9, (
        "a shared limiter must cap the COMBINED rate of both model instances, "
        f"not give each its own independent {shared_rate} req/s budget"
    )


# ---------------------------------------------------------------------------
# 4. Demo 4: the realistic shape -- a rate-limited chain composed with Day
#    22's with_retry(), the way a production LLM call would actually be
#    built: pace calls BEFORE they go out, retry the rare failure AFTER.
# ---------------------------------------------------------------------------
def demo_rate_limited_chain_with_retry() -> None:
    print(f"\n{' Demo 4: rate limiting composed with Day 22s with_retry() ':-^72}")

    prompt = ChatPromptTemplate.from_messages(
        [("system", "Answer in one short sentence."), ("human", "{question}")]
    )
    limiter = InMemoryRateLimiter(requests_per_second=5.0, check_every_n_seconds=0.02, max_bucket_size=1)

    if GROQ_API_KEY:
        from langchain_groq import ChatGroq

        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, rate_limiter=limiter)
        print("Model: live ChatGroq, paced by a real InMemoryRateLimiter at 5 req/s.")
    else:
        llm = FakeListChatModel(
            responses=["Yes -- rate limiting and retrying compose cleanly."],
            rate_limiter=limiter,
        )
        print("Model: offline FakeListChatModel (set GROQ_API_KEY for a live version), "
              "still paced by the same InMemoryRateLimiter.")

    # with_retry() still guards against a genuine mid-flight failure; the
    # rate limiter's job is only to keep calls from being sent too fast in
    # the first place -- the two concerns stack without conflicting.
    chain = (
        prompt
        | llm.with_retry(stop_after_attempt=2, wait_exponential_jitter=False)
        | StrOutputParser()
    )

    t0 = time.perf_counter()
    answer = chain.invoke({"question": "Do rate limiting and retrying compose?"})
    elapsed = time.perf_counter() - t0
    print(f"Answer ({elapsed * 1000:.0f}ms): {answer}")
    assert answer  # a non-empty answer either way


# ---------------------------------------------------------------------------
# 5. Exercise: use the limiter standalone (no chat model at all) to pace a
#    plain Python function wrapped in a RunnableLambda, then prove -- by
#    counting, not just timing -- that acquire(blocking=False) never sleeps
#    and instead reports immediately whether a token was available.
# ---------------------------------------------------------------------------
def exercise_standalone_limiter_and_nonblocking_acquire() -> None:
    print(f"\n{' Exercise: a standalone limiter protecting a plain function ':-^72}")

    rate = 3.0
    limiter = InMemoryRateLimiter(requests_per_second=rate, check_every_n_seconds=0.02, max_bucket_size=1)

    call_log = []

    def call_a_flaky_api(payload: dict) -> str:
        limiter.acquire()  # blocks until a token is available, THEN proceeds
        call_log.append(time.perf_counter())
        return f"processed {payload['item']!r}"

    paced_tool = RunnableLambda(call_a_flaky_api)

    t0 = time.perf_counter()
    for i in range(4):
        paced_tool.invoke({"item": f"job-{i}"})
    elapsed = time.perf_counter() - t0
    expected_min = 3 / rate
    print(f"4 non-LLM calls through a standalone limiter at {rate} req/s -> {elapsed:.2f}s "
          f"(expected floor: {expected_min:.2f}s)")
    assert elapsed >= expected_min * 0.9, "acquire() should pace a plain function exactly like a chat model"

    # Drain the bucket, then prove acquire(blocking=False) returns False
    # immediately instead of sleeping, when no token is currently available.
    drained = InMemoryRateLimiter(requests_per_second=0.5, check_every_n_seconds=0.02, max_bucket_size=1)
    first_grant = drained.acquire(blocking=False)  # bucket starts with ~0 tokens; may be False immediately
    t0 = time.perf_counter()
    second_grant = drained.acquire(blocking=False)  # bucket is now empty for sure (or was just spent)
    non_blocking_elapsed = time.perf_counter() - t0
    print(f"acquire(blocking=False) on an exhausted bucket -> granted={second_grant}, "
          f"took {non_blocking_elapsed * 1000:.1f}ms (first call granted={first_grant})")
    assert second_grant is False, "a second immediate non-blocking acquire on a 0.5 req/s bucket should be refused"
    assert non_blocking_elapsed < 0.05, (
        "acquire(blocking=False) must return IMMEDIATELY when no token is available, "
        f"not sleep -- took {non_blocking_elapsed * 1000:.1f}ms"
    )


def main() -> None:
    demo_steady_state_pacing()
    demo_burst_allowance()
    demo_shared_limiter_across_models()
    demo_rate_limited_chain_with_retry()
    exercise_standalone_limiter_and_nonblocking_acquire()

    print(f"\n{' Summary ':-^72}")
    print(
        "All assertions passed: requests_per_second enforced even spacing "
        "between calls; max_bucket_size allowed a pre-filled burst before "
        "falling back to the steady rate; one shared limiter capped the "
        "COMBINED rate of two separate model instances; a rate-limited "
        "chain composed cleanly with Day 22's with_retry(); a standalone "
        "limiter paced a plain non-LLM function the same way; and "
        "acquire(blocking=False) proved non-blocking by returning instantly "
        "instead of sleeping when the bucket was empty."
    )


if __name__ == "__main__":
    main()
