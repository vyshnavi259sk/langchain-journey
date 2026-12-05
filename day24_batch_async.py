"""
Day 24: Batch and Async Execution -- ``.batch()``/``.abatch()``,
``max_concurrency``, and ``batch_as_completed()``/``abatch_as_completed()``
for running many independent calls concurrently instead of one at a time.

Days 20-23 made a *single* chain call observable (callbacks), cheap on
repeats (caching), resilient to failure (retries/fallbacks), and polite to a
provider's rate limit (``InMemoryRateLimiter``). Every one of those demos,
though, still processed inputs one at a time in a plain Python ``for`` loop
-- and a real workload is rarely one question. Day 18's evaluation harness
ran six eval questions sequentially; a production batch job might score
thousands. Today's topic is the other lever entirely: running *many*
independent invocations of the same ``Runnable`` concurrently, using nothing
but the methods every ``Runnable`` already has.

What the concept is:

  * ``Runnable.batch(inputs, config=None, *, return_exceptions=False)`` takes
    a *list* of inputs and runs them concurrently (a thread pool under the
    hood for a sync chain), returning a list of outputs in the *same order*
    as the inputs -- not the order they finished in. By default, an
    exception in any one input aborts the whole call; ``return_exceptions=
    True`` instead collects each failure as an ``Exception`` *object* sitting
    in that input's slot in the result list, so one bad input can't take
    down every other one.
  * ``config={"max_concurrency": N}`` caps how many inputs are in flight at
    once -- ``batch()`` on its own will happily fire every input at the same
    time, which is exactly how an unpaced batch call blows through a
    provider's rate limit (Day 23) in one shot; ``max_concurrency`` is the
    direct, built-in fix, independent of (and composable with) attaching an
    ``InMemoryRateLimiter`` to the model itself.
  * ``Runnable.abatch(...)`` is the async twin -- same signature, same
    ``return_exceptions``/``max_concurrency`` options, but ``await``-ed
    instead of blocking, for use inside an already-async program (a FastAPI
    endpoint, an async worker) where spinning up a thread pool per call would
    be wasteful.
  * ``Runnable.batch_as_completed(inputs, ...)`` (and its async twin
    ``abatch_as_completed``) flips the ordering guarantee: instead of
    waiting for *every* input to finish before returning anything, it is a
    generator/async-generator that yields ``(index, output_or_exception)``
    pairs as each input finishes, in *completion* order -- the index is what
    ties a result back to its original input position, since completion
    order and input order are no longer the same thing. This is the shape a
    progress bar or a streaming batch UI actually needs: "show me each result
    the moment it's ready," not "wait for the slowest one."

Why it matters: Day 23's rate limiter answers "how fast can I call this
model;" today answers "how do I actually issue that many calls without
writing my own thread pool or ``asyncio.gather`` plumbing by hand." Every
chain, tool, and agent built since Day 6 already supports ``batch()``/
``abatch()`` for free, because they're part of the ``Runnable`` interface
itself, not something bolted on per-component -- the same interface
guarantee that let Day 17's streaming and Day 20's callbacks wrap any
``Runnable`` with zero changes to the thing being wrapped. The flip side,
proven in Demo 1: ``batch()`` is only a *default* implementation that any
component is free to override, so "I called ``.batch()``" is not, by
itself, proof that anything ran concurrently -- worth checking per
component, the same way a real provider's own batch endpoint (e.g. OpenAI's
Batch API) overrides it for an entirely different reason: trading latency
for a steep cost discount on work that can wait hours, not minutes.

Offline-first, like every day since Day 9: every demo and the exercise
simulate network latency with a real ``time.sleep``/``asyncio.sleep``
wrapped in a plain ``RunnableLambda``, so concurrency has something genuine
to parallelize against with no API key and no network call -- and, as it
turns out, a deliberate choice: see the gotcha called out in Demo 1 below.
``main()`` additionally batches a handful of real questions through a live
``ChatGroq`` when ``GROQ_API_KEY`` is set, to show the identical ``.batch()``
call against a real provider.
"""

import asyncio
import os
import time

from dotenv import load_dotenv

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# 1. Demo 1: batch() runs inputs concurrently -- N calls at `sleep` seconds
#    each take close to ONE `sleep` worth of wall-clock time, not N of them,
#    because they overlap instead of running back to back.
#
#    One real gotcha found while building this (verified today, not assumed):
#    FakeListChatModel -- the exact offline stand-in for ChatGroq used in
#    every demo since Day 9 -- turns out to be the WRONG object to benchmark
#    batch() concurrency against. Its own source overrides `.batch()` with a
#    plain Python loop over `.invoke()`, with the comment "manually override
#    batch to preserve batch ordering with no concurrency" -- a deliberate
#    choice so its internal `self.i` response-cycling counter advances in a
#    fully deterministic order for test authors, never racing across
#    threads. A real `ChatGroq` has no such override and genuinely batches
#    concurrently; this script proves the difference directly instead of
#    asserting it from memory.
# ---------------------------------------------------------------------------
def demo_batch_runs_concurrently() -> None:
    print(f"\n{' Demo 1: batch() overlaps calls instead of running them in series ':-^72}")

    n = 6
    per_call_sleep = 0.3

    def slow_echo(question: str) -> str:
        time.sleep(per_call_sleep)  # stands in for a network round trip
        return f"answered: {question}"

    model = RunnableLambda(slow_echo)
    inputs = [f"question {i}" for i in range(n)]

    # Baseline: a plain Python loop, one invoke() at a time -- this is what
    # every demo since Day 9 has actually done.
    t0 = time.perf_counter()
    sequential_results = [model.invoke(q) for q in inputs]
    sequential_elapsed = time.perf_counter() - t0

    t0 = time.perf_counter()
    batched_results = model.batch(inputs)
    batched_elapsed = time.perf_counter() - t0

    print(f"Sequential ({n} calls, {per_call_sleep}s each): {sequential_elapsed:.2f}s")
    print(f"batch()    ({n} calls, {per_call_sleep}s each): {batched_elapsed:.2f}s")
    assert sequential_results == batched_results, "batch() must return the same outputs as sequential invoke()"
    assert batched_elapsed < sequential_elapsed / 2, (
        f"expected batch() to be meaningfully faster than {n} sequential "
        f"{per_call_sleep}s calls ({sequential_elapsed:.2f}s), got {batched_elapsed:.2f}s"
    )
    # Order is preserved even though execution overlapped.
    assert batched_results == [f"answered: {q}" for q in inputs], "batch() results must stay in input order"

    # Now the gotcha, concretely: the exact same experiment, but against
    # FakeListChatModel instead of a plain RunnableLambda.
    fake_llm = FakeListChatModel(responses=[f"reply {i}" for i in range(n)], sleep=per_call_sleep)
    t0 = time.perf_counter()
    fake_llm.batch(inputs)
    fake_batched_elapsed = time.perf_counter() - t0
    print(f"FakeListChatModel.batch() ({n} calls, {per_call_sleep}s each): {fake_batched_elapsed:.2f}s "
          "-- NOT faster, because it deliberately overrides batch() to run with no concurrency")
    assert fake_batched_elapsed >= sequential_elapsed * 0.8, (
        "FakeListChatModel.batch() is documented (in its own source) to run sequentially; "
        f"expected it to take about as long as {n} sequential calls (~{sequential_elapsed:.2f}s), "
        f"but it finished in {fake_batched_elapsed:.2f}s"
    )


# ---------------------------------------------------------------------------
# 2. Demo 2: max_concurrency caps how many inputs are in flight at once --
#    the direct, built-in way to keep a batch call from blowing through a
#    provider's rate limit in one shot.
# ---------------------------------------------------------------------------
def demo_max_concurrency_caps_parallelism() -> None:
    print(f"\n{' Demo 2: max_concurrency caps in-flight calls ':-^72}")

    n = 6
    per_call_sleep = 0.2
    cap = 2

    def slow_echo(question: str) -> str:
        time.sleep(per_call_sleep)
        return f"answered: {question}"

    model = RunnableLambda(slow_echo)
    inputs = [f"question {i}" for i in range(n)]

    t0 = time.perf_counter()
    results = model.batch(inputs, config={"max_concurrency": cap})
    elapsed = time.perf_counter() - t0

    # With only `cap` calls allowed in flight at once, n calls take at least
    # ceil(n / cap) "waves" of per_call_sleep each.
    waves = -(-n // cap)  # ceil division
    expected_min = (waves - 1) * per_call_sleep  # the last wave doesn't need to be waited "after"
    print(f"{n} calls, max_concurrency={cap} -> {elapsed:.2f}s (expected floor ~{expected_min:.2f}s, "
          f"{waves} waves of {per_call_sleep}s)")
    assert elapsed >= expected_min * 0.8, (
        f"max_concurrency={cap} should have forced at least {waves} sequential waves, "
        f"but {n} calls finished in {elapsed:.2f}s"
    )
    assert results == [f"answered: {q}" for q in inputs], "capped concurrency must not change the results or their order"

    # Uncapped, the same batch should be noticeably faster -- proof the cap
    # above was the thing actually slowing it down, not something else.
    t0 = time.perf_counter()
    model.batch(inputs)
    uncapped_elapsed = time.perf_counter() - t0
    print(f"Same {n} calls, uncapped batch() -> {uncapped_elapsed:.2f}s")
    assert uncapped_elapsed < elapsed, "removing max_concurrency should let the batch run faster, not slower"


# ---------------------------------------------------------------------------
# 3. Demo 3: return_exceptions=True keeps one bad input from aborting every
#    other one in the batch -- each failure lands as an Exception object in
#    that input's own slot instead of propagating.
# ---------------------------------------------------------------------------
def demo_return_exceptions_isolates_failures() -> None:
    print(f"\n{' Demo 3: return_exceptions=True isolates one bad input ':-^72}")

    def maybe_fail(payload: dict) -> str:
        # A deliberately empty question is today's error case, same
        # "an empty/invalid input raises" contract as safe_divide (Day 9),
        # is_prime (Day 10), and precision_at_k(k=0) (Day 18).
        if not payload["question"].strip():
            raise ValueError("question must not be empty")
        return f"answered: {payload['question']}"

    tool = RunnableLambda(maybe_fail)
    inputs = [{"question": "what is LCEL?"}, {"question": ""}, {"question": "what is a retriever?"}]

    # Without return_exceptions, the one bad input takes the whole call down.
    try:
        tool.batch(inputs)
        raise AssertionError("expected the empty-question input to raise")
    except ValueError as exc:
        print(f"Default batch() (no return_exceptions): the whole call raised -- {exc!r}")

    # With it, every OTHER input still succeeds, and the failure is isolated
    # to its own slot, in the original input order.
    results = tool.batch(inputs, return_exceptions=True)
    print("With return_exceptions=True, per-input results:")
    for payload, result in zip(inputs, results):
        print(f"  {payload['question']!r:30} -> {result!r}")
    assert results[0] == "answered: what is LCEL?"
    assert isinstance(results[1], ValueError), "the failing input's slot should hold the Exception itself"
    assert results[2] == "answered: what is a retriever?", (
        "a later input must still succeed even though an earlier one failed"
    )


# ---------------------------------------------------------------------------
# 4. Demo 4: batch_as_completed() yields (index, result) pairs in COMPLETION
#    order, not input order -- the shape a progress bar / streaming batch UI
#    actually needs (Day 17 covered token-level streaming; this is batch-level).
# ---------------------------------------------------------------------------
def demo_batch_as_completed_streams_results() -> None:
    print(f"\n{' Demo 4: batch_as_completed() yields results as they finish ':-^72}")

    # Deliberately mixed latencies via per-response sleep isn't supported by
    # FakeListChatModel (one `sleep` for the whole model), so a RunnableLambda
    # with per-input sleep makes the "out-of-order completion" visible instead.
    delays = [0.5, 0.1, 0.3, 0.05]

    def slow_echo(payload: dict) -> str:
        time.sleep(payload["delay"])
        return f"done #{payload['idx']} (slept {payload['delay']}s)"

    tool = RunnableLambda(slow_echo)
    inputs = [{"idx": i, "delay": d} for i, d in enumerate(delays)]

    completion_order = []
    t0 = time.perf_counter()
    for index, result in tool.batch_as_completed(inputs):
        elapsed = time.perf_counter() - t0
        print(f"  t={elapsed:.2f}s  input #{index} finished -> {result!r}")
        completion_order.append(index)

    print(f"Input order was:      {[inp['idx'] for inp in inputs]}")
    print(f"Completion order was: {completion_order}")
    # The input with the shortest delay (index 3, 0.05s) should finish before
    # the one with the longest (index 0, 0.5s), even though it comes later in
    # the input list -- proof this is genuinely completion order.
    assert completion_order.index(3) < completion_order.index(0), (
        "the fastest input (#3) should complete before the slowest one (#0), "
        f"but completion order was {completion_order}"
    )
    assert sorted(completion_order) == [0, 1, 2, 3], "every index must appear exactly once, just reordered"


# ---------------------------------------------------------------------------
# 5. Demo 5: the async twins, abatch() and abatch_as_completed(), inside a
#    real asyncio program -- the realistic shape for a FastAPI endpoint or
#    any other already-async caller, where spinning up batch()'s thread pool
#    per call would be wasteful.
# ---------------------------------------------------------------------------
async def _demo_async_batch() -> None:
    n = 5
    per_call_sleep = 0.2

    def slow_echo(question: str) -> str:
        time.sleep(per_call_sleep)
        return f"answered: {question}"

    async def slow_echo_async(question: str) -> str:
        await asyncio.sleep(per_call_sleep)  # a real await, not a thread -- the async-native path
        return f"answered: {question}"

    model = RunnableLambda(slow_echo, afunc=slow_echo_async)
    inputs = [f"async question {i}" for i in range(n)]

    t0 = time.perf_counter()
    results = await model.abatch(inputs)
    elapsed = time.perf_counter() - t0
    print(f"abatch() -- {n} calls, {per_call_sleep}s each -> {elapsed:.2f}s (overlapped, not {n * per_call_sleep:.2f}s)")
    assert results == [f"answered: {q}" for q in inputs]
    assert elapsed < n * per_call_sleep * 0.6, "abatch() should overlap calls just like batch() does"

    completion_order = []
    async for index, _result in model.abatch_as_completed(inputs):
        completion_order.append(index)
    assert sorted(completion_order) == list(range(n)), "abatch_as_completed must yield every index exactly once"
    print(f"abatch_as_completed() completion order: {completion_order}")


def demo_async_batch_and_as_completed() -> None:
    print(f"\n{' Demo 5: the async twins, abatch() and abatch_as_completed() ':-^72}")
    asyncio.run(_demo_async_batch())


# ---------------------------------------------------------------------------
# 6. Exercise: batch a real chain (prompt | llm | StrOutputParser()) over
#    several questions with max_concurrency, the realistic end-to-end shape --
#    composing with Day 23's rate limiter so a capped-concurrency batch also
#    never exceeds the provider's own steady-state rate.
# ---------------------------------------------------------------------------
def exercise_batched_chain_with_rate_limit() -> None:
    print(f"\n{' Exercise: a batched chain composed with a rate limiter ':-^72}")

    from langchain_core.rate_limiters import InMemoryRateLimiter

    questions = [
        "What does RunnableParallel do?",
        "What is a text splitter for?",
        "What does a vector store let you search by?",
        "What does max_concurrency control?",
    ]
    prompt = ChatPromptTemplate.from_messages(
        [("system", "Answer in at most one short sentence."), ("human", "{question}")]
    )
    # 3 requests/second, no burst -- every call in the batch must still
    # respect this ceiling no matter how many max_concurrency allows in
    # flight at once; the two controls stack rather than conflict.
    limiter = InMemoryRateLimiter(requests_per_second=3.0, check_every_n_seconds=0.02, max_bucket_size=1)
    llm = FakeListChatModel(
        responses=[f"Answer #{i}." for i in range(len(questions))],
        sleep=0.05,
        rate_limiter=limiter,
    )
    chain = prompt | llm | StrOutputParser()

    t0 = time.perf_counter()
    answers = chain.batch(
        [{"question": q} for q in questions],
        config={"max_concurrency": 4},
    )
    elapsed = time.perf_counter() - t0

    for question, answer in zip(questions, answers):
        print(f"  Q: {question}\n  A: {answer}")
    rate_floor = (len(questions) - 1) / 3.0
    print(f"{len(questions)} batched calls, max_concurrency=4, rate_limiter=3/s -> {elapsed:.2f}s "
          f"(rate floor: {rate_floor:.2f}s)")
    assert len(answers) == len(questions)
    assert elapsed >= rate_floor * 0.8, (
        "a shared rate_limiter on the model must still cap the batch's overall "
        f"pace even with max_concurrency allowing several calls in flight at once; "
        f"expected at least ~{rate_floor:.2f}s, got {elapsed:.2f}s"
    )

    if GROQ_API_KEY:
        from langchain_groq import ChatGroq

        print("\n(GROQ_API_KEY set -- also batching the same questions through a live ChatGroq:)")
        live_llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
        live_chain = prompt | live_llm | StrOutputParser()
        live_answers = live_chain.batch([{"question": q} for q in questions], config={"max_concurrency": 4})
        for question, answer in zip(questions, live_answers):
            print(f"  Q: {question}\n  A: {answer}")
    else:
        print("\n(GROQ_API_KEY not set -- ran fully offline against FakeListChatModel; "
              "set it to also batch these questions through a live ChatGroq.)")


def main() -> None:
    demo_batch_runs_concurrently()
    demo_max_concurrency_caps_parallelism()
    demo_return_exceptions_isolates_failures()
    demo_batch_as_completed_streams_results()
    demo_async_batch_and_as_completed()
    exercise_batched_chain_with_rate_limit()

    print(f"\n{' Summary ':-^72}")
    print(
        "All assertions passed: batch() overlapped independent calls instead "
        "of running them in series while preserving input order; "
        "max_concurrency capped how many were in flight at once; "
        "return_exceptions=True isolated one bad input's failure to its own "
        "result slot instead of aborting the whole batch; "
        "batch_as_completed() yielded (index, result) pairs in genuine "
        "completion order rather than input order; the async twins "
        "abatch()/abatch_as_completed() behaved identically inside a real "
        "asyncio program; and a batched chain composed cleanly with Day 23's "
        "InMemoryRateLimiter, with max_concurrency and the rate limiter each "
        "enforcing their own ceiling at the same time."
    )


if __name__ == "__main__":
    main()
