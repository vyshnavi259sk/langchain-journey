"""
Day 21: Caching LLM Responses -- ``set_llm_cache()`` with ``InMemoryCache``
and ``SQLiteCache``.

Day 20 built a callback handler that measures how long every traced run
took, but never asked *why* a run was slow or whether it even needed to
run at all. Every one of this project's chains and agents (Days 6-20)
calls the model fresh every single time, even when the exact same
question was just asked a moment ago -- an identical repeated call (a
retried request, a re-run evaluation prompt from Day 18, the same test
fixture invoked by every CI run) pays the full network round trip and
token cost again for an answer that is, by definition, already known.
Today's topic is LangChain's caching layer: a lookup that sits in front
of every chat-model call and, on a repeat, returns the stored response
without the model ever being invoked.

What the concept is: ``langchain_core.globals.set_llm_cache(cache)``
installs a process-wide cache that every chat model checks before
generating. The cache key is the pair ``(prompt, llm_string)`` --
``llm_string`` is a serialization of the *model's own parameters*
(model name, temperature, and everything else that would change what it
returns), computed by the model itself. Two cache backends are used
below:

  * ``InMemoryCache`` (``langchain_core.caches``) -- a plain
    in-process dict. Fast, zero setup, gone the moment the process
    exits -- good for a single long-running script or a dev loop.
  * ``SQLiteCache`` (``langchain_community.cache``) -- the same lookup
    backed by a SQLite file on disk, so it survives a process restart,
    the same persistence trade-off Day 15's ``SqliteSaver`` made for
    agent checkpoints, applied here to LLM responses instead. (Importing
    it prints a deprecation notice: it is about ``langchain-community``
    as a *package* being sunset long-term, not a signal that
    ``SQLiteCache`` itself is deprecated or that a newer standalone
    replacement exists today -- it is still the current recommended way
    to get a persistent, file-backed LLM cache.)

A critical caveat demonstrated below: this is **exact-key** caching, not
semantic caching. "What's the capital of France?" and "what is France's
capital?" are different cache keys and both cost a real call -- true
semantic (embedding-similarity) caching is a separate, more advanced
technique outside today's scope. Changing *any* of the model's own
parameters (not just the prompt) also changes the key, so switching
models or temperature invalidates every cached entry even for prompts
seen before.

Why it matters: this is the single cheapest reliability/cost lever in
the whole LangChain toolkit -- no new infrastructure, no new service,
just one ``set_llm_cache()`` call before building any chain -- and it
composes with everything else in this project: Day 20's callback
handler still fires ``on_llm_start``/``on_llm_end`` for a cache hit (the
``Runnable`` interface doesn't change), so a cache hit is only visible
as a *latency* difference, never as a missing trace event. That is
exactly what today's demos measure, and exactly what today's exercise
proves more rigorously than a stopwatch can.

Offline-first, like every day since Day 9: with no ``GROQ_API_KEY`` set
(this environment, verified today, fully offline), every demo uses
``langchain_core.language_models.fake_chat_models.FakeListChatModel``
with its built-in ``sleep=`` field standing in for real network
latency, and its ``i`` counter (the index into ``responses`` that only
advances on a real generation) as direct, zero-instrumentation proof
that a cache hit truly never calls the model. With ``GROQ_API_KEY`` set,
the same code runs against a live ``ChatGroq`` instead -- the cache
layer doesn't know or care which model is underneath it, so a real
model's own network latency makes the same point without the
artificial ``sleep``.
"""

import os
import tempfile
import time
from pathlib import Path
from typing import Tuple

from dotenv import load_dotenv

from langchain_core.caches import InMemoryCache
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# SQLiteCache lives in langchain-community, not langchain-core -- importing
# it emits a package-level DeprecationWarning (see module docstring).
from langchain_community.cache import SQLiteCache

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# 1. The chat model: live ChatGroq when a key is configured, otherwise a
#    FakeListChatModel whose `sleep` field stands in for network latency.
# ---------------------------------------------------------------------------
def _build_llm(responses, sleep_seconds: float = 0.35) -> Tuple[object, str]:
    if GROQ_API_KEY:
        from langchain_groq import ChatGroq

        return (
            ChatGroq(model="llama-3.1-8b-instant", temperature=0),
            "ChatGroq (live -- real network latency demonstrates the cache)",
        )
    fake = FakeListChatModel(responses=responses, sleep=sleep_seconds)
    return (
        fake,
        f"FakeListChatModel (offline demo -- sleep={sleep_seconds}s per real "
        "generation stands in for network latency; set GROQ_API_KEY for a "
        "live model instead)",
    )


def _build_chain(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Answer in one short sentence."),
            ("human", "{question}"),
        ]
    )
    return prompt | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# 2. Demo 1: InMemoryCache -- same question twice, timed
# ---------------------------------------------------------------------------
def demo_inmemory_cache() -> dict:
    print(f"\n{' Demo 1: InMemoryCache ':-^72}")
    set_llm_cache(InMemoryCache())
    llm, label = _build_llm(
        [
            "Caching stores a model's response keyed by the exact prompt "
            "text and the model's own parameters, so an identical repeat "
            "call never reaches the network or the model at all."
        ]
    )
    print(f"Model: {label}")
    chain = _build_chain(llm)
    question = {"question": "What does set_llm_cache() actually cache?"}

    t0 = time.perf_counter()
    answer_1 = chain.invoke(question)
    miss_ms = (time.perf_counter() - t0) * 1000
    print(f"Call 1 (cache MISS, real generation) -> {miss_ms:.1f}ms")

    t0 = time.perf_counter()
    answer_2 = chain.invoke(question)
    hit_ms = (time.perf_counter() - t0) * 1000
    print(f"Call 2 (identical prompt, cache HIT)  -> {hit_ms:.1f}ms")

    assert answer_1 == answer_2, "a cache hit must return byte-identical output to the original"
    assert hit_ms < miss_ms / 3, (
        f"expected the cache hit ({hit_ms:.1f}ms) to be dramatically faster "
        f"than the miss ({miss_ms:.1f}ms)"
    )

    # A *different* question is a fresh key -> a fresh miss, same latency as call 1.
    t0 = time.perf_counter()
    chain.invoke({"question": "Name one cache backend used today."})
    other_ms = (time.perf_counter() - t0) * 1000
    print(f"Call 3 (different prompt, fresh MISS) -> {other_ms:.1f}ms")

    return {"miss_ms": miss_ms, "hit_ms": hit_ms, "other_miss_ms": other_ms}


# ---------------------------------------------------------------------------
# 3. Demo 2: SQLiteCache -- persistence across a simulated process restart,
#    plus proof that the key is exact-match, not semantic.
# ---------------------------------------------------------------------------
def demo_sqlite_cache(db_path: Path) -> None:
    print(f"\n{' Demo 2: SQLiteCache (persistent, exact-match) ':-^72}")
    print(f"Cache file: {db_path}")

    set_llm_cache(SQLiteCache(database_path=str(db_path)))
    llm_a, label = _build_llm(["Persisted answer, written once and reused."])
    print(f"Model: {label}")
    chain_a = _build_chain(llm_a)
    question = {"question": "Does a SQLite-backed cache survive a restart?"}

    t0 = time.perf_counter()
    chain_a.invoke(question)
    write_ms = (time.perf_counter() - t0) * 1000
    print(f"Process 'A', call 1 (MISS, writes to {db_path.name}) -> {write_ms:.1f}ms")

    # Simulate a brand-new process: a fresh SQLiteCache object (and a fresh
    # model instance with the *same* params, so the cache key matches)
    # pointed at the same file on disk, with no shared Python state at all.
    set_llm_cache(SQLiteCache(database_path=str(db_path)))
    llm_b, _ = _build_llm(["Persisted answer, written once and reused."])
    chain_b = _build_chain(llm_b)

    t0 = time.perf_counter()
    reused_answer = chain_b.invoke(question)
    read_ms = (time.perf_counter() - t0) * 1000
    print(f"Process 'B', same question, fresh cache object -> {read_ms:.1f}ms (HIT, loaded from disk)")
    assert read_ms < write_ms / 3, "a fresh SQLiteCache object on the same file should still hit"

    # Exact-match caveat: identical prompt *text*, but a model with different
    # parameters (a different `responses` list here stands in for a
    # different temperature/model name) computes a different llm_string ->
    # different cache key -> a miss, even though a human would call this
    # "the same question".
    llm_c, _ = _build_llm(["A differently configured model's answer."])
    chain_c = _build_chain(llm_c)
    t0 = time.perf_counter()
    chain_c.invoke(question)
    reconfigured_ms = (time.perf_counter() - t0) * 1000
    print(
        f"Process 'C', same question text, different model params -> "
        f"{reconfigured_ms:.1f}ms (MISS -- caching is exact-match on "
        "prompt + model params, not semantic similarity)"
    )
    assert reconfigured_ms > read_ms * 3, "a differently-configured model must not reuse another model's cache entry"


# ---------------------------------------------------------------------------
# 4. Exercise: prove -- without trusting a stopwatch -- that a cache hit
#    never calls the model at all, using FakeListChatModel's own `i`
#    counter (the index into `responses`, which only advances on a real
#    generation).
# ---------------------------------------------------------------------------
def exercise_prove_model_not_called() -> None:
    print(f"\n{' Exercise: prove the model is never called on a hit ':-^72}")
    if GROQ_API_KEY:
        print("Skipped: this exercise relies on FakeListChatModel's internal "
              "call counter, which only exists in the offline fallback.")
        return

    set_llm_cache(InMemoryCache())
    llm = FakeListChatModel(responses=["first", "second", "third"], sleep=0.1)
    question = {"question": "How many times was the model really invoked?"}
    chain = _build_chain(llm)

    print(f"llm.i before any calls: {llm.i}")
    chain.invoke(question)
    after_first = llm.i
    print(f"llm.i after call 1 (miss -> real generation): {after_first}")
    assert after_first == 1

    for n in range(2, 6):
        chain.invoke(question)  # identical prompt every time -> should be a pure cache hit
    after_repeats = llm.i
    print(f"llm.i after 4 more identical calls (expected to stay at 1): {after_repeats}")
    assert after_repeats == after_first == 1, (
        "the model's own call counter advanced, meaning a 'cache hit' was "
        "actually a real (and wasteful) re-generation"
    )

    chain.invoke({"question": "a genuinely new question"})
    after_new = llm.i
    print(f"llm.i after one NEW question (expected to advance to 2): {after_new}")
    assert after_new == 2

    print(
        "Proven: 5 identical calls produced exactly 1 real generation -- "
        "the other 4 were served entirely from the cache, never reaching "
        "the model, regardless of what the wall-clock timings in Demo 1/2 "
        "already suggested."
    )


# ---------------------------------------------------------------------------
# 5. Extension: opt a single component out of the global cache with
#    `cache=False`, for the rare case where a call must always be fresh
#    (e.g. a tool whose result is time-sensitive) even while caching is on
#    everywhere else.
# ---------------------------------------------------------------------------
def extension_opt_out_per_instance() -> None:
    print(f"\n{' Extension: opting one model instance out with cache=False ':-^72}")
    set_llm_cache(InMemoryCache())  # cache is ON globally
    if GROQ_API_KEY:
        from langchain_groq import ChatGroq

        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, cache=False)
        print("Using a live ChatGroq with cache=False (always re-invokes the model).")
        llm.invoke("Say hi in one word.")
        llm.invoke("Say hi in one word.")
        print("(Two live calls were made; cache=False bypassed the global cache for this instance.)")
        return

    # `i` only keeps climbing (instead of wrapping back to 0) while there are
    # more unseen responses than calls made, so a 4-element list comfortably
    # covers the 3 calls below -- it's the real-generation counter from the
    # exercise above, reused here for the same reason.
    llm = FakeListChatModel(responses=["r0", "r1", "r2", "r3"], sleep=0.1, cache=False)
    print(f"llm.i before: {llm.i}")
    llm.invoke("same question, every time")
    llm.invoke("same question, every time")
    llm.invoke("same question, every time")
    print(f"llm.i after 3 identical calls with cache=False: {llm.i} (expected 3 -- never cached)")
    assert llm.i == 3, "cache=False should make every call a real generation, cache or no cache"


def main() -> None:
    timings = demo_inmemory_cache()

    with tempfile.TemporaryDirectory() as tmp_dir:
        demo_sqlite_cache(Path(tmp_dir) / "day21_llm_cache.sqlite")

    exercise_prove_model_not_called()
    extension_opt_out_per_instance()

    print(f"\n{' Summary ':-^72}")
    print(
        f"InMemoryCache: miss={timings['miss_ms']:.1f}ms, "
        f"hit={timings['hit_ms']:.1f}ms "
        f"({timings['miss_ms'] / max(timings['hit_ms'], 0.001):.0f}x faster)"
    )
    assert get_llm_cache() is not None, "a global cache should still be installed at exit"
    print("\nAll assertions passed: cache hits were faster, byte-identical, "
          "persisted across a simulated restart, exact-match keyed, and "
          "proven (via the model's own call counter) to never invoke the "
          "model at all.")


if __name__ == "__main__":
    main()
