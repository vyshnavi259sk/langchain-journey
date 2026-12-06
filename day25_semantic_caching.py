"""
Day 25: Semantic Caching -- a custom `BaseCache` that matches on meaning,
not exact text
================================================================================

Day 21 (day21_caching.py) installed `set_llm_cache()` and called out one
explicit caveat in its own write-up: "this is exact-key caching, not semantic
caching -- 'What's the capital of France?' and 'what is France's capital?'
are different keys and both cost a real call." Today's topic picks up that
exact caveat and builds the thing it was pointing at: a cache that treats
near-paraphrases of the same question as the same cache entry.

What the concept is
--------------------
Every LangChain cache -- built-in or custom -- implements the same three-
method interface, `langchain_core.caches.BaseCache`:

    - `lookup(prompt, llm_string) -> list[Generation] | None`
    - `update(prompt, llm_string, return_val) -> None`
    - `clear(**kwargs) -> None`

`InMemoryCache`/`SQLiteCache` (Day 21) implement `lookup` as an exact
dictionary read on the literal `(prompt, llm_string)` pair -- a single
character of difference is a full miss. A **semantic cache** keeps the same
three-method contract (so it drops into `set_llm_cache()` exactly like Day
21's backends, with zero changes to any calling code) but implements
`lookup` differently: it embeds the incoming prompt into a vector, compares
it by cosine similarity against the vectors of every previously cached
prompt *for that same `llm_string`* (the model's own config -- a cache entry
for one model must never leak to a differently-configured model, exactly as
Day 21 demonstrated), and returns the cached response if the closest match
clears a similarity `threshold`. No match above the threshold -- including an
empty cache -- is a normal miss, exactly like `InMemoryCache`.

The embedding backend here is scikit-learn's `HashingVectorizer`, not Day 5's
`TfidfVectorizer`. The difference matters for a cache specifically: a
`TfidfVectorizer` has to be `.fit()` on a known corpus before it can vectorize
anything (Day 5 fit it once, upfront, on the whole document set). A cache's
"corpus" is whatever prompts happen to arrive, in an order that is not known
in advance, and it has to vectorize the *very first* prompt it ever sees --
there is no corpus to fit on yet. `HashingVectorizer` sidesteps this: it maps
each token to a fixed-size feature index via a hash function, so it needs no
fitting step at all and is stateless and stable from the first call onward.
The trade-off, the well-known one for the hashing trick, is a small,
accepted risk of two different words colliding into the same feature index;
with `n_features=2**16` here that risk is negligible for short questions.

An important, honest caveat this implementation does NOT paper over: bag-of-
words cosine similarity (what `HashingVectorizer` + `cosine_similarity`
computes) is *lexical* similarity, not true *semantic* similarity. It is a
reasonable, free, local, offline stand-in -- good enough to demonstrate the
real mechanics and the real failure modes of a similarity-based cache -- but
a production semantic cache normally embeds with a dense neural model
(`OpenAIEmbeddings`, a sentence-transformer, etc.) that captures meaning
beyond shared vocabulary. Demo 3 below deliberately shows where the lexical
approximation breaks: two questions that share almost every word but differ
in exactly the one word that changes the correct answer.

Why it matters
---------------
Exact-key caching (Day 21) only pays off when the *identical* string is
asked twice -- a retried request, a re-run test fixture. In a real
user-facing app, the same underlying question is asked dozens of different
ways ("What's the capital of France?" / "capital of France?" / "what is
france's capital city"), and an exact-key cache treats every phrasing as a
brand-new, full-price call. A similarity-based cache collapses those
into one entry, at the cost of a new failure mode exact-key caching cannot
have at all: a *false-positive* hit, where a sufficiently similar-looking
but actually-different question gets served someone else's cached answer.
That trade-off -- fewer calls vs. a nonzero wrong-answer risk -- is the
central engineering judgment call a semantic cache forces, which is exactly
why `threshold` is a tunable constructor argument here rather than a fixed
constant, and why Demo 3 is a deliberate failure case, not a hidden one.

The practical implementation
-----------------------------
`day25_semantic_caching.py` defines `SemanticCache(BaseCache)`, with cached
entries kept in a `dict[llm_string, list[_Entry]]` (`_Entry` = prompt text,
its hashed vector, and the cached `return_val`), plus an optional
`max_entries_per_key` that evicts the oldest entry (FIFO) once a single
`llm_string`'s entry list would grow past it -- a basic, necessary bound,
since an unbounded cache is a slow memory leak by another name. All demos
run fully offline today (verified, `GROQ_API_KEY` unset), using
`FakeListChatModel` exactly as Day 21/22/23/24 did:

- Demo 1 shows the headline behavior: `set_llm_cache(SemanticCache())`, then
  one call with "What's the capital of France?" followed by a differently-
  worded but same-meaning paraphrase -- a cache hit (same answer, no new
  `FakeListChatModel.i` advance) where Day 21's `InMemoryCache` would have
  been a guaranteed miss.
- Demo 2 proves that side-by-side against `InMemoryCache`: the identical two
  prompts run through Day 21's exact-key cache first (two misses -- a
  `call_count` field tracks real invocations explicitly, since Day 24 found
  `FakeListChatModel.i` alone can be a misleading signal, see below) and
  then through `SemanticCache` (one miss, one hit) -- the contrast is
  asserted, not just narrated.
- Demo 3 is the deliberate failure case from the caveat above: two prompts
  that differ by exactly one entity word ("France" vs "Germany") score a
  high lexical similarity (most of the sentence is shared) and -- at a
  threshold picked too loosely -- the cache serves the wrong cached answer.
  Tightening `threshold` is then shown to correctly separate them. This is
  the realistic shape of tuning a similarity cache in production: too loose
  risks wrong answers, too tight risks losing the hit rate Demo 1 relies on.
  Getting this demo's numbers right surfaced a second real gotcha, verified
  the same way Day 24 verified its own: `BaseChatModel` hands the cache a
  JSON-serialized list of *every* message in the prompt, not the bare human
  text, so a shared system message (or just shared JSON schema boilerplate --
  `"lc"`, `"kwargs"`, `"HumanMessage"`, etc.) inflates similarity between
  otherwise-different questions. `SemanticCache` corrects for this with
  `_extract_text_for_embedding()`, which parses that JSON and embeds only
  each message's real `content`.
- Demo 4 confirms `llm_string` isolation still holds (Day 21's point, reused
  here): the same prompt text against two differently-configured
  `FakeListChatModel` instances never cross-hits.
- The exercise, `exercise_eviction()`, fills a `SemanticCache(max_entries_per_key=3)`
  past its cap with four distinct prompts and asserts the oldest entry was
  evicted and is now a guaranteed miss, while the three newest are still hits.

No new dependencies -- `BaseCache`, `FakeListChatModel`, and
`langchain_core.globals.set_llm_cache` are all part of `langchain-core`
(already in `requirements.txt` since Day 2); `HashingVectorizer` and
`cosine_similarity` are part of `scikit-learn` (already in `requirements.txt`
since Day 5). No new environment variables -- this file optionally reuses
`GROQ_API_KEY` exactly as Day 21 did, for one live `ChatGroq` paraphrase demo
at the bottom, with everything above it fully offline and deterministic.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.globals import set_llm_cache
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

try:
    from langchain_core.caches import InMemoryCache
except ImportError:  # pragma: no cover - older/newer langchain-core layouts
    from langchain_core.globals import InMemoryCache  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# The cache itself
# ---------------------------------------------------------------------------


@dataclass
class _Entry:
    """One cached (prompt, vector, response) triple."""

    prompt: str
    vector: np.ndarray
    return_val: RETURN_VAL_TYPE


class SemanticCache(BaseCache):
    """A `BaseCache` that matches on cosine similarity instead of exact text.

    Parameters
    ----------
    threshold:
        Minimum cosine similarity (0..1) a stored prompt must reach to count
        as a hit. Higher = fewer false-positive hits but fewer true hits too.
    n_features:
        Size of the hashed feature space `HashingVectorizer` projects into.
        2**16 is generous overkill for short natural-language questions and
        keeps hash collisions negligible.
    max_entries_per_key:
        If set, caps how many prompts are retained per `llm_string`. Once a
        key's entry list would exceed this, the oldest entry is evicted
        (FIFO) before the new one is appended.
    """

    def __init__(
        self,
        threshold: float = 0.84,
        n_features: int = 2**16,
        max_entries_per_key: int | None = None,
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold!r}")
        self.threshold = threshold
        self.max_entries_per_key = max_entries_per_key
        self._vectorizer = HashingVectorizer(
            n_features=n_features, alternate_sign=False, norm="l2"
        )
        self._store: dict[str, list[_Entry]] = {}
        # Lightweight stats so the demos can assert on behavior, not just
        # print it -- mirrors Day 21's "prove it, don't just time it" style.
        self.hits = 0
        self.misses = 0

    def _embed(self, text: str) -> np.ndarray:
        # HashingVectorizer needs no .fit() -- it is a pure, stateless hash
        # of tokens into a fixed-size vector, which is exactly why it works
        # for a cache that cannot know its future prompts in advance.
        # `_extract_text_for_embedding` strips LangChain's own JSON message
        # schema out first -- see its docstring for why that matters.
        return self._vectorizer.transform([_extract_text_for_embedding(text)])

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        entries = self._store.get(llm_string)
        if not entries:
            self.misses += 1
            return None

        query_vec = self._embed(prompt)
        sims = cosine_similarity(
            query_vec, _stack_vectors(entries)
        )[0]
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= self.threshold:
            self.hits += 1
            return entries[best_idx].return_val
        self.misses += 1
        return None

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        entries = self._store.setdefault(llm_string, [])
        if self.max_entries_per_key is not None and len(entries) >= self.max_entries_per_key:
            entries.pop(0)  # evict oldest (FIFO) before appending the new one
        entries.append(_Entry(prompt=prompt, vector=self._embed(prompt), return_val=return_val))

    def clear(self, **kwargs) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def similarity(self, prompt_a: str, prompt_b: str) -> float:
        """Convenience helper the demos use to show raw scores, not just hit/miss."""
        va, vb = self._embed(prompt_a), self._embed(prompt_b)
        return float(cosine_similarity(va, vb)[0, 0])


def _stack_vectors(entries: list[_Entry]):
    import scipy.sparse as sp

    return sp.vstack([e.vector for e in entries])


def _extract_text_for_embedding(prompt: str) -> str:
    """Pull the actual message content out of the `prompt` string a chat
    model hands the cache, instead of embedding it verbatim.

    This is a real gotcha, found the same way Day 24 found its `.batch()`
    gotcha -- by printing the raw value during development instead of
    assuming it. `BaseChatModel` does not hand `BaseCache.lookup`/`.update`
    the bare human text; it hands a JSON-serialized list of *every* message
    in the prompt, LangChain's own message schema included, e.g.:

        '[{"lc": 1, "type": "constructor", "id": ["langchain", "schema",
          "messages", "SystemMessage"], "kwargs": {"content": "Answer in
          one short sentence.", "type": "system"}}, {"lc": 1, ... "id":
          [..., "HumanMessage"], "kwargs": {"content": "What is the
          capital of France?", ...}}]'

    Every one of those prompts shares the identical system message and the
    identical `"lc"`/`"type"`/`"constructor"`/`"kwargs"`/`"SystemMessage"`/
    `"HumanMessage"` schema boilerplate -- so naive bag-of-words similarity
    over the raw string is dominated by that shared scaffolding, and two
    genuinely different questions (e.g. France vs. Germany below) come out
    looking *more* similar than they really are, not less. This function
    parses the JSON and joins just each message's `content` field, so
    similarity is computed over the actual conversation text. If `prompt`
    isn't JSON at all (not every cache key is -- a plain completion-style
    LLM caches a plain string), it falls back to using it verbatim.
    """
    try:
        messages = json.loads(prompt)
        parts = [
            msg["kwargs"]["content"]
            for msg in messages
            if isinstance(msg, dict) and isinstance(msg.get("kwargs", {}).get("content"), str)
        ]
        if parts:
            return "\n".join(parts)
    except (json.JSONDecodeError, TypeError, KeyError):
        pass
    return prompt


# ---------------------------------------------------------------------------
# Shared demo plumbing
# ---------------------------------------------------------------------------


class CountingFakeListChatModel(FakeListChatModel):
    """`FakeListChatModel` plus an explicit, unambiguous call counter.

    Day 24 (day24_batch_async.py) already found one real gotcha in
    `FakeListChatModel`: its own `.i` field only tells you which response is
    *next in line*, cycling back to 0 once the list is exhausted -- with a
    single-item `responses` list, `.i` never moves at all (`0 < 0` is
    `False`, so it resets to 0 every time), which makes `.i` useless as a
    "was the model actually invoked?" signal in a caching demo where a
    single, reused response is exactly what you want to assert *on*. Rather
    than route around that by padding every `responses` list with filler
    entries, this subclass adds a `call_count` field that increments on
    every real `_call`, independent of cycling -- a direct, unambiguous
    "did the underlying model actually run" signal for the asserts below.
    """

    call_count: int = 0

    def _call(self, *args, **kwargs) -> str:  # type: ignore[override]
        self.call_count += 1
        return super()._call(*args, **kwargs)


def _offline_chain(
    responses: list[str], with_system: bool = True
) -> tuple[CountingFakeListChatModel, object]:
    llm = CountingFakeListChatModel(responses=responses)
    messages = [("human", "{question}")]
    if with_system:
        messages.insert(0, ("system", "Answer in one short sentence."))
    prompt = ChatPromptTemplate.from_messages(messages)
    chain = prompt | llm | StrOutputParser()
    return llm, chain


def _hr(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# Demo 1: a paraphrase is a hit under SemanticCache
# ---------------------------------------------------------------------------


def demo_1_paraphrase_hit() -> None:
    _hr("Demo 1: SemanticCache treats a paraphrase as a cache hit")

    cache = SemanticCache(threshold=0.84)
    set_llm_cache(cache)

    llm, chain = _offline_chain(responses=["Paris is the capital of France."])

    q1 = "What's the capital of France?"
    q2 = "What is the capital city of France?"  # paraphrase, not identical text
    assert q1 != q2, "the two prompts must differ in exact text"

    out1 = chain.invoke({"question": q1})
    calls_after_first = llm.call_count
    out2 = chain.invoke({"question": q2})
    calls_after_second = llm.call_count

    sim = cache.similarity(q1, q2)
    print(f"q1: {q1!r}\nq2: {q2!r}")
    print(f"lexical cosine similarity: {sim:.3f} (threshold: {cache.threshold})")
    print(f"answer 1: {out1!r}")
    print(f"answer 2: {out2!r}")
    print(f"model call_count after call 1: {calls_after_first}, after call 2: {calls_after_second}")
    print(f"cache stats: hits={cache.hits}, misses={cache.misses}")

    assert out1 == out2, "paraphrase should return the identical cached answer"
    assert calls_after_first == 1, "first call is a genuine miss -- model must run once"
    assert calls_after_second == 1, "second call must be a hit -- model must NOT run again"
    assert cache.hits == 1 and cache.misses == 1
    print("PASS: paraphrase served from cache, model invoked exactly once.")


# ---------------------------------------------------------------------------
# Demo 2: side-by-side against Day 21's exact-key InMemoryCache
# ---------------------------------------------------------------------------


def demo_2_exact_vs_semantic() -> None:
    _hr("Demo 2: exact-key InMemoryCache (Day 21) vs. SemanticCache, same prompts")

    q1 = "What's the capital of France?"
    q2 = "What is the capital city of France?"

    # -- exact-key cache: Day 21's InMemoryCache --
    set_llm_cache(InMemoryCache())
    llm_exact, chain_exact = _offline_chain(responses=["Paris."])
    chain_exact.invoke({"question": q1})
    chain_exact.invoke({"question": q2})
    print(f"InMemoryCache: model.call_count after both calls = {llm_exact.call_count} (expect 2 -- both miss)")
    assert llm_exact.call_count == 2, "exact-key cache must treat the paraphrase as a brand-new miss"

    # -- semantic cache --
    semantic = SemanticCache(threshold=0.84)
    set_llm_cache(semantic)
    llm_sem, chain_sem = _offline_chain(responses=["Paris."])
    chain_sem.invoke({"question": q1})
    chain_sem.invoke({"question": q2})
    print(f"SemanticCache:  model.call_count after both calls = {llm_sem.call_count} (expect 1 -- second is a hit)")
    assert llm_sem.call_count == 1, "semantic cache must serve the paraphrase from cache"

    print("PASS: identical prompts, two different outcomes -- the cache strategy is the variable.")


# ---------------------------------------------------------------------------
# Demo 3: the honest failure case -- lexical similarity is not meaning
# ---------------------------------------------------------------------------


def demo_3_false_positive_and_threshold_tuning() -> None:
    _hr("Demo 3: a loose threshold serves the WRONG cached answer")

    q_france = "What is the capital of France?"
    q_germany = "What is the capital of Germany?"  # one word differs, answer differs completely

    probe = SemanticCache()
    sim = probe.similarity(q_france, q_germany)
    print(f"q_france: {q_france!r}")
    print(f"q_germany: {q_germany!r}")
    print(f"lexical cosine similarity between them: {sim:.3f}")
    print(
        "These two questions share every word except one entity, so a bag-of-words "
        "cache sees them as nearly identical -- a real semantic (meaning-based) "
        "embedding would not make this mistake, which is exactly the caveat in "
        "this file's module docstring."
    )

    # A threshold loose enough to be at/below that similarity reproduces the
    # false-positive hit: Germany's question gets served France's cached answer.
    loose_threshold = max(0.50, round(sim - 0.03, 2))
    loose_cache = SemanticCache(threshold=loose_threshold)
    set_llm_cache(loose_cache)
    # with_system=False: a human-only prompt, so the cache embeds exactly the
    # bare question text the `sim` above was measured on -- a system message
    # shared by every call would itself add shared tokens and inflate every
    # similarity score, which would make `sim` printed above a misleading
    # stand-in for what the cache actually compares.
    llm, chain = _offline_chain(responses=["Paris is the capital of France."], with_system=False)
    out_france = chain.invoke({"question": q_france})
    out_germany = chain.invoke({"question": q_germany})
    print(f"\n[loose threshold={loose_threshold}] France -> {out_france!r}")
    print(f"[loose threshold={loose_threshold}] Germany -> {out_germany!r}  <-- WRONG, cached-France answer")
    assert out_germany == out_france, "demonstrating the false-positive failure mode on purpose"
    assert llm.call_count == 1, "the model was only ever asked about France -- Germany got a bad cache hit"

    # A tight threshold (above the measured similarity) correctly treats
    # Germany as a genuine miss and asks the model for real.
    tight_threshold = min(0.999, round(sim + 0.03, 2))
    tight_cache = SemanticCache(threshold=tight_threshold)
    set_llm_cache(tight_cache)
    llm2, chain2 = _offline_chain(
        responses=["Paris is the capital of France.", "Berlin is the capital of Germany."],
        with_system=False,
    )
    out_france2 = chain2.invoke({"question": q_france})
    out_germany2 = chain2.invoke({"question": q_germany})
    print(f"\n[tight threshold={tight_threshold}] France -> {out_france2!r}")
    print(f"[tight threshold={tight_threshold}] Germany -> {out_germany2!r}  <-- correct, genuine miss")
    assert out_france2 != out_germany2, "tightening the threshold must separate the two questions"
    assert llm2.call_count == 2, "both questions must have genuinely reached the model this time"

    print(
        "PASS: same sentence pair, same cache implementation -- `threshold` alone "
        "decides whether this is a free hit rate win or a silent wrong-answer bug."
    )


# ---------------------------------------------------------------------------
# Demo 4: llm_string isolation still holds (Day 21's point, reused)
# ---------------------------------------------------------------------------


def demo_4_llm_string_isolation() -> None:
    _hr("Demo 4: identical prompt text, two different model configs -- no cross-hit")

    cache = SemanticCache(threshold=0.84)
    set_llm_cache(cache)

    question = "What's the capital of France?"
    llm_a = CountingFakeListChatModel(responses=["Paris. (model A)"])
    llm_b = CountingFakeListChatModel(responses=["Paris. (model B)"])  # different `responses` -> different llm_string
    prompt = ChatPromptTemplate.from_messages([("human", "{question}")])
    chain_a = prompt | llm_a | StrOutputParser()
    chain_b = prompt | llm_b | StrOutputParser()

    out_a = chain_a.invoke({"question": question})
    out_b = chain_b.invoke({"question": question})
    print(f"model A answer: {out_a!r} (call_count={llm_a.call_count})")
    print(f"model B answer: {out_b!r} (call_count={llm_b.call_count})")

    assert out_a != out_b, "two differently-configured models must not share a cache entry"
    assert llm_a.call_count == 1 and llm_b.call_count == 1, "both models must have been genuinely invoked"
    print("PASS: cache keys stay scoped to llm_string exactly as Day 21 established.")


# ---------------------------------------------------------------------------
# Exercise: bounded cache with FIFO eviction
# ---------------------------------------------------------------------------


def exercise_eviction() -> None:
    _hr("Exercise: max_entries_per_key evicts the oldest entry once the cap is hit")

    cache = SemanticCache(threshold=0.95, max_entries_per_key=3)
    set_llm_cache(cache)

    # Four genuinely distinct topics, each repeated verbatim as its own
    # "re-ask" to prove a hit/miss without relying on paraphrase similarity.
    topics = [
        ("What is the capital of France?", "Paris."),
        ("What is the capital of Japan?", "Tokyo."),
        ("What is the capital of Brazil?", "Brasilia."),
        ("What is the capital of Kenya?", "Nairobi."),
    ]

    llm = CountingFakeListChatModel(responses=[a for _, a in topics])
    prompt = ChatPromptTemplate.from_messages([("human", "{question}")])
    chain = prompt | llm | StrOutputParser()

    # Prime the cache with the first three -- fills it exactly to the cap.
    for question, _ in topics[:3]:
        chain.invoke({"question": question})
    assert llm.call_count == 3

    # Re-asking the FIRST (oldest) question right now would still be a hit.
    chain.invoke({"question": topics[0][0]})
    assert llm.call_count == 3, "France should still be cached before the 4th entry arrives"
    print(f"Before eviction: re-asking {topics[0][0]!r} -> hit, model.call_count stays at {llm.call_count}")

    # Now push a 4th, distinct question through -- this must evict the
    # oldest entry (France) to stay within max_entries_per_key=3.
    chain.invoke({"question": topics[3][0]})
    assert llm.call_count == 4, "Kenya is a genuine miss and must reach the model"

    # France, the oldest entry, must now be evicted -> guaranteed miss again.
    reasked_france = chain.invoke({"question": topics[0][0]})
    print(f"After 4th entry pushed France out: re-asking France -> model.call_count={llm.call_count}")
    assert llm.call_count == 5, "France must have been evicted -- re-asking it must cost a real call"
    assert reasked_france == topics[0][1]

    print("PASS: cache stayed bounded at 3 entries per key via FIFO eviction.")


# ---------------------------------------------------------------------------
# Optional live demo
# ---------------------------------------------------------------------------


def optional_live_demo() -> None:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print(
            "\n(GROQ_API_KEY not set -- skipping the live ChatGroq paraphrase demo. "
            "All four demos and the exercise above already ran fully offline.)"
        )
        return

    _hr("Optional live demo: SemanticCache against a real ChatGroq call")
    try:
        from langchain_groq import ChatGroq
    except ImportError:
        print("langchain-groq not installed -- skipping live demo.")
        return

    cache = SemanticCache(threshold=0.84)
    set_llm_cache(cache)
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    prompt = ChatPromptTemplate.from_messages(
        [("system", "Answer in under 10 words."), ("human", "{question}")]
    )
    chain = prompt | llm | StrOutputParser()

    try:
        a1 = chain.invoke({"question": "What's the capital of France?"})
        a2 = chain.invoke({"question": "What is the capital city of France?"})
        print(f"live answer 1: {a1!r}")
        print(f"live answer 2: {a2!r}")
        print(f"cache stats: hits={cache.hits}, misses={cache.misses}")
    except Exception as exc:  # network/auth errors shouldn't crash the whole file
        print(f"Live ChatGroq call failed ({type(exc).__name__}: {exc}); offline demos above still stand.")


# ---------------------------------------------------------------------------


def main() -> None:
    demo_1_paraphrase_hit()
    demo_2_exact_vs_semantic()
    demo_3_false_positive_and_threshold_tuning()
    demo_4_llm_string_isolation()
    exercise_eviction()
    optional_live_demo()
    print("\nAll demos and the exercise completed successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # surface a clean failure instead of a raw traceback
        print(f"\nFAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
