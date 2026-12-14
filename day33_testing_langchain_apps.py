"""
Day 33: Testing LangChain Applications -- pytest, fixtures, monkeypatch, and
mocking an LLM deterministically with FakeListChatModel.

Every day since Day 6 has proven its own code the same way: a handful of
module-level `demo_*()`/`exercise_*()` functions, each printing its output
and ending in a bare `assert`, all called from `if __name__ == "__main__"`.
That style is honest and it has genuinely caught real bugs this project hit
live (Day 22's broken fallback model name, Day 31's unguarded-graph
recursion error, Day 32's `TestClient(raise_server_exceptions=True)` gotcha)
-- but it has real limits: a failing `assert` aborts the whole script instead
of reporting every other failure too, there's no way to ask "run only the
grading tests" from the command line, and every file re-invents its own
pass/fail bookkeeping by hand. Today's topic is formalizing that same
instinct -- "prove this works, offline and deterministically" -- as an actual
**pytest** test suite, and introducing the one new technique the last 32
days never needed: **mocking an LLM call itself** with
`langchain_core.language_models.fake_chat_models.FakeListChatModel`, rather
than branching each file's own code on whether `GROQ_API_KEY` is set.

What the concept is: pytest discovers any `test_*` function in a `test_*.py`
or (as here) any file it's pointed at, runs each one in isolation, and
reports every pass/fail/error instead of stopping at the first `assert`.
**Fixtures** (`@pytest.fixture`) are pytest's dependency-injection mechanism
-- a function that builds something a test needs (a `TestClient`, a small
LCEL chain) and hands it to any test that names it as a parameter; pytest
builds it once per test (or once per module, with `scope="module"`) and
tears it down automatically. **`monkeypatch`** is a built-in fixture for
safely overriding global state for the duration of one test -- an
environment variable, an attribute on an already-imported module -- and
pytest reverts it automatically afterwards, even if the test raises.
**`pytest.mark.parametrize`** runs the same test body once per row of input
data, so five related assertions become five independently-reported test
cases instead of one function with five `assert` lines (if row 2 fails, rows
3-5 still run and still report). **`pytest.raises`** replaces the
try/except-assert-else-fail pattern Day 31's `demo_unguarded_graph_loops_forever`
had to write out by hand, as a context manager that fails the test if the
expected exception does *not* occur.

Important components and how they work:

- **`FakeListChatModel(responses=[...])`** -- a `BaseChatModel` subclass built
  into `langchain-core` specifically for tests: each `.invoke()` call returns
  the next string in `responses`, cycling back to the start once exhausted,
  with zero network calls and zero randomness. Dropped into an LCEL chain in
  place of a real `ChatGroq`, it makes a chain's *plumbing* (prompt
  formatting, output parsing, routing) testable on its own, independent of
  whether a real model would phrase an answer the same way twice.
- **Patching a module-level global, not `os.environ`** -- Day 32's
  `GROQ_API_KEY = os.getenv("GROQ_API_KEY")` runs once, at import time, and
  every later function reads that cached module attribute, not the live
  environment. So `monkeypatch.setenv("GROQ_API_KEY", ...)` *after* import
  would silently do nothing to `build_engine()`'s behavior -- the fix is
  `monkeypatch.setattr(day32, "GROQ_API_KEY", None)`, patching the already-
  imported module's attribute directly. This is a real, common testing
  gotcha (the mirror image of Day 32's own `TestClient(raise_server_exceptions=...)`
  gotcha) and `test_offline_model_used_without_api_key` below exists
  specifically to demonstrate and guard against it.
- **Testing one graph node/edge in isolation vs. the whole graph** -- Day 31's
  `decide_to_generate` is a plain Python function that reads a `CRAGState`
  dict and returns a routing string; it needs no LLM, no FAISS index, and no
  compiled graph to unit-test directly with a few hand-built state dicts.
  `test_crag_graph_terminates_without_recursion_error` and
  `test_crag_graph_buggy_guard_raises_recursion_error` then test the *whole*
  compiled graph end-to-end, the way `decide_to_generate` actually gets
  exercised in production -- the same unit-vs-integration split any tested
  system needs, now applied to a LangGraph graph specifically.
- **`fastapi.testclient.TestClient` as a pytest fixture** -- Day 32 built one
  `TestClient` inside its own `if __name__ == "__main__"` block; here it
  becomes a `scope="module"` fixture instead, so every test in this file that
  needs it shares the one already-started app (lifespan included) rather
  than each test paying the startup cost again.

Why it matters: an LLM application's most expensive-to-debug failures are
rarely "the model said something wrong" -- they're "the prompt template had a
typo," "the retriever's `k` was too low," "the FastAPI route forgot to
validate an empty string," "the cycle guard regressed." All of those are
ordinary software bugs with nothing to do with model quality, and pytest
catches them the same way it catches a bug in any other Python project --
fast, deterministic, and offline, by mocking the one genuinely
non-deterministic piece (the LLM call) rather than working around it with
hand-rolled print-and-assert scripts. This is also the generic engineering
skill underneath every "offline-first" demo this project has written since
Day 5: this file is what turns that recurring instinct into a real,
reusable test suite that a CI pipeline could run on every commit.

Practical implementation: this file is both a real pytest suite -- run it
with `pytest day33_testing_langchain_apps.py -v` -- and, per this project's
own convention, directly executable with `python day33_testing_langchain_apps.py`
(which just calls `pytest.main()` on itself). It tests a brand-new
`FakeListChatModel`-backed chain built in this file, plus Day 31's CRAG
graph (`decide_to_generate`, `grade_document`, `build_graph`, `run`) and Day
32's FastAPI app (`app`, `build_engine`, `TfidfEmbeddings`) by importing
them directly -- no copy-pasted logic, so a real regression in either file
would fail these tests too. Every test needs no API key at all.
"""

import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.errors import GraphRecursionError

# Make sibling day-files importable regardless of the working directory
# pytest was invoked from (mirrors how pytest's own "rootdir" insertion
# works, made explicit so `python day33_testing_langchain_apps.py` behaves
# identically to `pytest day33_testing_langchain_apps.py`).
sys.path.insert(0, str(Path(__file__).resolve().parent))

import day31_corrective_rag as day31  # noqa: E402
import day32_fastapi_deployment as day32  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Fixtures -- built once per test (default) or once per module (shared),
#    and torn down automatically by pytest even if a test raises.
# ---------------------------------------------------------------------------
@pytest.fixture
def fake_llm_chain():
    """A brand-new LCEL chain backed by FakeListChatModel: no network call,
    no real API key, and a response that's identical on every run -- the
    'mock the model, not the whole file' pattern this day introduces."""
    llm = FakeListChatModel(responses=["LangChain is an LLM orchestration framework.",
                                        "Chains compose into pipelines with the | operator."])
    prompt = ChatPromptTemplate.from_messages([("human", "{question}")])
    return prompt | llm | StrOutputParser()


@pytest.fixture(scope="module")
def api_client():
    """One shared TestClient (and therefore one shared FastAPI lifespan /
    app.state.engine) for every test in this module that needs the real
    HTTP app, instead of each test paying app-startup cost again."""
    from fastapi.testclient import TestClient

    with TestClient(day32.app, raise_server_exceptions=False) as client:
        yield client


# ---------------------------------------------------------------------------
# 2. Mocking the LLM itself with FakeListChatModel -- this file's one new
#    technique. The chain's prompt-formatting and parsing logic is tested
#    with zero dependence on what a real model would actually say.
# ---------------------------------------------------------------------------
def test_fake_llm_chain_returns_first_canned_response(fake_llm_chain):
    result = fake_llm_chain.invoke({"question": "What is LangChain?"})
    assert result == "LangChain is an LLM orchestration framework."


def test_fake_llm_chain_cycles_through_responses_in_order(fake_llm_chain):
    # FakeListChatModel advances through `responses` on every call, cycling
    # back to the start once exhausted -- deterministic across repeated
    # invokes of the SAME chain instance, which is exactly what lets a test
    # assert on call N's output without any randomness to account for.
    first = fake_llm_chain.invoke({"question": "anything"})
    second = fake_llm_chain.invoke({"question": "anything else"})
    third = fake_llm_chain.invoke({"question": "a third question"})
    assert [first, second, third] == [
        "LangChain is an LLM orchestration framework.",
        "Chains compose into pipelines with the | operator.",
        "LangChain is an LLM orchestration framework.",  # cycled back to index 0
    ]


# ---------------------------------------------------------------------------
# 3. Unit-testing one CRAG node/edge in isolation (Day 31) -- no FAISS
#    index, no compiled graph, no LLM: just the plain function and a few
#    hand-built inputs, parametrized so each case reports independently.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "has_documents, used_fallback, expected_route",
    [
        (True, False, "generate"),        # relevant docs found on first pass -> done
        (True, True, "generate"),         # relevant docs found after escalation -> done
        (False, False, "transform_query"),  # empty on first pass -> escalate once
        (False, True, "generate"),         # empty even after escalation -> guard stops the loop
    ],
)
def test_decide_to_generate_routes_correctly(has_documents, used_fallback, expected_route):
    state: day31.CRAGState = {
        "original_question": "irrelevant for this routing decision",
        "question": "irrelevant for this routing decision",
        "documents": [day31.primary_documents[0]] if has_documents else [],
        "used_fallback": used_fallback,
        "generation": "",
        "log": [],
    }
    assert day31.decide_to_generate(state) == expected_route


@pytest.mark.parametrize(
    "question, source_containing_the_answer",
    [
        ("How does a retriever get wired into an LCEL chain for RAG?", "day6_retrieval_rag"),
        ("What does EnsembleRetriever fuse together?", "day26_hybrid_search"),
    ],
)
def test_grade_document_marks_matching_document_relevant(question, source_containing_the_answer):
    doc = next(d for d in day31.fallback_documents if d.metadata["source"] == source_containing_the_answer)
    grade = day31.grade_document(question, doc)
    assert isinstance(grade, day31.GradeDocuments)
    assert grade.binary_score == "yes"


def test_grade_document_marks_unrelated_document_not_relevant():
    off_topic_question = "What ingredients go into a sourdough starter?"
    doc = day31.fallback_documents[0]  # any real note -- none of them discuss baking
    grade = day31.grade_document(off_topic_question, doc)
    assert grade.binary_score == "no"


# ---------------------------------------------------------------------------
# 4. Integration-testing the WHOLE compiled graph (Day 31) -- the guard's
#    actual job, proven end to end rather than inferred from the unit tests
#    above alone.
# ---------------------------------------------------------------------------
def test_crag_graph_terminates_without_recursion_error():
    result = day31.run(
        "What ingredients go into a sourdough starter?",  # answerable by neither index
        guarded=True,
        recursion_limit=15,
    )
    assert result["used_fallback"] is True  # escalated exactly once, as designed
    assert "don't have relevant information" in result["generation"]


def test_crag_graph_buggy_guard_raises_recursion_error():
    # pytest.raises replaces the hand-written try/except/else/fail block
    # Day 31's demo_unguarded_graph_loops_forever needed for the identical
    # check -- this is the direct, idiomatic pytest equivalent.
    with pytest.raises(GraphRecursionError):
        day31.run(
            "What ingredients go into a sourdough starter?",
            guarded=False,
            recursion_limit=10,
        )


# ---------------------------------------------------------------------------
# 5. Testing error handling with pytest.raises + a match regex (Day 32's
#    TfidfEmbeddings).
# ---------------------------------------------------------------------------
def test_tfidf_embeddings_rejects_empty_corpus():
    embeddings = day32.TfidfEmbeddings()
    with pytest.raises(ValueError, match="empty corpus"):
        embeddings.fit([])


def test_tfidf_embeddings_rejects_query_before_fit():
    embeddings = day32.TfidfEmbeddings()
    with pytest.raises(RuntimeError, match="must be fitted"):
        embeddings.embed_query("a question asked before fit() ever ran")


# ---------------------------------------------------------------------------
# 6. The monkeypatch gotcha this file's docstring calls out: patching the
#    module's cached GROQ_API_KEY attribute, not os.environ, is what
#    actually changes build_engine()'s behavior.
# ---------------------------------------------------------------------------
def test_offline_model_used_without_api_key(monkeypatch):
    monkeypatch.setattr(day32, "GROQ_API_KEY", None)
    engine = day32.build_engine()
    assert engine["model_name"] == "offline-retrieval-only"
    # The retriever itself is unaffected by the API key -- only which LLM
    # path answers with it is. A real question should still come back with
    # a real, non-empty source.
    answer = engine["chain"].invoke("What does CrossEncoderReranker do?")
    assert "day27_reranking" in answer


def test_monkeypatch_env_var_alone_does_not_change_already_imported_module(monkeypatch):
    """Demonstrates the gotcha itself, not just its fix: setting the
    environment variable after day32 was already imported leaves the
    module's cached GROQ_API_KEY untouched, because build_engine() reads
    the module attribute, never os.getenv(), at call time."""
    monkeypatch.setenv("GROQ_API_KEY", "fake-key-for-this-test-only")
    assert day32.GROQ_API_KEY != "fake-key-for-this-test-only"  # still whatever it was at import


# ---------------------------------------------------------------------------
# 7. Driving the real FastAPI app (Day 32) through a shared, module-scoped
#    TestClient fixture instead of a one-off client built inside __main__.
# ---------------------------------------------------------------------------
def test_health_endpoint(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "question, expected_source",
    [
        ("What does MultiQueryRetriever do?", "day28_multi_query_retrieval"),
        ("How does ParentDocumentRetriever keep context?", "day29_parent_document_retriever"),
        ("What happens when CRAG grading finds nothing relevant?", "day31_corrective_rag"),
    ],
)
def test_query_endpoint_returns_expected_source(api_client, question, expected_source):
    response = api_client.post("/query", json={"question": question})
    assert response.status_code == 200
    assert expected_source in response.json()["sources"]


def test_query_endpoint_rejects_empty_question(api_client):
    response = api_client.post("/query", json={"question": ""})
    assert response.status_code == 422  # FastAPI's own Field(min_length=1) validation


# ---------------------------------------------------------------------------
# Exercise: write one more parametrized test of your own. This one checks
# that EVERY entry in day32's KNOWLEDGE_BASE is actually findable by a
# question built straight from a keyword phrase in its own text -- a quick
# "did I accidentally break retrieval for one topic while adding another"
# regression guard, generated from the data instead of hand-copied per row.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, source",
    day32.KNOWLEDGE_BASE,
    ids=[source for _, source in day32.KNOWLEDGE_BASE],
)
def test_exercise_every_knowledge_base_entry_is_retrievable_by_its_own_wording(text, source):
    engine = day32.build_engine()
    # Ask with the note's own first sentence -- the easiest possible
    # question for a retriever indexing that exact text to get right.
    question = text.split(".")[0]
    retrieved = engine["retriever"].invoke(question)
    retrieved_sources = [d.metadata["source"] for d in retrieved]
    assert source in retrieved_sources, (
        f"{source}'s own knowledge-base text wasn't retrieved by a question "
        f"built directly from it -- {retrieved_sources!r} came back instead."
    )


if __name__ == "__main__":
    # Per this project's convention, the file is directly runnable too --
    # pytest.main() in-process, no subprocess, no shell-out.
    print("Day 33: running this file's test suite via pytest.main()...\n")
    exit_code = pytest.main([__file__, "-v"])
    print("\n" + "=" * 70)
    if exit_code == 0:
        print("All tests (including the parametrized exercise) passed.")
    else:
        print(f"pytest exited with code {exit_code} -- see failures above.")
    print("=" * 70)
    raise SystemExit(exit_code)
