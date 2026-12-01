"""
Day 20: Callbacks and Observability -- a custom BaseCallbackHandler that
traces LLM calls, tool calls, and chain execution.

Every day since Day 9 has called ``.invoke()`` on a chain, a tool, or an
agent and only ever looked at the *return value*. That throws away
everything about *how* the answer was produced: how long each step took,
how many tokens the model used, which tool ran, and whether anything
raised partway through. Today's topic is LangChain's callback system --
the hook mechanism that fires a structured event (``on_llm_start``,
``on_llm_end``, ``on_tool_start``, ``on_tool_end``, ``on_chain_start``,
``on_chain_end``, and their ``*_error`` counterparts) at every one of
those moments, for every ``Runnable`` -- a prompt, a chat model, a
``@tool``, an LCEL chain, or a LangGraph graph -- without changing a
single line of the chain itself.

Why it matters: this is *exactly* the mechanism a hosted tracing product
like LangSmith (mentioned later in this project's own roadmap, under
"observability") is built on -- it subscribes a callback handler to every
run the same way this file does. Understanding callbacks means an
agent's execution can be traced, its latency budgeted, and its token
spend tracked with nothing more than langchain-core -- no SaaS account,
no extra service -- which also makes it the right tool for a cheap,
self-hosted debug log in front of a real tracing backend later.

Two ways to attach a handler, both used below:
  * per-call, via ``config={"callbacks": [handler]}`` passed to
    ``.invoke()`` -- scoped to that one call and everything nested
    inside it (a chain's model and tool calls all inherit it);
  * constructor-time, via ``callbacks=[handler]`` on the component
    itself -- scoped to every call that component ever makes.

Each event carries a ``run_id`` (unique per step) and a
``parent_run_id`` (the step that triggered it), which is exactly enough
to reconstruct the execution tree a trace viewer draws -- so
``TracingCallbackHandler`` below rebuilds that tree from nothing but
those two IDs, the same data LangSmith's own UI starts from.

Offline-first, like every day since Day 9: with ``GROQ_API_KEY`` set,
Demo 1 traces a real ``ChatGroq`` call and reports its real
``token_usage``. Without one (this environment, verified today), it
traces ``langchain_core.language_models.fake_chat_models.FakeListChatModel``
instead -- a deterministic, network-free chat model built into
langchain-core for exactly this purpose -- and the handler fires the
identical sequence of callback events either way, because the callback
system doesn't know or care which chat model produced them. Demo 2
needs no LLM at all: it traces two ``@tool``-decorated functions
directly, including a deliberate ``ZeroDivisionError`` to exercise
``on_tool_error``.
"""

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from dotenv import load_dotenv

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import LLMResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# 1. One record per run_id the handler hears about
# ---------------------------------------------------------------------------
@dataclass
class RunRecord:
    run_id: str
    parent_run_id: Optional[str]
    kind: str  # "llm" | "tool" | "chain"
    name: str
    start: float
    end: Optional[float] = None
    input_repr: str = ""
    output_repr: str = ""
    error: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None

    @property
    def latency_ms(self) -> Optional[float]:
        if self.end is None:
            return None
        return (self.end - self.start) * 1000


# ---------------------------------------------------------------------------
# 2. The callback handler: collects a flat dict of RunRecords, keyed by
#    run_id, with parent_run_id links -- enough to rebuild the tree.
# ---------------------------------------------------------------------------
class TracingCallbackHandler(BaseCallbackHandler):
    """Traces every LLM / tool / chain run LangChain fires callbacks for.

    Subclassing BaseCallbackHandler and overriding only the events you
    care about is the standard pattern -- the base class no-ops every
    event you don't override, so a handler can start small.
    """

    def __init__(self) -> None:
        self.records: Dict[str, RunRecord] = {}
        self.order: List[str] = []
        self.errors: List[RunRecord] = []

    # --- LLM / chat-model events ------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kwargs):
        serialized = serialized or {}
        n_messages = sum(len(turn) for turn in messages)
        self._start(run_id, parent_run_id, "llm", serialized.get("name") or "chat_model",
                    input_repr=f"{n_messages} message(s)")

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, **kwargs):
        serialized = serialized or {}
        self._start(run_id, parent_run_id, "llm", serialized.get("name") or "llm",
                    input_repr=f"{len(prompts)} prompt(s)")

    def on_llm_end(self, response: LLMResult, *, run_id, parent_run_id=None, **kwargs):
        rec = self._end(run_id, output_repr=self._summarize_generations(response))
        usage = (response.llm_output or {}).get("token_usage") if response.llm_output else None
        if usage:
            rec.prompt_tokens = usage.get("prompt_tokens")
            rec.completion_tokens = usage.get("completion_tokens")

    def on_llm_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self._error(run_id, error)

    # --- tool events ----------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, inputs=None, **kwargs):
        serialized = serialized or {}
        self._start(run_id, parent_run_id, "tool", serialized.get("name") or "tool", input_repr=input_str)

    def on_tool_end(self, output, *, run_id, parent_run_id=None, **kwargs):
        self._end(run_id, output_repr=str(output)[:200])

    def on_tool_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self._error(run_id, error)

    # --- chain events (every LCEL step is a "chain" for this purpose) --
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs):
        serialized = serialized or {}
        name = serialized.get("name")
        if not name:
            ident = serialized.get("id") or ["chain"]
            name = ident[-1]
        self._start(run_id, parent_run_id, "chain", name, input_repr=str(inputs)[:200])

    def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kwargs):
        self._end(run_id, output_repr=str(outputs)[:200])

    def on_chain_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self._error(run_id, error)

    # --- bookkeeping helpers --------------------------------------------
    def _start(self, run_id, parent_run_id, kind, name, input_repr=""):
        rid = str(run_id)
        self.records[rid] = RunRecord(
            run_id=rid,
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            kind=kind,
            name=name,
            start=time.perf_counter(),
            input_repr=input_repr,
        )
        self.order.append(rid)

    def _end(self, run_id, output_repr="") -> RunRecord:
        rid = str(run_id)
        rec = self.records.get(rid)
        if rec is None:
            # A run this handler never saw start (can happen for a step
            # nested inside a component that only forwards *some*
            # callbacks). Rebuild a minimal record instead of crashing --
            # a tracing handler must never break the run it's observing.
            rec = RunRecord(run_id=rid, parent_run_id=None, kind="unknown", name="?", start=time.perf_counter())
            self.records[rid] = rec
            self.order.append(rid)
        rec.end = time.perf_counter()
        rec.output_repr = output_repr
        return rec

    def _error(self, run_id, error) -> None:
        rec = self._end(run_id, output_repr="")
        rec.error = f"{type(error).__name__}: {error}"
        self.errors.append(rec)

    @staticmethod
    def _summarize_generations(response: LLMResult) -> str:
        pieces = []
        for generation_list in response.generations:
            for generation in generation_list:
                text = getattr(generation, "text", None)
                if not text and getattr(generation, "message", None) is not None:
                    text = str(generation.message.content)
                pieces.append((text or "")[:80])
        return " | ".join(pieces)

    # --- reporting -------------------------------------------------------
    def _depth(self, rec: RunRecord) -> int:
        depth = 0
        parent = rec.parent_run_id
        seen = set()
        while parent and parent in self.records and parent not in seen:
            seen.add(parent)
            depth += 1
            parent = self.records[parent].parent_run_id
        return depth

    def print_summary(self) -> None:
        print(f"\n{' RUN TRACE ':-^72}")
        for rid in self.order:
            rec = self.records[rid]
            indent = "  " * self._depth(rec)
            status = "ERROR" if rec.error else "ok"
            latency = f"{rec.latency_ms:.1f}ms" if rec.latency_ms is not None else "pending"
            print(f"{indent}[{rec.kind:5s}] {rec.name:<24s} {latency:>10s}  {status}")
            if rec.error:
                print(f"{indent}   -> {rec.error}")
        finished = [r for r in self.records.values() if r.latency_ms is not None]
        total_latency = sum(r.latency_ms for r in finished)
        token_recs = [r for r in self.records.values() if r.prompt_tokens is not None]
        print(f"{'':-^72}")
        print(f"Total runs: {len(self.records)}   Errors: {len(self.errors)}   "
              f"Wall time traced: {total_latency:.1f}ms")
        if token_recs:
            total_prompt = sum(r.prompt_tokens for r in token_recs)
            total_completion = sum(r.completion_tokens or 0 for r in token_recs)
            print(f"Tokens -- prompt: {total_prompt}  completion: {total_completion}")
        else:
            print("Tokens -- not reported by this run (expected offline: FakeListChatModel "
                  "doesn't meter tokens; a live ChatGroq call reports real usage here instead)")


# ---------------------------------------------------------------------------
# 3. Two @tool functions to trace directly (same decorator as Day 9)
# ---------------------------------------------------------------------------
@tool
def word_count(text: str) -> int:
    """Count the whitespace-separated words in text."""
    return len(text.split())


@tool
def divide(a: float, b: float) -> float:
    """Divide a by b.

    Deliberately raises ZeroDivisionError when b is 0, so the handler's
    on_tool_error path has a real error to catch instead of a simulated
    one.
    """
    return a / b


# ---------------------------------------------------------------------------
# 4. The chat model: live ChatGroq when a key is configured, otherwise a
#    deterministic FakeListChatModel so the callback events still fire.
# ---------------------------------------------------------------------------
def _build_llm():
    if GROQ_API_KEY:
        from langchain_groq import ChatGroq

        return ChatGroq(model="llama-3.1-8b-instant", temperature=0), "ChatGroq (live)"
    fake = FakeListChatModel(
        responses=[
            "Callbacks fire for every LLM call, tool call, and chain step, "
            "and carry a run_id/parent_run_id pair that reconstructs the "
            "full execution tree -- the same data a tracing UI renders.",
        ]
    )
    return fake, "FakeListChatModel (offline demo -- set GROQ_API_KEY for a live model + real token counts)"


# ---------------------------------------------------------------------------
# 5. Demo 1: trace an LCEL chain end to end
# ---------------------------------------------------------------------------
def demo_chain_tracing(handler: TracingCallbackHandler) -> str:
    llm, label = _build_llm()
    print(f"\n=== Demo 1: tracing an LCEL chain ({label}) ===")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Answer in one short sentence."),
            ("human", "{question}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke(
        {"question": "What do LangChain callbacks let you observe?"},
        config={"callbacks": [handler], "run_name": "qa_chain"},
    )
    print("Answer:", answer)
    return answer


# ---------------------------------------------------------------------------
# 6. Demo 2: trace direct tool calls, including a deliberate error
# ---------------------------------------------------------------------------
def demo_tool_tracing(handler: TracingCallbackHandler) -> None:
    print("\n=== Demo 2: tracing tool calls (including a forced error) ===")

    count = word_count.invoke({"text": "trace every tool call with callbacks"}, config={"callbacks": [handler]})
    print("word_count ->", count)

    quotient = divide.invoke({"a": 10, "b": 2}, config={"callbacks": [handler]})
    print("divide(10, 2) ->", quotient)

    try:
        divide.invoke({"a": 10, "b": 0}, config={"callbacks": [handler]})
    except ZeroDivisionError as exc:
        print("divide(10, 0) raised as expected, and on_tool_error recorded it:", exc)


# ---------------------------------------------------------------------------
# 7. Exercise: enforce a latency budget from the trace, the way a real
#    on_llm_end/on_tool_end hook would page someone or log a warning,
#    instead of a human eyeballing a dashboard after the fact.
# ---------------------------------------------------------------------------
def exercise_latency_budget(handler: TracingCallbackHandler, budget_ms: float = 2000.0) -> List[RunRecord]:
    slow = [r for r in handler.records.values() if r.latency_ms and r.latency_ms > budget_ms]
    if slow:
        print(f"\n{len(slow)} run(s) exceeded the {budget_ms:.0f}ms budget:")
        for rec in slow:
            print(f"  {rec.kind} {rec.name}: {rec.latency_ms:.1f}ms")
    else:
        print(f"\nAll {len(handler.records)} traced run(s) stayed within the {budget_ms:.0f}ms budget.")
    return slow


def main() -> None:
    handler = TracingCallbackHandler()

    demo_chain_tracing(handler)
    demo_tool_tracing(handler)

    handler.print_summary()
    exercise_latency_budget(handler)

    assert len(handler.errors) == 1, "expected exactly the forced divide-by-zero to be recorded as an error"
    assert handler.errors[0].kind == "tool" and handler.errors[0].name == "divide"
    assert any(r.kind == "llm" for r in handler.records.values()), "expected at least one traced LLM run"
    print("\nAll assertions passed: one tool error traced, at least one LLM run traced.")


if __name__ == "__main__":
    main()
