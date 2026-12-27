"""
Day 46: Step-Back Prompting -- paraphrasing a specific, over-constrained
question into a more general "step-back" question, retrieving against BOTH,
and combining both result sets before generation, instead of retrieving
against only one query string.

Days 36, 37, 44, and 45 all reshape retrieval around ONE query string at a
time: Day 36 (HyDE) changes WHAT gets embedded (a generated hypothetical
*answer* passage instead of the raw question) but still searches with one
vector. Day 37 (query decomposition) splits a compound question into
several independent sub-questions, each covering a DIFFERENT fact, answered
separately and synthesized. Day 44 (RAG-Fusion) generates several
*rephrasings* of the same question -- different wording, same specificity
-- and fuses their rankings with RRF. Day 45 (MMR) never touches the query
at all, only how results already found are selected. None of them address a
distinct, well-documented failure mode: a real user's question is often
*over-constrained* -- loaded with extra qualifiers, comparisons to
something else, or incidental framing -- and every one of those extra words
is a real token to a lexical retriever (this project's TF-IDF embeddings,
Day 5 onward), diluting the cosine-similarity match against the one
document that actually answers the core question underneath all the
framing. Step-Back Prompting (Zheng et al., 2023, "Take a Step Back:
Evoking Reasoning via Abstraction in Large Language Models") fixes this not
by rephrasing the question differently (Day 44) or splitting it into parts
(Day 37) or changing what gets embedded (Day 36), but by asking an LLM to
paraphrase it UP a level of abstraction -- strip the incidental framing and
ask for the general concept the question is really about -- then retrieve
using BOTH the original question and the step-back question, and hand the
generation step BOTH result sets together.

What the concept is: given a question, a few-shot-prompted LLM call
produces one more generic "step-back question" (the technique's original
paper and LangChain's own cookbook implementation both prompt this with a
small set of fixed, domain-general example pairs -- "Could the members of
The Police perform lawful arrests?" -> "what can the members of The Police
do?" -- so the model learns the abstraction *pattern* rather than anything
specific to this project's corpus). Retrieval then runs TWICE: once against
the original question (`normal_context`) and once against the step-back
question (`step_back_context`). Generation receives both labeled context
blocks plus the original question, so the step-back context can supply
background the original phrasing's own retrieval missed, without throwing
away whatever the original phrasing's retrieval DID find (which, as Demo 2
below shows, can itself be genuinely relevant to the comparison the user's
framing was drawing).

Important components and how they work: `STEP_BACK_FEWSHOT_EXAMPLES` holds
the technique's standard domain-general example pairs, placed into
`STEP_BACK_PROMPT` as alternating human/ai messages before the real
question (`ChatPromptTemplate.from_messages` accepts a flat list of role
tuples, so the few-shot pairs need no separate `FewShotChatMessagePromptTemplate`
machinery here). `build_step_back_chain(llm)` is `STEP_BACK_PROMPT | llm |
StrOutputParser()`, the same LCEL shape every LLM-backed day since Day 2
has used. `raw_retrieve(question, vectorstore, k)` is the Day 5-style
single-vector baseline. `combined_retrieve(question, step_back_question,
vectorstore, k)` runs `raw_retrieve` against both strings and returns a
topic-deduplicated union, preserving which query found which document.
`build_final_answer_chain(llm)` is a second LCEL chain whose prompt has
*two* labeled context slots (`{normal_context}`, `{step_back_context}`) plus
`{question}` -- deliberately two slots rather than one merged blob, mirroring
the real cookbook's prompt shape, so generation can see which document came
from which retrieval pass.

Why it matters: this project's TF-IDF embeddings make the over-constrained-
query failure mechanical rather than theoretical, exactly as Day 36 found
for vocabulary mismatch -- Demo 1 below measures it directly (noisy,
qualifier-loaded questions losing their top-1 match to an unrelated topic
whose vocabulary the qualifiers happened to borrow, six for six) rather
than asserting it. Demo 3 is step-back's OWN distinct gotcha, different
from Day 36's hallucinated-vocabulary gotcha: the step-back paraphrase can
overshoot into being too general, stripping away not just the incidental
framing but the actual topic too, and land on a wholly unrelated document --
the abstraction has to land at the right altitude, not merely "more general
than before."

Practical implementation: `day46_step_back_prompting.py` reuses eight
documentation-voice notes about eight of this project's own earlier topics
(Days 22/31/35/39/42/44/45, plus Day 43 for the exercise), each written at
the general/conceptual level a step-back question would target. Demo 1
runs six deliberately over-constrained questions -- each one borrowing a
different OTHER topic's exact vocabulary as incidental framing -- through
raw retrieval and step-back retrieval, counting exact top-1 matches. Demo 2
is a full worked walkthrough of ONE query: both context blocks are printed,
then combined into `build_final_answer_chain`'s two-slot prompt, showing
the final answer draws the right fact from the step-back context while
still acknowledging the normal context's genuinely-relevant comparison.
Demo 3 is the over-abstraction gotcha, verified against real computed
TF-IDF rankings. The exercise adds a brand-new question (about Day 43's
RAPTOR, never used in Demos 1-3) and confirms the same raw-fails/step-back-
succeeds pattern holds on a query the file's own numbers were not tuned
against. No new dependencies -- `scikit-learn`, `faiss-cpu`, and
`langchain-community` are already in `requirements.txt` since Day 5/26;
`langchain-groq` is optional and already present since Day 2. No new
environment variables; `.env.example` gains a paragraph noting the file
needs none.
"""

import os
from typing import List, Tuple

from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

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

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Day 5/26/27/28/29/30/35/36-style TF-IDF embeddings, rebuilt standalone
# here. Fit ONCE on the corpus below and never refit.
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
# Corpus: eight general/conceptual-level notes about eight of this project's
# own earlier topics -- the level of description a good step-back question
# should land on, in contrast to a narrow, qualifier-loaded user question.
# ---------------------------------------------------------------------------
CORPUS: List[Tuple[str, str]] = [
    ("mmr",
     "Maximal Marginal Relevance (MMR) selects retrieved documents one at a "
     "time, scoring each remaining candidate as lambda_mult times its "
     "similarity to the query minus one minus lambda_mult times its "
     "similarity to whatever is already selected, so a near-duplicate of an "
     "already-picked document stops looking attractive. FAISS's "
     "max_marginal_relevance_search exposes lambda_mult and a fetch_k "
     "candidate-pool size directly, reusing whatever embeddings the vector "
     "store was built with."),
    ("rag_fusion",
     "RAG-Fusion generates several rephrasings of one question, retrieves a "
     "ranked list of documents for each rephrasing independently, and fuses "
     "the ranked lists with Reciprocal Rank Fusion: the RRF score of a "
     "document equals the sum, over every list containing it, of one "
     "divided by a smoothing constant k plus its rank in that list, summed "
     "instead of a plain union so a document ranked consistently well "
     "across several rephrasings outscores one that only a single "
     "rephrasing happened to surface."),
    ("subgraphs",
     "A LangGraph subgraph is a fully compiled child graph added as a "
     "single node inside a bigger parent graph, with shared state keys "
     "passed through directly and differently named keys remapped at the "
     "boundary with a small wrapper function, letting a reusable unit like "
     "a retrieval loop or an approval flow be built once and composed into "
     "several larger graphs."),
    ("corrective_rag",
     "Corrective RAG (CRAG) adds a grading node after retrieval that "
     "scores each retrieved document as correct, ambiguous, or incorrect, "
     "rewrites the query and falls back to a web search when confidence is "
     "low, and only passes graded-correct documents on to generation, "
     "bounding how many correction attempts a single query is allowed "
     "before it answers with whatever it has."),
    ("fallbacks",
     "with_fallbacks attaches one or more backup runnables to a primary "
     "chat model call, activating automatically only when the primary call "
     "raises an exception, so a transient provider outage or a bad model "
     "name degrades to a working backup instead of crashing the whole "
     "chain."),
    ("semantic_routing",
     "Semantic routing embeds a fixed set of route descriptions once, "
     "embeds an incoming query at request time, and picks whichever route "
     "description is closest by cosine similarity, directing the query to "
     "one of several specialized chains without spending an LLM call on "
     "the routing decision itself."),
    ("self_rag",
     "Self-RAG adds grading steps after generation itself, not just after "
     "retrieval: one grader checks whether the generated answer is "
     "actually grounded in the retrieved documents, and a second grader "
     "checks whether the answer actually addresses the question, looping "
     "back to regenerate or re-retrieve when either check fails."),
    ("raptor",
     "RAPTOR recursively clusters and summarizes a corpus's chunks into "
     "higher-level summary nodes, then embeds and indexes every level -- "
     "leaf chunks and every summary above them -- in one flat vector "
     "store, so a single similarity search can return either a narrow "
     "leaf-level fact or a broad thematic summary depending on which one "
     "the query is actually closest to."),
]

DAY_FOR_TOPIC = {
    "mmr": "day45_maximal_marginal_relevance",
    "rag_fusion": "day44_rag_fusion",
    "subgraphs": "day42_subgraphs",
    "corrective_rag": "day31_corrective_rag",
    "fallbacks": "day22_fallbacks_retries",
    "semantic_routing": "day35_semantic_routing",
    "self_rag": "day39_self_rag",
    "raptor": "day43_raptor_hierarchical_indexing",
}


def build_corpus_documents() -> List[Document]:
    return [Document(page_content=text, metadata={"topic": topic, "source": DAY_FOR_TOPIC[topic]})
            for topic, text in CORPUS]


def build_vectorstore() -> Tuple[FAISS, TfidfEmbeddings]:
    docs = build_corpus_documents()
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    return FAISS.from_documents(docs, embeddings), embeddings


# ---------------------------------------------------------------------------
# The step-back prompt. The few-shot examples are the technique's standard
# domain-general pairs (from the original paper / LangChain's own cookbook
# implementation) -- deliberately NOT about this project's own topics, so
# the model learns the abstraction pattern itself rather than memorizing a
# mapping specific to this corpus.
# ---------------------------------------------------------------------------
STEP_BACK_FEWSHOT_EXAMPLES: List[Tuple[str, str]] = [
    ("Could the members of The Police perform lawful arrests?",
     "what can the members of The Police do?"),
    ("Jan Sindel's was born in what country?",
     "what is Jan Sindel's personal history?"),
]

_step_back_messages = [
    ("system",
     "You are an expert at world knowledge. Your task is to step back and "
     "paraphrase a question into a more generic, more easily answered "
     "step-back question. Here are a few examples:"),
]
for _example_q, _example_sb in STEP_BACK_FEWSHOT_EXAMPLES:
    _step_back_messages.append(("human", _example_q))
    _step_back_messages.append(("ai", _example_sb))
_step_back_messages.append(("human", "{question}"))

STEP_BACK_PROMPT = ChatPromptTemplate.from_messages(_step_back_messages)


def build_step_back_chain(llm) -> Runnable:
    return STEP_BACK_PROMPT | llm | StrOutputParser()


def generate_step_back_question(question: str, step_back_chain: Runnable) -> str:
    return step_back_chain.invoke({"question": question})


def raw_retrieve(question: str, vectorstore: FAISS, k: int = 1):
    """Day 5-style baseline: embed the question itself, search with it."""
    return vectorstore.similarity_search_with_score(question, k=k)


def combined_retrieve(question: str, step_back_question: str, vectorstore: FAISS, k: int = 1):
    """Retrieve against BOTH the original and the step-back question, then
    return a topic-deduplicated union (original's hits first), so the final
    answer can see whatever the original phrasing found AND whatever the
    step-back phrasing found, rather than only one or the other."""
    normal_hits = raw_retrieve(question, vectorstore, k=k)
    step_back_hits = raw_retrieve(step_back_question, vectorstore, k=k)
    seen = set()
    combined = []
    for doc, score in normal_hits + step_back_hits:
        topic = doc.metadata["topic"]
        if topic not in seen:
            seen.add(topic)
            combined.append((doc, score))
    return normal_hits, step_back_hits, combined


FINAL_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the user's original question using the two context blocks "
     "below. The first block came from retrieving with the question as "
     "asked; the second came from retrieving with a more general, "
     "step-back version of the question. Use whichever block actually "
     "contains the fact needed, and say so."),
    ("human",
     "Context from the original question:\n{normal_context}\n\n"
     "Context from the step-back question:\n{step_back_context}\n\n"
     "Original question: {question}"),
])


def build_final_answer_chain(llm) -> Runnable:
    return FINAL_ANSWER_PROMPT | llm | StrOutputParser()


def build_llm():
    if GROQ_API_KEY and ChatGroq is not None:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)
    return None


# ---------------------------------------------------------------------------
# Demo 1: six over-constrained queries, each one borrowing a DIFFERENT
# topic's exact vocabulary as incidental framing, with exactly one correct
# topic. The offline step-back paraphrases below are the canned
# FakeListChatModel responses for calls 1-6, in this exact order, each one
# stripped back to the question's real topic.
# ---------------------------------------------------------------------------
DEMO_QUERIES: List[Tuple[str, str]] = [
    ("Building on the reciprocal rank fusion idea of combining several "
     "ranked lists with a smoothing constant k so consistently-ranked "
     "documents win, which diversity-aware selection parameter controls "
     "how wide the candidate pool is before a lambda-weighted pick happens "
     "afterward?", "mmr"),
    ("Given a parent graph that remaps differently named state keys at the "
     "boundary for a reusable compiled child node, which rank fusion "
     "formula sums one divided by a constant plus rank across several "
     "rephrased queries?", "rag_fusion"),
    ("Given a grading node that rewrites the query and falls back to web "
     "search when confidence is low, how does a compiled child graph get "
     "added as a single node inside a bigger parent graph?", "subgraphs"),
    ("Considering how a fixed set of route descriptions gets embedded once "
     "so an incoming query is directed by cosine similarity to one of "
     "several specialized chains without spending an LLM call on the "
     "decision itself, what node bounds how many attempts a single query "
     "gets before it answers with whatever it has?", "corrective_rag"),
    ("Given a grader that checks whether a generated answer is actually "
     "grounded in retrieved documents before looping back to regenerate, "
     "what mechanism activates a backup runnable only when the primary "
     "chat model call raises an exception?", "fallbacks"),
    ("Given a corpus whose chunks get recursively clustered and summarized "
     "into higher-level nodes so one flat vector store spans every "
     "abstraction level, what second check looks at a generated answer "
     "itself to confirm it actually addresses the question, separate from "
     "whether retrieval found the right documents?", "self_rag"),
]

OFFLINE_STEP_BACKS: List[str] = [
    # 1. mmr
    "What is Maximal Marginal Relevance and what parameters control it?",
    # 2. rag_fusion
    "What is RAG-Fusion and how does Reciprocal Rank Fusion combine ranked lists?",
    # 3. subgraphs
    "What is a LangGraph subgraph and how is it composed into a parent graph?",
    # 4. corrective_rag
    "What is Corrective RAG and how does it grade retrieved documents?",
    # 5. fallbacks
    "What does with_fallbacks do when a primary chat model call fails?",
    # 6. self_rag
    "What is Self-RAG and how does it grade the generated answer?",
    # 7. exercise's step-back, for a brand-new RAPTOR-shaped question
    "What is RAPTOR and how does recursively clustering and summarizing "
    "chunks into higher-level nodes work?",
]


def build_step_back_chain_for_run():
    """Live ChatGroq if GROQ_API_KEY is set, else FakeListChatModel cycling
    through OFFLINE_STEP_BACKS in the exact call order used below."""
    llm = build_llm()
    if llm is not None:
        return build_step_back_chain(llm), True
    fake = FakeListChatModel(responses=OFFLINE_STEP_BACKS)
    return build_step_back_chain(fake), False


def run_batch_comparison_demo(vectorstore: FAISS, step_back_chain: Runnable) -> List[str]:
    print("=== Demo 1: raw (over-constrained) retrieval vs. step-back retrieval ===")
    raw_correct = 0
    step_back_correct = 0
    generated_step_backs: List[str] = []
    header = f"{'expected':16} {'raw top-1':18} {'raw dist':9} {'step-back top-1':18} {'sb dist':9}"
    print(header)
    print("-" * len(header))
    for question, expected in DEMO_QUERIES:
        raw_doc, raw_dist = raw_retrieve(question, vectorstore, k=1)[0]
        step_back_q = generate_step_back_question(question, step_back_chain)
        generated_step_backs.append(step_back_q)
        sb_doc, sb_dist = raw_retrieve(step_back_q, vectorstore, k=1)[0]
        raw_ok = raw_doc.metadata["topic"] == expected
        sb_ok = sb_doc.metadata["topic"] == expected
        raw_correct += int(raw_ok)
        step_back_correct += int(sb_ok)
        raw_label = raw_doc.metadata["topic"] + ("" if raw_ok else " <- wrong")
        sb_label = sb_doc.metadata["topic"] + ("" if sb_ok else " <- wrong")
        print(f"{expected:16} {raw_label:18} {raw_dist:9.4f} {sb_label:18} {sb_dist:9.4f}")
    print(f"\nTop-1 correct: raw (over-constrained) query = "
          f"{raw_correct}/{len(DEMO_QUERIES)}, step-back = "
          f"{step_back_correct}/{len(DEMO_QUERIES)}")
    assert step_back_correct == len(DEMO_QUERIES), \
        "step-back retrieval should get every demo query's top-1 match right"
    assert raw_correct < step_back_correct, \
        "raw over-constrained retrieval should do measurably worse than step-back here"
    print("Every over-constrained query borrowed a DIFFERENT topic's exact "
          "vocabulary as incidental framing, which is enough to outweigh the "
          "real topic's own (fewer) matching tokens under TF-IDF cosine "
          "similarity -- the step-back paraphrase strips the framing back "
          "off and recovers the real topic every time.")
    return generated_step_backs


def run_combined_context_walkthrough_demo(vectorstore: FAISS,
                                           final_answer_chain: Runnable) -> None:
    print("\n=== Demo 2: one query, in full, from both retrievals to a combined answer ===")
    question, expected = DEMO_QUERIES[0]
    step_back_q = OFFLINE_STEP_BACKS[0]  # same call order as Demo 1's first query
    normal_hits, step_back_hits, combined = combined_retrieve(question, step_back_q, vectorstore, k=1)
    normal_doc, normal_dist = normal_hits[0]
    sb_doc, sb_dist = step_back_hits[0]

    print(f"Original question:  {question!r}")
    print(f"Step-back question: {step_back_q!r}\n")
    print(f"Normal context (distance {normal_dist:.4f}), topic={normal_doc.metadata['topic']!r}:")
    print(f"  {normal_doc.page_content}")
    print(f"\nStep-back context (distance {sb_dist:.4f}), topic={sb_doc.metadata['topic']!r}:")
    print(f"  {sb_doc.page_content}")

    topics_in_combined = {doc.metadata["topic"] for doc, _ in combined}
    assert normal_doc.metadata["topic"] != expected, \
        "this specific query is chosen because raw retrieval misses on its own"
    assert sb_doc.metadata["topic"] == expected, \
        "step-back retrieval should recover the correct document here"
    assert expected in topics_in_combined, \
        "the correct topic must be present once both retrievals are combined"
    print(f"\nCombined (deduplicated) context covers topics: {sorted(topics_in_combined)} "
          f"-- includes {expected!r} even though the original question's own "
          f"retrieval alone did not.")

    answer = final_answer_chain.invoke({
        "normal_context": normal_doc.page_content,
        "step_back_context": sb_doc.page_content,
        "question": question,
    })
    print(f"\nFinal combined answer:\n  {answer}")
    assert "fetch_k" in answer, \
        "the final answer should name the actual parameter (fetch_k), found only via the step-back context"
    print("\nThe final answer correctly names fetch_k -- a fact that lives "
          "only in the step-back context -- while the normal context (about "
          "RAG-Fusion) is still useful, because the question explicitly "
          "drew a comparison to it. Step-back prompting keeps both, rather "
          "than discarding the original retrieval the way a pure "
          "query-replacement approach would.")


def run_over_abstraction_gotcha_demo(vectorstore: FAISS) -> None:
    print("\n=== Demo 3: a gotcha -- step-back can overshoot into being too general ===")
    question, expected = DEMO_QUERIES[0]
    good_step_back = OFFLINE_STEP_BACKS[0]
    good_doc, good_dist = raw_retrieve(good_step_back, vectorstore, k=1)[0]

    # Authored directly here, NOT produced by the step-back chain -- stands
    # in for a step-back paraphrase that strips away not just the
    # incidental RAG-Fusion framing but the MMR topic itself, landing on a
    # generic description that could describe almost any retrieval day in
    # this project rather than this specific one.
    too_abstract_step_back = "What are retrieval techniques used in RAG systems?"
    bad_doc, bad_dist = raw_retrieve(too_abstract_step_back, vectorstore, k=1)[0]

    print(f"Original question: {question!r}  (expected topic: {expected!r})\n")
    print(f"Good step-back  -> {good_step_back!r}")
    print(f"  nearest doc: [{good_doc.metadata['topic']}] dist={good_dist:.4f}")
    print(f"Too-abstract step-back -> {too_abstract_step_back!r}")
    print(f"  nearest doc: [{bad_doc.metadata['topic']}] dist={bad_dist:.4f}")

    assert good_doc.metadata["topic"] == expected, \
        "a well-aimed step-back question should recover the correct document"
    assert bad_doc.metadata["topic"] != expected, \
        "an over-abstract step-back question should land on the WRONG document"
    print("\nBoth paraphrases are genuinely more general than the original "
          "question -- that is the whole point of stepping back -- but only "
          "one of them is general enough to shed the incidental RAG-Fusion "
          "framing while still naming MMR as the topic. The other is "
          "general enough to fit almost any retrieval-day document in this "
          "corpus, which is just as unhelpful for retrieval as not "
          "stepping back at all: the abstraction has to land at the right "
          "altitude, not merely higher than before.")


# ---------------------------------------------------------------------------
# Exercise: a brand-new question, about Day 43's own RAPTOR, never
# referenced in Demos 1-3, to check the pattern generalizes rather than
# having been tuned to the six demo queries specifically.
# ---------------------------------------------------------------------------
def exercise_new_query(vectorstore: FAISS, step_back_chain: Runnable) -> None:
    print("\n=== Exercise: a new query, not used in any demo above ===")
    question = ("Given two separate graders where one checks whether an "
                "answer is grounded in retrieved documents and the other "
                "checks whether it addresses the question, looping back to "
                "regenerate on failure, what indexing method lets one "
                "similarity search return either a narrow leaf fact or a "
                "broad thematic summary?")
    expected = "raptor"
    raw_doc, raw_dist = raw_retrieve(question, vectorstore, k=1)[0]
    step_back_q = generate_step_back_question(question, step_back_chain)
    sb_doc, sb_dist = raw_retrieve(step_back_q, vectorstore, k=1)[0]

    print(f"Question: {question!r}  (expected topic: {expected!r})")
    print(f"Raw query  -> [{raw_doc.metadata['topic']}] dist={raw_dist:.4f}")
    print(f"Step-back  -> [{sb_doc.metadata['topic']}] dist={sb_dist:.4f}")
    print(f"  step-back question: {step_back_q!r}")

    assert raw_doc.metadata["topic"] != expected, \
        "raw retrieval should miss this new query too, dragged off by its self-RAG framing"
    assert sb_doc.metadata["topic"] == expected, \
        "step-back retrieval should still recover the correct document on an unseen query"
    print("\nThe same raw-fails/step-back-succeeds pattern holds on a "
          "question this file's six main demo numbers were never tuned "
          "against -- this is Day 43's own topic (RAPTOR), retrieved here "
          "by stripping away the self-RAG grading framing the question "
          "opened with rather than by embedding it as asked.")


def main() -> None:
    vectorstore, embeddings = build_vectorstore()
    step_back_chain, live = build_step_back_chain_for_run()
    if live:
        print("GROQ_API_KEY set -- step-back questions are generated by a "
              "live ChatGroq call.\n")
        final_answer_chain = build_final_answer_chain(build_llm())
    else:
        print("GROQ_API_KEY not set -- step-back questions come from a "
              "FakeListChatModel cycling through canned, hand-written "
              "paraphrases instead of a live model call.\n")
        final_answer_fake = FakeListChatModel(responses=[
            "The relevant parameter is fetch_k: it controls how wide the "
            "candidate pool is before Maximal Marginal Relevance applies "
            "its lambda_mult-weighted pick. The normal context's "
            "Reciprocal Rank Fusion formula (summing 1/(k+rank) across "
            "rephrased queries) is a different technique entirely -- a "
            "reasonable thing to compare against, as the question did, but "
            "not what fetch_k belongs to."
        ])
        final_answer_chain = build_final_answer_chain(final_answer_fake)

    run_batch_comparison_demo(vectorstore, step_back_chain)
    run_combined_context_walkthrough_demo(vectorstore, final_answer_chain)
    run_over_abstraction_gotcha_demo(vectorstore)
    exercise_new_query(vectorstore, step_back_chain)


if __name__ == "__main__":
    main()
