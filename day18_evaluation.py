"""
Day 18: Evaluation -- scoring a RAG pipeline instead of eyeballing it.

Days 5/6/8/11 all built retrieval pipelines (TF-IDF + FAISS) and judged them by
reading printed output and deciding "that looks right." That doesn't scale and
isn't repeatable -- the next person (or CI run) can't tell if a change made
retrieval better or worse without re-reading transcripts by eye. Today's topic
is building an actual **evaluation harness**: a small, labeled eval set plus
real metrics, so retrieval quality and answer groundedness are numbers that can
be tracked across changes, not impressions.

Two separate things are evaluated today, because they fail independently:

1. Retrieval quality -- did the right documents come back at all?
   - Precision@k: of the k documents retrieved, what fraction are relevant?
   - Recall@k:    of all relevant documents that exist, what fraction were
                  retrieved in the top k?
   - MRR (Mean Reciprocal Rank): how high up the ranked list was the FIRST
     relevant document? (1.0 if it's rank 1, 0.5 if rank 2, 0 if it never
     appears at all.)

2. Answer groundedness -- even if retrieval was perfect, did the generated
   answer actually stick to what was retrieved, or did the model add claims
   the context never supported (a hallucination)? This is scored two ways:
   - A deterministic, offline **lexical-overlap** scorer (content-word overlap
     between the answer and the retrieved context) that needs no API key.
   - An **LLM-as-judge** scorer using ChatGroq when GROQ_API_KEY is set, which
     asks a second model call to rate groundedness 1-5 and explain why.

Why it matters: "it looks fine" does not survive a swapped embedding model, a
changed chunk size, or a new prompt template. A small eval set with real
metrics is what lets a RAG system's retrieval and generation be improved (or
simplified) with evidence instead of vibes -- the first step on the roadmap's
"evaluation, deployment, observability" arc that Day 31+ continues.
"""

import os
import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from sklearn.feature_extraction.text import TfidfVectorizer

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# A handful of common English stopwords, used by both the TF-IDF vectorizer's
# downstream text handling and the lexical-overlap groundedness scorer below.
# Kept tiny and local (no nltk download) -- same offline-first spirit as every
# prior day's scripts.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "and", "or", "but", "with", "by",
    "it", "its", "this", "that", "these", "those", "as", "from", "into",
    "about", "what", "which", "who", "does", "do", "did", "has", "have",
    "had", "not", "no", "so", "than", "then", "can", "will", "would",
}


# ---------------------------------------------------------------------------
# Day 5/6-style TF-IDF embeddings -- rebuilt standalone here, same contract.
# ---------------------------------------------------------------------------
class TfidfEmbeddings(Embeddings):
    """A free, local, offline Embeddings backend using scikit-learn's TF-IDF.

    Implements only the two methods the Embeddings interface requires, so it
    plugs into FAISS exactly like a real OpenAI/HuggingFace embedding model.
    """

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
# A small self-referential knowledge base (facts about this very project),
# each with a stable "doc_id" used as the ground-truth relevance label.
# ---------------------------------------------------------------------------
KNOWLEDGE_BASE: Dict[str, str] = {
    "kb-splitting": (
        "RecursiveCharacterTextSplitter splits text using a list of separators "
        "tried in order -- paragraph, line, sentence, word -- and is the "
        "recommended default splitter for generic text in LangChain."
    ),
    "kb-embeddings": (
        "FAISS is a local, in-memory vector store with no server and no API "
        "key required, built from documents via FAISS.from_documents()."
    ),
    "kb-memory": (
        "LangGraph's InMemorySaver checkpointer keys state by thread_id, so "
        "reusing a thread_id resumes a conversation and a new thread_id "
        "starts an isolated one."
    ),
    "kb-store": (
        "LangGraph's Store (InMemoryStore or SqliteStore) holds long-term "
        "memory namespaced by user_id, so facts survive across threads "
        "instead of being scoped to one conversation."
    ),
    "kb-streaming": (
        "graph.stream() returns an iterator of events controlled by "
        "stream_mode -- values, updates, messages, or custom -- instead of "
        "blocking until the full answer is ready."
    ),
    "kb-handoffs": (
        "LangGraph's Command object lets a node return a state update and a "
        "routing decision together via goto, enabling direct specialist-to-"
        "specialist handoffs without revisiting a central supervisor."
    ),
    "kb-unrelated": (
        "The project's README explains how to install requirements.txt and "
        "copy .env.example to .env before running any of the daily scripts."
    ),
}


def build_retriever(k: int = 3):
    """Builds a FAISS retriever over KNOWLEDGE_BASE, returning doc_id in metadata."""
    docs = [
        Document(page_content=text, metadata={"doc_id": doc_id})
        for doc_id, text in KNOWLEDGE_BASE.items()
    ]
    embeddings = TfidfEmbeddings([d.page_content for d in docs])
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": k})


# ---------------------------------------------------------------------------
# Eval set: each query has the doc_id(s) a human has labeled as relevant.
# This is the "ground truth" every metric below is measured against.
# ---------------------------------------------------------------------------
@dataclass
class EvalCase:
    query: str
    relevant_ids: List[str]


EVAL_SET: List[EvalCase] = [
    EvalCase("How does RecursiveCharacterTextSplitter decide where to cut text?", ["kb-splitting"]),
    EvalCase("What vector store runs locally with no API key?", ["kb-embeddings"]),
    EvalCase("How does a checkpointer know which conversation to resume?", ["kb-memory"]),
    EvalCase("How is long-term memory kept separate between different users?", ["kb-store"]),
    EvalCase("What does stream_mode control in graph.stream()?", ["kb-streaming"]),
    EvalCase("How can one agent hand control directly to another?", ["kb-handoffs"]),
]


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------
def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """Fraction of the top-k retrieved documents that are actually relevant."""
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    relevant_set = set(relevant_ids)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hits / len(top_k)


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """Fraction of all relevant documents that appear in the top-k retrieved."""
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    if not relevant_ids:
        return 0.0
    top_k_set = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    hits = len(top_k_set & relevant_set)
    return hits / len(relevant_set)


def reciprocal_rank(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """1 / (rank of the first relevant document), or 0 if none appear at all."""
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


@dataclass
class RetrievalReport:
    k: int
    precision: float = 0.0
    recall: float = 0.0
    mrr: float = 0.0
    per_query: List[Dict] = field(default_factory=list)


def evaluate_retrieval(retriever, eval_set: List[EvalCase], k: int) -> RetrievalReport:
    """Runs every eval case through the retriever and aggregates the metrics."""
    report = RetrievalReport(k=k)
    precisions, recalls, rr_scores = [], [], []

    for case in eval_set:
        results = retriever.invoke(case.query)
        retrieved_ids = [doc.metadata["doc_id"] for doc in results]

        p = precision_at_k(retrieved_ids, case.relevant_ids, k)
        r = recall_at_k(retrieved_ids, case.relevant_ids, k)
        rr = reciprocal_rank(retrieved_ids, case.relevant_ids)

        precisions.append(p)
        recalls.append(r)
        rr_scores.append(rr)
        report.per_query.append({
            "query": case.query,
            "retrieved": retrieved_ids,
            "relevant": case.relevant_ids,
            "precision": p,
            "recall": r,
            "reciprocal_rank": rr,
        })

    n = len(eval_set)
    report.precision = sum(precisions) / n
    report.recall = sum(recalls) / n
    report.mrr = sum(rr_scores) / n
    return report


# ---------------------------------------------------------------------------
# Groundedness scoring: does the answer stick to the retrieved context?
# ---------------------------------------------------------------------------
def _content_words(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def score_groundedness_lexical(answer: str, context: str) -> float:
    """Deterministic, offline groundedness proxy: fraction of the answer's
    content words that also appear somewhere in the retrieved context.

    This is a cheap proxy, not a semantic check -- a paraphrase that uses
    different words will score lower than it deserves. It needs no API key
    and no network call, which is exactly why it is the fallback.
    """
    answer_words = set(_content_words(answer))
    if not answer_words:
        return 0.0
    context_words = set(_content_words(context))
    grounded = answer_words & context_words
    return len(grounded) / len(answer_words)


def score_groundedness_llm(answer: str, context: str, question: str) -> Optional[Dict]:
    """LLM-as-judge groundedness scorer. Returns None (never raises) if no
    GROQ_API_KEY is configured or the call fails for any reason, so callers
    can fall back to the lexical scorer -- same offline-first contract as
    every prior day's optional ChatGroq usage.
    """
    if not GROQ_API_KEY:
        return None
    try:
        from langchain_groq import ChatGroq
        from langchain_core.prompts import ChatPromptTemplate

        judge = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a strict evaluator. Given CONTEXT and an ANSWER to a "
             "QUESTION, rate how well the answer is supported *only* by the "
             "context on a 1-5 scale (5 = fully grounded, 1 = unsupported or "
             "contradicted). Reply as exactly: SCORE: <1-5> REASON: <one sentence>"),
            ("human", "QUESTION: {question}\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}"),
        ])
        chain = prompt | judge
        result = chain.invoke({"question": question, "context": context, "answer": answer})
        text = result.content
        match = re.search(r"SCORE:\s*(\d)", text)
        score = int(match.group(1)) if match else None
        reason_match = re.search(r"REASON:\s*(.+)", text)
        reason = reason_match.group(1).strip() if reason_match else text.strip()
        return {"score": score, "reason": reason, "raw": text}
    except Exception as exc:  # noqa: BLE001 -- judge call must never crash the harness
        print(f"  [warning] LLM judge call failed, falling back to lexical score only: {exc}")
        return None


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def print_retrieval_report(report: RetrievalReport) -> None:
    print(f"\n--- Retrieval evaluation (k={report.k}) ---")
    for row in report.per_query:
        hit = "OK " if row["reciprocal_rank"] > 0 else "MISS"
        print(f"  [{hit}] {row['query']}")
        print(f"        retrieved={row['retrieved']}  relevant={row['relevant']}"
              f"  P@{report.k}={row['precision']:.2f}  R@{report.k}={row['recall']:.2f}"
              f"  RR={row['reciprocal_rank']:.2f}")
    print(f"  Aggregate: Precision@{report.k}={report.precision:.3f}  "
          f"Recall@{report.k}={report.recall:.3f}  MRR={report.mrr:.3f}")


def main() -> None:
    print("=== Day 18: Evaluating a RAG pipeline ===\n")
    if not GROQ_API_KEY:
        print("No GROQ_API_KEY set -- running fully offline. The retrieval metrics "
              "are unaffected (they never call an LLM); the groundedness demo will "
              "use the lexical scorer only, and the LLM-judge path is shown but "
              "skipped.\n")

    retriever = build_retriever(k=3)

    # --- Part 1: retrieval metrics ---
    report_k3 = evaluate_retrieval(retriever, EVAL_SET, k=3)
    print_retrieval_report(report_k3)

    # --- Part 2: groundedness, on a genuinely grounded answer ---
    print("\n--- Groundedness: a grounded answer ---")
    question = "What vector store runs locally with no API key?"
    docs = retriever.invoke(question)
    context = "\n".join(d.page_content for d in docs)
    grounded_answer = (
        "FAISS is the local, in-memory vector store that needs no API key; "
        "it is built with FAISS.from_documents()."
    )
    lexical_score = score_groundedness_lexical(grounded_answer, context)
    print(f"  Answer: {grounded_answer!r}")
    print(f"  Lexical groundedness score: {lexical_score:.2f}")

    llm_verdict = score_groundedness_llm(grounded_answer, context, question)
    if llm_verdict:
        print(f"  LLM judge: score={llm_verdict['score']}/5  reason={llm_verdict['reason']}")
    else:
        print("  LLM judge: skipped (no GROQ_API_KEY, or the call failed)")

    # --- Part 3: groundedness, on a deliberately hallucinated answer ---
    print("\n--- Groundedness: a hallucinated answer (for contrast) ---")
    hallucinated_answer = (
        "The project uses Pinecone, a paid cloud vector database that requires "
        "a monthly subscription and an API key from pinecone.io."
    )
    lexical_score_bad = score_groundedness_lexical(hallucinated_answer, context)
    print(f"  Answer: {hallucinated_answer!r}")
    print(f"  Lexical groundedness score: {lexical_score_bad:.2f}  "
          f"(lower than the grounded answer's {lexical_score:.2f}, as expected)")

    llm_verdict_bad = score_groundedness_llm(hallucinated_answer, context, question)
    if llm_verdict_bad:
        print(f"  LLM judge: score={llm_verdict_bad['score']}/5  reason={llm_verdict_bad['reason']}")
    else:
        print("  LLM judge: skipped (no GROQ_API_KEY, or the call failed)")

    assert lexical_score_bad < lexical_score, (
        "expected the hallucinated answer to score lower than the grounded one"
    )

    # --- Exercise: precision/recall tradeoff at k=1 vs k=3, quantified ---
    print("\n--- Exercise: precision/recall tradeoff, k=1 vs k=3 ---")
    retriever_k1 = build_retriever(k=1)
    report_k1 = evaluate_retrieval(retriever_k1, EVAL_SET, k=1)
    print(f"  k=1 -> Precision={report_k1.precision:.3f}  Recall={report_k1.recall:.3f}  "
          f"MRR={report_k1.mrr:.3f}")
    print(f"  k=3 -> Precision={report_k3.precision:.3f}  Recall={report_k3.recall:.3f}  "
          f"MRR={report_k3.mrr:.3f}")
    print("  Day 6 showed this tradeoff qualitatively (printed context got longer "
          "or shorter); today's harness puts an actual number on both sides of it.")

    # --- Exercise error-handling check: k must be positive ---
    print("\n--- Exercise: invalid k is rejected, not silently wrong ---")
    try:
        precision_at_k(["kb-embeddings"], ["kb-embeddings"], k=0)
        raise AssertionError("expected ValueError for k=0")
    except ValueError as exc:
        print(f"  precision_at_k(k=0) correctly raised ValueError: {exc}")

    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()
