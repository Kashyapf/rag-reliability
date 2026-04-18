"""
metrics.py — Scoring functions for RAG evaluation.

Metrics implemented:
  1. answer_correctness  — semantic similarity vs ground truth (embedding cosine)
  2. faithfulness        — LLM judge: is answer supported by context?
  3. context_relevance   — LLM judge: does context contain the answer?
"""

import os
import numpy as np
from openai import OpenAI

_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
EMBED_MODEL = "text-embedding-3-small"
JUDGE_MODEL = "gpt-3.5-turbo"


# ── 1. Answer Correctness (Semantic Similarity) ───────────────────────────────

def _embed(text: str) -> np.ndarray:
    resp = _client.embeddings.create(model=EMBED_MODEL, input=text.replace("\n", " "))
    return np.array(resp.data[0].embedding, dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def answer_correctness(answer: str, ground_truth: str) -> float:
    """
    Returns semantic similarity [0, 1] between answer and ground truth.
    1.0 = identical meaning, 0.0 = completely different.
    """
    if not answer or answer.strip().lower() in ["i don't know", "i do not know"]:
        return 0.0
    vec_a = _embed(answer)
    vec_gt = _embed(ground_truth)
    score = cosine_similarity(vec_a, vec_gt)
    # Clamp to [0, 1] — cosine can be slightly negative for unrelated texts
    return max(0.0, score)


# ── 2. Faithfulness (Hallucination Check) ────────────────────────────────────

_FAITHFULNESS_PROMPT = """You are an impartial evaluator.

Given the CONTEXT and ANSWER below, decide if the answer is fully supported by the context.
- Respond with YES if every claim in the answer can be traced back to the context.
- Respond with NO if the answer contains information NOT found in the context.
- Respond with YES if the answer is "I don't know" (that is always safe).

Respond with ONLY "YES" or "NO".

CONTEXT:
{context}

ANSWER:
{answer}

Is the answer fully supported by the context? (YES/NO):"""


def faithfulness(answer: str, context: str) -> float:
    """
    Returns 1.0 if answer is faithful to context, 0.0 if not.
    Uses LLM-as-judge.
    """
    prompt = _FAITHFULNESS_PROMPT.format(context=context[:3000], answer=answer)
    resp = _client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=5,
        temperature=0,
    )
    verdict = resp.choices[0].message.content.strip().upper()
    return 1.0 if verdict.startswith("YES") else 0.0


# ── 3. Context Relevance ──────────────────────────────────────────────────────

_CONTEXT_RELEVANCE_PROMPT = """You are an impartial evaluator.

Given the QUESTION and CONTEXT below, decide if the context contains enough information to answer the question.
- Respond with YES if the context clearly contains relevant information to answer the question.
- Respond with NO if the context does not contain information relevant to the question.

Respond with ONLY "YES" or "NO".

QUESTION: {query}

CONTEXT:
{context}

Does the context contain relevant information to answer the question? (YES/NO):"""


def context_relevance(query: str, context: str) -> float:
    """
    Returns 1.0 if context is relevant to query, 0.0 if not.
    Uses LLM-as-judge.
    """
    prompt = _CONTEXT_RELEVANCE_PROMPT.format(query=query, context=context[:3000])
    resp = _client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=5,
        temperature=0,
    )
    verdict = resp.choices[0].message.content.strip().upper()
    return 1.0 if verdict.startswith("YES") else 0.0


# ── Combined Scoring ──────────────────────────────────────────────────────────

def score_result(answer: str, ground_truth: str, context: str, query: str) -> dict:
    """Run all three metrics and return a combined score dict."""
    ac = answer_correctness(answer, ground_truth)
    f  = faithfulness(answer, context)
    cr = context_relevance(query, context)
    return {
        "answer_correctness": round(ac, 3),
        "faithfulness":       round(f, 3),
        "context_relevance":  round(cr, 3),
        "composite":          round((ac + f + cr) / 3, 3),
    }
