"""
llm.py — LLM calls to OpenAI with different prompt strategies.
Supports Experiment 2: Prompt Engineering.
"""

import os
from openai import OpenAI

_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
LLM_MODEL = "gpt-3.5-turbo"  # Switch to gpt-4o for better quality


# ── Prompt Templates ──────────────────────────────────────────────────────────

PROMPT_A_BASIC = """Answer the question below.

Question: {query}
Answer:"""

PROMPT_B_STRICT = """You are a precise assistant. Answer the question using ONLY the information in the context below.
If the answer is not found in the context, respond with exactly: "I don't know"
Do NOT use any outside knowledge.

Context:
{context}

Question: {query}
Answer:"""

PROMPT_C_COT = """You are a precise assistant. Think step by step.

First, identify which parts of the context are relevant to the question.
Then, compose an answer using ONLY the context. If the answer is not found, say "I don't know".

Context:
{context}

Question: {query}
Step-by-step reasoning:"""

PROMPTS = {
    "basic":  PROMPT_A_BASIC,
    "strict": PROMPT_B_STRICT,
    "cot":    PROMPT_C_COT,
}


def call_llm(prompt: str, max_tokens: int = 300) -> str:
    """Single LLM call. Returns answer string."""
    response = _client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0,   # deterministic for evaluation
    )
    return response.choices[0].message.content.strip()


def generate_answer(
    query: str,
    context: str,
    prompt_type: str = "strict"
) -> str:
    """
    Generate answer using the specified prompt strategy.
    prompt_type: 'basic' | 'strict' | 'cot'
    """
    template = PROMPTS.get(prompt_type, PROMPTS["strict"])
    if prompt_type == "basic":
        prompt = template.format(query=query)
    else:
        prompt = template.format(context=context, query=query)
    return call_llm(prompt)
