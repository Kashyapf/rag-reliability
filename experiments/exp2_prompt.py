"""
Experiment 2: Prompt Engineering
==================================
Hypothesis: Strict context-grounding prompts reduce hallucination
            compared to open-ended prompts.

We test 3 prompt types:
  - basic  : No context, no constraints (max hallucination)
  - strict : Context + "only use context" + "say I don't know"
  - cot    : Chain-of-thought reasoning before answer
"""

import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evaluation"))

from pipeline import build_shared_pipeline
from evaluator import evaluate_pipeline, save_results

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "documents")
QUERIES  = os.path.join(os.path.dirname(__file__), "..", "data", "queries.json")
OUTPUT   = os.path.join(os.path.dirname(__file__), "..", "evaluation", "results.json")

PROMPT_TYPES = ["basic", "strict", "cot"]


def run():
    print("\n" + "="*60)
    print("EXPERIMENT 2: Prompt Engineering")
    print("="*60)

    base_pipeline = build_shared_pipeline(
        docs_dir=DOCS_DIR,
        top_k=3,
        prompt_type="strict"
    )

    all_results = {}

    for ptype in PROMPT_TYPES:
        print(f"\n── Testing prompt_type = '{ptype}' ──")
        base_pipeline.prompt_type = ptype
        result = evaluate_pipeline(
            pipeline=base_pipeline,
            queries_path=QUERIES,
            label=f"prompt_{ptype}",
        )
        all_results[ptype] = result["summary"]

    print("\n\n── Experiment 2 Final Comparison ──")
    print(f"{'Metric':<25} {'basic':>8} {'strict':>8} {'cot':>8}")
    print("-" * 52)
    for metric in ["answer_correctness", "faithfulness", "context_relevance", "composite"]:
        row = f"{metric:<25}"
        for ptype in PROMPT_TYPES:
            row += f"  {all_results[ptype][metric]:>6.3f}"
        print(row)

    if os.path.exists(OUTPUT):
        with open(OUTPUT) as f:
            existing = json.load(f)
    else:
        existing = {}

    existing["exp2_prompt"] = all_results
    save_results(existing, OUTPUT)

    return all_results


if __name__ == "__main__":
    run()
