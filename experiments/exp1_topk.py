"""
Experiment 1: Top-K Retrieval
==============================
Hypothesis: Higher top-k increases recall but introduces noise,
            potentially hurting faithfulness.

We test top_k = [1, 3, 5] with the same strict prompt.
"""

import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evaluation"))

from pipeline import build_shared_pipeline
from evaluator import evaluate_pipeline, save_results

DOCS_DIR   = os.path.join(os.path.dirname(__file__), "..", "data", "documents")
QUERIES    = os.path.join(os.path.dirname(__file__), "..", "data", "queries.json")
OUTPUT     = os.path.join(os.path.dirname(__file__), "..", "evaluation", "results.json")

TOP_K_VALUES = [1, 3, 5]


def run():
    print("\n" + "="*60)
    print("EXPERIMENT 1: Top-K Retrieval")
    print("="*60)

    # Build index once, reuse across top-k values
    # (We build a base pipeline and override top_k)
    base_pipeline = build_shared_pipeline(
        docs_dir=DOCS_DIR,
        top_k=3,
        prompt_type="strict"
    )

    all_results = {}

    for k in TOP_K_VALUES:
        print(f"\n── Testing top_k = {k} ──")
        base_pipeline.top_k = k  # swap top_k
        result = evaluate_pipeline(
            pipeline=base_pipeline,
            queries_path=QUERIES,
            label=f"topk_{k}",
        )
        all_results[f"k={k}"] = result["summary"]

    print("\n\n── Experiment 1 Final Comparison ──")
    print(f"{'Metric':<25} {'k=1':>8} {'k=3':>8} {'k=5':>8}")
    print("-" * 52)
    for metric in ["answer_correctness", "faithfulness", "context_relevance", "composite"]:
        row = f"{metric:<25}"
        for k in TOP_K_VALUES:
            row += f"  {all_results[f'k={k}'][metric]:>6.3f}"
        print(row)

    # Load existing results or start fresh
    if os.path.exists(OUTPUT):
        with open(OUTPUT) as f:
            existing = json.load(f)
    else:
        existing = {}

    existing["exp1_topk"] = all_results
    save_results(existing, OUTPUT)

    return all_results


if __name__ == "__main__":
    run()
