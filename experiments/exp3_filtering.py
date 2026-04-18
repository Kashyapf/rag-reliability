"""
Experiment 3: Context Filtering
=================================
Hypothesis: Removing low-relevance chunks reduces noise and
            improves faithfulness, but may hurt recall.

We compare:
  - no_filter    : top_k=5, no score threshold
  - filter_0.3   : top_k=5, drop chunks with score < 0.30
  - filter_0.4   : top_k=5, drop chunks with score < 0.40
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

CONFIGS = [
    {"label": "no_filter",  "use_filter": False, "min_score": 0.0},
    {"label": "filter_0.3", "use_filter": True,  "min_score": 0.3},
    {"label": "filter_0.4", "use_filter": True,  "min_score": 0.4},
]


def run():
    print("\n" + "="*60)
    print("EXPERIMENT 3: Context Filtering")
    print("="*60)

    all_results = {}

    for cfg in CONFIGS:
        print(f"\n── Testing {cfg['label']} ──")
        pipeline = build_shared_pipeline(
            docs_dir=DOCS_DIR,
            top_k=5,
            prompt_type="strict",
            use_filter=cfg["use_filter"],
            min_score=cfg["min_score"],
        )
        result = evaluate_pipeline(
            pipeline=pipeline,
            queries_path=QUERIES,
            label=cfg["label"],
        )
        all_results[cfg["label"]] = result["summary"]

    labels = [c["label"] for c in CONFIGS]
    print("\n\n── Experiment 3 Final Comparison ──")
    header = f"{'Metric':<25}" + "".join(f"  {l:>12}" for l in labels)
    print(header)
    print("-" * (25 + 14 * len(labels)))
    for metric in ["answer_correctness", "faithfulness", "context_relevance", "composite"]:
        row = f"{metric:<25}"
        for label in labels:
            row += f"  {all_results[label][metric]:>12.3f}"
        print(row)

    if os.path.exists(OUTPUT):
        with open(OUTPUT) as f:
            existing = json.load(f)
    else:
        existing = {}

    existing["exp3_filtering"] = all_results
    save_results(existing, OUTPUT)

    return all_results


if __name__ == "__main__":
    run()
