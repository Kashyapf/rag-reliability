"""
evaluator.py — Runs the full evaluation loop over all queries.
Returns per-query scores and aggregated summary.
"""

import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from metrics import score_result


def load_queries(queries_path: str) -> list[dict]:
    with open(queries_path, "r") as f:
        return json.load(f)


def evaluate_pipeline(
    pipeline,
    queries_path: str,
    label: str = "experiment",
    verbose: bool = True,
) -> dict:
    """
    Run pipeline on all queries and score each result.

    Returns:
        {
          "label": str,
          "per_query": [...],
          "summary": {avg metrics}
        }
    """
    queries = load_queries(queries_path)
    per_query_results = []

    for i, q in enumerate(queries):
        if verbose:
            print(f"  [{label}] Q{i+1}/{len(queries)}: {q['question'][:60]}...")

        result = pipeline.run(q["question"])
        scores = score_result(
            answer=result["answer"],
            ground_truth=q["answer"],
            context=result["context"],
            query=q["question"],
        )

        per_query_results.append({
            "id": q["id"],
            "question": q["question"],
            "ground_truth": q["answer"],
            "answer": result["answer"],
            "num_chunks": result["num_chunks_used"],
            "scores": scores,
        })

    # Aggregate
    metrics = ["answer_correctness", "faithfulness", "context_relevance", "composite"]
    summary = {}
    for m in metrics:
        vals = [r["scores"][m] for r in per_query_results]
        summary[m] = round(sum(vals) / len(vals), 3)

    if verbose:
        print(f"\n  ── {label} Summary ──")
        for k, v in summary.items():
            print(f"     {k}: {v}")

    return {
        "label": label,
        "per_query": per_query_results,
        "summary": summary,
    }


def save_results(results: dict, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Evaluator] Results saved → {output_path}")
