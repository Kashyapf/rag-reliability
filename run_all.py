"""
run_all.py — Master script: run all 3 experiments end-to-end.

Usage:
    python run_all.py

Make sure OPENAI_API_KEY is set in your .env or environment.
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    print("ERROR: OPENAI_API_KEY not set. Create a .env file with OPENAI_API_KEY=sk-...")
    sys.exit(1)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "evaluation"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "experiments"))

import exp1_topk
import exp2_prompt
import exp3_filtering
import json

if __name__ == "__main__":
    print("\n" + "█"*60)
    print("  RAG RELIABILITY EVALUATION — FULL RUN")
    print("█"*60)

    r1 = exp1_topk.run()
    r2 = exp2_prompt.run()
    r3 = exp3_filtering.run()

    print("\n\n" + "="*60)
    print("  ALL EXPERIMENTS COMPLETE")
    print("="*60)
    print("Results saved to: evaluation/results.json")
    print("\nQuick summary (composite scores):")
    print("\n  Exp 1 — Top-K:")
    for k, v in r1.items():
        print(f"    {k}: {v['composite']}")
    print("\n  Exp 2 — Prompt Type:")
    for k, v in r2.items():
        print(f"    {k}: {v['composite']}")
    print("\n  Exp 3 — Context Filtering:")
    for k, v in r3.items():
        print(f"    {k}: {v['composite']}")
