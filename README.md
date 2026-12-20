# RAG Reliability: Evaluation & Experimentation Framework

> A systematic study of how retrieval and prompting decisions affect LLM answer quality, faithfulness, and hallucination rates in Retrieval-Augmented Generation systems.

---

## Problem

Large Language Models hallucinate — even when given a retrieval system to ground their answers. The cause is rarely just the model itself. Retrieval quality, chunk strategy, and prompt design all interact to determine whether a RAG system produces reliable answers or confidently wrong ones.

Most RAG tutorials stop at "it works." This project asks: *how well* does it work, *why* does it fail, and *what changes make it better?*

---

## Approach

Built a complete RAG pipeline from scratch with a modular evaluation framework, then ran controlled experiments to isolate the effect of three key variables:

1. **Retrieval depth** — how many chunks the model sees
2. **Prompt design** — how strictly the model is constrained to context
3. **Context filtering** — whether low-relevance chunks are discarded before generation

Each experiment measures three metrics across 15 domain-specific questions with ground truth answers.

---

## Architecture

```
Query
  │
  ▼
[Embedding Model]  ──→  Query Vector
                              │
                              ▼
                    [FAISS Vector Index]
                              │
                         top-k chunks
                              │
                    (optional: score filter)
                              │
                              ▼
                    [Prompt Template]  ←── prompt_type
                              │
                              ▼
                        [LLM (GPT-3.5)]
                              │
                              ▼
                           Answer
                              │
                              ▼
                    [Evaluation Layer]
                    ┌─────────────────────┐
                    │ Answer Correctness  │  ← embedding cosine vs ground truth
                    │ Faithfulness        │  ← LLM judge: grounded in context?
                    │ Context Relevance   │  ← LLM judge: context had the answer?
                    └─────────────────────┘
```

**Stack:** Python · OpenAI API (embeddings + GPT-3.5) · FAISS · tiktoken

---

## Evaluation Metrics

| Metric | Method | What It Measures |
|--------|--------|-----------------|
| Answer Correctness | Embedding cosine similarity vs ground truth | Semantic accuracy of the answer |
| Faithfulness | LLM-as-judge (binary Yes/No) | Whether answer is grounded in retrieved context |
| Context Relevance | LLM-as-judge (binary Yes/No) | Whether retrieval surfaced relevant chunks |
| Composite | Average of above three | Overall pipeline reliability |

**Design choice:** Semantic similarity for correctness (not exact match) because paraphrased correct answers should score well. LLM-as-judge for faithfulness because rule-based approaches cannot detect subtle hallucinations where extra facts are woven in naturally.

---

## Experiments

The tables report mean scores across 15 reference questions drawn from five synthetic ML/RAG documents. Source: [recorded results](evaluation/results.json).

### Experiment 1: Top-k retrieval

Compared `k=1`, `k=3`, and `k=5` with the strict prompt and no filtering.

| Metric | `k=1` | `k=3` | `k=5` |
| --- | ---: | ---: | ---: |
| Answer correctness | 0.750 | 0.793 | 0.805 |
| Faithfulness | 0.867 | 0.933 | 1.000 |
| Context relevance | 0.867 | 0.867 | 0.867 |
| **Composite** | 0.828 | 0.864 | 0.891 |

**Finding:** `k=5` had the highest composite score tested (0.891 vs. 0.864 for `k=3`). Correctness and faithfulness increased, while context relevance stayed at 0.867. This does not establish that five chunks is the best setting for other datasets.

### Experiment 2: Prompt and context setup

Retrieval used `k=3` with no filtering for all variants. `basic` did not pass the retrieved context to the generator. `strict` passed context and instructed the model to abstain when it did not support an answer. `cot` also passed context and prompted the model to identify relevant evidence before answering.

| Metric | `basic` | `strict` | `cot` |
| --- | ---: | ---: | ---: |
| Answer correctness | 0.642 | 0.797 | 0.813 |
| Faithfulness | 0.067 | 0.933 | 0.933 |
| Context relevance | 0.867 | 0.867 | 0.867 |
| **Composite** | 0.525 | 0.866 | 0.871 |

**Finding:** Faithfulness rose from 0.067 with `basic` to 0.933 with `strict`. Because both context availability and instructions changed, this comparison does not isolate the effect of wording. The two grounded variants tied on faithfulness; `cot` scored slightly higher on correctness. The relevance judge still evaluated retrieved context for `basic`, even though the generator did not receive it.

### Experiment 3: Context filtering

Used the strict prompt and retrieved up to five chunks before filtering by similarity. If filtering removed every chunk, the pipeline kept the highest-ranked one.

| Metric | No filter | Threshold 0.30 | Threshold 0.40 |
| --- | ---: | ---: | ---: |
| Answer correctness | 0.814 | 0.811 | 0.735 |
| Faithfulness | 0.933 | 1.000 | 1.000 |
| Context relevance | 0.867 | 0.867 | 0.867 |
| **Composite** | 0.871 | 0.893 | 0.867 |

**Finding:** The 0.30 threshold gave the best composite in this experiment (0.893 vs. 0.871 unfiltered). Both thresholds increased judged faithfulness to 1.000. At 0.40, correctness fell to 0.735 from 0.814 unfiltered, while measured context relevance stayed unchanged.

## Results Summary

Within each experiment, the highest composites were **0.891** for `k=5`, **0.871** for `cot`, and **0.893** for the 0.30 threshold. Compare configurations within their own experiment: separate runs can give different scores for nominally identical settings.

## Limitations

- This is a small, single-domain benchmark, not evidence of production performance. No reranker or document-freshness benchmark was included.
- Correctness uses embedding similarity as a proxy, not manual verification of individual claims.
- The model judge counts an abstention as faithful. A faithfulness score of 1.000 does not mean every question was answered correctly.
---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Set your OpenAI API key
cp .env.example .env
# Edit .env and add: OPENAI_API_KEY=sk-...

# Run all experiments
python run_all.py

# Or run individually
python experiments/exp1_topk.py
python experiments/exp2_prompt.py
python experiments/exp3_filtering.py

---

## Project Structure

```
rag-reliability/
├── data/
│   ├── documents/        ← 5 synthetic ML/RAG knowledge docs
│   └── queries.json      ← 15 QA pairs with ground truth
├── src/
│   ├── ingestion.py      ← Document loading + token-based chunking
│   ├── embedding.py      ← OpenAI embeddings + FAISS VectorStore
│   ├── retrieval.py      ← Retrieval with optional score filtering
│   ├── llm.py            ← LLM calls with 3 prompt strategies
│   └── pipeline.py       ← Configurable end-to-end RAGPipeline
├── evaluation/
│   ├── metrics.py        ← Correctness, faithfulness, context relevance
│   ├── evaluator.py      ← Full evaluation loop + aggregation
│   └── results.json      ← Experiment outputs
├── experiments/
│   ├── exp1_topk.py      ← Top-K retrieval experiment
│   ├── exp2_prompt.py    ← Prompt engineering experiment
│   └── exp3_filtering.py ← Context filtering experiment
└── run_all.py            ← Master runner
```

---

## Future Work

- Add hybrid search (BM25 + dense) and measure recall improvement
- Test with a stronger judge model (GPT-4) to reduce evaluation bias
- Evaluate on a public RAG benchmark (e.g., HotpotQA, TriviaQA)
- Add a reranking step (Cohere Rerank or cross-encoder) as Experiment 4
- Build a simple Streamlit dashboard for interactive query testing
