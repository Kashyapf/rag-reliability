"""
retrieval.py — Retrieval abstraction layer on top of VectorStore.
Lets experiments vary top_k and filtering strategies cleanly.
"""

from embedding import VectorStore


def retrieve(store: VectorStore, query: str, top_k: int = 3) -> list[dict]:
    """Basic retrieval: return top_k chunks by cosine similarity."""
    return store.search(query, top_k=top_k)


def retrieve_with_score_filter(
    store: VectorStore,
    query: str,
    top_k: int = 5,
    min_score: float = 0.3
) -> list[dict]:
    """
    Experiment 3: Retrieve top_k then filter out low-relevance chunks.
    Only keeps chunks with similarity score >= min_score.
    """
    results = store.search(query, top_k=top_k)
    filtered = [r for r in results if r["score"] >= min_score]
    # Always return at least 1 chunk to avoid empty context
    return filtered if filtered else results[:1]


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a single context string for the prompt."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[Source {i}: {chunk['source']}]\n{chunk['text']}")
    return "\n\n".join(parts)
