"""
embedding.py — Create embeddings using OpenAI and store/search with FAISS.
"""

import os
from pathlib import Path

import numpy as np
import faiss
from dotenv import load_dotenv
from openai import OpenAI

# Load .env from the repo root if present, but allow real environment vars to override it.
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env", override=False)

EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise EnvironmentError(
        "OPENAI_API_KEY is not set. Set it in your shell or add it to a .env file at the repository root."
    )

_client = OpenAI(api_key=OPENAI_API_KEY)


def get_embedding(text: str) -> np.ndarray:
    """Get embedding for a single text string."""
    response = _client.embeddings.create(
        model=EMBED_MODEL,
        input=text.replace("\n", " ")
    )
    return np.array(response.data[0].embedding, dtype=np.float32)


def get_embeddings_batch(texts: list[str]) -> np.ndarray:
    """Get embeddings for a list of texts in one API call."""
    cleaned = [t.replace("\n", " ") for t in texts]
    response = _client.embeddings.create(model=EMBED_MODEL, input=cleaned)
    vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
    return np.array(vectors, dtype=np.float32)


class VectorStore:
    """FAISS-backed vector store for chunk retrieval."""

    def __init__(self):
        self.index = faiss.IndexFlatIP(EMBED_DIM)  # Inner product (cosine after normalization)
        self.chunks: list[dict] = []

    def add_chunks(self, chunks: list[dict]) -> None:
        """Embed all chunks and add to FAISS index."""
        texts = [c["text"] for c in chunks]
        print(f"[Embedding] Embedding {len(texts)} chunks...")
        vectors = get_embeddings_batch(texts)
        # Normalize for cosine similarity
        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        self.chunks = chunks
        print(f"[Embedding] Stored {self.index.ntotal} vectors in FAISS.")

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Retrieve top_k most similar chunks for a query."""
        q_vec = get_embedding(query).reshape(1, -1)
        faiss.normalize_L2(q_vec)
        scores, indices = self.index.search(q_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)
            results.append(chunk)
        return results


if __name__ == "__main__":
    from ingestion import ingest_documents
    chunks = ingest_documents("../data/documents")
    store = VectorStore()
    store.add_chunks(chunks)
    results = store.search("What is RAG?", top_k=3)
    for r in results:
        print(f"\n[Score: {r['score']:.3f}] {r['source']}")
        print(r['text'][:200])
