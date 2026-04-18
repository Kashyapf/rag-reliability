"""
ingestion.py — Load documents and split into overlapping chunks.
"""

import os
import glob
import tiktoken

CHUNK_SIZE = 300      # tokens per chunk
CHUNK_OVERLAP = 50    # overlap tokens between chunks

_enc = tiktoken.get_encoding("cl100k_base")


def load_documents(docs_dir: str) -> list[dict]:
    """Load all .txt files from docs_dir. Returns list of {source, text}."""
    docs = []
    for path in glob.glob(os.path.join(docs_dir, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        docs.append({"source": os.path.basename(path), "text": text})
    print(f"[Ingestion] Loaded {len(docs)} documents.")
    return docs


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping token-based chunks."""
    tokens = _enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(_enc.decode(chunk_tokens))
        if end == len(tokens):
            break
        start += chunk_size - overlap
    return chunks


def ingest_documents(docs_dir: str) -> list[dict]:
    """
    Full ingestion: load docs → chunk → return list of chunk dicts.
    Each chunk: {chunk_id, source, text}
    """
    docs = load_documents(docs_dir)
    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{doc['source']}_chunk{i}",
                "source": doc["source"],
                "text": chunk
            })
    print(f"[Ingestion] Created {len(all_chunks)} chunks from {len(docs)} documents.")
    return all_chunks


if __name__ == "__main__":
    chunks = ingest_documents("../data/documents")
    print(f"\nSample chunk:\n{chunks[0]['text'][:300]}")
