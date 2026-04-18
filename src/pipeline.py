"""
pipeline.py — Full RAG pipeline: retrieve → format → generate.
This is the entry point experiments call.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from ingestion import ingest_documents
from embedding import VectorStore
from retrieval import retrieve, retrieve_with_score_filter, format_context
from llm import generate_answer


class RAGPipeline:
    """
    Configurable RAG pipeline.

    Parameters
    ----------
    top_k        : number of chunks to retrieve
    prompt_type  : 'basic' | 'strict' | 'cot'
    use_filter   : if True, apply score-based context filtering (Exp 3)
    min_score    : minimum similarity score for filtering
    """

    def __init__(
        self,
        top_k: int = 3,
        prompt_type: str = "strict",
        use_filter: bool = False,
        min_score: float = 0.3,
    ):
        self.top_k = top_k
        self.prompt_type = prompt_type
        self.use_filter = use_filter
        self.min_score = min_score
        self.store: VectorStore = None

    def build_index(self, docs_dir: str) -> None:
        """Ingest documents and build the FAISS index."""
        chunks = ingest_documents(docs_dir)
        self.store = VectorStore()
        self.store.add_chunks(chunks)

    def run(self, query: str) -> dict:
        """
        Run the full pipeline for a single query.
        Returns dict with: query, retrieved_chunks, context, answer
        """
        if self.store is None:
            raise RuntimeError("Call build_index() before run()")

        # Retrieve
        if self.use_filter:
            chunks = retrieve_with_score_filter(
                self.store, query, top_k=self.top_k, min_score=self.min_score
            )
        else:
            chunks = retrieve(self.store, query, top_k=self.top_k)

        context = format_context(chunks)

        # Generate
        answer = generate_answer(query, context, prompt_type=self.prompt_type)

        return {
            "query": query,
            "retrieved_chunks": chunks,
            "context": context,
            "answer": answer,
            "num_chunks_used": len(chunks),
        }


def build_shared_pipeline(docs_dir: str, **kwargs) -> RAGPipeline:
    """Helper: build and index a pipeline in one call."""
    pipeline = RAGPipeline(**kwargs)
    pipeline.build_index(docs_dir)
    return pipeline


if __name__ == "__main__":
    pipeline = build_shared_pipeline(
        docs_dir="../data/documents",
        top_k=3,
        prompt_type="strict"
    )
    result = pipeline.run("What is RAG?")
    print(f"\nQ: {result['query']}")
    print(f"A: {result['answer']}")
    print(f"\nRetrieved {result['num_chunks_used']} chunks.")
