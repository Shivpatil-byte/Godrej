from __future__ import annotations

from typing import List
import pandas as pd

from src.config import (
    CHUNKING_STRATEGIES,
    DEFAULT_EMBEDDING_MODEL,
    DOCS_DIR,
    EVAL_FILE,
    OPENAI_MODEL,
    TOP_K,
)
from src.data_loader import load_documents, load_eval_queries
from src.rag_pipeline import RAGPipeline


def precision_at_k(retrieved_sources: List[str], relevant_sources: List[str], k: int) -> float:
    retrieved_k = retrieved_sources[:k]
    if not retrieved_k:
        return 0.0
    hits = sum(1 for src in retrieved_k if src in relevant_sources)
    return hits / k


def recall_at_k(retrieved_sources: List[str], relevant_sources: List[str], k: int) -> float:
    if not relevant_sources:
        return 0.0
    retrieved_k = retrieved_sources[:k]
    hits = sum(1 for src in retrieved_k if src in relevant_sources)
    return hits / len(set(relevant_sources))


def hit_rate_at_k(retrieved_sources: List[str], relevant_sources: List[str], k: int) -> float:
    retrieved_k = retrieved_sources[:k]
    return 1.0 if any(src in relevant_sources for src in retrieved_k) else 0.0


def mean_reciprocal_rank(retrieved_sources: List[str], relevant_sources: List[str]) -> float:
    for rank, src in enumerate(retrieved_sources, start=1):
        if src in relevant_sources:
            return 1.0 / rank
    return 0.0


def run_benchmark(use_hybrid: bool = False) -> pd.DataFrame:
    documents = load_documents(DOCS_DIR)
    eval_queries = load_eval_queries(EVAL_FILE)

    if not documents:
        raise ValueError("No documents found in data/docs/. Add your corpus first.")

    all_rows = []

    for strategy_name, params in CHUNKING_STRATEGIES.items():
        print(f"\nRunning strategy: {strategy_name}")

        pipeline = RAGPipeline(
            embedding_model_name=DEFAULT_EMBEDDING_MODEL,
            chunk_size=params["chunk_size"],
            chunk_overlap=params["chunk_overlap"],
            use_hybrid=use_hybrid,
            openai_model=OPENAI_MODEL,
        )
        pipeline.build_index(documents)

        for sample in eval_queries:
            query = sample["query"]
            relevant_sources = sample["relevant_sources"]

            retrieved = pipeline.retrieve(query, top_k=TOP_K)
            retrieved_sources = [chunk.metadata.get("source", "") for chunk, _ in retrieved]

            all_rows.append(
                {
                    "strategy": strategy_name,
                    "query_id": sample["id"],
                    "query": query,
                    "retrieved_sources": retrieved_sources,
                    "relevant_sources": relevant_sources,
                    "expected_answer": sample["expected_answer"],
                    "precision@k": precision_at_k(retrieved_sources, relevant_sources, TOP_K),
                    "recall@k": recall_at_k(retrieved_sources, relevant_sources, TOP_K),
                    "hit_rate@k": hit_rate_at_k(retrieved_sources, relevant_sources, TOP_K),
                    "mrr": mean_reciprocal_rank(retrieved_sources, relevant_sources),
                }
            )

    return pd.DataFrame(all_rows)


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("strategy")[["precision@k", "recall@k", "hit_rate@k", "mrr"]]
        .mean()
        .reset_index()
        .sort_values(by="mrr", ascending=False)
    )


if __name__ == "__main__":
    detailed = run_benchmark(use_hybrid=False)
    summary = summarize_results(detailed)

    print("\nDetailed Results:\n")
    print(detailed.to_string(index=False))

    print("\nSummary Results:\n")
    print(summary.to_string(index=False))

    detailed.to_csv("benchmark_detailed.csv", index=False)
    summary.to_csv("benchmark_summary.csv", index=False)

    print("\nSaved: benchmark_detailed.csv, benchmark_summary.csv")