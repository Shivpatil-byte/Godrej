from __future__ import annotations

import argparse

from src.benchmark import run_benchmark, summarize_results
from src.config import (
    CHUNKING_STRATEGIES,
    DEFAULT_EMBEDDING_MODEL,
    DOCS_DIR,
    OPENAI_MODEL,
    TOP_K,
)
from src.data_loader import load_documents
from src.rag_pipeline import RAGPipeline


def run_chat(strategy_name: str, use_hybrid: bool) -> None:
    documents = load_documents(DOCS_DIR)
    if not documents:
        raise ValueError("No documents found in data/docs/. Add your corpus first.")

    params = CHUNKING_STRATEGIES[strategy_name]

    pipeline = RAGPipeline(
        embedding_model_name=DEFAULT_EMBEDDING_MODEL,
        chunk_size=params["chunk_size"],
        chunk_overlap=params["chunk_overlap"],
        use_hybrid=use_hybrid,
        openai_model=OPENAI_MODEL,
    )
    pipeline.build_index(documents)

    print(f"\nLoaded {len(documents)} document units.")
    print(f"Using strategy={strategy_name} | hybrid={use_hybrid}")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Query: ").strip()
        if query.lower() in {"exit", "quit"}:
            break

        retrieved = pipeline.retrieve(query, top_k=TOP_K)

        print("\nTop retrieved chunks:\n")
        for i, (chunk, score) in enumerate(retrieved, start=1):
            source = chunk.metadata.get("source", "unknown")
            page = chunk.metadata.get("page", "NA")
            preview = chunk.text[:220].replace("\n", " ")
            print(f"{i}. {source} | page {page} | score={score:.4f}")
            print(f"   {preview}...\n")

        answer = pipeline.generate_answer(query, retrieved)
        print("Answer:\n")
        print(answer)
        print("\n" + "=" * 80 + "\n")


def run_eval(use_hybrid: bool) -> None:
    detailed = run_benchmark(use_hybrid=use_hybrid)
    summary = summarize_results(detailed)

    print("\nDetailed Results:\n")
    print(detailed.to_string(index=False))

    print("\nSummary Results:\n")
    print(summary.to_string(index=False))

    detailed.to_csv("benchmark_detailed.csv", index=False)
    summary.to_csv("benchmark_summary.csv", index=False)

    print("\nSaved: benchmark_detailed.csv, benchmark_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG System with Retrieval Benchmarking")
    parser.add_argument("--mode", choices=["chat", "benchmark"], required=True)
    parser.add_argument("--strategy", choices=list(CHUNKING_STRATEGIES.keys()), default="large_chunks")
    parser.add_argument("--hybrid", action="store_true", help="Use hybrid retrieval")

    args = parser.parse_args()

    if args.mode == "chat":
        run_chat(strategy_name=args.strategy, use_hybrid=args.hybrid)
    else:
        run_eval(use_hybrid=args.hybrid)