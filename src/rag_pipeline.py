from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import os

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: Dict[str, Any]


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    if chunk_size <= chunk_overlap:
        raise ValueError("chunk_size must be greater than chunk_overlap")

    chunks: List[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == text_length:
            break

        start = end - chunk_overlap

    return chunks


class TfidfRetriever:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.texts = [chunk.text for chunk in chunks]

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(self.texts)

        self.bm25_corpus = [text.split() for text in self.texts]
        self.bm25 = BM25Okapi(self.bm25_corpus)

    def dense_search(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix)[0]

        ranked_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in ranked_indices]

    def hybrid_search(self, query: str, top_k: int = 5, alpha: float = 0.6) -> List[Tuple[Chunk, float]]:
        dense_scores = cosine_similarity(
            self.vectorizer.transform([query]),
            self.doc_matrix
        )[0]

        bm25_scores_raw = np.array(self.bm25.get_scores(query.split()), dtype=np.float32)

        # Normalize both score arrays
        if dense_scores.max() > dense_scores.min():
            dense_scores = (dense_scores - dense_scores.min()) / (dense_scores.max() - dense_scores.min())

        if bm25_scores_raw.max() > bm25_scores_raw.min():
            bm25_scores = (bm25_scores_raw - bm25_scores_raw.min()) / (
                bm25_scores_raw.max() - bm25_scores_raw.min()
            )
        else:
            bm25_scores = bm25_scores_raw

        combined_scores = alpha * dense_scores + (1 - alpha) * bm25_scores
        ranked_indices = np.argsort(combined_scores)[::-1][:top_k]

        return [(self.chunks[i], float(combined_scores[i])) for i in ranked_indices]


class RAGPipeline:
    def __init__(
        self,
        embedding_model_name: str,
        chunk_size: int,
        chunk_overlap: int,
        use_hybrid: bool = False,
        openai_model: Optional[str] = None,
    ):
        self.embedding_model_name = embedding_model_name  # kept for compatibility
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_hybrid = use_hybrid
        self.openai_model = openai_model

        self.chunks: List[Chunk] = []
        self.retriever: Optional[TfidfRetriever] = None

        self.client = None
        if openai_model and OpenAI is not None and os.getenv("OPENAI_API_KEY"):
            self.client = OpenAI()

    def build_index(self, documents: List[Any]) -> None:
        all_chunks: List[Chunk] = []
        chunk_counter = 0

        for doc in documents:
            split_chunks = chunk_text(
                doc.text,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )

            for piece in split_chunks:
                chunk_counter += 1
                all_chunks.append(
                    Chunk(
                        chunk_id=f"chunk_{chunk_counter}",
                        text=piece,
                        metadata=doc.metadata,
                    )
                )

        self.chunks = all_chunks
        self.retriever = TfidfRetriever(self.chunks)

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        if self.retriever is None:
            raise RuntimeError("Index not built yet. Call build_index() first.")

        if self.use_hybrid:
            return self.retriever.hybrid_search(query, top_k=top_k)

        return self.retriever.dense_search(query, top_k=top_k)

    def generate_answer(self, query: str, retrieved: List[Tuple[Chunk, float]]) -> str:
        context_blocks: List[str] = []

        for chunk, score in retrieved:
            source = chunk.metadata.get("source", "unknown")
            page = chunk.metadata.get("page", "NA")
            context_blocks.append(
                f"[Source: {source}, Page: {page}, Score: {score:.4f}]\n{chunk.text}"
            )

        context = "\n\n".join(context_blocks)

        if self.client:
            prompt = f"""
You are a grounded RAG assistant.

Use ONLY the retrieved context below to answer the question.
Do not use outside knowledge.
If the answer is not supported by the context, say:
"I could not find enough support in the retrieved documents to answer confidently."

Include source references in the answer.

Question:
{query}

Retrieved Context:
{context}
"""
            response = self.client.chat.completions.create(
                model=self.openai_model,
                messages=[
                    {"role": "system", "content": "You answer only from provided evidence."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            return response.choices[0].message.content.strip()

        lines = ["Grounded extractive response from retrieved context:", ""]
        for i, (chunk, score) in enumerate(retrieved, start=1):
            source = chunk.metadata.get("source", "unknown")
            page = chunk.metadata.get("page", "NA")
            excerpt = chunk.text[:350].strip()
            lines.append(f"{i}. ({source}, page {page}, score={score:.4f}) {excerpt}")

        lines.append(
            "\nNote: No OPENAI_API_KEY detected, so the system returned an extractive grounded response."
        )
        return "\n".join(lines)