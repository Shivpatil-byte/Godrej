# Nestlé Reporting RAG System with Retrieval Benchmarking

## Overview
This project implements a Retrieval-Augmented Generation (RAG) pipeline on a curated corpus of official Nestlé reporting documents, such as annual reviews and sustainability-related reports. The system retrieves the most relevant document chunks for a user query and generates answers grounded only in the retrieved evidence.

In addition to question answering, the project benchmarks retrieval quality across different chunking strategies and supports optional hybrid retrieval using dense vector search and BM25.

The main goal of this project is to study how retrieval design choices affect relevance, grounding, and hallucination risk in a domain-specific RAG system.

---

## Assignment Context
This project was developed for **Question 4 (Option B)** of the **Godrej AI Intern Hackathon assignment**.

The task requires:
- building a working RAG-based system,
- evaluating retrieval performance on at least 10 test queries,
- comparing at least one experimental variable such as chunking strategy or retrieval method,
- and discussing limitations, hallucination risks, and possible improvements.

---

## Problem Statement
Large language models are useful for answering natural-language questions, but they can hallucinate when they do not have reliable supporting context. This project addresses that issue by building a Retrieval-Augmented Generation system over a curated set of Nestlé reports.

The system first retrieves relevant evidence from the document corpus and then generates an answer only from that evidence. This improves transparency, grounding, and reliability compared to free-form generation.

---

## Features
- Document ingestion from **PDF, TXT, and Markdown** files
- Text cleaning and preprocessing
- Overlapping chunk generation
- Dense embedding generation using **Sentence Transformers**
- **FAISS-based** vector retrieval
- Optional **hybrid retrieval** using FAISS + BM25
- Grounded answer generation using retrieved context
- Retrieval benchmarking on curated evaluation queries
- Comparison across chunking strategies
- Evaluation metrics:
  - Precision@K
  - Recall@K
  - Hit Rate@K
  - Mean Reciprocal Rank (MRR)

---

## Project Structure

```text
rag_benchmarking/
│
├── data/
│   ├── docs/                  # Nestlé source documents used in the corpus
│   └── eval_queries.json      # evaluation queries, expected answers, relevant sources
│
├── src/
│   ├── config.py              # configuration and experiment settings
│   ├── data_loader.py         # document loading and preprocessing
│   ├── rag_pipeline.py        # chunking, embedding, indexing, retrieval, answering
│   ├── benchmark.py           # retrieval evaluation logic and metrics
│   └── cli.py                 # command-line interface
│
├── requirements.txt
└── README.md

Corpus:

The corpus for this project consists of official Nestlé reporting documents, primarily: annual reviews, annual reports, sustainability or shared-value style reports, and related official corporate reporting documents.
All source documents are stored in: data/docs/

Using a single-company official corpus helps: reduce noise, improve retrieval consistency, make evaluation easier, and lower hallucination risk.

Methodology:

The system follows these stages:
1. Document Ingestion: Documents are loaded from the local corpus directory and parsed into raw text.
Supported formats: PDF,TXT, MD

2. Text Cleaning: The extracted text is cleaned by:
Removing invalid characters, reducing excessive whitespace, and normalizing formatting before chunking.

3. Chunking: Documents are split into overlapping chunks so that retrieval becomes more precise while preserving local context. This project compares two chunking strategies:
Large Chunks 
chunk size: 1000
overlap: 200

Small Chunks
chunk size: 350
overlap: 75

4. Embedding Generation: Each chunk is converted into a dense vector representation using a Sentence Transformer model.
Default embedding model:
sentence-transformers/all-MiniLM-L6-v2

5. Indexing: Chunk embeddings are stored in a FAISS vector index for efficient similarity search.

6. Retrieval: For each query, the system retrieves the top-k most relevant chunks using:
dense retrieval with FAISS, optional hybrid retrieval using dense search + BM25.

7. Answer Generation: The answer is generated only from the retrieved context.
If an OpenAI API key is available, the system produces a synthesized grounded response. Otherwise, it produces an extractive response directly from the retrieved chunks.

8. Benchmarking: The retrieval system is benchmarked on a manually curated evaluation set of 10+ queries to compare retrieval quality across experimental settings.

Experimental Setup:
The primary comparison in this project is between two chunking strategies:
Strategy A: Large chunks
Strategy B: Small chunks

This comparison helps analyze the trade-off between:
context preservation, retrieval specificity, and overall retrieval quality.

Optional additional comparison:
Dense retrieval only
Hybrid retrieval (dense + BM25)
Default retrieval depth:
Top-K = 5

Evaluation: The system is evaluated using a curated set of 10+ test queries stored in:
data/eval_queries.json
Each evaluation item contains:
a user query, an expected answer, and the relevant source documents.

Retrieval Metrics:

The following metrics are used:

Precision@K
Measures how many retrieved top-k results are relevant.

Recall@K
Measures how many relevant documents are retrieved in the top-k results.

Hit Rate@K
Indicates whether at least one relevant document appears in the top-k results.

Mean Reciprocal Rank (MRR)
Rewards systems that rank a relevant document earlier.

The benchmarking pipeline computes these metrics per query and also aggregates them across strategies.

Hallucination Mitigation: A major objective of this project is to reduce hallucination and improve grounding.
The system uses the following safeguards:
answers are generated only from retrieved context, retrieved chunks preserve source metadata, unsupported questions can be answered with an insufficient-evidence response, retrieval quality is measured separately from generation quality, and the retrieval step can be inspected in demo mode.

This ensures that the system behaves as a retrieval-grounded assistant rather than a free-form generative model.


Installation:
1.Install dependencies using:
'pip install -r requirements.txt'

2.OpenAI API Key
If you want the system to generate synthesized grounded answers using OpenAI, set your API key.
'set OPENAI_API_KEY=your_api_key'

If no API key is set, the system will still work, but it will return an extractive grounded response instead of an LLM-synthesized answer.


Usage
1. Add source documents
Place all Nestlé source documents inside:
'data/docs/'

2. Add evaluation queries
Prepare the evaluation file:
'data/eval_queries.json'

3.Run benchmark mode
This evaluates retrieval quality and saves benchmark outputs.
'python -m src.cli --mode benchmark'

4. Run benchmark with hybrid retrieval
'python -m src.cli --mode benchmark --hybrid'

5.Run interactive chat / demo mode
python -m src.cli --mode chat --strategy large_chunks

6. Run chat mode with hybrid retrieval
'python -m src.cli --mode chat --strategy large_chunks --hybrid'

7. Run chat mode with small-chunk strategy
'7. Run chat mode with small-chunk strategy'


Outputs:
Running benchmark mode generates:
benchmark_detailed.csv
benchmark_summary.csv
benchmark_detailed.csv

Contains:
query id
query text
retrieved sources
expected answer
precision@k
recall@k
hit rate@k
MRR
benchmark_summary.csv

Contains aggregated retrieval metrics for each strategy.

These files are useful for:
report preparation, result comparison, and presentation/demo screenshots.

Example Questions
The system is designed to answer questions such as:

What sustainability priorities are highlighted in Nestlé’s reports?

How does Nestlé describe digital transformation in operations?

Which reports mention sourcing, resilience, or supply chain challenges?

What commitments are mentioned around emissions, packaging, or responsible sourcing?

How do themes differ across multiple Nestlé reports or years?


Results Summary: The benchmarking framework compares retrieval quality across chunking strategies and optional retrieval methods.

The final report should summarize: which chunking strategy performed best,
whether hybrid retrieval improved results, and what trade-offs were observed.

Note: Final metric values depend on the selected document corpus and evaluation set. This repository provides the benchmarking pipeline, but actual results are obtained only after running the experiments.

Limitations: Retrieval quality depends heavily on the relevance and quality of the selected corpus.Chunking strategy strongly affects both retrieval precision and context preservation.
The current implementation is designed for a relatively small curated dataset, not a large-scale production system.
Grounded generation quality is limited by retrieval quality.
PDF parsing quality may vary depending on document formatting.
Hybrid retrieval is supported but may require tuning for best performance.

Future Improvements:
Add reranking for improved retrieval precision
Compare multiple embedding models
Add metadata-aware filtering
Improve PDF parsing and page-aware chunking
Add answer faithfulness / groundedness evaluation
Include latency and cost benchmarking
Expand corpus size and document diversity
Build a lightweight web interface for easier demonstration

Reproducibility Notes

To reproduce results consistently:
keep the dataset fixed across experiments,
use the same evaluation query set,
do not modify chunking parameters during comparison unless benchmarking them intentionally,
and record the exact retrieval settings used in the final report.
This is important because the project includes retrieval benchmarking and comparative analysis.