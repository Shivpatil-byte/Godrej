from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
EVAL_FILE = DATA_DIR / "eval_queries.json"

DEFAULT_EMBEDDING_MODEL = "tfidf"
OPENAI_MODEL = "gpt-4o-mini"
TOP_K = 5

CHUNKING_STRATEGIES = {
    "large_chunks": {
        "chunk_size": 1000,
        "chunk_overlap": 200,
    },
    "small_chunks": {
        "chunk_size": 350,
        "chunk_overlap": 75,
    },
}