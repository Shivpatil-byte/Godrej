from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
import json
import re

from pypdf import PdfReader


@dataclass
class Document:
    text: str
    metadata: Dict[str, Any]


def clean_text(text: str) -> str:
    """Normalize extracted text."""
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_pdf(path: Path) -> List[Document]:
    """Load a PDF file page by page."""
    docs: List[Document] = []
    reader = PdfReader(str(path))

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = clean_text(text)

        if text:
            docs.append(
                Document(
                    text=text,
                    metadata={
                        "source": path.name,
                        "page": page_num,
                        "doc_type": "pdf",
                        "path": str(path),
                    },
                )
            )

    return docs


def load_text_file(path: Path) -> List[Document]:
    """Load TXT or MD file as a single document."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = clean_text(text)

    if not text:
        return []

    return [
        Document(
            text=text,
            metadata={
                "source": path.name,
                "page": None,
                "doc_type": path.suffix.lower().replace(".", ""),
                "path": str(path),
            },
        )
    ]


def load_documents(folder: Path) -> List[Document]:
    """Load all supported documents from a folder recursively."""
    all_docs: List[Document] = []

    for path in folder.rglob("*"):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            all_docs.extend(load_pdf(path))
        elif suffix in {".txt", ".md"}:
            all_docs.extend(load_text_file(path))

    return all_docs


def load_eval_queries(path: Path) -> List[Dict[str, Any]]:
    """Load evaluation query file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)