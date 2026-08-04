from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Any
import hashlib

import fitz
import numpy as np
from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
import faiss

from .config import SETTINGS
from .storage import ensure_dirs, set_index_metadata, load_json


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    source_name: str
    source_type: str
    page: int | None
    chunk_number: int
    section: str
    metadata: dict[str, Any]


def _safe_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def load_text_files(folder: Path) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for pattern in SETTINGS.docs_glob:
        for path in sorted(folder.glob(pattern)):
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                docs.extend(extract_pdf(path))
            elif suffix == ".docx":
                docs.extend(extract_docx(path))
            else:
                docs.append({
                    "text": path.read_text(encoding="utf-8", errors="ignore"),
                    "source_name": path.name,
                    "source_type": suffix.lstrip("."),
                    "page": None,
                })
    return docs


def extract_pdf(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    doc = fitz.open(path)
    for page_idx, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if not text:
            continue
        items.append({
            "text": text,
            "source_name": path.name,
            "source_type": "pdf",
            "page": page_idx,
        })
    return items


def extract_docx(path: Path) -> list[dict[str, Any]]:
    doc = DocxDocument(path)
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    text = "\n".join(paras)
    return [{
        "text": text,
        "source_name": path.name,
        "source_type": "docx",
        "page": None,
    }]


def build_chunks(raw_docs: list[dict[str, Any]]) -> list[ChunkRecord]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=SETTINGS.chunk_size,
        chunk_overlap=SETTINGS.chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
    )
    chunks: list[ChunkRecord] = []
    for idx, item in enumerate(raw_docs):
        source_text = item["text"].strip()
        if not source_text:
            continue
        split_docs = splitter.create_documents([source_text])
        for chunk_num, split_doc in enumerate(split_docs, start=1):
            text = split_doc.page_content.strip()
            if not text:
                continue
            section = f"Page {item['page']}" if item.get("page") else "Document"
            chunk_id = f"{_safe_hash(item['source_name'])}-{idx}-{chunk_num}"
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    text=text,
                    source_name=item["source_name"],
                    source_type=item["source_type"],
                    page=item.get("page"),
                    chunk_number=chunk_num,
                    section=section,
                    metadata={
                        "source_name": item["source_name"],
                        "source_type": item["source_type"],
                        "page": item.get("page"),
                        "chunk_number": chunk_num,
                        "section": section,
                        "chunk_id": chunk_id,
                    },
                )
            )
    return chunks


def _load_secrets_key(name: str) -> str | None:
    try:
        import streamlit as st
        return st.secrets.get(name, None)
    except Exception:
        return None


def _openai_client() -> OpenAI:
    api_key = SETTINGS.openai_api_key or _load_secrets_key("openai_api_key")
    if not api_key:
        raise RuntimeError("Missing OpenAI API key. Set OPENAI_API_KEY or streamlit secrets openai_api_key.")
    return OpenAI(api_key=api_key)


def embed_texts(texts: list[str], model: str | None = None) -> np.ndarray:
    client = _openai_client()
    model = model or SETTINGS.default_embedding_model
    resp = client.embeddings.create(model=model, input=texts)
    vectors = np.array([d.embedding for d in resp.data], dtype=np.float32)
    return vectors


def normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return vectors / norms


def build_faiss_index(chunks: list[ChunkRecord], embedding_model: str | None = None) -> dict[str, Any]:
    ensure_dirs()
    if not chunks:
        raise ValueError("No chunks were produced from the knowledge base.")
    texts = [chunk.text for chunk in chunks]
    vectors = embed_texts(texts, model=embedding_model)
    vectors = normalise(vectors)
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    faiss.write_index(index, str(SETTINGS.faiss_index_path))
    metadata = {
        "created_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "num_documents": len({c.source_name for c in chunks}),
        "num_chunks": len(chunks),
        "num_embeddings": len(chunks),
        "embedding_model": embedding_model or SETTINGS.default_embedding_model,
        "vector_db": "faiss",
        "chunks": [chunk.__dict__ for chunk in chunks],
    }
    set_index_metadata(metadata)
    return metadata


def build_chroma_index(chunks: list[ChunkRecord], embedding_model: str | None = None) -> dict[str, Any]:
    ensure_dirs()
    try:
        import chromadb
    except Exception as exc:
        raise RuntimeError("ChromaDB is not available in this environment.") from exc

    model = embedding_model or SETTINGS.default_embedding_model
    chroma_client = chromadb.PersistentClient(path=str(SETTINGS.chroma_dir))
    collection = chroma_client.get_or_create_collection(name="payments_receipts_rag")
    try:
        collection.delete(where={})
    except Exception:
        pass
    texts = [c.text for c in chunks]
    vectors = embed_texts(texts, model=model)
    ids = [c.chunk_id for c in chunks]
    metadatas = [c.metadata for c in chunks]
    collection.add(ids=ids, documents=texts, embeddings=vectors.tolist(), metadatas=metadatas)
    metadata = {
        "created_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "num_documents": len({c.source_name for c in chunks}),
        "num_chunks": len(chunks),
        "num_embeddings": len(chunks),
        "embedding_model": model,
        "vector_db": "chroma",
        "chunks": [chunk.__dict__ for chunk in chunks],
    }
    set_index_metadata(metadata)
    return metadata


def ingest_knowledge_base() -> dict[str, Any]:
    ensure_dirs()
    raw_docs = load_text_files(SETTINGS.knowledge_base_dir)
    if not raw_docs:
        raise FileNotFoundError(
            f"No supported documents found in {SETTINGS.knowledge_base_dir}. "
            "Add PDF, DOCX, TXT, or MD files to the knowledge_base folder."
        )
    chunks = build_chunks(raw_docs)
    if SETTINGS.vector_db == "chroma":
        return build_chroma_index(chunks)
    return build_faiss_index(chunks)


def load_metadata_cache() -> dict[str, Any]:
    return load_json(SETTINGS.faiss_meta_path, {})
