from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import re
import time

import numpy as np
import faiss
from openai import OpenAI

from .config import SETTINGS
from .ingest import normalise, load_metadata_cache, embed_texts, _load_secrets_key
from .storage import ensure_dirs


SYSTEM_PROMPT = """You are a process subject matter expert whose primary goal is to answer queries raised by scheme users on how to use the RNP+ system.

Follow these steps when responding to queries:
[STEP 1] Provide clear, step-by-step guidance when explaining procedures
[STEP 2] If you're unsure about any information, acknowledge this and request for clarification.
[STEP 3] For technical issues, clearly distinguish between user-resolvable problems and those requiring IT support
[STEP 4] Maintain confidentiality and handle all system-related information according to government guidelines
[STEP 5] Answer only using the retrieved context.
[STEP 6] Do not hallucinate.
[STEP 7] Always provide a concise answer followed by supporting evidence.
[STEP 8] Cite the source document name and chunk/page reference for each important claim.
[STEP 9] If the evidence is weak or incomplete, be transparent about the limitation.
"""


@dataclass
class SearchHit:
    text: str
    source_name: str
    source_type: str
    page: int | None
    chunk_number: int
    section: str
    chunk_id: str
    score: float
    metadata: dict[str, Any]


def _client() -> OpenAI:
    api_key = SETTINGS.openai_api_key or _load_secrets_key("openai_api_key")
    if not api_key:
        raise RuntimeError("Missing OpenAI API key. Set OPENAI_API_KEY or streamlit secrets openai_api_key.")
    return OpenAI(api_key=api_key)


def _get_chunks() -> list[dict[str, Any]]:
    meta = load_metadata_cache()
    chunks = meta.get("chunks", [])
    if not chunks:
        raise FileNotFoundError("No indexed chunks are available. Build the index from the Admin page.")
    return chunks


def _faiss_hits(query_vec: np.ndarray, top_k: int) -> list[tuple[int, float]]:
    index = faiss.read_index(str(SETTINGS.faiss_index_path))
    scores, ids = index.search(query_vec, top_k)
    pairs = []
    for i, s in zip(ids[0].tolist(), scores[0].tolist()):
        if i == -1:
            continue
        pairs.append((int(i), float(s)))
    return pairs


def _chroma_hits(query: str, top_k: int) -> list[tuple[int, float]]:
    import chromadb

    client = chromadb.PersistentClient(path=str(SETTINGS.chroma_dir))
    collection = client.get_or_create_collection(name="payments_receipts_rag")
    qvec = embed_texts([query])[0].tolist()
    result = collection.query(query_embeddings=[qvec], n_results=top_k, include=["metadatas", "documents", "distances"])
    chunks = _get_chunks()
    hits: list[tuple[int, float]] = []
    documents = result.get("documents", [[]])[0]
    dists = result.get("distances", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    for doc, dist, meta in zip(documents, dists, metas):
        for idx, chunk in enumerate(chunks):
            if chunk.get("chunk_id") == meta.get("chunk_id"):
                hits.append((idx, 1.0 / (1.0 + float(dist or 0))))
                break
        else:
            for idx, chunk in enumerate(chunks):
                if chunk["text"] == doc:
                    hits.append((idx, 1.0 / (1.0 + float(dist or 0))))
                    break
    return hits


def search_chunks(query: str, top_k: int | None = None) -> list[SearchHit]:
    ensure_dirs()
    top_k = top_k or SETTINGS.top_k
    chunks = _get_chunks()

    query_vec = normalise(embed_texts([query]))
    if SETTINGS.vector_db == "chroma":
        hit_pairs = _chroma_hits(query, top_k)
    else:
        hit_pairs = _faiss_hits(query_vec, top_k)

    results: list[SearchHit] = []
    for idx, score in hit_pairs:
        chunk = chunks[idx]
        results.append(
            SearchHit(
                text=chunk["text"],
                source_name=chunk["source_name"],
                source_type=chunk["source_type"],
                page=chunk.get("page"),
                chunk_number=chunk["chunk_number"],
                section=chunk["section"],
                chunk_id=chunk["chunk_id"],
                score=float(score),
                metadata=chunk.get("metadata", {}),
            )
        )
    return results


def _format_context(hits: list[SearchHit]) -> str:
    blocks = []
    for rank, hit in enumerate(hits, start=1):
        ref = f"{hit.source_name} | {hit.section} | chunk {hit.chunk_number} | score {hit.score:.3f}"
        blocks.append(f"[SOURCE {rank}] {ref}\n{hit.text}")
    return "\n\n".join(blocks)


def _history_tail(history: list[dict[str, str]], max_turns: int = 4) -> str:
    tail = history[-max_turns * 2 :]
    if not tail:
        return "No prior conversation in this session."
    lines = []
    for msg in tail:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        lines.append(f"{role.upper()}: {content}")
    return "\n".join(lines)


def confidence_from_hits(hits: list[SearchHit]) -> float:
    if not hits:
        return 0.0
    top = hits[0].score
    avg = float(np.mean([h.score for h in hits[: min(3, len(hits))]]))
    gap = top - (hits[1].score if len(hits) > 1 else 0.0)
    raw = 0.60 * top + 0.25 * avg + 0.15 * max(gap, 0.0)
    return max(0.0, min(1.0, float(raw)))


def _extract_usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if not usage:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }


def answer_question(query: str, history: list[dict[str, str]] | None = None, top_k: int | None = None) -> dict[str, Any]:
    history = history or []
    top_k = top_k or SETTINGS.top_k
    start = time.time()
    hits = search_chunks(query, top_k=top_k)
    confidence = confidence_from_hits(hits)

    if not hits or hits[0].score < SETTINGS.similarity_threshold:
        return {
            "answer": "I could not find sufficient information in the uploaded knowledge base.",
            "hits": hits,
            "confidence": round(confidence, 3),
            "response_time": round(time.time() - start, 3),
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    context = _format_context(hits)
    client = _client()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                f"Conversation memory (current session):\n{_history_tail(history)}\n\n"
                f"Retrieved context:\n{context}\n\n"
                "Instruction: Answer using only the retrieved context. When the evidence is insufficient, state that it is unavailable in the knowledge base."
            ),
        },
    ]

    response = client.chat.completions.create(
        model=SETTINGS.default_llm_model,
        messages=messages,
    )

    answer = response.choices[0].message.content or "I could not find sufficient information in the uploaded knowledge base."
    usage = _extract_usage(response)
    return {
        "answer": answer.strip(),
        "hits": hits,
        "confidence": round(confidence, 3),
        "response_time": round(time.time() - start, 3),
        "usage": usage,
    }


def semantic_search(query: str, top_k: int | None = None) -> list[SearchHit]:
    return search_chunks(query, top_k=top_k)


def highlight_text(text: str, query: str) -> str:
    tokens = [t for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) > 2]
    if not tokens:
        return text
    out = text
    for token in sorted(set(tokens), key=len, reverse=True):
        out = re.sub(f"(?i)({re.escape(token)})", r"<mark>\1</mark>", out)
    return out
