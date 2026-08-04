from __future__ import annotations

from datetime import datetime
from pathlib import Path
import csv
import json
from typing import Any

import pandas as pd

from .config import SETTINGS


def ensure_dirs() -> None:
    SETTINGS.data_dir.mkdir(parents=True, exist_ok=True)
    SETTINGS.feedback_dir.mkdir(parents=True, exist_ok=True)
    SETTINGS.knowledge_base_dir.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def load_feedback() -> pd.DataFrame:
    ensure_dirs()
    if not SETTINGS.feedback_path.exists():
        return pd.DataFrame(columns=["timestamp", "question", "answer", "rating", "source_refs", "confidence"])
    return pd.read_csv(SETTINGS.feedback_path)


def append_feedback(question: str, answer: str, rating: str, source_refs: str, confidence: float) -> None:
    ensure_dirs()
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "answer": answer,
        "rating": rating,
        "source_refs": source_refs,
        "confidence": confidence,
    }
    exists = SETTINGS.feedback_path.exists()
    with SETTINGS.feedback_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def set_index_metadata(metadata: dict[str, Any]) -> None:
    save_json(SETTINGS.faiss_meta_path, metadata)


def get_index_metadata() -> dict[str, Any]:
    return load_json(SETTINGS.faiss_meta_path, {})


def clear_chat_state() -> None:
    import streamlit as st

    keys = [k for k in st.session_state.keys() if k.startswith("chat_") or k in {
        "messages",
        "current_query",
        "search_query",
        "pending_question",
        "search_results",
        "last_answer",
        "last_sources",
        "last_confidence",
        "prompt_tokens",
        "completion_tokens",
    }]
    for key in keys:
        del st.session_state[key]
