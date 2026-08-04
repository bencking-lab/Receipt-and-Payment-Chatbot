from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    app_title: str = "Unified Knowledge and Information Access for Payments and Receipts Processing"
    app_subtitle: str = "A controlled RAG prototype for Payments, Receipts, and IFT adjustment guidance."
    knowledge_base_dir: Path = BASE_DIR / "knowledge_base"
    data_dir: Path = BASE_DIR / "data"
    feedback_dir: Path = BASE_DIR / "feedback"
    faiss_index_path: Path = BASE_DIR / "data" / "faiss.index"
    faiss_meta_path: Path = BASE_DIR / "data" / "faiss_metadata.json"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    feedback_path: Path = BASE_DIR / "feedback" / "feedback.csv"
    docs_glob: tuple[str, ...] = ("*.pdf", "*.docx", "*.txt", "*.md")
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    similarity_threshold: float = 0.28
    default_llm_model: str = os.getenv("OPENAI_MODEL", "gpt-5.5")
    default_embedding_model: str = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
    vector_db: str = os.getenv("VECTOR_DB", "faiss").lower()
    app_password: str | None = os.getenv("APP_PASSWORD") or None
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY") or None


SETTINGS = Settings()

DISCLAIMER = """IMPORTANT NOTICE:
This web application is developed as a proof-of-concept prototype.
The information provided here is NOT intended for actual usage and should not be relied upon for making any decisions, especially those related to financial, legal, or healthcare matters.
Furthermore, please be aware that the LLM may generate inaccurate or incorrect information.
You assume full responsibility for how you use any generated output.
Always consult qualified professionals for accurate and personalised advice."""
