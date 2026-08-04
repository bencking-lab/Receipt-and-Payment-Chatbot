from __future__ import annotations

import streamlit as st

from src.auth import require_password_gate
from src.config import SETTINGS
from src.ingest import ingest_knowledge_base
from src.storage import clear_chat_state, ensure_dirs, get_index_metadata, load_feedback

st.set_page_config(page_title="Admin", page_icon="🛠️", layout="wide")

require_password_gate()
ensure_dirs()

st.title("Admin")
st.markdown("Use this page to inspect the knowledge base and manage the app state.")

meta = get_index_metadata()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Documents", meta.get("num_documents", 0))
c2.metric("Chunks", meta.get("num_chunks", 0))
c3.metric("Embeddings", meta.get("num_embeddings", 0))
c4.metric("Vector DB", meta.get("vector_db", SETTINGS.vector_db.upper()))

st.write("Embedding model:", meta.get("embedding_model", SETTINGS.default_embedding_model))
st.write("LLM model:", SETTINGS.default_llm_model)
st.write("Vector database status:", "Ready" if meta else "Not indexed")

left, right = st.columns(2)
with left:
    if st.button("Re-index"):
        with st.spinner("Rebuilding the vector store..."):
            new_meta = ingest_knowledge_base()
            st.success(f"Re-indexed {new_meta['num_documents']} documents.")
            st.rerun()
with right:
    if st.button("Clear chat"):
        clear_chat_state()
        st.success("Chat state cleared.")
        st.rerun()

st.subheader("Feedback log")
feedback_df = load_feedback()
st.dataframe(feedback_df, use_container_width=True, hide_index=True)
