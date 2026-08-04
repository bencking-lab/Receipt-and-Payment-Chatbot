from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.auth import require_password_gate
from src.config import SETTINGS, DISCLAIMER
from src.ingest import ingest_knowledge_base
from src.rag import answer_question, semantic_search, highlight_text
from src.storage import (
    append_feedback,
    clear_chat_state,
    ensure_dirs,
    get_index_metadata,
)


st.set_page_config(
    page_title="Unified Knowledge and Information Access",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    .soft-card {
        background: white;
        border: 1px solid #e4ebf5;
        border-radius: 18px;
        padding: 16px;
        box-shadow: 0 8px 24px rgba(21, 44, 84, 0.05);
    }
    .source-box {
        background: #fbfdff;
        border: 1px solid #dce7f5;
        border-radius: 14px;
        padding: 12px;
        margin-bottom: 10px;
    }
    .muted { color: #667085; }
    .tiny { font-size: 0.92rem; }
    mark {background: #fff2a8; padding: 0 3px; border-radius: 4px;}
</style>
"""

SUGGESTED_QUESTIONS = [
    "How do I create a Receipt Request?",
    "When should I use IFT Adjustment?",
    "What is the cut-off timing for Payment Requests?",
    "What are the required fields for a GIRO Payment?",
    "How do I cancel a Receipt Request?",
    "How do I acknowledge payment settlements?",
    "How do I onboard a new receipt type?",
]


def init_state() -> None:
    defaults = {
        "messages": [],
        "main_query": "",
        "search_query": "",
        "pending_question": "",
        "last_answer": "",
        "last_sources": [],
        "last_confidence": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def kb_stats() -> dict[str, object]:
    meta = get_index_metadata()
    return {
        "last_indexed": meta.get("created_at", "Not indexed yet"),
        "documents": meta.get("num_documents", 0),
        "chunks": meta.get("num_chunks", 0),
        "embeddings": meta.get("num_embeddings", 0),
        "embedding_model": meta.get("embedding_model", SETTINGS.default_embedding_model),
        "vector_db": meta.get("vector_db", SETTINGS.vector_db.upper()),
    }


def render_disclaimer() -> None:
    st.warning(DISCLAIMER)


def sidebar_panel() -> None:
    st.sidebar.header("Navigation")
    st.sidebar.info("Use the pages listed in the sidebar for Home, About Us, Methodology, and Admin.")
    st.sidebar.divider()
    stats = kb_stats()
    st.sidebar.subheader("System status")
    st.sidebar.write(f"Vector DB: **{stats['vector_db']}**")
    st.sidebar.write(f"Model: **{stats['embedding_model']}**")
    st.sidebar.write(f"Last indexed: **{stats['last_indexed']}**")
    st.sidebar.write("Password gate: **enabled**" if SETTINGS.app_password else "Password gate: **disabled**")
    st.sidebar.divider()
    if st.sidebar.button("Clear chat"):
        clear_chat_state()
        st.rerun()


def render_metrics(stats: dict[str, object]) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last indexed date", str(stats["last_indexed"]))
    c2.metric("Documents", str(stats["documents"]))
    c3.metric("Chunks", str(stats["chunks"]))
    c4.metric("Embeddings", str(stats["embeddings"]))


def set_query(question: str) -> None:
    st.session_state.main_query = question
    st.session_state.search_query = question
    st.session_state.pending_question = question


def render_suggested_questions() -> None:
    st.subheader("Suggested questions")
    cols = st.columns(2)
    for idx, question in enumerate(SUGGESTED_QUESTIONS):
        with cols[idx % 2]:
            st.button(
                question,
                key=f"suggest_{idx}",
                use_container_width=True,
                on_click=set_query,
                args=(question,),
            )
    

def render_search_results(query: str) -> None:
    hits = semantic_search(query, top_k=SETTINGS.top_k)
    if not hits:
        st.info("No matching sections were found.")
        return

    st.subheader("Matched sections")
    for hit in hits:
        with st.container(border=True):
            st.markdown(f"**{hit.source_name}**")
            st.caption(f"{hit.section} • chunk {hit.chunk_number} • similarity {hit.score:.3f}")
            st.markdown(highlight_text(hit.text[:1200], query), unsafe_allow_html=True)
            with st.expander("Show full retrieved chunk"):
                st.markdown(highlight_text(hit.text, query), unsafe_allow_html=True)


def render_chat_and_search() -> None:
    if st.session_state.pending_question and not st.session_state.search_query:
        st.session_state.search_query = st.session_state.pending_question

    query = st.text_input(
        "Search or ask a question",
        value=st.session_state.search_query,
        placeholder="Ask about payments, receipts, or IFT adjustments...",
        key="main_query",
    )

    button_cols = st.columns([1, 1, 3])
    with button_cols[0]:
        ask = st.button("Ask chatbot", use_container_width=True, type="primary")
    with button_cols[1]:
        search = st.button("Semantic search only", use_container_width=True)

    if query:
        st.session_state.search_query = query

    if ask and query:
        try:
            result = answer_question(query, history=st.session_state.messages)
            st.session_state.last_answer = result["answer"]
            st.session_state.last_sources = result["hits"]
            st.session_state.last_confidence = result["confidence"]
            st.session_state.prompt_tokens = result["usage"]["prompt_tokens"]
            st.session_state.completion_tokens = result["usage"]["completion_tokens"]
            st.session_state.messages.append({"role": "user", "content": query})
            st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
        except Exception as exc:
            st.error(str(exc))
            return

    if search and query:
        st.session_state.last_sources = semantic_search(query, top_k=SETTINGS.top_k)

    if st.session_state.messages:
        st.subheader("Chat history")

        #show newest messages first, up to 8 messages
        for msg in reversed(st.session_state.messages[-8:]):
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    if st.session_state.last_answer:
        st.subheader("Latest answer")
        st.markdown(st.session_state.last_answer)

        c1, c2, c3 = st.columns(3)
        c1.metric("Confidence", f"{st.session_state.last_confidence:.2f}")
        c2.metric("Prompt tokens", st.session_state.prompt_tokens)
        c3.metric("Completion tokens", st.session_state.completion_tokens)

        st.markdown("**Sources used**")
        if st.session_state.last_sources:
            for hit in st.session_state.last_sources:
                with st.container(border=True):
                    st.markdown(f"**{hit.source_name}**")
                    st.caption(f"{hit.section} • chunk {hit.chunk_number} • similarity {hit.score:.3f}")
                    st.write(hit.text[:500] + ("..." if len(hit.text) > 500 else ""))

        with st.expander("Retrieved chunks"):
            for hit in st.session_state.last_sources:
                st.markdown(
                    f"""
                    <div class="source-box">
                    <strong>{hit.source_name}</strong><br/>
                    <span class="muted">{hit.section} • chunk {hit.chunk_number} • similarity {hit.score:.3f}</span>
                    <pre style="white-space: pre-wrap; margin-top: 8px;">{hit.text}</pre>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        feedback_cols = st.columns(2)
        source_refs = "; ".join([f"{h.source_name}|p{h.page or '-'}|c{h.chunk_number}" for h in st.session_state.last_sources])
        with feedback_cols[0]:
            if st.button("Helpful", key="helpful_btn", use_container_width=True):
                append_feedback(
                    question=query,
                    answer=st.session_state.last_answer,
                    rating="Helpful",
                    source_refs=source_refs,
                    confidence=float(st.session_state.last_confidence),
                )
                st.success("Feedback saved.")
        with feedback_cols[1]:
            if st.button("Not Helpful", key="not_helpful_btn", use_container_width=True):
                append_feedback(
                    question=query,
                    answer=st.session_state.last_answer,
                    rating="Not Helpful",
                    source_refs=source_refs,
                    confidence=float(st.session_state.last_confidence),
                )
                st.success("Feedback saved.")

    if query and search:
        with st.expander("Semantic search results"):
            render_search_results(query)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    ensure_dirs()
    require_password_gate()
    init_state()
    sidebar_panel()

    stats = kb_stats()
    st.title("Unified Knowledge and Information Access for Payments and Receipts Processing")
    st.caption(SETTINGS.app_subtitle)
    render_disclaimer()
    render_metrics(stats)

    c1, c2 = st.columns([1.2, 0.8])
    with c1:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        render_suggested_questions()
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Knowledge base statistics")
        st.write(f"Documents: **{stats['documents']}**")
        st.write(f"Chunks: **{stats['chunks']}**")
        st.write(f"Embeddings: **{stats['embeddings']}**")
        st.write(f"Vector DB: **{stats['vector_db']}**")
        st.write(f"Embedding model: **{stats['embedding_model']}**")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### Chatbot and Intelligent Search")
    render_chat_and_search()

    meta = get_index_metadata()
    chunks = meta.get("chunks", [])
    if chunks:
        counts = pd.DataFrame(chunks).groupby("source_name").size().reset_index(name="chunks")
        fig = px.bar(counts, x="source_name", y="chunks", title="Chunks per document", labels={"source_name": "Document", "chunks": "Chunks"})
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    try:
        meta = get_index_metadata()
        if not meta:
            ingest_knowledge_base()
    except Exception:
        pass
    main()
