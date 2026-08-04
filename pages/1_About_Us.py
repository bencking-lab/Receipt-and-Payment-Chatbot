from __future__ import annotations

import streamlit as st

from src.auth import require_password_gate
from src.storage import get_index_metadata, ensure_dirs

st.set_page_config(page_title="About Us", page_icon="ℹ️", layout="wide")

require_password_gate()
ensure_dirs()

st.title("About Us")
st.markdown(
    """
This proof-of-concept demonstrates a controlled RAG assistant for Payments and Receipts processing.

### Project overview
The app helps users ask natural-language questions about internal processing procedures and receive answers grounded only in the uploaded knowledge base.

### Problem statement
Finance support teams often spend time answering repeat questions about payment requests, receipt requests, acknowledgements, cut-off timings, and related operational processes.

### Objectives
- Improve access to authoritative process knowledge
- Reduce email dependency
- Provide fast, consistent, and source-grounded responses
- Expose retrieval evidence for human review

### Business value
- Faster self-service for operational staff
- Reduced support burden
- More consistent guidance
- Better visibility into the sources behind each answer

### Architecture overview
- Document ingestion
- Chunking and embedding generation
- Vector storage in FAISS by default
- Semantic retrieval
- Prompt construction with retrieved evidence
- GPT response generation
- Confidence scoring and source display

### Technology stack
Python 3.12, Streamlit, LangChain components, OpenAI models, FAISS, optional ChromaDB, PyMuPDF, python-docx, Pandas, Plotly, Graphviz, and Markdown.

### Knowledge sources
The app uses only the uploaded documentation as its authoritative source of truth.

### Features
- Chatbot
- Intelligent search
- Suggested questions
- Source references
- Confidence score
- Feedback capture
- Admin controls
- Session memory

### Benefits
- Self-service access
- Better user experience
- Repeatable answers
- Traceable evidence

### Limitations
- Only as good as the supplied documents
- Retrieval can still miss context
- The model may produce incomplete answers when the knowledge base is sparse

### Future enhancements
- Metadata filters
- Question rewriting
- Multi-query retrieval
- Reranking
- Context compression
- RAG evaluation dashboard
"""
)

meta = get_index_metadata()
st.subheader("Current index status")
st.write(meta if meta else "No index has been built yet.")
