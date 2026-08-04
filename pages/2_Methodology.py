from __future__ import annotations

import streamlit as st

from src.auth import require_password_gate
from src.storage import get_index_metadata, ensure_dirs

st.set_page_config(page_title="Methodology", page_icon="🧭", layout="wide")

require_password_gate()
ensure_dirs()

st.title("Methodology")

st.markdown(
    """
This page provides a comprehensive explanation of the application's data flows and implementation details.

## 1. End-to-end data flow

The application follows a controlled Retrieval-Augmented Generation (RAG) flow:

1. **Document ingestion**  
   The app reads the authoritative Payments, Receipts, and IFT documents from the `knowledge_base/` folder.

2. **Text extraction**  
   PDFs are read page by page using PyMuPDF, and Word documents are converted to text with `python-docx`.

3. **Chunking**  
   The extracted text is split into overlapping chunks of about 800 characters so that important context is not lost across section boundaries.

4. **Embedding generation**  
   Each chunk is converted into a numeric vector using the configured OpenAI embedding model.

5. **Vector storage**  
   The vectors are stored in FAISS by default, with ChromaDB available as an optional alternative.

6. **Query processing**  
   When a user asks a question or performs a semantic search, the query is embedded into the same vector space.

7. **Retrieval**  
   The application retrieves the most similar chunks, ranks them by similarity, and surfaces the highest-scoring context.

8. **Prompt construction**  
   For chatbot use cases, the retrieved chunks, system instructions, and current session conversation are combined into a single prompt.

9. **Response generation**  
   The LLM answers only from the retrieved evidence and returns the result with citations, confidence information, and supporting source references.

10. **Evaluation and feedback**  
    The app exposes retrieved chunks, similarity scores, token usage, response time, and user feedback to support review and iterative improvement.

## 2. Implementation details

### Document ingestion
The ingestion pipeline supports PDF, DOCX, TXT, and Markdown files. The documents are treated as the sole source of truth for answers.

### Chunking
Chunking is intentionally conservative so that each chunk remains readable and relevant. Overlap is used to keep related sentences together when a chunk boundary occurs.

### Embeddings
Embeddings are generated once during indexing and reused during retrieval. This reduces repeated processing and keeps search fast.

### Vector storage
FAISS is used as the default local vector database because it is simple, fast, and suitable for a proof-of-concept deployment. ChromaDB is supported as an alternative for teams that prefer a persistent local collection.

### Retrieval and ranking
The query embedding is compared against stored chunk embeddings. The top-K chunks are returned with similarity scores so the user can inspect the evidence behind the answer.

### Prompt engineering
The system prompt instructs the model to:
- answer only from retrieved context,
- avoid hallucination,
- say when the knowledge base is insufficient,
- provide concise answers with supporting evidence.

### Conversation memory
The app retains the current session's conversation history so follow-up questions can be answered in context.

### Confidence scoring
Confidence is derived from the retrieval scores of the top matches. It is displayed to help users understand how strong the retrieved evidence appears to be.

### Evaluation
The app exposes:
- retrieved chunks,
- source document names,
- similarity scores,
- prompt token count,
- completion token count,
- response time,
- user feedback.

## 3. Use case flowcharts

### Use case A: Chat with information
This flow shows how a user question becomes a grounded answer.

```text
User Question
↓
Embedding
↓
Semantic Search
↓
Retrieve Top K
↓
Prompt Construction
↓
GPT
↓
Response
↓
References
```

```mermaid
flowchart TB
    A[User Question] --> B[Embedding]
    B --> C[Semantic Search]
    C --> D[Retrieve Top K]
    D --> E[Prompt Construction]
    E --> F[GPT]
    F --> G[Response]
    G --> H[References]
```

### Use case B: Intelligent search
This flow shows the non-LLM semantic search path used to surface matching content without summarisation.

```text
User Query
↓
Embedding
↓
Vector Search
↓
Rank Results
↓
Display Matches
```

```mermaid
flowchart TB
    A[User Query] --> B[Embedding]
    B --> C[Vector Search]
    C --> D[Rank Results]
    D --> E[Display Matches]
```

## 4. Index snapshot

The current index metadata is shown below for reference.
"""
)

meta = get_index_metadata()
st.write(meta if meta else "No index has been built yet.")
