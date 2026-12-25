# Intelligent Document Q&A — Multi-PDF RAG

An AI-powered question-answering system that lets users upload multiple PDF documents and chat with their contents.

Built using **Retrieval-Augmented Generation (RAG)**, it retrieves relevant passages from your documents and generates answers grounded in them, with document names and page numbers so answers are easier to verify.

<!-- Add a screenshot or demo GIF here: ![Demo](assets/demo.gif) -->

## Features

- **Multi-PDF Upload:** Upload and index several PDFs at once (10 MB limit per file).
- **Conversational Q&A:** Ask contextual follow-up questions.
- **Document Filtering:** Search all indexed documents or only selected ones.
- **Balanced Multi-Document Retrieval:** When searching 2–5 files, retrieve from each one so a single document does not dominate the context.
- **Question Rewriting:** Turn follow-ups into standalone questions using recent chat history.
- **Source References:** See the filenames and page numbers of retrieved passages.
- **Document Management:** View indexed documents and delete them when no longer needed.
- **Persistent Vector Storage:** Indexed documents remain available after restarts.

## Application Screenshots

### Main Interface
![Main Interface](screenshots/main-interface.png)

### Multi-PDF Upload
![Multi-PDF Upload](screenshots/multi-pdf-upload.png)

### Multi-PDF Question Answering
![Document Q&A](screenshots/document-qa.png)

### Cross-Document Question Answering
![Cross-Document Q&A](screenshots/cross-question-qa.png)

### Fastapi(backend)
![Fastapi backend](screenshots/fastapi.png)

### System Architecture
![Architecture](screenshots/architecture.png)

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI, Uvicorn |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embedding Model | OpenAI `text-embedding-3-large` |
| Language Model | OpenAI `gpt-6-luna` |
| PDF Processing | PyPDF / PyPDFLoader |
| HTTP Communication | Requests |
| Programming Language | Python |
| Containerization | Docker, Docker Compose |

## System Architecture

Streamlit handles user interaction, while FastAPI manages document processing, retrieval and answer generation.

```mermaid
flowchart TD
    U[User] --> S[Streamlit Frontend]
    S -->|HTTP Requests| F[FastAPI Backend]

    subgraph Backend
        F --> V[Validation]
        V --> R[RAG Service]
        R --> I[Document Indexing]
        R --> Q[Question Answering]
        I --> P[PDF Loading and Chunking]
        P --> E[OpenAI Embeddings]
        E --> C[(ChromaDB)]
        Q --> C
        Q --> L[LLM Generation]
        L --> A[Answer and Source References]
    end

    A --> F
    F --> S
    S --> U
```

## How It Works

### 1. Document Indexing Pipeline

1. **File Validation:** Check the file extension, size and PDF header.
2. **PDF Loading:** Extract text page by page using `PyPDFLoader`.
3. **Text Chunking:** Split text with `RecursiveCharacterTextSplitter` (500 characters, 100 overlap).
4. **Metadata Assignment:** Attach the document ID, filename, document type and page number to each chunk.
5. **Embedding Generation:** Convert chunks into vectors with `text-embedding-3-large`.
6. **Vector Storage:** Store vectors, text and metadata in ChromaDB.

### 2. Question Answering Pipeline

1. **Question Rewriting:** Use up to the last six messages to turn a follow-up into a standalone question.
2. **Document Selection:** Search the selected documents, or all indexed documents if none are selected.
3. **Relevant Chunk Retrieval:** Use Maximal Marginal Relevance (MMR) to balance relevance and diversity.
4. **Per-Document Retrieval:** When 2–5 documents are being searched (selected, or all indexed), retrieve up to three chunks from each. Otherwise, retrieve up to ten chunks in a single search.
5. **Context Preparation:** Combine the passages and their metadata into the model's context.
6. **Answer Generation:** Instruct the model to answer only from the retrieved context.
7. **Source Attribution:** Return the answer with the filenames and page numbers of the retrieved passages.

## Backend — FastAPI

- `backend/main.py`: API endpoints, request validation and HTTP responses.
- `backend/services/rag_service.py`: PDF processing, chunking, embeddings, storage, retrieval and answer generation.

PDF processing and question answering run in a thread pool using `run_in_threadpool`, so they do not block FastAPI's event loop.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Returns a welcome message |
| GET | `/health` | Checks backend availability |
| POST | `/documents/upload` | Uploads and indexes PDF documents |
| GET | `/documents` | Lists indexed documents |
| GET | `/documents/stats` | Returns the total number of chunks |
| DELETE | `/documents/{document_id}` | Deletes a document and its indexed chunks |
| POST | `/chat` | Answers a question |

### Example Chat Request

**POST `/chat`**

```json
{
  "question": "Can you explain it in more detail?",
  "document_ids": null,
  "chat_history": [
    {"role": "user", "content": "What is normalization?"},
    {"role": "assistant", "content": "A way of organizing data to reduce redundancy."}
  ]
}
```

Set `document_ids` to `null` to search all documents, or provide IDs to restrict the search.

Interactive API documentation: `http://127.0.0.1:8000/docs`

## Frontend — Streamlit

The sidebar handles uploading, selecting and deleting documents, and clearing the chat. The main area shows the conversation and the passages searched for each answer. Chat history is kept in Streamlit session state for the current browser session.

## Frontend and Backend Communication

Streamlit and FastAPI run as separate processes and communicate over HTTP using `requests`. The frontend never accesses ChromaDB or the OpenAI API directly.

| Frontend Action | HTTP Request |
|---|---|
| Upload PDF files | `POST /documents/upload` |
| Retrieve document list | `GET /documents` |
| Delete a document | `DELETE /documents/{document_id}` |
| Ask a question | `POST /chat` |

The backend URL defaults to `http://127.0.0.1:8000` and can be changed with the `API_URL` environment variable.

## Project Structure

```text
Document-QnA-RAG/
├── backend/
│   ├── services/
│   │   ├── __init__.py
│   │   └── rag_service.py
│   ├── uploads/          # Uploaded PDFs (local)
│   ├── vector_db/        # ChromaDB storage (local)
│   └── main.py
├── frontend/
│   └── app.py
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── .env                  # API key (local)
├── .gitignore
├── requirements.txt
└── README.md
```

`backend/uploads/`, `backend/vector_db/` and `.env` stay on your machine and should not be committed.

## Run with Docker

Requires Docker Desktop (or Docker Engine with Compose), Git and an OpenAI API key.

```bash
git clone https://github.com/nischal-027/Multi-PDF-RAG-Chatbot.git
cd Multi-PDF-RAG-Chatbot
```

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
```

Then start both services:

```bash
docker compose up --build
```

Open http://localhost:8501. To stop, press `Ctrl + C`, then run `docker compose down`. Uploaded documents are kept in Docker volumes.

## Local Setup (without Docker)

### Prerequisites

- Python 3.10 or later (subject to dependency compatibility)
- OpenAI API key
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/nischal-027/Multi-PDF-RAG-Chatbot.git
cd Multi-PDF-RAG-Chatbot
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
```

### 5. Start the FastAPI Backend

```bash
uvicorn backend.main:app --reload
```

### 6. Start the Streamlit Frontend

In a second terminal, activate the same virtual environment and run:

```bash
streamlit run frontend/app.py
```

## Limitations

- **Text-Based PDFs Only:** OCR for scanned or image-based documents is not implemented.
- **No User Authentication:** Users connected to the same backend share the document collection.
- **Session-Based Chat History:** Conversations are not saved across sessions.
- **Retrieval-Dependent Answers:** Quality depends on text extraction, chunking and retrieval.
- **Source References:** Page numbers identify retrieved passages, not necessarily every page used in the answer.
- **API Dependency:** The OpenAI API is required and usage may incur costs.

## Future Improvements

- OCR support for scanned PDFs
- Persistent chat history
- User authentication and document access control
- DOCX and TXT support
- Hybrid search and reranking

## Key Learning Outcomes

Through this project I practised building a RAG pipeline end to end, handling retrieval across multiple documents, and connecting a FastAPI backend to a Streamlit frontend.