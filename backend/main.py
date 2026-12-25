from starlette.concurrency import run_in_threadpool
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from pathlib import Path
from uuid import uuid4
from typing import Literal
from backend.services.rag_service import (process_document,answer_question,vector_db)
from pydantic import BaseModel

import hashlib

from dotenv import load_dotenv
load_dotenv()

app = FastAPI(
    title="Intelligent Document Q&A API",
    description="Backend API for an AI-powered Document Q&A application",
    version="1.0.0"
)

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class QuestionRequest(BaseModel):
    question: str
    document_ids: list[str] | None = None
    document_type: str | None = None
    chat_history: list[Message] = []

# Upload directory
UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Maximum upload size: 10 MB
MAX_FILE_SIZE = 10 * 1024 * 1024


@app.get("/")
def home():
    return {
        "message": "Welcome to Intelligent Document Q&A API"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "Backend is running successfully"
    }

@app.get("/documents")
def list_documents():
    data = vector_db.get(include=["metadatas"])
    docs = {m["document_id"]: m["filename"] for m in data["metadatas"]}
    return [{"document_id": i, "filename": f} for i, f in docs.items()]


@app.delete("/documents/{document_id}")
def delete_document(document_id: str):
    ids = vector_db.get(where={"document_id": document_id})["ids"]

    if not ids:
        raise HTTPException(status_code=404, detail="Document not found.")

    vector_db.delete(ids=ids)
    (UPLOAD_DIR / f"{document_id}.pdf").unlink(missing_ok=True)

    return {"message": "Document deleted."}

@app.post("/documents/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    document_type: str = Form("other")
):

    if not files:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one PDF."
        )

    results = []
    failed = []

    try:

        for file in files:

            file_path = None

            try:

                if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
                    raise ValueError("Only PDF files are allowed.")

                contents = await file.read(MAX_FILE_SIZE + 1)

                if len(contents) > MAX_FILE_SIZE:
                    raise ValueError("File exceeds the 10 MB limit.")

                if not contents.startswith(b"%PDF-"):
                    raise ValueError("Invalid PDF file.")

                document_id = hashlib.sha256(contents).hexdigest()

                if vector_db.get(where={"document_id": document_id}, limit=1)["ids"]:
                    results.append({
                        "document_id": document_id,
                        "filename": file.filename,
                        "already_indexed": True
                    })
                    continue
                saved_filename = f"{document_id}.pdf"

                file_path = UPLOAD_DIR / saved_filename
                file_path.write_bytes(contents)

                result = await run_in_threadpool(
                    process_document,
                    file_path,
                    document_id,
                    file.filename,
                    document_type
                )

                results.append(result)

            except Exception as e:

                if file_path and file_path.exists():
                    file_path.unlink()

                failed.append({
                    "filename": file.filename,
                    "error": str(e)
                })

            finally:
                await file.close()

        return {
            "message": "Document upload processing completed.",
            "total_uploaded": len(results),
            "total_failed": len(failed),
            "documents": results,
            "failed_documents": failed
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Upload failed: {str(e)}"
        )


@app.get("/documents/stats")
def document_stats():

    collection = vector_db._collection

    return {
        "total_chunks": collection.count()
    }

@app.post("/chat")
async def chat(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        result = await run_in_threadpool(
            answer_question,
            question,
            document_ids=request.document_ids,
            document_type=request.document_type,
            chat_history=request.chat_history,
        )

        return result

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Question answering failed: {str(e)}"
        )