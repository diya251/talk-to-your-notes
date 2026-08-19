import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import rag_core
from fastapi.staticfiles import StaticFiles
app = FastAPI(title="Talk to your Notes", description="Ask questions and get answers grounded in your own documents.")
app.mount("/app", StaticFiles(directory="static", html=True), name="static")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "docs")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# In-memory store for chat sessions: {session_id: [{"role": ..., "content": ...}, ...]}
chat_sessions = {}

class QueryRequest(BaseModel):
    query: str
    session_id: str = "default"
    n_chunks: int = 4

@app.get("/")
def root():
    return {"message": "RAG API is running. Visit /docs for the interactive API."}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document (.pdf, .docx, .txt) and add it to the vector database"""
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        ids, texts, metadatas = rag_core.process_document(file_path)
        rag_core.add_to_collection(ids, texts, metadatas)

        return {
            "filename": file.filename,
            "chunks_added": len(texts),
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/query")
async def query_documents(request: QueryRequest):
    """Ask a question and get an answer, with conversational memory per session"""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    history = chat_sessions.get(request.session_id, [])

    answer, sources, standalone_query = rag_core.rag_query_with_memory(
        request.query, history, request.n_chunks
    )

    # Update session history
    history.append({"role": "user", "content": request.query})
    history.append({"role": "assistant", "content": answer})
    chat_sessions[request.session_id] = history

    return {
        "query": request.query,
        "standalone_query": standalone_query,
        "answer": answer,
        "sources": sources,
        "session_id": request.session_id
    }

@app.post("/reset-session")
def reset_session(session_id: str = "default"):
    """Clear conversation history for a session"""
    chat_sessions.pop(session_id, None)
    return {"status": "session cleared", "session_id": session_id}

@app.get("/collection-info")
def collection_info():
    """Check how many chunks are currently stored"""
    count = rag_core.collection.count()
    return {"total_chunks": count}