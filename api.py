from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os
import shutil

from app.ingest import ingest_documents
from app.rag import ask_question
from app.paths import DATA_DIR, READY_FLAG

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(DATA_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def ui():
    return FileResponse("static/index.html")

class QueryRequest(BaseModel):
    question: str

@app.post("/upload")
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF allowed")

    for f in os.listdir(DATA_DIR):
        if f.endswith(".pdf"):
            os.remove(os.path.join(DATA_DIR, f))

    path = os.path.join(DATA_DIR, file.filename)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    background_tasks.add_task(ingest_documents)

    return {"message": "PDF uploaded. Indexing started."}

@app.get("/status")
async def status():
    return {
        "status": "ready" if os.path.exists(READY_FLAG) else "processing"
    }

@app.post("/ask")
async def ask(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Empty question")
    return ask_question(req.question)
