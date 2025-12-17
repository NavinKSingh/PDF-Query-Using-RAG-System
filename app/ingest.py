import os
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from app.paths import DATA_DIR, DB_PATH, READY_FLAG, VECTOR_DIR

def ingest_documents():
    # clean old data
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
    if os.path.exists(READY_FLAG):
        os.remove(READY_FLAG)

    documents = []

    for file in os.listdir(DATA_DIR):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(DATA_DIR, file))
            docs = loader.load()

            # ✅ FIX: ensure source & page metadata
            for d in docs:
                d.metadata["source"] = file          # document name
                d.metadata["page"] = d.metadata.get("page", 0)  # page number

            documents.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    os.makedirs(VECTOR_DIR, exist_ok=True)
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_PATH)

    # ✅ FINAL signal: indexing complete
    with open(READY_FLAG, "w") as f:
        f.write("ready")
