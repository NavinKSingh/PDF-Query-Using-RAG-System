import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "docs")
VECTOR_DIR = os.path.join(BASE_DIR, "vectorstore")
DB_PATH = os.path.join(VECTOR_DIR, "faiss_index")
READY_FLAG = os.path.join(VECTOR_DIR, "READY")
