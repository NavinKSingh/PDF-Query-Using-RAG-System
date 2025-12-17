import os
import time
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from app.prompt import build_prompt
from app.paths import DB_PATH, READY_FLAG

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

llm = OllamaLLM(
    model="llama3:latest",
    temperature=0,
    num_gpu=0
)

def ask_question(query: str):
    waited = 0
    while not os.path.exists(READY_FLAG):
        time.sleep(1)
        waited += 1
        if waited > 30:
            return {
                "answer": "Indexing is taking longer than expected. Please try again.",
                "sources": []
            }

    db = FAISS.load_local(
        DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    docs = db.similarity_search(query, k=3)

    if not docs:
        return {
            "answer": "Answer not found in the document.",
            "sources": []
        }

    context = ""
    sources = []

    for doc in docs:
        if len(context) < 3000:
            context += doc.page_content + "\n\n"

        # ✅ MINIMAL & REQUIRED FIX FOR SOURCES
        source_name = doc.metadata.get("source", "unknown")
        page_num = doc.metadata.get("page", None)

        sources.append({
            "source": os.path.basename(source_name),
            # frontend usually +1 karta hai, isliye raw page bhej rahe hain
            "page": page_num
        })

    prompt = build_prompt(context, query)
    answer = llm.invoke(prompt)

    return {
        "answer": answer,
        "sources": sources
    }
