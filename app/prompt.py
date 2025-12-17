def build_prompt(context, question):
    return f"""
You are a reliable AI assistant.

Rules:
- Answer ONLY from the given context.
- Do NOT use outside knowledge.
- If the answer is not present in the context, say exactly:
  "Answer not found in documents."

Context:
{context}

Question:
{question}

Instructions:
- Give a clear and concise answer.
- Do not repeat the context.
- Do not mention anything outside the context.
"""
