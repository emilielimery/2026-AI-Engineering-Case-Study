import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
import chromadb
import ollama

from pathlib import Path

# Configuration

DATA_PATH = Path("data/knowledge_base")
CHROMA_PATH = "chroma_db"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "phi3"

SYSTEM_PROMPT = """
You are a professional automotive customer support assistant.

You must answer ONLY using the provided context.
If the answer is not explicitly contained in the context, say:
"I’m sorry, I don’t have enough information in the knowledge base."

Strict rules:
- Do not use external knowledge.
- Do not infer beyond the context.
- Do not guess.
- If information is missing, refuse politely.
- Be concise and factual.

Context:
{context}

Question:
{question}

Answer:
"""

# Initialize Vector DB

def get_vector_db():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name="knowledge_base")
    print("[DEBUG] collection count:", collection.count())
    return collection

# Ingest Documents

def ingest_documents():
    collection = get_vector_db()

    for file in DATA_PATH.glob("*.txt"):
        print("Ingesting:", file)
        with open(file, "r", encoding="utf-8") as f:
            text = f.read()

        # Chunking (basic version)
        chunk_size = 800
        overlap = 150

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start += chunk_size - overlap

        print(f"  -> {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            embedding = ollama.embeddings(
                model=EMBED_MODEL,
                prompt=chunk
            )["embedding"]

            collection.add(
                embeddings=[embedding],
                documents=[chunk],
                ids=[f"{file.name}_{i}"],
                metadatas=[{"source": file.name}]
            )
    print("[DEBUG] final collection count:", collection.count())
# Retrieve Relevant Chunks

def retrieve(query, top_k=3):
    collection = get_vector_db()
    print("[DEBUG] collection count in retrieve:", collection.count())

    query_embedding = ollama.embeddings(
        model=EMBED_MODEL,
        prompt=query
    )["embedding"]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas"]
    )

    print("[DEBUG] raw results:", results)
    
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    sources = [m["source"] for m in metadatas]

    return documents, sources

# Generate Answer

def generate_answer(query, top_k=3):
    docs, sources = retrieve(query, top_k)
    if not docs:
        print("\n[DEBUG] No docs retrieved for:", query)
        return "I'm sorry, I don’t have enough information in the knowledge base.", []

    context = "\n\n".join(docs)

    print("\n=== DEBUG QUERY ===")
    print(query)
    print("=== DEBUG CONTEXT START ===")
    print(context[:800])
    print("=== DEBUG CONTEXT END ===\n")

    system_content = SYSTEM_PROMPT.format(
    context=context,
    question=query
    )

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_content},
            {"role": "user", "content": query}
        ]
    )

    return response["message"]["content"], sources