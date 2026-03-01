import os
import chromadb
import ollama

from pathlib import Path

# Configuration

DATA_PATH = Path("data/knowledge_base")
CHROMA_PATH = "chroma_db"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "phi3"

# Initialize Vector DB

def get_vector_db():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name="knowledge_base")
    return collection

# Ingest Documents

def ingest_documents():
    collection = get_vector_db()

    for file in DATA_PATH.glob("*.txt"):
        with open(file, "r", encoding="utf-8") as f:
            text = f.read()

        # Chunking (basic version)
        chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]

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

# Retrieve Relevant Chunks

def retrieve(query, top_k=3):
    collection = get_vector_db()

    query_embedding = ollama.embeddings(
        model=EMBED_MODEL,
        prompt=query
    )["embedding"]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    documents = results["documents"][0]
    sources = [meta["source"] for meta in results["metadatas"][0]]

    return documents, sources

# Generate Answer

def generate_answer(query, top_k=3):
    docs, sources = retrieve(query, top_k)

    context = "\n\n".join(docs)

    prompt = f"""
    Use the following context to answer the question.

    Context:
    {context}

    Question:
    {query}
    """

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"], sources