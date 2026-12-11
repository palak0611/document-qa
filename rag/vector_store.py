import uuid

import chromadb
from sentence_transformers import SentenceTransformer

def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def build_index(model, chunks):
    client = chromadb.EphemeralClient()  # kept in memory while the app runs
    collection = client.create_collection(
        name=f"docs-{uuid.uuid4().hex}",
        metadata={"hnsw:space": "cosine"},
    )
    texts = [chunk["text"] for chunk in chunks]
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=texts,
        embeddings=model.encode(texts).tolist(),
        metadatas=[{"file": c["file"], "page": c["page"]} for c in chunks],
    )
    return collection