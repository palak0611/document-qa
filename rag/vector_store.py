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
def search(model, collection, question, top_k=4):
    query_embedding = model.encode([question]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
    )

    matches = []
    for text, meta, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        matches.append({
            "text": text,
            "file": meta["file"],
            "page": meta["page"],
            "score": round(1 - distance, 3),  # higher means more similar
        })
    return matches