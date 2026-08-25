"""
Free local RAG: sentence-transformers embeddings + Chroma vector store.
No API calls, no cost. Point KB_DIR at a folder of .txt/.md files containing
fraud typology notes, PCI-DSS summaries, or your own incident write-ups.
"""

import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from functools import lru_cache

KB_DIR = Path(os.getenv("KB_DIR", "rag/knowledge_base"))
CHROMA_DIR = os.getenv("CHROMA_DIR", "data/chroma")
COLLECTION_NAME = "fraud_typology"


@lru_cache(maxsize=1)
def _get_embed_fn():
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"  # small, free, runs on CPU
    )


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=_get_embed_fn())


def index_knowledge_base() -> int:
    """Chunk and index every file in KB_DIR. Returns number of chunks indexed."""
    collection = get_collection()
    KB_DIR.mkdir(parents=True, exist_ok=True)

    docs, ids, metas = [], [], []
    for path in KB_DIR.glob("*.md"):
        text = path.read_text()
        chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
        for i, chunk in enumerate(chunks):
            docs.append(chunk)
            ids.append(f"{path.stem}-{i}")
            metas.append({"source": path.name})

    if docs:
        collection.upsert(documents=docs, ids=ids, metadatas=metas)
    return len(docs)


def retrieve(query: str, top_k: int = 4) -> list[dict]:
    collection = get_collection()
    results = collection.query(query_texts=[query], n_results=top_k)
    hits = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        hits.append({"text": doc, "source": meta.get("source", "unknown")})
    return hits


if __name__ == "__main__":
    n = index_knowledge_base()
    print(f"Indexed {n} chunks from {KB_DIR}")
