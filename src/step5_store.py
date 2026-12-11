"""Step 5: Store embeddings and page metadata in ChromaDB (cosine similarity)."""

import chromadb


def build_chroma_collection(chunks, vectors, collection_name="hostel_handbook"):
    """Create a fresh in-memory ChromaDB collection configured with cosine distance."""
    client = chromadb.Client()
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"]} for c in chunks],
        embeddings=[v.tolist() for v in vectors],
    )
    return collection
