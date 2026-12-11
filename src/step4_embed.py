"""Step 4: Embed chunks using Sentence Transformers (SBERT)."""

import time


def embed_chunks(chunks, model):
    """Generate normalized dense embeddings for all chunks and measure runtime."""
    t0 = time.perf_counter()
    texts = [c["text"] for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    elapsed = time.perf_counter() - t0
    dim = int(vectors.shape[1]) if len(vectors) > 0 else 0
    return vectors, dim, elapsed
