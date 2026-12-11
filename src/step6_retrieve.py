"""Step 6: Retrieval module supporting Naive Dense Search and Hybrid Search (BM25 + Dense + RRF)."""

import re
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def naive_dense_search(query, collection, model, k=3):
    """Plain top-k dense vector search from ChromaDB."""
    q_vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
    n_docs = collection.count()
    top_k = min(k, n_docs)
    res = collection.query(query_embeddings=[q_vec], n_results=top_k, include=["documents", "metadatas", "distances"])

    results = []
    for rank, (cid, doc, meta, dist) in enumerate(
        zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1
    ):
        score = max(0.0, 1.0 - float(dist))
        results.append({
            "rank": rank,
            "id": cid,
            "page": int(meta["page"]),
            "text": doc,
            "dense_rank": rank,
            "bm25_rank": None,
            "rrf_score": 1.0 / (60 + rank),
            "dense_score": score,
        })
    return results


class HybridRetriever:
    """Combines BM25 keyword search and ChromaDB dense search via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, chunks, collection, model, rrf_k=60):
        self.chunks = chunks
        self.by_id = {c["id"]: c for c in chunks}
        self.collection = collection
        self.model = model
        self.rrf_k = rrf_k
        corpus = [tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(corpus)

    def retrieve(self, query, k=3):
        n_docs = len(self.chunks)
        if n_docs == 0:
            return []

        # 1. Dense ranking across all chunks (or top pool)
        q_vec = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        dense_res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=n_docs,
            include=["documents", "metadatas", "distances"],
        )
        dense_ranks = {}
        dense_scores = {}
        for rank, (cid, dist) in enumerate(zip(dense_res["ids"][0], dense_res["distances"][0]), start=1):
            dense_ranks[cid] = rank
            dense_scores[cid] = max(0.0, 1.0 - float(dist))

        # 2. BM25 keyword ranking (only assign rank when BM25 score > 0)
        q_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        scored_pairs = sorted(
            [(self.chunks[i]["id"], float(bm25_scores[i])) for i in range(n_docs) if bm25_scores[i] > 0],
            key=lambda x: x[1],
            reverse=True,
        )
        bm25_ranks = {cid: rank for rank, (cid, _) in enumerate(scored_pairs, start=1)}

        # 3. Reciprocal Rank Fusion
        fused = []
        for c in self.chunks:
            cid = c["id"]
            d_rank = dense_ranks.get(cid)
            b_rank = bm25_ranks.get(cid)
            rrf = (1.0 / (self.rrf_k + d_rank) if d_rank else 0.0) + (
                1.0 / (self.rrf_k + b_rank) if b_rank else 0.0
            )
            fused.append({
                "id": cid,
                "page": c["page"],
                "text": c["text"],
                "dense_rank": d_rank,
                "bm25_rank": b_rank,
                "rrf_score": rrf,
                "dense_score": dense_scores.get(cid, 0.0),
            })

        fused.sort(key=lambda x: (-x["rrf_score"], -(x["dense_score"])))
        top = fused[:k]
        for idx, item in enumerate(top, start=1):
            item["rank"] = idx
        return top
