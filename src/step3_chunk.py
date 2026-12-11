"""Step 3: Semantic Chunking (split where similarity between neighbouring sentences drops, never across pages)."""

import re
import numpy as np


def split_sentences(text):
    """Split page text into sentences while keeping section headings attached or discrete."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    sentences = []
    for block in blocks:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", block)
        for pt in parts:
            pt = pt.strip()
            if pt:
                sentences.append(pt)
    return sentences


def cosine_sim(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def semantic_chunk_pages(
    cleaned_pages,
    model,
    similarity_threshold=0.30,
    min_chars=120,
    max_chars=700,
):
    """Group sentences per page into semantically coherent chunks without crossing page boundaries."""
    chunks = []
    chunk_counter = 0

    for page_obj in cleaned_pages:
        page_num = page_obj["page"]
        sentences = split_sentences(page_obj["clean_text"])
        if not sentences:
            continue

        sent_vecs = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
        cur_sents = [sentences[0]]
        cur_len = len(sentences[0])

        for i in range(1, len(sentences)):
            sim = cosine_sim(sent_vecs[i - 1], sent_vecs[i])
            next_sent = sentences[i]
            would_exceed = (cur_len + 1 + len(next_sent)) > max_chars
            can_split = cur_len >= min_chars

            if would_exceed or (sim < similarity_threshold and can_split):
                chunk_text = " ".join(cur_sents).strip()
                chunks.append({
                    "id": f"p{page_num}_c{chunk_counter:02d}",
                    "page": page_num,
                    "text": chunk_text,
                    "chars": len(chunk_text),
                })
                chunk_counter += 1
                cur_sents = [next_sent]
                cur_len = len(next_sent)
            else:
                cur_sents.append(next_sent)
                cur_len += 1 + len(next_sent)

        if cur_sents:
            chunk_text = " ".join(cur_sents).strip()
            chunks.append({
                "id": f"p{page_num}_c{chunk_counter:02d}",
                "page": page_num,
                "text": chunk_text,
                "chars": len(chunk_text),
            })
            chunk_counter += 1

    return chunks
