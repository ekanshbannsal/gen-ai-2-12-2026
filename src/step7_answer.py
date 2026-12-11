"""Step 7: Generate grounded answer with page citation and out-of-scope refusal."""

import os
import re

REFUSAL_TEXT = "I couldn't find this in the document."

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "many", "must", "not", "of",
    "on", "or", "should", "the", "to", "what", "when", "where", "which", "who",
    "will", "with", "within", "your",
}


def _content_terms(text):
    return {
        t for t in re.findall(r"[a-z0-9]+", text.lower())
        if len(t) > 2 and t not in STOPWORDS
    }


def _try_llm_answer(question, retrieved):
    """Use Gemini or OpenAI if an API key is configured; otherwise return None."""
    context = "\n".join(f"[page {r['page']}] {r['text']}" for r in retrieved)
    prompt = (
        "Answer the question strictly using ONLY the retrieved context below. "
        "Cite the source page as [page N]. If the answer is not in the context, reply exactly: "
        f"'{REFUSAL_TEXT}'\n\nContext:\n{context}\n\nQuestion: {question}"
    )

    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if google_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
            resp = llm.invoke(prompt)
            return resp.content.strip(), "gemini-2.0-flash"
        except Exception:
            pass

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        try:
            import urllib.request
            import json
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=json.dumps({
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                }).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {openai_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip(), "gpt-4o-mini"
        except Exception:
            pass

    return None, "none (best passage returned as the answer)"


def detect_llm_mode():
    if os.getenv("GOOGLE_API_KEY", "").strip():
        return "gemini-2.0-flash (if reachable, else extractive fallback)"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "gpt-4o-mini (if reachable, else extractive fallback)"
    return "none (best passage returned as the answer)"


def generate_answer(question, retrieved, score_threshold=0.30, use_llm=True):
    """Return grounded answer with [page N] citation, or refuse if out of scope."""
    if not retrieved:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "top_score": 0.0,
            "threshold": score_threshold,
            "sources": [],
            "llm_used": "none",
        }

    top_score = max(r["dense_score"] for r in retrieved)
    sources = [r["id"] for r in retrieved]

    q_terms = _content_terms(question)

    def _overlap(text):
        if not q_terms:
            return 0.0
        return len(q_terms & _content_terms(text)) / len(q_terms)

    best = max(retrieved, key=lambda r: 0.5 * r["dense_score"] + 0.5 * _overlap(r["text"]))
    best_overlap = max(_overlap(r["text"]) for r in retrieved)

    # Refuse if semantic similarity is below threshold OR (moderate score with <40% keyword overlap)
    if top_score < score_threshold or (top_score < 0.48 and best_overlap < 0.40):
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "top_score": top_score,
            "threshold": score_threshold,
            "sources": sources,
            "llm_used": "none (refused below threshold)",
        }

    if use_llm:
        llm_ans, llm_name = _try_llm_answer(question, retrieved)
        if llm_ans:
            refused = REFUSAL_TEXT.lower() in llm_ans.lower()
            return {
                "answer": llm_ans,
                "refused": refused,
                "top_score": top_score,
                "threshold": score_threshold,
                "sources": sources,
                "llm_used": llm_name,
            }

    answer = f"{best['text']}  [page {best['page']}]"
    return {
        "answer": answer,
        "refused": False,
        "top_score": top_score,
        "threshold": score_threshold,
        "sources": sources,
        "llm_used": "none (best passage returned as the answer)",
    }
