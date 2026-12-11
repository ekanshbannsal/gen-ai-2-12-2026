"""Step 8: Evaluate Naive RAG baseline vs. Required Hybrid RAG pipeline at K = 3."""

import csv
import re
import time
from step6_retrieve import naive_dense_search
from step7_answer import generate_answer


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "the", "to", "will", "with", "page",
}


def content_tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def compute_correctness(answer, expected_keywords, ref_answer, refused):
    if refused:
        return 0.0
    ans_lower = answer.lower()
    kws = [k.strip().lower() for k in expected_keywords.split("|") if k.strip()]
    if kws:
        hits = sum(1 for kw in kws if kw in ans_lower)
        return round(hits / len(kws), 2)
    ref_toks = set(content_tokens(ref_answer))
    ans_toks = set(content_tokens(answer))
    if not ref_toks:
        return 1.0
    return round(len(ref_toks & ans_toks) / len(ref_toks), 2)


def compute_faithfulness(answer, retrieved, refused):
    if refused:
        return 1.0
    ctx = " ".join(r["text"] for r in retrieved).lower()
    ans_toks = set(content_tokens(answer))
    if not ans_toks:
        return 0.0
    ctx_toks = set(content_tokens(ctx))
    overlap = len(ans_toks & ctx_toks) / len(ans_toks)
    return round(overlap, 2)


def evaluate_pipelines(golden_csv_path, collection, model, hybrid_retriever, results_csv_path, k=3):
    """Run both Naive RAG and Required Hybrid RAG on golden_test_set.csv and export results.csv."""
    with open(golden_csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    all_results = {"Naive RAG": [], "Required (Hybrid)": []}
    csv_records = []

    for pipeline_name in ("Naive RAG", "Required (Hybrid)"):
        for row in rows:
            qid = row["id"]
            question = row["question"]
            should_refuse = row["should_refuse"].strip().lower() == "yes"
            expected_page = int(row["expected_page"]) if row["expected_page"].strip().isdigit() else None
            expected_keywords = row.get("expected_keywords", "")
            ref_answer = row.get("reference_answer", "")

            t0 = time.perf_counter()
            if pipeline_name == "Naive RAG":
                retrieved = naive_dense_search(question, collection, model, k=k)
            else:
                retrieved = hybrid_retriever.retrieve(question, k=k)
            ans_obj = generate_answer(question, retrieved, score_threshold=0.30, use_llm=True)
            elapsed = time.perf_counter() - t0

            if should_refuse:
                rec = {
                    "pipeline": pipeline_name,
                    "id": qid,
                    "question": question,
                    "should_refuse": "yes",
                    "hit_at_3": "-",
                    "rr": "-",
                    "correctness": "-",
                    "faithfulness": "-",
                    "refused": "yes" if ans_obj["refused"] else "no",
                    "top_score": round(ans_obj["top_score"], 4),
                    "latency_s": round(elapsed, 4),
                    "answer": ans_obj["answer"],
                }
            else:
                # Find first rank in top-k matching expected page and at least one expected keyword
                kws = [kw.strip().lower() for kw in expected_keywords.split("|") if kw.strip()]
                match_rank = None
                for idx, chunk in enumerate(retrieved, start=1):
                    page_ok = (expected_page is None) or (chunk["page"] == expected_page)
                    kw_ok = any(kw in chunk["text"].lower() for kw in kws) if kws else True
                    if page_ok and kw_ok:
                        match_rank = idx
                        break

                hit = 1 if match_rank is not None else 0
                rr = round(1.0 / match_rank, 2) if match_rank else 0.0
                corr = compute_correctness(ans_obj["answer"], expected_keywords, ref_answer, ans_obj["refused"])
                faith = compute_faithfulness(ans_obj["answer"], retrieved, ans_obj["refused"])

                rec = {
                    "pipeline": pipeline_name,
                    "id": qid,
                    "question": question,
                    "should_refuse": "no",
                    "hit_at_3": hit,
                    "rr": rr,
                    "correctness": corr,
                    "faithfulness": faith,
                    "refused": "yes" if ans_obj["refused"] else "no",
                    "top_score": round(ans_obj["top_score"], 4),
                    "latency_s": round(elapsed, 4),
                    "answer": ans_obj["answer"],
                }

            all_results[pipeline_name].append(rec)
            csv_records.append(rec)

    fieldnames = [
        "pipeline", "id", "question", "should_refuse", "hit_at_3", "rr",
        "correctness", "faithfulness", "refused", "top_score", "latency_s", "answer",
    ]
    with open(results_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_records)

    summaries = {}
    for pname, recs in all_results.items():
        in_scope = [r for r in recs if r["should_refuse"] == "no"]
        out_scope = [r for r in recs if r["should_refuse"] == "yes"]
        hit_rate = sum(r["hit_at_3"] for r in in_scope) / len(in_scope)
        mrr = sum(r["rr"] for r in in_scope) / len(in_scope)
        avg_corr = sum(r["correctness"] for r in in_scope) / len(in_scope)
        avg_faith = sum(r["faithfulness"] for r in in_scope) / len(in_scope)
        ref_hits = sum(1 for r in out_scope if r["refused"] == "yes")
        ref_rate = ref_hits / len(out_scope) if out_scope else 1.0
        wrong_refusals = sum(1 for r in in_scope if r["refused"] == "yes")
        avg_time = sum(r["latency_s"] for r in recs) / len(recs)
        summaries[pname] = {
            "hit_rate": hit_rate,
            "mrr": mrr,
            "correctness": avg_corr,
            "faithfulness": avg_faith,
            "refusal_rate": ref_rate,
            "refusal_hits": ref_hits,
            "refusal_total": len(out_scope),
            "wrongly_refused": wrong_refusals,
            "avg_time": avg_time,
        }

    return all_results, summaries
