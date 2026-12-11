"""Main runner for the Image-to-Text RAG Assignment (Steps 0 through 8)."""

import argparse
import datetime
import io
import os
import sys
import time
import warnings

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
sys.path.insert(0, SRC_DIR)

import chromadb
import fitz
import pytesseract
import rank_bm25
import sentence_transformers
from sentence_transformers import SentenceTransformer

from create_sample_pdf import create_scanned_pdf
from step1_extract import extract_pages
from step2_clean import clean_pages
from step3_chunk import semantic_chunk_pages
from step4_embed import embed_chunks
from step5_store import build_chroma_collection
from step6_retrieve import HybridRetriever
from step7_answer import detect_llm_mode, generate_answer
from step8_evaluate import evaluate_pipelines


class TeeLogger:
    """Writes terminal output simultaneously to stdout and an in-memory buffer."""

    def __init__(self):
        self.buf = io.StringIO()

    def log(self, text=""):
        print(text)
        self.buf.write(text + "\n")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.buf.getvalue())


def _pkg_ver(mod, pkg_name=None):
    v = getattr(mod, "__version__", None)
    if v:
        return v
    if pkg_name:
        try:
            from importlib.metadata import version
            return version(pkg_name)
        except Exception:
            pass
    return "unknown"


def run_pipeline(pdf_path, golden_csv, results_csv, output_txt, student_label, extra_question=None, interactive=False):
    tee = TeeLogger()
    run_t0 = time.perf_counter()

    if not os.path.exists(pdf_path):
        create_scanned_pdf(pdf_path)

    # ---------- STEP 0: RUN INFO ----------
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    try:
        tess_ver = str(pytesseract.get_tesseract_version()).splitlines()[0]
    except Exception:
        tess_ver = "unavailable"

    libs = (
        f"pymupdf=={_pkg_ver(fitz, 'PyMuPDF')}, "
        f"pytesseract=={_pkg_ver(pytesseract, 'pytesseract')}, "
        f"sentence-transformers=={_pkg_ver(sentence_transformers, 'sentence-transformers')}, "
        f"chromadb=={_pkg_ver(chromadb, 'chromadb')}, "
        f"rank-bm25=={_pkg_ver(rank_bm25, 'rank-bm25')}"
    )
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    tee.log("========== STEP 0: RUN INFO ==========")
    tee.log(f"Student / team : {student_label}")
    tee.log(f"Document       : {os.path.basename(pdf_path)}")
    tee.log(f"Python version : {py_ver}")
    tee.log(f"Libraries      : {libs}")
    tee.log(f"OCR engine     : Tesseract {tess_ver}")
    tee.log(f"LLM used       : {detect_llm_mode()}")
    tee.log(f"Run started    : {now_str}")
    tee.log("")

    # ---------- STEP 1: LOAD & EXTRACT ----------
    pages = extract_pages(pdf_path, dpi=300)
    total_raw_chars = sum(p["ocr_chars"] for p in pages)
    tee.log("========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========")
    tee.log(f"File: {os.path.basename(pdf_path)}")
    tee.log(f"Pages loaded: {len(pages)}")
    tee.log("Page | Text layer chars | Images | OCR chars | Method")
    for p in pages:
        tee.log(f"{p['page']:<4} | {p['text_layer_chars']:<16} | {p['images']:<6} | {p['ocr_chars']:<9} | {p['method']}")
    tee.log(f"Total characters: {total_raw_chars}")
    tee.log("")

    # ---------- STEP 2: CLEAN ----------
    cleaned_pages, counts = clean_pages(pages)
    total_clean_chars = sum(p["clean_chars"] for p in cleaned_pages)
    tee.log("========== STEP 2: CLEAN ==========")
    tee.log(f"Characters before cleaning: {total_raw_chars}")
    tee.log(f"Characters after cleaning : {total_clean_chars}")
    tee.log("Method                      | Count")
    for method, cnt in counts.items():
        tee.log(f"{method:<27} | {cnt}")
    if pages:
        tee.log("--- Sample BEFORE (page 1, first 300 characters) ---")
        tee.log(pages[0]["raw_text"][:300].strip())
        tee.log("--- Sample AFTER (page 1, first 300 characters) ---")
        tee.log(cleaned_pages[0]["clean_text"][:300].strip())
    tee.log("")

    # ---------- STEP 3: CHUNK (SEMANTIC) ----------
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    sim_thresh, min_c, max_c = 0.25, 150, 580
    try:
        model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name)
    chunks = semantic_chunk_pages(
        cleaned_pages,
        model=model,
        similarity_threshold=sim_thresh,
        min_chars=min_c,
        max_chars=max_c,
    )
    lengths = [c["chars"] for c in chunks] or [0]
    tee.log("========== STEP 3: CHUNK (SEMANTIC) ==========")
    tee.log("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
    tee.log(f"Parameters: model=all-MiniLM-L6-v2, similarity_threshold={sim_thresh}, min_chars={min_c}, max_chars={max_c}, never across pages")
    tee.log(f"Number of chunks: {len(chunks)}")
    tee.log(f"Chunk length (characters): min {min(lengths)} | avg {round(sum(lengths)/len(lengths))} | max {max(lengths)}")
    for idx, c in enumerate(chunks[:2], start=1):
        tee.log(f"--- Sample chunk {idx} ---")
        tee.log(f"id: {c['id']} | metadata: page {c['page']}")
        tee.log(c["text"])
    tee.log("")

    # ---------- STEP 4: EMBED ----------
    vectors, dim, embed_time = embed_chunks(chunks, model)
    tee.log("========== STEP 4: EMBED ==========")
    tee.log(f"Model: {model_name} (SBERT)")
    tee.log(f"Embedding dimension: {dim}")
    tee.log(f"Vectors created: {len(vectors)}")
    tee.log(f"Time taken: {embed_time:.2f} s")
    tee.log("")

    # ---------- STEP 5: VECTOR STORE ----------
    collection_name = "web301_midsem"
    collection = build_chroma_collection(chunks, vectors, collection_name=collection_name)
    tee.log("========== STEP 5: VECTOR STORE ==========")
    tee.log("Store: ChromaDB")
    tee.log(f"Collection / index name: {collection_name}")
    tee.log(f"Vectors stored: {collection.count()}")
    tee.log("Distance metric: cosine")
    tee.log("")

    # ---------- STEP 6: RETRIEVE (HYBRID SEARCH) ----------
    retriever = HybridRetriever(chunks, collection, model, rrf_k=60)
    sample_q = "What is the special booking rule for P1 Hostel Room Booking?"
    hybrid_hits = retriever.retrieve(sample_q, k=3)
    tee.log("========== STEP 6: RETRIEVE (HYBRID SEARCH) ==========")
    tee.log(f"Question: {sample_q}")
    tee.log("Rank | Chunk id | Page | Dense rank | BM25 rank | RRF score")
    for h in hybrid_hits:
        b_str = str(h["bm25_rank"]) if h["bm25_rank"] is not None else "-"
        d_str = str(h["dense_rank"]) if h["dense_rank"] is not None else "-"
        tee.log(f"{h['rank']:<4} | {h['id']:<8} | {h['page']:<4} | {d_str:<10} | {b_str:<9} | {h['rrf_score']:.4f}")
    tee.log("")

    # ---------- STEP 7: ANSWERS ----------
    demo_questions = [
        ("Q1", "What are the restrictions on libraries and frameworks like Redux or CSS frameworks?"),
        ("Q2", "What is the special rule for P5 Job Portal regarding maximum applications?"),
        ("Q3 (out of scope)", "What is the placement record of the college?"),
    ]
    if extra_question:
        demo_questions.append(("Q4 (instructor)", extra_question))

    tee.log("========== STEP 7: ANSWERS ==========")
    for idx, (label, q_text) in enumerate(demo_questions, start=1):
        hits = retriever.retrieve(q_text, k=3)
        ans = generate_answer(q_text, hits, score_threshold=0.30, use_llm=True)
        tee.log(f"{label}: {q_text}")
        tee.log(f"A{idx}: {ans['answer']}")
        tee.log(f"Sources: {', '.join(ans['sources'])}")
        ref_flag = "YES" if ans["refused"] else "NO"
        tee.log(f"Refused: {ref_flag} (top score {ans['top_score']:.2f}, threshold {ans['threshold']:.2f})")
        tee.log("----------")
    tee.log("")

    # ---------- STEP 8: EVALUATION (K = 3) ----------
    all_results, summaries = evaluate_pipelines(
        golden_csv_path=golden_csv,
        collection=collection,
        model=model,
        hybrid_retriever=retriever,
        results_csv_path=results_csv,
        k=3,
    )
    tee.log("========== STEP 8: EVALUATION (K = 3) ==========")
    for pname in ("Naive RAG", "Required (Hybrid)"):
        tee.log(f"Pipeline: {pname}")
        tee.log("ID  | Hit@3 | RR   | Correctness | Faithfulness | Refused")
        for rec in all_results[pname]:
            rr_s = f"{rec['rr']:.2f}" if isinstance(rec["rr"], float) else str(rec["rr"])
            co_s = f"{rec['correctness']:.2f}" if isinstance(rec["correctness"], float) else str(rec["correctness"])
            fa_s = f"{rec['faithfulness']:.2f}" if isinstance(rec["faithfulness"], float) else str(rec["faithfulness"])
            tee.log(f"{rec['id']:<3} | {str(rec['hit_at_3']):<5} | {rr_s:<4} | {co_s:<11} | {fa_s:<12} | {rec['refused']}")
        tee.log("")

    tee.log("---------- SUMMARY ----------")
    tee.log("Pipeline           | Hit@3 | MRR  | Correctness | Faithfulness | Refusal rate")
    for pname in ("Naive RAG", "Required (Hybrid)"):
        s = summaries[pname]
        tee.log(
            f"{pname:<18} | {s['hit_rate']:.2f}  | {s['mrr']:.2f} | "
            f"{s['correctness']:.2f}        | {s['faithfulness']:.2f}         | "
            f"{s['refusal_rate']:.2f} ({s['refusal_hits']} of {s['refusal_total']})"
        )
    s_n, s_r = summaries["Naive RAG"], summaries["Required (Hybrid)"]
    tee.log(f"Wrongly refused in-scope questions: Naive {s_n['wrongly_refused']} | Required {s_r['wrongly_refused']}")
    tee.log(f"Average time per question: Naive {s_n['avg_time']:.2f} s | Required {s_r['avg_time']:.2f} s")
    tee.log(f"Saved per-question results to {os.path.basename(results_csv)}")
    tee.log("")

    total_elapsed = time.perf_counter() - run_t0
    tee.log(f"========== RUN COMPLETE: {total_elapsed:.1f} s ==========")
    tee.save(output_txt)

    if interactive:
        print("\nInteractive demo ready (type 'exit' to quit):")
        while True:
            q_in = input("Instructor/User question: ").strip()
            if not q_in or q_in.lower() == "exit":
                break
            hits = retriever.retrieve(q_in, k=3)
            ans = generate_answer(q_in, hits, score_threshold=0.30, use_llm=True)
            print(f"Answer : {ans['answer']}")
            print(f"Sources: {', '.join(ans['sources'])}")
            print(f"Refused: {'YES' if ans['refused'] else 'NO'} (top score {ans['top_score']:.2f})\n")


def main():
    parser = argparse.ArgumentParser(description="Image-to-Text RAG Pipeline (Steps 0-8)")
    parser.add_argument("--pdf", default=os.path.join(ROOT_DIR, "data", "web301_midsem_scanned.pdf"))
    parser.add_argument("--golden", default=os.path.join(ROOT_DIR, "golden_test_set.csv"))
    parser.add_argument("--results", default=os.path.join(ROOT_DIR, "results.csv"))
    parser.add_argument("--output", default=os.path.join(ROOT_DIR, "terminal_output.txt"))
    parser.add_argument("--student", default="Sapna Singh")
    parser.add_argument("--question", default=None, help="Optional extra demo question (e.g., instructor question)")
    parser.add_argument("--interactive", action="store_true", help="Prompt interactively after evaluation")
    args = parser.parse_args()

    run_pipeline(
        pdf_path=args.pdf,
        golden_csv=args.golden,
        results_csv=args.results,
        output_txt=args.output,
        student_label=args.student,
        extra_question=args.question,
        interactive=args.interactive,
    )


if __name__ == "__main__":
    main()
