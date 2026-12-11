# RAG Assignment — Image-to-Text Pipeline

End-to-end Retrieval-Augmented Generation (RAG) assistant built over scanned, image-only documents using OCR, semantic chunking, SBERT embeddings, ChromaDB, and Hybrid Search (BM25 + Dense + Reciprocal Rank Fusion).

## Pipeline Architecture (Steps 1–8)

1. **Load & Extract (`src/step1_extract.py`)**: Renders scanned PDF pages at 300 DPI with PyMuPDF and extracts text via Tesseract OCR (`pytesseract`) while preserving source page numbers.
2. **Clean (`src/step2_clean.py`)**: Applies whitespace removal, repeated header/footer removal, page-number stripping, duplicate text removal, and Unicode/ligature normalization with per-method audit counts.
3. **Chunk (`src/step3_chunk.py`)**: Performs semantic chunking per page (never crossing page boundaries) using `all-MiniLM-L6-v2` cosine similarity between neighbouring sentences (`similarity_threshold=0.30`, `min_chars=120`, `max_chars=700`).
4. **Embed (`src/step4_embed.py`)**: Encodes chunks into 384-dimensional normalized vectors using `sentence-transformers/all-MiniLM-L6-v2`.
5. **Vector Store (`src/step5_store.py`)**: Stores chunk documents, embeddings, and page metadata in ChromaDB with cosine distance.
6. **Retrieve (`src/step6_retrieve.py`)**: Implements both a **Naive RAG** dense baseline (`k=3`) and the **Required Hybrid Search** (BM25 keyword ranking + ChromaDB dense ranking fused via Reciprocal Rank Fusion, `rrf_k=60`, `k=3`).
7. **Answer Generation (`src/step7_answer.py`)**: Answers strictly from retrieved chunks with `[page N]` citations and refuses out-of-scope queries below the `0.30` similarity threshold (`"I couldn't find this in the document."`). Supports Gemini/OpenAI when API keys are set or deterministic best-passage extraction offline.
8. **Evaluation (`src/step8_evaluate.py`)**: Benchmarks Naive RAG vs. Required Hybrid RAG on `golden_test_set.csv` at `K=3` across **Hit@3**, **MRR**, **Answer Correctness**, **Faithfulness**, and **Refusal Rate**, saving per-question logs to `results.csv`.

## Quickstart

```bash
# 1. Install system Tesseract OCR (macOS)
brew install tesseract

# 2. Create virtualenv & install Python dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Run the complete pipeline from a fresh start
python main.py

# 4. Run with an extra instructor demo question or interactive prompt
python main.py --question "What are the quiet hours in the hostel?"
python main.py --interactive
```

## Terminal Output Screenshot

![RAG Pipeline Terminal Output](docs/terminal_output.jpg)

## Repository Deliverables

- `main.py` & `src/` — Modular 8-step pipeline implementation (auto-generates `data/web301_midsem_scanned.pdf` on first run via `src/create_sample_pdf.py`)
- `docs/terminal_output.jpg` — Screenshot of end-to-end terminal output (Hybrid Search, Answers, and Evaluation)
- `golden_test_set.csv` — 6 in-scope + 2 out-of-scope evaluation questions
- `results.csv` — Per-question evaluation metrics for both Naive and Hybrid pipelines
- `terminal_output.txt` — Captured end-to-end terminal output (Steps 0–8)
