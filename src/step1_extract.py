"""Step 1: Load scanned PDF / page images and extract text via Tesseract OCR while keeping page numbers."""

import io
import os
import fitz
import pytesseract
from PIL import Image


def extract_pages(pdf_path, dpi=300):
    """Render each PDF page (or image) at `dpi` and run Tesseract OCR."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Input file not found: {pdf_path}")

    ext = os.path.splitext(pdf_path)[1].lower()
    pages = []

    if ext in {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}:
        img = Image.open(pdf_path).convert("RGB")
        ocr_text = pytesseract.image_to_string(img)
        pages.append({
            "page": 1,
            "text_layer_chars": 0,
            "images": 1,
            "ocr_chars": len(ocr_text),
            "method": f"OCR (Tesseract, {dpi} dpi)",
            "raw_text": ocr_text,
        })
        return pages

    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    for idx, page in enumerate(doc, start=1):
        text_layer = page.get_text("text").strip()
        img_count = len(page.get_images(full=True))
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        ocr_text = pytesseract.image_to_string(img)

        pages.append({
            "page": idx,
            "text_layer_chars": len(text_layer),
            "images": img_count,
            "ocr_chars": len(ocr_text),
            "method": f"OCR (Tesseract, {dpi} dpi)",
            "raw_text": ocr_text,
        })

    doc.close()
    return pages
