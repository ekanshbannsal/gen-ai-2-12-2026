"""Step 2: Clean OCR text using all five required cleaning operations."""

import re
import unicodedata
from collections import Counter

PAGE_NUM_FULL_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|\d+\s*/\s*\d+|-\s*\d+\s*-|\[\s*\d+\s*\]|\d{1,3})\s*$",
    re.IGNORECASE,
)
PAGE_NUM_INLINE_RE = re.compile(r"\bPage\s+\d+(?:\s+of\s+\d+)?\b", re.IGNORECASE)


def _strip_page_num(line):
    if PAGE_NUM_FULL_RE.match(line):
        return "", True
    m = PAGE_NUM_INLINE_RE.search(line)
    if m:
        cleaned = (line[:m.start()] + line[m.end():]).strip(" |-")
        return cleaned, True
    return line, False


def _detect_repeated_headers_footers(pages):
    """Find top/bottom non-empty lines (after stripping page numbers) repeated across >=2 pages."""
    edge_counts = Counter()
    for p in pages:
        lines = []
        for ln in p["raw_text"].splitlines():
            s = re.sub(r"[ \t]+", " ", ln.strip())
            if not s:
                continue
            s_no_pg, _ = _strip_page_num(s)
            if s_no_pg:
                lines.append(s_no_pg)
        if lines:
            edge_counts[lines[0]] += 1
        if len(lines) > 1:
            edge_counts[lines[-1]] += 1
    return {ln for ln, cnt in edge_counts.items() if cnt >= 2}


def clean_pages(pages):
    """Apply Whitespace, Header/Footer, Page Number, Duplicate Text, and Text Normalization."""
    counts = {
        "Whitespace Removal": 0,
        "Header and Footer Removal": 0,
        "Page Number Removal": 0,
        "Duplicate Text Removal": 0,
        "Text Normalization": 0,
    }

    repeated_banners = _detect_repeated_headers_footers(pages)
    cleaned_pages = []
    seen_global = set()

    for p in pages:
        raw = p["raw_text"]
        lines = raw.splitlines()
        kept_lines = []

        for idx, line in enumerate(lines):
            stripped = line.strip()

            # 1. Whitespace Removal
            if not stripped:
                counts["Whitespace Removal"] += 1
                continue
            collapsed = re.sub(r"[ \t]+", " ", stripped)
            if collapsed != stripped:
                counts["Whitespace Removal"] += 1

            # 2. Page Number Removal
            collapsed, had_pg = _strip_page_num(collapsed)
            if had_pg:
                counts["Page Number Removal"] += 1
            if not collapsed:
                continue

            # 3. Header and Footer Removal
            is_edge = idx <= 2 or idx >= len(lines) - 3
            if collapsed in repeated_banners or (
                is_edge and ("|" in collapsed or "examination guidelines" in collapsed.lower())
            ):
                counts["Header and Footer Removal"] += 1
                continue

            # 4. Text Normalization (NFKC, smart quotes/dashes, ligatures)
            norm = unicodedata.normalize("NFKC", collapsed)
            norm = (
                norm.replace("\u2018", "'")
                .replace("\u2019", "'")
                .replace("\u201c", '"')
                .replace("\u201d", '"')
                .replace("\u2013", "-")
                .replace("\u2014", "-")
                .replace("ﬁ", "fi")
                .replace("ﬂ", "fl")
            )
            if norm != collapsed:
                counts["Text Normalization"] += 1

            # 5. Duplicate Text Removal
            norm_key = norm.lower()
            if len(norm_key) > 40 and norm_key in seen_global:
                counts["Duplicate Text Removal"] += 1
                continue
            if len(norm_key) > 40:
                seen_global.add(norm_key)

            kept_lines.append(norm)

        paragraphs = []
        buf = []
        for ln in kept_lines:
            is_heading = bool(re.match(r"^(?:\d+\.\s+[A-Z]|P\d+\s*-|Section\s+\d+|WEB\s+301)", ln))
            if is_heading and buf:
                paragraphs.append(" ".join(buf))
                buf = [ln]
            else:
                buf.append(ln)
                if ln.endswith((".", "!", "?")) and len(" ".join(buf)) > 180:
                    paragraphs.append(" ".join(buf))
                    buf = []
        if buf:
            paragraphs.append(" ".join(buf))

        cleaned_text = "\n\n".join(paragraphs)
        counts["Whitespace Removal"] += len(re.findall(r"\n{3,}", raw))

        cleaned_pages.append({
            **p,
            "clean_text": cleaned_text,
            "clean_chars": len(cleaned_text),
        })

    return cleaned_pages, counts
