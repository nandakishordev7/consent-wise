"""Stage 1-2: document input and text extraction, keeping page numbers."""

from __future__ import annotations

import re
from pathlib import Path

Pages = list[tuple[int, list[str]]]  # [(page_no, [paragraph, ...]), ...]


def extract_pdf(path: str | Path) -> Pages:
    try:
        import pymupdf  # PyMuPDF >= 1.24.3
    except ImportError:
        try:
            import fitz as pymupdf  # older releases
        except ImportError as e:
            raise RuntimeError("PDF input needs PyMuPDF: pip install pymupdf") from e

    pages: Pages = []
    with pymupdf.open(str(path)) as doc:
        for i, page in enumerate(doc, start=1): # type: ignore
            blocks = page.get_text("blocks", sort=True)
            paras = [b[4].strip() for b in blocks if b[6] == 0 and b[4].strip()]
            pages.append((i, paras))
    if not any(paras for _, paras in pages):
        raise ValueError("No text layer found. Scanned PDFs need OCR, which is out of scope for v1.")
    return pages


def extract_text(text: str) -> Pages:
    """Pasted text. A form-feed (\\f) starts a new page; otherwise it is one page."""
    pages: Pages = []
    for i, chunk in enumerate(text.split("\f"), start=1):
        chunk = chunk.replace("\r\n", "\n").strip()
        if not chunk:
            continue
        paras = [p for p in re.split(r"\n\s*\n", chunk) if p.strip()]
        if len(paras) == 1 and chunk.count("\n") > 3:  # one line per paragraph
            paras = [p for p in chunk.split("\n") if p.strip()]
        pages.append((i, paras))
    if not pages:
        raise ValueError("Empty document.")
    return pages



def load_document(source: str | Path) -> tuple[str, Pages]:
    s = str(source)
    if "\n" not in s and len(s) < 1024:
        try:
            p = Path(s.strip().strip('"'))
            is_file = p.is_file()
        except (OSError, ValueError):
            is_file = False
        if is_file:
            if p.suffix.lower() == ".pdf": # type: ignore
                return p.name, extract_pdf(p) # type: ignore
            return p.name, extract_text(p.read_text(encoding="utf-8", errors="replace")) # type: ignore
    return "pasted text", extract_text(s)
