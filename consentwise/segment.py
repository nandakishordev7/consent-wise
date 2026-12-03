"""Stage 3: split pages into clause-sized units with page/paragraph ids."""

from __future__ import annotations

import re

from .extract import Pages
from .schemas import Clause

_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "inc.", "ltd.", "pvt.", "no.", "u.s.", "approx.")
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9“\"'(])")
_BULLET = re.compile(r"^\s*(?:[•●▪■\-–*]|\(?\d{1,2}[.)]|\(?[a-z][.)])\s+")


def clean(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join hyphenated line breaks
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    protected = text
    for abbr in _ABBREVIATIONS:
        protected = re.sub(re.escape(abbr), abbr.replace(".", "\x00"), protected, flags=re.I)
    parts = _SENT_SPLIT.split(protected)
    return [p.replace("\x00", ".").strip() for p in parts if p.strip()]


def _is_heading(text: str) -> bool:
    return len(text.split()) <= 6 and not re.search(r"[.!?;:,]$", text) and not _BULLET.match(text)


def _merge_lists(paragraphs: list[str]) -> list[str]:
    """'We collect the following:' + its bullet items become one paragraph."""
    out: list[str] = []
    i = 0
    while i < len(paragraphs):
        para = clean(paragraphs[i])
        i += 1
        if para.endswith(":"):
            items: list[str] = []
            while i < len(paragraphs) and len(items) < 15:
                nxt = clean(paragraphs[i])
                if _BULLET.match(nxt) or len(nxt.split()) <= 12:
                    items.append(_BULLET.sub("", nxt).rstrip(".;,"))
                    i += 1
                else:
                    break
            if items:
                para = para + " " + "; ".join(items) + "."
        out.append(para)
    return out


def segment(pages: Pages, min_words: int = 6, max_words: int = 90) -> list[Clause]:
    clauses: list[Clause] = []
    section: str | None = None
    n = 0
    for page_no, raw in pages:
        for p_idx, para in enumerate(_merge_lists(raw), start=1):
            if not para:
                continue
            if _is_heading(para):
                section = para
                continue
            if len(para.split()) < min_words:
                continue
            chunk: list[str] = []
            count = 0
            for sent in split_sentences(para):
                w = len(sent.split())
                if chunk and count + w > max_words:
                    n += 1
                    clauses.append(Clause(id=f"c{n}", page=page_no, paragraph=p_idx, text=" ".join(chunk), section=section))
                    chunk, count = [], 0
                chunk.append(sent)
                count += w
            if chunk:
                n += 1
                clauses.append(Clause(id=f"c{n}", page=page_no, paragraph=p_idx, text=" ".join(chunk), section=section))
    return clauses