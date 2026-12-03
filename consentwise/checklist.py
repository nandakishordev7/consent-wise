"""Gap analysis against a reference checklist (DPDP-inspired)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .schemas import ChecklistResult, Finding

CHECKLIST_PATH = Path(__file__).parent / "data" / "dpdp_checklist.json"


def load_items(path: Path = CHECKLIST_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def run_checklist(findings: list[Finding], all_clauses: list, items: list[dict] | None = None) -> list[ChecklistResult]:
    items = items if items is not None else load_items()
    by_cat: dict[str, list] = {}
    for f in findings:
        for cat in f.classification.categories:
            by_cat.setdefault(cat, []).append(f.clause)

    results: list[ChecklistResult] = []
    for it in items:
        pool = by_cat.get(it["category"], []) if it["category"] else all_clauses
        pats = [re.compile(p, re.I) for p in it["patterns"]]
        hits = [c.id for c in pool if any(p.search(c.text) for p in pats)]
        results.append(ChecklistResult(
            item_id=it["id"], reference=it["reference"], question=it["question"],
            category=it["category"], status="addressed" if hits else "not_found", evidence_clause_ids=hits,
        ))
    return results