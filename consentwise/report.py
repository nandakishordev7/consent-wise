"""Stage 8: render the structured Report as Markdown (JSON comes from pydantic)."""

from __future__ import annotations

from .schemas import CATEGORIES, CATEGORY_LABELS, Report

BADGE = {"supported": "SUPPORTED", "partially_supported": "PARTIALLY SUPPORTED",
         "unsupported": "UNSUPPORTED", "uncertain": "UNCERTAIN"}
STATUS = {"explicit": "Explicit", "vague": "Vague", "not_found": "Not found in document"}

_PRIORITY = ("Vague third party", "Vague tracking", "Vague retention", "Mentions advertising", "The explanation")


def _priority(note: str) -> int:
    return next((i for i, p in enumerate(_PRIORITY) if note.startswith(p)), len(_PRIORITY))


def at_a_glance(r: Report, max_items: int = 6) -> dict:
    """The one-screen summary shared by the Markdown report and the web app."""
    disclosure = []
    for d in r.disclosure_summary:
        note = f"{len(d.vague_clause_ids)} vague clause(s)" if d.vague_clause_ids else "; ".join(d.gaps)
        disclosure.append((CATEGORY_LABELS[d.category], STATUS[d.status], note))

    notes: list[tuple[int, str]] = []
    seen: set[str] = set()
    for f in r.findings:
        for n in f.review_notes:
            text = f"p.{f.clause.page} ({f.clause.id}): {n}"
            if text not in seen:
                seen.add(text)
                notes.append((_priority(n), text))
    review = [t for _, t in sorted(notes, key=lambda x: x[0])][:max_items]
    missing = [c.question for c in r.checklist if c.status == "not_found"]
    return {"disclosure": disclosure, "review": review, "missing": missing}


def to_markdown(r: Report) -> str:
    clause_by_id = {f.clause.id: f.clause for f in r.findings}
    L: list[str] = []
    L += [f"# ConsentWise report: {r.source}", ""]
    L += [f"{r.n_pages} page(s), {r.n_clauses} clauses, {len(r.findings)} privacy-relevant findings. Generated {r.generated_at}.", ""]
    L += ["> ConsentWise explains what the document *states*. It is not legal advice and does not decide consent for you.", ""]

    g = at_a_glance(r)
    L += ["## At a glance", ""]
    L += [f"- **{label}:** {status}" + (f" ({note})" if note and note != "-" else "") for label, status, note in g["disclosure"]]
    if g["review"]:
        L += ["", "**Worth a closer look**", ""] + [f"- {x}" for x in g["review"]]
    if g["missing"]:
        L += ["", "**Not found in this document**", ""] + [f"- {x}" for x in g["missing"]]
    L.append("")

    L += ["## Disclosure overview", "", "| Category | Disclosure | What is missing | Evidence |", "|---|---|---|---|"]
    for d in r.disclosure_summary:
        def refs(ids: list[str]) -> str:
            return ", ".join(f"p.{clause_by_id[c].page} ({c})" for c in ids[:4] if c in clause_by_id) or "-"

        missing = "; ".join(d.gaps) or "-"
        if d.vague_clause_ids:
            missing = f"{len(d.vague_clause_ids)} other clause(s) are vague: {refs(d.vague_clause_ids)}"
        L.append(f"| {CATEGORY_LABELS[d.category]} | {STATUS[d.status]} | {missing} | {refs(d.evidence_clause_ids)} |")
    L.append("")

    L += ["## Reference checklist (DPDP-inspired)", "", "| Item | Reference | Status |", "|---|---|---|"]
    for c in r.checklist:
        L.append(f"| {c.question} | {c.reference} | {'Addressed' if c.status == 'addressed' else 'Not found in document'} |")
    L += ["", "_Checklist references are pointers to verify against the official texts._", ""]

    L += ["## Findings by category", ""]
    for cat in CATEGORIES:
        items = [f for f in r.findings if cat in f.classification.categories]
        if not items:
            continue
        items.sort(key=lambda f: -len(f.review_notes))  # most concerning first (stable otherwise)
        L += [f"### {CATEGORY_LABELS[cat]} ({len(items)})", ""]
        for f in items:
            # Only show the verification badge when it is an exception worth reading.
            badge = "" if f.verification.verdict == "supported" else f" | verification: **{BADGE[f.verification.verdict]}**"
            L.append(f"**p.{f.clause.page}, para {f.clause.paragraph} ({f.clause.id})** "
                     f"| confidence {f.classification.confidence.get(cat, 0):.2f}{badge}")
            L += ["", f"> {f.clause.text}", "", f"**Explanation:** {f.explanation.plain_language}", ""]
            if f.explanation.potential_implication:
                L += [f"**Potential implication (inference, not verified):** {f.explanation.potential_implication}", ""]
            if f.explanation.uncertainty_note:
                L += [f"**Uncertainty:** {f.explanation.uncertainty_note}", ""]
            for d in f.disclosure:
                if d.category == cat:
                    L += [f"**Disclosure:** {STATUS[d.status]}" + (f" - missing: {'; '.join(d.gaps)}" if d.gaps else ""), ""]
            for c in f.verification.claims:
                if c.verdict == "unsupported":
                    L += [f"- Flagged claim: “{c.sentence}” " + "; ".join(c.flags), ""]
            for n in f.review_notes:
                L.append(f"- Review: {n}")
            L += ["", "---", ""]

    L += ["## Limitations", ""] + [f"- {x}" for x in r.limitations]
    return "\n".join(L) + "\n"