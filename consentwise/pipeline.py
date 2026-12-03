"""Stages 1-8 wired together. Nothing is persisted: documents are processed in memory."""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor

from . import checklist, classify, disclosure, explain as explain_mod, verify as verify_mod
from .config import Settings
from .extract import load_document
from .llm import LLMClient
from .schemas import DISCLOSURE_CATEGORIES, Clause, Finding, Report, Verification
from .segment import segment

log = logging.getLogger(__name__)

LIMITATIONS = [
    "ConsentWise explains what a document states. It does not determine legal compliance, verify what a company actually does, or discover undisclosed practices.",
    "'not_found' means 'no such language found in this document', not that the practice does not exist.",
    "Potential implications are cautious inferences and are not verified as facts.",
    "Scanned PDFs (no text layer) are not supported; definitions given elsewhere in a policy may be missed.",
    "This is not legal advice. You decide whether to consent.",
]
_AD_PROFILE = re.compile(r"\b(advertis\w+|profiling|sell|sold|sale of)\b", re.I)
_NO_SALE = re.compile(r"\b(do|does|will) not (sell|share)\b|\bnever (sell|share)\b", re.I)


class Pipeline:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self.s.validate()
        self.llm = LLMClient(self.s.llm_provider, self.s.llm_model) if self.s.llm_provider else None
        self.nli = verify_mod.load_nli(self.s.nli_model) if self.s.use_nli else None

    def run(self, source: str) -> Report:
        name, pages = load_document(source)
        clauses = segment(pages, max_words=self.s.max_clause_words)
        workers = self.s.workers if (self.llm and not self.nli) else 1  # NLI model runs single-threaded
        classes = classify.classify_all(clauses, self.s.classifier, self.llm, self.s.llm_batch_size, workers)

        relevant = [(c, cls) for c, cls in zip(clauses, classes) if cls.categories]
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:  # map keeps document order
                findings = list(pool.map(lambda cc: self._analyse(*cc), relevant))
        else:
            findings = [self._analyse(c, cls) for c, cls in relevant]

        return Report(
            source=name, n_pages=len(pages), n_clauses=len(clauses), findings=findings,
            disclosure_summary=disclosure.summarise(findings),
            checklist=checklist.run_checklist(findings, clauses),
            settings=self._settings_snapshot(findings), limitations=LIMITATIONS,
        )

    def _analyse(self, clause: Clause, cls) -> Finding:
        """Stages 5-7 for one clause: explain, verify, grade disclosure."""
        exp = explain_mod.explain(clause, list(cls.categories), self.llm)
        if exp.generator == "extractive":
            # A verbatim quote is supported by construction; the template lead-in is not a claim.
            ver = Verification(verdict="supported", method="verbatim")
        else:
            ver = verify_mod.verify(clause.text, exp.plain_language, self.nli)
        disc = [d for c in cls.categories if (d := disclosure.assess_clause(clause.text, c))]
        return Finding(
            clause=clause, classification=cls, disclosure=disc, explanation=exp,
            verification=ver, review_notes=self._review_notes(clause, disc, ver.verdict),
        )

    def _review_notes(self, clause: Clause, disc, verdict: str) -> list[str]:
        notes = []
        for d in disc:
            if d.status == "vague" and d.category in DISCLOSURE_CATEGORIES:
                notes.append(f"Vague {d.category.replace('_', ' ')} wording: " + "; ".join(d.gaps))
        if _AD_PROFILE.search(clause.text) and not _NO_SALE.search(clause.text):
            notes.append("Mentions advertising, profiling or sale of data - worth reading closely.")
        if verdict in {"unsupported", "partially_supported"}:
            notes.append("The explanation could not be fully confirmed against the source - rely on the original text.")
        return notes

    def _settings_snapshot(self, findings: list[Finding]) -> dict:
        gens = [f.explanation.generator for f in findings]
        return {
            "classifier": self.s.classifier,
            "llm": f"{self.llm.provider}:{self.llm.model}" if self.llm else None,
            "nli_model": self.nli.name if self.nli else None,
            "explanations": {"llm": gens.count("llm"), "extractive": gens.count("extractive")},
        }