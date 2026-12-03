"""Stage 6: plain-language explanation of ONE clause. Falls back to quoting the clause
if the LLM is missing or fails, so nothing is ever invented."""

from __future__ import annotations

import logging

from .llm import LLMClient, LLMError
from .schemas import CATEGORY_LABELS, Clause, Explanation

log = logging.getLogger(__name__)

EXPLAIN_SYSTEM = """You explain ONE clause of a privacy policy in plain language for a non-specialist.
Rules:
- Use ONLY information in the clause. Add no facts, numbers, durations, company or partner names.
- Keep hedges: "may", "selected", "as necessary" must stay hedged. Never upgrade "may" to "will".
- If the clause is vague, say what it does NOT specify in uncertainty_note.
- potential_implication is a cautious inference about what this could mean for the user; start it with "This could". It must not state new facts.
- Make no legal judgements (never say "illegal", "violates", "safe", "unsafe").
- plain_language: 1-2 short sentences.
Return ONLY JSON: {"plain_language": str, "potential_implication": str|null, "uncertainty_note": str|null}"""


def explain_extractive(clause: Clause, categories: list[str]) -> Explanation:
    labels = ", ".join(CATEGORY_LABELS[c] for c in categories) or "privacy"
    text = clause.text if len(clause.text) <= 300 else clause.text[:297].rsplit(" ", 1)[0] + "..."
    return Explanation(
        plain_language=f"This clause is about {labels.lower()}. The policy states: “{text}”",
        uncertainty_note="Plain-language rewriting is off (no LLM configured); this shows the policy's own words.",
        generator="extractive",
    )


def explain_llm(clause: Clause, categories: list[str], llm: LLMClient) -> Explanation:
    user = f"Section: {clause.section or 'n/a'}\nCategories: {', '.join(categories)}\nClause: {clause.text}"
    data = llm.chat_json(EXPLAIN_SYSTEM, user)
    plain = str(data.get("plain_language") or "").strip()
    if not plain:
        raise LLMError("empty plain_language")
    return Explanation(
        plain_language=plain,
        potential_implication=(str(data["potential_implication"]).strip() or None) if data.get("potential_implication") else None,
        uncertainty_note=(str(data["uncertainty_note"]).strip() or None) if data.get("uncertainty_note") else None,
        generator="llm",
    )


def explain(clause: Clause, categories: list[str], llm: LLMClient | None) -> Explanation:
    if llm is not None and not llm.disabled:
        try:
            return explain_llm(clause, categories, llm)
        except LLMError as e:
            log.warning("LLM explanation failed for %s (%s); using extractive fallback", clause.id, e)
    return explain_extractive(clause, categories)