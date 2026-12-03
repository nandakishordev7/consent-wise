from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, get_args

from pydantic import BaseModel, Field

Category = Literal[
    "data_collection", "third_party_sharing", "retention",
    "tracking_profiling", "user_rights", "consent_management",
]
CATEGORIES: tuple[str, ...] = get_args(Category)

# Categories a policy can only *disclose*, not prove. We grade how specific the disclosure is.
DISCLOSURE_CATEGORIES: tuple[str, ...] = ("third_party_sharing", "retention", "tracking_profiling")

Verdict = Literal["supported", "partially_supported", "unsupported", "uncertain"]
Disclosure = Literal["explicit", "vague", "not_found"]

CATEGORY_LABELS = {
    "data_collection": "Data collection",
    "third_party_sharing": "Third-party sharing",
    "retention": "Data retention",
    "tracking_profiling": "Tracking & profiling",
    "user_rights": "User rights",
    "consent_management": "Consent management",
}


class Clause(BaseModel):
    id: str
    page: int
    paragraph: int
    text: str
    section: str | None = None


class Classification(BaseModel):
    clause_id: str
    categories: list[Category] = Field(default_factory=list)
    confidence: dict[str, float] = Field(default_factory=dict)
    method: str = "rules"


class ClauseDisclosure(BaseModel):
    category: Category
    status: Disclosure
    gaps: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class Explanation(BaseModel):
    plain_language: str
    potential_implication: str | None = None   # an inference, never verified as fact
    uncertainty_note: str | None = None
    generator: Literal["llm", "extractive"] = "extractive"


class ClaimCheck(BaseModel):
    sentence: str
    verdict: Literal["supported", "unsupported", "uncertain"]
    entailment: float | None = None
    contradiction: float | None = None
    overlap: float = 0.0
    flags: list[str] = Field(default_factory=list)


class Verification(BaseModel):
    verdict: Verdict
    claims: list[ClaimCheck] = Field(default_factory=list)
    method: str = "lexical"


class Finding(BaseModel):
    clause: Clause
    classification: Classification
    disclosure: list[ClauseDisclosure] = Field(default_factory=list)
    explanation: Explanation
    verification: Verification
    review_notes: list[str] = Field(default_factory=list)


class DisclosureSummary(BaseModel):
    category: Category
    status: Disclosure
    gaps: list[str] = Field(default_factory=list)
    evidence_clause_ids: list[str] = Field(default_factory=list)
    vague_clause_ids: list[str] = Field(default_factory=list)  # vague even if another clause is explicit


class ChecklistResult(BaseModel):
    item_id: str
    reference: str
    question: str
    category: str | None
    status: Literal["addressed", "not_found"]
    evidence_clause_ids: list[str] = Field(default_factory=list)


class Report(BaseModel):
    source: str
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    n_pages: int
    n_clauses: int
    findings: list[Finding]
    disclosure_summary: list[DisclosureSummary]
    checklist: list[ChecklistResult]
    settings: dict
    limitations: list[str]  