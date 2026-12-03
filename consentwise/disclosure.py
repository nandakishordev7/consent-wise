"""Grade how specific the policy's wording is for sharing, retention, tracking:
explicit / vague / not_found. 'not_found' means "not found in this document",
never "the company doesn't do it"."""

from __future__ import annotations

import re

from .schemas import DISCLOSURE_CATEGORIES, Category, ClauseDisclosure, DisclosureSummary, Finding

_NUM = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirty|sixty|ninety)"

# retention
PERIOD = re.compile(rf"\b{_NUM}[\s-]*(?:day|week|month|year)s?\b", re.I)
TRIGGER = re.compile(
    r"\b(upon|after|following|until|within)\b[^.]{0,40}\b(account (deletion|closure|termination)|you delete|deletion of your account|termination|your request)\b"
    r"|\bas long as your account (is|remains) (active|open)\b|\bwhile your account (is|remains) active\b",
    re.I,
)
VAGUE_RETENTION = re.compile(
    r"\bas long as (is )?(necessary|needed|required|reasonable)\b|\bfor as long as\b|\bas needed\b|\breasonable period\b"
    r"|\blegitimate (business )?(purposes|interests)\b|\bbusiness purposes\b|\bfrom time to time\b",
    re.I,
)

# third-party sharing
SHARE_NEGATION = re.compile(r"\b(do|does|will) not (sell|share|rent)\b|\bnever (sell|share|rent)\b", re.I)
SPECIFIC_RECIPIENT = re.compile(
    r"\badvertis(?:ers|ing (?:networks?|partners?|companies))\b|\banalytics (?:providers?|services?|partners?)\b"
    r"|\bpayment (?:processors?|providers?|gateways?|partners?)\b|\bcloud (?:hosting|storage|service)? ?providers?\b"
    r"|\b(?:logistics|shipping|delivery|courier)\b|\blaw enforcement\b|\bgovernment(?:al)? (?:authorities|agencies|bodies)\b"
    r"|\bcourts?\b|\bregulators?\b|\bcredit (?:bureaus|agencies)\b|\bsocial media (?:platforms|networks)\b"
    r"|\b(?:such as|including|e\.g\.,?|namely)\s+[A-Z][\w&.\-]+",
)
GENERIC_PARTY = re.compile(
    r"\bthird[- ]part(?:y|ies)\b|\bpartners?\b|\baffiliates?\b|\bother (?:companies|organi[sz]ations|entities)\b"
    r"|\btrusted\b|\bselected\b|\bcertain (?:parties|companies|partners)\b|\bgroup companies\b|\bservice providers?\b",
    re.I,
)
PURPOSE = re.compile(
    r"\b(?:to|in order to|for the purpose of|for purposes of|so that|for)\s+(?:\w+\s+){0,2}"
    r"(?:provid|process|improv|personali|advertis|market|analy|prevent|fraud|secur|comply|deliver|fulfil|support|measure|operat|maintain)\w*",
    re.I,
)

# tracking & profiling
NAMED_TECH = re.compile(
    r"\b(?:cookies?|web beacons?|pixels?(?: tags?)?|local storage|sdks?|fingerprint\w*|advertising (?:id|identifier)|idfa|gaid"
    r"|google analytics|firebase|mixpanel|facebook pixel)\b",
    re.I,
)
SPECIFIC_TRACK_PURPOSE = re.compile(
    r"\badvertis\w+|\bad (?:targeting|personali[sz]ation)\b|\banalytics\b|\bmeasur\w+|\bfraud\b|\bsecurity\b|\bauthenticat\w+"
    r"|\bremember (?:your )?(?:login|preferences|language|settings)\b|\bsession\b",
    re.I,
)
GENERIC_TRACK = re.compile(r"\bsimilar technologies\b|\bimprove (?:your|the) (?:experience|services?)\b|\benhance\b|\bpersonali[sz]e\b", re.I)


def assess_clause(text: str, category: str) -> ClauseDisclosure | None:
    if category not in DISCLOSURE_CATEGORIES:
        return None
    cat: Category = category  # type: ignore[assignment]

    if category == "retention":
        if PERIOD.search(text) or TRIGGER.search(text):
            return ClauseDisclosure(category=cat, status="explicit")
        notes = ["uses open-ended wording ('as long as necessary' or similar)"] if VAGUE_RETENTION.search(text) else []
        return ClauseDisclosure(category=cat, status="vague", gaps=["no specific retention period or deletion trigger"], notes=notes)

    if category == "third_party_sharing":
        if SHARE_NEGATION.search(text):
            return ClauseDisclosure(category=cat, status="explicit", notes=["states that data is not sold/shared"])
        gaps = [] if PURPOSE.search(text) else ["purpose of sharing not stated"]
        if SPECIFIC_RECIPIENT.search(text):
            return ClauseDisclosure(category=cat, status="explicit", gaps=gaps)
        notes = ["generic recipients ('partners', 'affiliates', 'third parties')"] if GENERIC_PARTY.search(text) else []
        return ClauseDisclosure(category=cat, status="vague", gaps=["recipients not specifically identified", *gaps], notes=notes)

    named = bool(NAMED_TECH.search(text))
    purpose = bool(SPECIFIC_TRACK_PURPOSE.search(text))
    if named and purpose:
        return ClauseDisclosure(category=cat, status="explicit")
    gaps = []
    if not named:
        gaps.append("no specific tracking technology named")
    if not purpose:
        gaps.append("purpose is generic or not stated")
    notes = ["generic wording ('similar technologies', 'improve your experience')"] if GENERIC_TRACK.search(text) else []
    return ClauseDisclosure(category=cat, status="vague", gaps=gaps, notes=notes)


def summarise(findings: list[Finding]) -> list[DisclosureSummary]:
    """Document-level grade: explicit if any clause is explicit, else vague if the
    category appears at all, else not_found. Vague clauses are still listed."""
    out: list[DisclosureSummary] = []
    for cat in DISCLOSURE_CATEGORIES:
        graded = [(f.clause.id, d) for f in findings for d in f.disclosure if d.category == cat]
        if not graded:
            out.append(DisclosureSummary(category=cat, status="not_found"))  # type: ignore[arg-type]
            continue
        explicit = [(cid, d) for cid, d in graded if d.status == "explicit"]
        vague = [(cid, d) for cid, d in graded if d.status == "vague"]
        chosen = explicit or graded
        gaps = sorted({g for _, d in (vague if not explicit else chosen) for g in d.gaps})
        out.append(
            DisclosureSummary(
                category=cat,  # type: ignore[arg-type]
                status="explicit" if explicit else "vague",
                gaps=gaps,
                evidence_clause_ids=[cid for cid, _ in chosen],
                vague_clause_ids=[cid for cid, _ in vague] if explicit else [],
            )
        )
    return out