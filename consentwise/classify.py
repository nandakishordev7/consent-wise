"""Stage 4: multi-label classification. rules | llm | hybrid (union of both)."""
from __future__ import annotations
import json
import logging
import re
from .llm import LLMClient, LLMError
from .schemas import CATEGORIES, Category, Classification, Clause
from concurrent.futures import ThreadPoolExecutor

log = logging.getLogger(__name__)


def _c(*patterns: str) -> list[re.Pattern]:
    return [re.compile(p, re.I) for p in patterns]


RULES: dict[str, list[re.Pattern]] = {
    "data_collection": _c(
        r"\b(collect|gather|obtain|receive|capture|record)\w*\b[^.]{0,80}\b(information|data|details|identifiers?|address|number|location|name|email|content)\b",
        r"\b(information|data|details)\b[^.]{0,30}\b(you|we)\b[^.]{0,30}\b(provide|submit|give)\b",
        r"\b(you provide|you submit|provided by you)\b",
        r"\b(ip address|device (id|identifier|information|model)|browser type|operating system|usage data|log data|location data|geolocation)\b",
    ),
    "third_party_sharing": _c(
        r"\b(share|disclose|sell|sold|rent|transfer|transmit|provide|make available)\w*\b[^.]{0,100}\b(third[- ]part\w+|partners?|affiliates?|advertis\w+|vendors?|service providers?|processors?|authorities|law enforcement|other (companies|organi[sz]ations|users))\b",
        r"\bthird[- ]part(y|ies)\b",
        r"\b(do|does|will) not (sell|share|rent)\b|\bnever (sell|share|rent)\b",
    ),
    "retention": _c(
        r"\b(retain|retention|retained|store[sd]?|storage|keep|kept|preserve)\b[^.]{0,80}\b(information|data|records|logs|account|period|time|longer|years?|months?|days?)\b",
        r"\bas long as\b",
        r"\bretention period\b",
        r"\b(delete|erase|remov|anonymi[sz])\w*\b[^.]{0,60}\b(after|upon|once|when|following)\b",
        r"\b(after|upon|following)\b[^.]{0,40}\b(account (deletion|closure|termination)|termination|deactivat\w+)\b",
    ),
    "tracking_profiling": _c(
        r"\b(cookies?|web beacons?|pixels?|tracking|tracks?|tracked|fingerprint\w*|sdks?|advertising (id|identifier)|idfa|gaid|local storage|similar technologies)\b",
        r"\b(behaviou?ral|interest[- ]based|targeted|personali[sz]ed|tailored)\b[^.]{0,40}\b(advertis\w+|ads?|marketing|content|recommendations?)\b",
        r"\bprofiling\b|\b(build|create|develop)\w* (a |user |detailed )?profiles?\b",
        r"\banalytics\b|\bmonitor\w* (your )?(use|usage|activity|behaviou?r)\b",
    ),
    "user_rights": _c(
        r"\byou (have|may have|can|are entitled|may exercise)\b[^.]{0,60}\b(right|access|correct|rectif\w+|updat\w+|delet\w+|eras\w+|port\w+|object|restrict|download|request)\b",
        r"\bright (to|of) (access|correct\w*|rectif\w+|eras\w+|delet\w+|portab\w+|object\w*|restrict\w*|withdraw\w*|nominat\w+)\b",
        r"\b(grievance|data protection officer|dpo|nominee|complaint)\b",
        r"\b(request|ask)\b[^.]{0,40}\b(a copy|deletion|erasure|correction|access)\b",
    ),
    "consent_management": _c(
        r"\bconsent\b",
        r"\bopt[- ]?(in|out)\b",
        r"\bwithdraw\w*\b",
        r"\b(unsubscribe|revoke|revocation)\b",
        r"\b(manage|change|update) your (consent|preferences|choices|settings)\b",
        r"\bmarketing (communications?|emails?|messages?)\b",
    ),
}


def classify_rules(clause: Clause) -> Classification:
    cats: list[Category] = []
    conf: dict[str, float] = {}
    for cat, patterns in RULES.items():
        hits = sum(1 for p in patterns if p.search(clause.text))
        if hits:
            cats.append(cat)  # type: ignore[arg-type]
            conf[cat] = round(min(0.95, 0.55 + 0.15 * hits), 2)
    return Classification(clause_id=clause.id, categories=cats, confidence=conf, method="rules")


LLM_SYSTEM = """You label clauses of a privacy policy. Categories:
- data_collection: what personal/device/usage data is collected
- third_party_sharing: sharing/disclosure/sale to other parties
- retention: how long data is kept, deletion timing
- tracking_profiling: cookies, analytics, behavioural tracking, personalised ads, profiling
- user_rights: access, correction, deletion, portability, grievance
- consent_management: giving/withdrawing consent, opt-in/out, marketing preferences
A clause can have several labels or none. Judge ONLY the clause text; do not guess.
Return ONLY JSON: {"results":[{"clause_id":"c1","categories":["..."],"confidence":{"<category>":0.0-1.0}}]}

Example input: [{"clause_id":"x1","text":"We may share your location with selected advertising partners."}]
Example output: {"results":[{"clause_id":"x1","categories":["data_collection","third_party_sharing"],"confidence":{"data_collection":0.6,"third_party_sharing":0.95}}]}"""


def classify_batch(batch: list[Clause], llm: LLMClient) -> dict[str, Classification]: 
    payload = [{"clause_id": c.id, "section": c.section, "text": c.text} for c in batch]
    try: 
        data = llm.chat_json(LLM_SYSTEM, json.dumps(payload, ensure_ascii=False))
    except LLMError as e: 
        log.warning("LLM classification failed for %s: %s", [c.id for c in batch], e)
        return {} 
    out: dict[str, Classification] = {} 
    valid_ids = {c.id for c in batch}
    for r in data.get("results", []):
        cid = r.get("clause_id")
        if cid not in valid_ids:
            continue 
        cats = [c for c in r.get("categories", []) if c in CATEGORIES]
        conf = {} 
        for k, v in (r.get("confidence") or {}).items(): 
            if k in cats:
                try:
                    conf[k] = round(max(0.0, min(1.0, float(v))), 2)
                except (TypeError, ValueError):
                    pass 
        out[cid] = Classification(clause_id=cid, categories=cats, confidence=conf, method="llm")
    return out 


def classify_llm(clauses: list[Clause], llm: LLMClient, batch_size: int=6, worker: int=1) -> dict[str, Classification]: 
    batches = [clauses[i: i + batch_size] for i in range(0, len(clauses), batch_size)]
    out: dict[str, Classification] = {} 
    if worker <= 1: 
        for b in batches:
            out.update(classify_batch(b, llm))
        return out 
    with ThreadPoolExecutor(max_workers=worker) as pool:
        for result in pool.map(lambda b: classify_batch(b, llm), batches):
            out.update(result)
    return out


def merge(rule: Classification, llm: Classification | None) -> Classification:
    if llm is None:
        return rule
    cats = [c for c in CATEGORIES if c in rule.categories or c in llm.categories]
    conf = {c: max(rule.confidence.get(c, 0.0), llm.confidence.get(c, 0.0)) for c in cats}
    return Classification(clause_id=rule.clause_id, categories=cats, confidence=conf, method="hybrid")  # type: ignore[arg-type]


def classify_all(
    clauses: list[Clause], mode: str, llm: LLMClient | None, batch_size: int = 6, workers: int = 1) -> list[Classification]:
    rules = {c.id: classify_rules(c) for c in clauses}
    if mode == "rules" or llm is None:
        return list(rules.values())
    llm_out = classify_llm(clauses, llm, batch_size, workers)
    results = []
    for c in clauses:
        l = llm_out.get(c.id)
        results.append((l or rules[c.id]) if mode == "llm" else merge(rules[c.id], l))
    return results