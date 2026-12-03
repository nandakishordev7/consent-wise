"""Stage 7: is the explanation supported by the source clause?
Layer 1 (always on): evidence checks - certainty escalation (may->will, 'permanently'),
invented numbers/names, dropped negation.
Layer 2 (optional): NLI model, premise = clause, hypothesis = explanation sentence."""

from __future__ import annotations

import logging
import re

from .schemas import ClaimCheck, Verification
from .segment import split_sentences

log = logging.getLogger(__name__)

STOP = set(
    "a an the and or of to in on for with by from at as is are be been was were this that these those it its your you "
    "we our us they their them can may might could will would shall should do does did not no any all some other such "
    "which who whom what when where how if than then also about into over under up out so but".split()
)
NUM_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
             "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirty": "30", "sixty": "60", "ninety": "90"}
HEDGE = re.compile(
    r"\b(may|might|could|can|certain|selected|some|necessary|needed|from time to time|where applicable|as appropriate|occasionally)\b", re.I)
COMMIT = re.compile(r"\b(will|shall|must)\b", re.I)
NEGATION = re.compile(r"\b(not|never|no|neither|nor|cannot|n't)\b", re.I)
STRONG = {"permanently", "forever", "indefinitely", "always", "never", "everything", "entire", "completely",
          "unlimited", "anyone", "everyone", "sell", "sold", "all", "every", "any"}
HARD = ("certainty_escalation", "unsupported_number", "new_entity")   # these => unsupported


def stem(word: str) -> str:
    for suf in ("ingly", "edly", "ing", "ed", "es", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)]
    return word


def tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z][a-z'-]*", text.lower()) if w not in STOP]


def numbers(text: str) -> set[str]:
    nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", text))
    pat = r"\b(" + "|".join(NUM_WORDS) + r")\b[\s-]+(?:day|week|month|year)s?\b"
    nums |= {NUM_WORDS[m.group(1).lower()] for m in re.finditer(pat, text, re.I)}
    return nums


def _entities(sentence: str) -> set[str]:
    caps = re.findall(r"\b[A-Z][A-Za-z0-9&]+\b", sentence)
    first = sentence.split()[0].strip("\"'“”") if sentence.split() else ""
    return {c.lower() for i, c in enumerate(caps) if not (i == 0 and c == first)}


def evidence_flags(source: str, claim: str) -> tuple[list[str], float]:
    flags: list[str] = []
    src_stems = set(tokens(source))
    claim_stems = tokens(claim)

    for w in sorted(STRONG):
        if stem(w) in set(claim_stems) and stem(w) not in src_stems:
            flags.append(f"certainty_escalation: '{w}' is not in the source")
    if re.search(r"\bwill\b", claim, re.I) and HEDGE.search(source) and not COMMIT.search(source):
        flags.append("certainty_escalation: 'will' where the source is hedged ('may', 'selected', ...)")

    extra_nums = numbers(claim) - numbers(source)
    if extra_nums:
        flags.append(f"unsupported_number: {sorted(extra_nums)} not in the source")

    src_low = source.lower()
    new_ents = sorted(e for e in _entities(claim) if e not in src_low)
    if new_ents:
        flags.append(f"new_entity: {new_ents} not in the source")

    if bool(NEGATION.search(claim)) != bool(NEGATION.search(source)):
        flags.append("negation_mismatch: negation differs between claim and source")

    overlap = (sum(1 for t in claim_stems if t in src_stems) / len(claim_stems)) if claim_stems else 0.0
    if overlap < 0.3:
        flags.append("low_overlap: little wording in common with the source")
    return flags, round(overlap, 2)


class NLIModel:
    """Optional. Needs torch + transformers and downloads the model on first use."""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        labels = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.i_ent = next(i for i, l in labels.items() if l.startswith("entail"))
        self.i_con = next(i for i, l in labels.items() if l.startswith("contradict"))
        self.name = model_name

    def score(self, premise: str, hypothesis: str) -> tuple[float, float]:
        enc = self.tok(premise, hypothesis, truncation=True, max_length=512, return_tensors="pt")
        with self._torch.no_grad():
            probs = self.model(**enc).logits.softmax(-1)[0]
        return float(probs[self.i_ent]), float(probs[self.i_con])


def load_nli(model_name: str) -> NLIModel | None:
    try:
        return NLIModel(model_name)
    except Exception as e:
        log.warning("NLI model unavailable (%s); continuing with evidence checks only", e)
        return None


def check_claim(source: str, sentence: str, nli: NLIModel | None = None) -> ClaimCheck:
    flags, overlap = evidence_flags(source, sentence)
    hard = [f for f in flags if f.startswith(HARD)]
    soft = [f for f in flags if not f.startswith(HARD)]
    ent = con = None
    if nli is not None:
        ent, con = nli.score(source, sentence)
        ent, con = round(ent, 3), round(con, 3)

    if hard or (con is not None and con >= 0.5):
        verdict = "unsupported"
    elif ent is not None:
        verdict = "supported" if ent >= 0.7 and not soft else "uncertain"
    else:
        verdict = "supported" if overlap >= 0.6 and not soft else "uncertain"
    return ClaimCheck(sentence=sentence, verdict=verdict, entailment=ent, contradiction=con, overlap=overlap, flags=flags)


def aggregate(claims: list[ClaimCheck]) -> str:
    if not claims:
        return "uncertain"
    v = [c.verdict for c in claims]
    if all(x == "supported" for x in v):
        return "supported"
    if all(x == "unsupported" for x in v):
        return "unsupported"
    if "unsupported" in v or "supported" in v:
        return "partially_supported"
    return "uncertain"


def verify(source: str, explanation: str, nli: NLIModel | None = None) -> Verification:
    sentences = split_sentences(explanation) or [explanation]
    claims = [check_claim(source, s, nli) for s in sentences]
    return Verification(verdict=aggregate(claims), claims=claims, method="nli+evidence" if nli else "evidence")  # type: ignore[arg-type]