"""Inject known errors into faithful explanations; measure how many the verifier catches
and how many faithful ones it wrongly flags.   python -m eval.eval_verifier [--nli]"""

import argparse
import os
import re

from consentwise.verify import load_nli, verify

PAIRS = [  # (clause, faithful explanation) - extend with real clauses for your study
    ("We may retain personal information for as long as necessary to provide our services.",
     "The company may keep your personal information for as long as necessary to provide its services."),
    ("We may share your personal information with selected third-party advertising partners.",
     "The company may share your personal information with selected third-party advertising partners."),
    ("We use cookies to remember your language preferences and to measure how our site is used.",
     "The company uses cookies to remember your language preferences and to measure how the site is used."),
    ("You may withdraw your consent at any time through the app settings.",
     "You may withdraw your consent at any time through the app settings."),
    ("If you delete your account, we remove your profile data within 30 days.",
     "If you delete your account, your profile data is removed within 30 days."),
]

CORRUPTIONS = {
    "may->will": lambda e: re.sub(r"\bmay\b", "will", e, count=1) if re.search(r"\bmay\b", e) else None,
    "add 'permanently'": lambda e: e.rstrip(".") + ". Your data is kept permanently.",
    "add invented partners": lambda e: e.rstrip(".") + ". This data is also shared with Facebook and Amazon.",
    "add invented duration": lambda e: e.rstrip(".") + ". The data is kept for 10 years.",
}


def flagged(clause, explanation, nli):
    return any(c.verdict == "unsupported" for c in verify(clause, explanation, nli).claims)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", action="store_true")
    nli = load_nli(os.getenv("CW_NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")) if ap.parse_args().nli else None

    fp = sum(flagged(c, e, nli) for c, e in PAIRS)
    print(f"faithful explanations wrongly flagged: {fp}/{len(PAIRS)}")
    total = caught = 0
    for name, fn in CORRUPTIONS.items():
        n = c = 0
        for clause, exp in PAIRS:
            bad = fn(exp)
            if bad is not None:
                n += 1
                c += flagged(clause, bad, nli)
        total, caught = total + n, caught + c
        print(f"  {name:24s} caught {c}/{n}")
    print(f"injected errors caught: {caught}/{total}")


if __name__ == "__main__":
    main()