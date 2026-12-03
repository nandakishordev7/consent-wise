from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import Settings
from .llm import PROVIDERS
from .pipeline import Pipeline
from .report import to_markdown


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="consentwise", description="Explain and verify a privacy policy.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyze a PDF/.txt file or pasted text")
    a.add_argument("source", help="path to .pdf/.txt, or raw text")
    a.add_argument("--llm", choices=sorted(PROVIDERS), help="LLM provider. Omit for fully offline mode.")
    a.add_argument("--model", help="override the provider's default model")
    a.add_argument("--classifier", choices=["rules", "llm", "hybrid"], help="default: hybrid with --llm, else rules")
    a.add_argument("--nli", action="store_true", help="enable NLI verification (needs torch + transformers)")
    a.add_argument("--md", type=Path, help="write Markdown report here")
    a.add_argument("--json", type=Path, help="write JSON report here")
    a.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    settings = Settings(
        classifier=args.classifier or ("hybrid" if args.llm else "rules"),
        llm_provider=args.llm, llm_model=args.model, use_nli=args.nli,
    )
    try:
        report = Pipeline(settings).run(args.source)
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    
    md = to_markdown(report)
    if args.md:
        args.md.write_text(md, encoding="utf-8")
    if args.json:
        args.json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if not args.md and not args.json:
        print(md)

    print(f"\n{report.n_clauses} clauses, {len(report.findings)} findings")
    for d in report.disclosure_summary:
        print(f"  {d.category:22s} {d.status}")
    for p in (args.md, args.json):
        if p:
            print(f"wrote {p}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())