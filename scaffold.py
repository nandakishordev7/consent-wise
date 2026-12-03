from pathlib import Path

PKG = "app"   # use "app" if you want the layout exactly as you pasted it

FILES = [
    ".env", ".gitignore", "requirements.txt", "README.md",
    f"{PKG}/__init__.py", f"{PKG}/schemas.py", f"{PKG}/llm.py", f"{PKG}/extract.py",
    f"{PKG}/segment.py", f"{PKG}/classify.py", f"{PKG}/explain.py", f"{PKG}/verify.py",
    f"{PKG}/disclosure.py", f"{PKG}/pipeline.py", f"{PKG}/report.py",
    "eval/__init__.py", "eval/eval_classifier.py", "eval/eval_verifier.py",
    "eval/baseline_summarizer.py", "eval/datasets/.gitkeep",
    "data/sample_policy.txt",
    "tests/__init__.py", "tests/test_segment.py",
]

DEFAULTS = {
    ".gitignore": ".env\n.venv/\n__pycache__/\n*.pyc\n.pytest_cache/\n",
    ".env": "ANTHROPIC_API_KEY=your_key_here\n# LLM_MODEL=claude-sonnet-5-5\n",
    "requirements.txt": "pymupdf\npydantic\nanthropic\npython-dotenv\npytest\n",
}

for f in FILES:
    p = Path(f)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(DEFAULTS.get(f, ""), encoding="utf-8")
        print("created", f)
    else:
        print("kept   ", f)