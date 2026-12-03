from __future__ import annotations
import os
import tempfile
import streamlit as st
from consentwise.config import Settings
from consentwise.llm import PROVIDERS
from consentwise.pipeline import Pipeline
from consentwise.report import BADGE, STATUS, at_a_glance, to_markdown
from consentwise.schemas import CATEGORIES, CATEGORY_LABELS

st.set_page_config(page_title="ConsentWise", page_icon="📜", layout="wide")
st.title("📜 ConsentWise")
st.caption("Understand what a privacy policy says, see the evidence, and check the AI's explanation. "
           "Not legal advice; you decide whether to consent.")

with st.sidebar:
    st.header("Settings")
    # A provider is offered only if its key is set. Ollama needs no key, so it is offered
    # only when you opt in with LLM_PROVIDER=ollama.
    configured = [
        p for p, c in PROVIDERS.items()
        if (c["key_env"] and os.getenv(c["key_env"])) or (p == "ollama" and os.getenv("LLM_PROVIDER") == "ollama")
    ]
    use_llm = st.toggle("Use an LLM for plain-language explanations", value=bool(configured),
                        disabled=not configured,
                        help="Needs a provider key in .env (e.g. ANTHROPIC_API_KEY). Off = offline mode that quotes the policy.")
    default_idx = configured.index(os.getenv("LLM_PROVIDER")) if os.getenv("LLM_PROVIDER") in configured else 0 # type: ignore
    provider = st.selectbox("Provider", configured or ["(none configured)"], index=default_idx,
                            disabled=not (use_llm and configured))
    st.caption("Offline mode uses rule-based classification and quoted explanations.")

tab_up, tab_paste = st.tabs(["Upload a file", "Paste text"])
with tab_up:
    upload = st.file_uploader("Privacy policy or terms (PDF or .txt)", type=["pdf", "txt", "md"])
with tab_paste:
    pasted = st.text_area("Paste the policy text", height=220)

go = st.button("Analyze", type="primary")


def run_analysis() -> None:
    settings = Settings(
        classifier="hybrid" if use_llm and configured else "rules",
        llm_provider=provider if use_llm and configured else None,
    )
    pipe = Pipeline(settings)
    if upload is not None:
        suffix = ".pdf" if upload.name.lower().endswith(".pdf") else ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(upload.getvalue())
            path = tmp.name
        try:
            report = pipe.run(path)
            report.source = upload.name
        finally:
            os.unlink(path)  # privacy: never keep the uploaded document
    else:
        report = pipe.run(pasted)
    st.session_state["report"] = report


if go:
    if upload is None and not pasted.strip():
        st.warning("Upload a file or paste some text first.")
    else:
        try:
            with st.spinner("Analyzing..."):
                run_analysis()
        except (ValueError, RuntimeError) as e:
            st.session_state.pop("report", None)
            st.error(str(e))

r = st.session_state.get("report")
if r:
    g = at_a_glance(r)
    c1, c2, c3 = st.columns(3)
    c1.metric("Pages", r.n_pages)
    c2.metric("Clauses read", r.n_clauses)
    c3.metric("Privacy-relevant findings", len(r.findings))

    st.subheader("At a glance")
    cols = st.columns(3)
    for col, (label, status, note) in zip(cols, g["disclosure"]):
        icon = {"Explicit": "🟢", "Vague": "🟠"}.get(status, "⚪")
        col.markdown(f"**{label}**  \n{icon} {status}" + (f"  \n<small>{note}</small>" if note else ""),
                     unsafe_allow_html=True)
    if g["review"]:
        st.markdown("**Worth a closer look**")
        for x in g["review"]:
            st.markdown(f"- {x}")
    if g["missing"]:
        with st.expander(f"Not found in this document ({len(g['missing'])})"):
            for x in g["missing"]:
                st.markdown(f"- {x}")
            st.caption("Not found in this document is not the same as not done by the company.")

    st.subheader("Findings")
    present = [c for c in CATEGORIES if any(c in f.classification.categories for f in r.findings)]
    if present:
        for tab, cat in zip(st.tabs([CATEGORY_LABELS[c] for c in present]), present):
            with tab:
                items = [f for f in r.findings if cat in f.classification.categories]
                items.sort(key=lambda f: -len(f.review_notes))
                for f in items:
                    flag = "⚠️ " if f.review_notes else ""
                    with st.expander(f"{flag}p.{f.clause.page} ({f.clause.id}): {f.clause.text[:90]}..."):
                        st.markdown(f"> {f.clause.text}")
                        st.markdown(f"**Explanation:** {f.explanation.plain_language}")
                        if f.explanation.potential_implication:
                            st.markdown(f"*Potential implication (inference, not verified):* {f.explanation.potential_implication}")
                        if f.explanation.uncertainty_note:
                            st.markdown(f"*Uncertainty:* {f.explanation.uncertainty_note}")
                        for d in f.disclosure:
                            if d.category == cat:
                                st.markdown(f"**Disclosure:** {STATUS[d.status]}" + (f" (missing: {'; '.join(d.gaps)})" if d.gaps else ""))
                        if f.verification.verdict != "supported":
                            st.warning(f"Verification: {BADGE[f.verification.verdict]}")
                            for c in f.verification.claims:
                                if c.verdict == "unsupported":
                                    st.markdown(f"- “{c.sentence}” → " + "; ".join(c.flags))
                        for n in f.review_notes:
                            st.markdown(f"- {n}")
    else:
        st.info("No privacy-related clauses were found in this document.")

    with st.expander("Reference checklist (DPDP-inspired)"):
        for c in r.checklist:
            st.markdown(f"{'✅' if c.status == 'addressed' else '➖'} {c.question}  \n<small>{c.reference}</small>",
                        unsafe_allow_html=True)

    d1, d2 = st.columns(2)
    d1.download_button("Download report (Markdown)", to_markdown(r), file_name="consentwise_report.md")
    d2.download_button("Download report (JSON)", r.model_dump_json(indent=2), file_name="consentwise_report.json")
    st.caption("Limitations: " + " ".join(r.limitations[:2]))