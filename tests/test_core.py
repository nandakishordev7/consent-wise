import pytest
from consentwise.classify import classify_rules
from consentwise.config import Settings
from consentwise.disclosure import assess_clause
from consentwise.extract import extract_text
from consentwise.pipeline import Pipeline
from consentwise.schemas import Clause
from consentwise.segment import segment
from consentwise.verify import verify

POLICY = """Information We Collect

We collect your name, email address and phone number when you create an account.

We may share your personal information with selected third-party partners when necessary.

We may retain personal information for as long as necessary to provide our services.

You can withdraw your consent at any time through the app settings."""

SOURCE = "We may retain personal information for as long as necessary to provide our services."


def clause(text):
    return Clause(id="t", page=1, paragraph=1, text=text)


def test_segmentation_keeps_page_and_section():
    cl = segment(extract_text(POLICY))
    assert cl and cl[0].section == "Information We Collect" and all(c.page == 1 for c in cl)


def test_rules_classify_main_categories():
    assert "data_collection" in classify_rules(clause("We collect your name and email address.")).categories
    assert "third_party_sharing" in classify_rules(clause("We share data with third-party partners.")).categories
    assert "consent_management" in classify_rules(clause("You may withdraw your consent at any time.")).categories


def test_vague_vs_explicit_disclosure():
    assert assess_clause(SOURCE, "retention").status == "vague" # type: ignore 
    assert assess_clause("We delete your data within 30 days of account deletion.", "retention").status == "explicit" #type: ignore


def test_verifier_flags_the_unsupported_claim():
    assert verify(SOURCE, "Your data will be stored permanently.").verdict == "unsupported"
    assert verify(SOURCE, "The company may keep your data as long as necessary to provide its services.").verdict != "unsupported"


def test_end_to_end_offline():
    r = Pipeline(Settings()).run(POLICY)
    cats = {c for f in r.findings for c in f.classification.categories}
    assert {"data_collection", "third_party_sharing", "retention", "consent_management"} <= cats
    assert all(f.clause.page >= 1 and f.clause.text for f in r.findings)


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        Pipeline(Settings()).run("")