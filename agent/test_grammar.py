"""Tests for the deterministic gender engine — the agent's ground truth.

These exist because the whole architecture rests on grammar.py being RIGHT:
the agent trusts it instead of guessing. If the famous traps below ever break,
the tutor would teach Amara wrong German. So we pin them.

Run: .venv/bin/python -m pytest agent/test_grammar.py -q
"""
from grammar import article_for, explain_gender


def test_nominativ_singular_articles():
    assert article_for("m") == "der"
    assert article_for("f") == "die"
    assert article_for("n") == "das"


def test_strong_suffix_rules_are_recognised():
    # -ung -> feminine, with a real verified rule (not "memorize it").
    r = explain_gender("Wohnung", "f")
    assert r["has_rule"] is True
    assert "-ung" in r["reason"]
    assert r["article"] == "die"


def test_chen_diminutive_beats_meaning():
    # The classic trap: das Mädchen, not die — the -chen suffix wins over the
    # word's meaning. If the engine ever returns "no rule" here, the tutor would
    # fail the single most-asked German-gender question.
    r = explain_gender("Mädchen", "n")
    assert r["has_rule"] is True
    assert r["article"] == "das"
    assert "chen" in r["reason"]


def test_no_rule_is_honest_not_invented():
    # Brot (bread) is neuter but follows no suffix pattern. The engine must SAY
    # so rather than fabricate a rule — honesty is the point.
    r = explain_gender("Brot", "n")
    assert r["has_rule"] is False
    assert "memoriz" in r["reason"].lower()


def test_wrong_gender_is_corrected_not_rubber_stamped():
    # The thesis of the whole architecture: the model can hallucinate a gender,
    # but the deterministic floor catches it. Brot is neuter; if the model
    # claims it's feminine, explain_gender must OVERRIDE the claim using the
    # word bank — not meekly return "no rule, memorize it" for the wrong gender.
    r = explain_gender("Brot", "f")          # model wrongly thinks "die Brot"
    assert r["corrected"] is True
    assert r["article"] == "das"             # corrected to the truth
    assert r["gender"] == "neuter"
    assert "Correction" in r["reason"]


def test_correct_gender_is_not_flagged_as_corrected():
    # The honest counterpart: when the model is RIGHT, we must not cry wolf.
    r = explain_gender("Brot", "n")
    assert r["corrected"] is False


def test_unknown_word_falls_back_to_claim():
    # For a word not in the bank we have no truth to override with, so we trust
    # the claim and lean on the rule engine — but never falsely flag a correction.
    r = explain_gender("Freiheit", "f")      # not in WORDS, but -heit rule applies
    assert r["corrected"] is False
    assert r["has_rule"] is True
    assert r["article"] == "die"


def test_case_declension_seam():
    # The Ambition seam: the full table is already correct across cases.
    assert article_for("m", "akk", "sg") == "den"   # den Mann
    assert article_for("m", "dat", "sg") == "dem"   # dem Mann
    assert article_for("f", "dat", "sg") == "der"   # der Frau
    assert article_for("n", "gen", "sg") == "des"   # des Kindes


def test_explain_gender_exposes_case():
    # The seam is now LIVE through the tool: ask for a case, get the declined
    # article — with no new grammar code, just the existing table.
    r = explain_gender("Tisch", "m", case="dat")     # dem Tisch
    assert r["case"] == "dat"
    assert r["article"] == "dem"
    # And it still defaults to Nominativ for existing callers.
    assert explain_gender("Tisch", "m")["article"] == "der"
