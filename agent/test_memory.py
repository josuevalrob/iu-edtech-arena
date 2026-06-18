"""Tests for LearnerMemory — the per-session learner model.

The key architectural claim is that memory is per-learner, not global, so two
learners never share state. These tests pin that, plus the spaced-repetition
mastery rule (mastery = a previously-missed word answered right).

Run: .venv/bin/python -m pytest agent/test_memory.py -q
"""
from main import LearnerMemory


def test_wrong_then_right_is_mastery():
    m = LearnerMemory()
    m.record("Tisch", "table", correct=False)
    assert m.pending() == ["Tisch"]          # queued for re-surfacing
    note = m.record("Tisch", "table", correct=True)
    assert "mastered" in note.lower()
    assert m.pending() == []                  # cleared from the queue
    assert "Tisch" in m.mastered


def test_first_time_right_is_not_mastery():
    # Getting a word right the first time is good, but it isn't "mastery" —
    # mastery is recovering from a miss. So it must not enter `mastered`.
    m = LearnerMemory()
    m.record("Brot", "bread", correct=True)
    assert m.mastered == set()


def test_two_learners_do_not_share_state():
    # The whole point of making memory an object instead of a global.
    amara, boris = LearnerMemory(), LearnerMemory()
    amara.record("Amt", "office", correct=False)
    assert amara.pending() == ["Amt"]
    assert boris.pending() == []              # Boris is unaffected
