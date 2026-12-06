# tests/test_labels.py

import json
from pathlib import Path

from banking_intent.labels import canonicalize

LABELS = json.loads(
    (Path(__file__).resolve().parent.parent / "data" / "labels.json").read_text()
)


def test_restores_capitalised_label():
    assert canonicalize("refund_not_showing_up", LABELS) == "Refund_not_showing_up"


def test_tolerates_case_and_whitespace():
    assert canonicalize("  Card_Arrival \n", LABELS) == "card_arrival"


def test_unknown_stays_invalid():
    out = canonicalize("not_a_real_intent", LABELS)
    assert out == "not_a_real_intent" and out not in LABELS
