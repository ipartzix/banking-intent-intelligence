from banking_intent.baseline import normalize

LABELS = ["card_arrival", "Refund_not_showing_up"]


def test_normalize_clean():
    assert normalize("card_arrival", LABELS) == "card_arrival"
