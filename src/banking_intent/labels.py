# src/banking_intent/labels.py


def canonicalize(pred: str, labels: list[str]) -> str:
    """Map raw model output to the exact label spelling, case-insensitively.
    Unknown strings come back stripped, so they still count as invalid."""
    lookup = {label.lower(): label for label in labels}
    return lookup.get(pred.strip().lower(), pred.strip())
