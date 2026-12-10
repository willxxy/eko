from ..client import request


def ecg_classifier(ecg_path: str) -> list[str]:
    """Return findings above 0.5, sorted by probability, as 'LABEL (percentage)'."""
    return request("EKO_CLASSIFIER", ecg_path)
