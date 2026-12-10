from ...leads import DEFAULT_MEASUREMENT_LEAD
from ..client import request


def ecg_delineator(ecg_path: str, lead: str = DEFAULT_MEASUREMENT_LEAD) -> dict:
    """Return P, QRS, and T as inclusive [onset, offset] sample indices for one lead."""
    return request("EKO_DELINEATOR", ecg_path, lead=lead)
