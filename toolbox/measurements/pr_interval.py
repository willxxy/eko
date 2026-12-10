def pr_interval(ecg_path: str) -> float | None:
    """Return median P-onset to QRS-onset (ms), keeping the delineator's PR range, or None."""
    from .preprocessing import prepare_beats

    return from_beats(prepare_beats(ecg_path))


def from_beats(beats) -> float | None:
    values = beats.interval("pr")
    value = beats.median("pr", values)
    return round(value, 2) if value is not None else None
