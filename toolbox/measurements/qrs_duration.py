def qrs_duration(ecg_path: str) -> float | None:
    """Return median QRS duration (ms), keeping the delineator's QRS range, or None."""
    from .preprocessing import prepare_beats

    return from_beats(prepare_beats(ecg_path))


def from_beats(beats) -> float | None:
    values = beats.interval("qrs", require_increasing=True)
    value = beats.median("qrs", values)
    return round(value, 2) if value is not None else None
