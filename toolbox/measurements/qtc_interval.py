import math


def qtc_interval(ecg_path: str) -> float | None:
    """Return median Bazett QTc (ms), keeping the delineator's QTc range, or None."""
    from .preprocessing import prepare_beats

    return from_beats(prepare_beats(ecg_path))


def from_beats(beats) -> float | None:
    # The first beat has no preceding RR interval.
    qt_ms = beats.interval("qt")[1:]
    values = [qt / math.sqrt(rr) for qt, rr in zip(qt_ms, beats.rr_seconds) if 0 < rr < 2]
    value = beats.median("qtc", values)
    return round(value, 2) if value is not None else None
