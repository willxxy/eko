"""Single-lead beat delineation: R-U-Net or ECG-Agent's NeuroKit method."""

from dataclasses import dataclass
from functools import cached_property
import os
from pathlib import Path
from typing import ClassVar

import numpy as np

from ..leads import DEFAULT_MEASUREMENT_LEAD, LEADS
from ..record import load_record

# ECG-Agent's kept values (ms) per measurement. RR bounds heart rate.
ECG_AGENT_RANGES = {"rr": (300, 2000), "pr": (80, 400), "qrs": (80, 240), "qtc": (300, 600)}

# Eko sets the run's delineator. Outside Eko, NeuroKit needs no host service.
DELINEATOR_ENV = "EKO_MEASUREMENT_DELINEATOR"
STANDALONE_DELINEATOR = "neurokit"

_cache = None
_cache_dir = None
_delineate_cached = None
_detect_beats_cached = None


def _neurokit_cache():
    """Initialize joblib's NeuroKit cache lazily so R-U-Net runs stay dependency-free."""
    global _cache, _cache_dir, _delineate_cached, _detect_beats_cached
    target = Path.cwd() / ".eko-cache"
    if _cache is None or _cache_dir != target:
        from joblib import Memory

        target.mkdir(mode=0o700, exist_ok=True)
        _cache_dir = target
        _cache = Memory(target / "measurements", verbose=0)
        _delineate_cached = _cache.cache(_delineate_neurokit)
        _detect_beats_cached = _cache.cache(_detect_beats_neurokit)
    return _cache


def _delineate_neurokit(cleaned, r_peaks, sampling_rate, neurokit_version):
    import neurokit2 as nk

    return nk.ecg_delineate(cleaned, r_peaks, sampling_rate=sampling_rate, method="dwt")[1]


class BeatLandmarks:
    """Per-beat landmark sample indices, aligned by beat, with NaN where missing."""

    # Measurement name -> (start landmark, end landmark).
    BOUNDS: ClassVar[dict[str, tuple[str, str]]]

    # Measurement name -> (minimum, maximum) kept values (ms).
    RANGES: ClassVar[dict[str, tuple[float, float]]]

    # Records with fewer beats fail every measurement.
    MIN_BEATS: ClassVar[int]

    @property
    def rr_seconds(self) -> np.ndarray:
        return np.diff(self.beat_samples) / self.sampling_rate

    def interval(self, name: str, *, require_increasing=False) -> np.ndarray:
        """Return one measurement's per-beat durations (ms)."""
        start, end = self.BOUNDS[name]
        return self.intervals(start, end, require_increasing=require_increasing)

    def median(self, name: str, values) -> float | None:
        """Return the median of values within this delineator's range for name."""
        return median(values, *self.RANGES[name])

    def intervals(self, start: str, end: str, *, require_increasing=False) -> np.ndarray:
        """Drop missing landmark pairs and count both endpoints, as ECG-Agent does."""
        starts = np.asarray(self.waves.get(start, []), dtype=float)
        ends = np.asarray(self.waves.get(end, []), dtype=float)
        count = min(starts.size, ends.size)
        starts, ends = starts[:count], ends[:count]
        valid = ~np.isnan(starts) & ~np.isnan(ends)
        if require_increasing:
            valid &= ends > starts
        return (ends[valid] - starts[valid] + 1) / self.sampling_rate * 1000


@dataclass
class NeuroKitBeats(BeatLandmarks):
    """NeuroKit beats. ECG-Agent measures QRS and QT from the Q peak."""

    BOUNDS = {"pr": ("ECG_P_Onsets", "ECG_R_Onsets"),
              "qrs": ("ECG_Q_Peaks", "ECG_S_Peaks"),
              "qt": ("ECG_Q_Peaks", "ECG_T_Offsets")}
    RANGES = ECG_AGENT_RANGES
    MIN_BEATS = 7

    cleaned: np.ndarray
    sampling_rate: int
    r_peaks: np.ndarray

    @property
    def beat_samples(self) -> np.ndarray:
        return self.r_peaks

    @cached_property
    def waves(self) -> dict:
        import neurokit2 as nk

        _neurokit_cache()
        return _delineate_cached(self.cleaned, self.r_peaks, self.sampling_rate, nk.__version__)


@dataclass
class RUNetBeats(BeatLandmarks):
    """R-U-Net beats, one per QRS. Intervals use wave onsets and offsets."""

    BOUNDS = {"pr": ("P_Onsets", "QRS_Onsets"),
              "qrs": ("QRS_Onsets", "QRS_Offsets"),
              "qt": ("QRS_Onsets", "T_Offsets")}

    # Onset-to-offset QRS can be normal below 80 ms: 68 ms observed where 12SL reports 82.
    RANGES = {**ECG_AGENT_RANGES, "qrs": (40, 240)}

    # Three beats give two RR intervals. At 32 bpm, a 10 s record holds only five beats.
    MIN_BEATS = 3

    sampling_rate: float
    waves: dict

    @property
    def beat_samples(self) -> np.ndarray:
        return self.waves["QRS_Onsets"]


def median(values: np.ndarray, minimum: float, maximum: float) -> float | None:
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values) & (values >= minimum) & (values <= maximum)]
    return float(np.median(valid)) if valid.size else None


def _load_measurement_lead(ecg_path: str) -> tuple[np.ndarray, int, str]:
    """Load the measurement waveform, defaulting to lead II for standard MAT files."""
    data, rate = load_record(ecg_path)
    signal = np.asarray(data["feats"], dtype=float)
    if rate != 500:
        raise ValueError("ECG-Agent's measurement tool requires 500 Hz ECGs")
    lead = np.asarray(data.get("measurement_lead", DEFAULT_MEASUREMENT_LEAD)).item()
    return signal[LEADS.index(lead)], 500, lead


def _detect_beats_neurokit(ecg_path: str, file_version: tuple,
                           neurokit_version: str) -> NeuroKitBeats:
    import neurokit2 as nk

    signal, sampling_rate, lead = _load_measurement_lead(ecg_path)
    if np.all(signal == 0) or np.all(np.isnan(signal)):
        raise ValueError(f"Lead {lead} contains only zeros or NaNs")

    cleaned = nk.ecg_clean(signal, sampling_rate=sampling_rate, method="neurokit")
    info = nk.ecg_peaks(cleaned, sampling_rate=sampling_rate)[1]
    r_peaks = np.asarray(info["ECG_R_Peaks"], dtype=float)
    if r_peaks.size < NeuroKitBeats.MIN_BEATS:
        raise ValueError(
            f"At least {NeuroKitBeats.MIN_BEATS} R-peaks are required; found {r_peaks.size}")

    # Joblib hashes array strides. Match the layout of beats reloaded from disk.
    return NeuroKitBeats(np.ascontiguousarray(cleaned), sampling_rate, r_peaks)


def _delineate_runet(ecg_path: Path) -> RUNetBeats:
    """Ask the host's R-U-Net for waves, then assign P and T to each QRS."""
    from ..neural_networks.delineation import ecg_delineator

    data, _ = load_record(ecg_path)
    lead = np.asarray(data.get("measurement_lead", DEFAULT_MEASUREMENT_LEAD)).item()
    result = ecg_delineator(str(ecg_path), lead=lead)
    spans = {wave: np.asarray(found, dtype=float).reshape(-1, 2)
             for wave, found in result["waves"].items()}
    qrs = spans["QRS"]
    if len(qrs) < RUNetBeats.MIN_BEATS:
        raise ValueError(f"At least {RUNetBeats.MIN_BEATS} QRS complexes are required; "
                         f"found {len(qrs)}")

    # A beat owns the P wave closest before its QRS and the first T wave after it,
    # each lying wholly between the neighboring QRS complexes.
    previous_offsets = np.concatenate(([-np.inf], qrs[:-1, 1]))
    next_onsets = np.concatenate((qrs[1:, 0], [np.inf]))
    p_onsets, t_offsets = [], []
    for (onset, offset), previous, following in zip(qrs, previous_offsets, next_onsets):
        p = [p_on for p_on, p_off in spans["P"] if p_on > previous and p_off < onset]
        t = [t_off for t_on, t_off in spans["T"] if t_on > offset and t_off < following]
        p_onsets.append(p[-1] if p else np.nan)
        t_offsets.append(t[0] if t else np.nan)

    return RUNetBeats(result["sampling_rate"], {
        "P_Onsets": np.asarray(p_onsets), "QRS_Onsets": qrs[:, 0],
        "QRS_Offsets": qrs[:, 1], "T_Offsets": np.asarray(t_offsets),
    })


def prepare_beats(ecg_path: str | Path) -> BeatLandmarks:
    """Share detected beats across measurements of the same record."""
    path = Path(ecg_path).expanduser().resolve(strict=True)
    delineator = os.environ.get(DELINEATOR_ENV, STANDALONE_DELINEATOR)
    if delineator == "runet":
        return _delineate_runet(path)
    if delineator == "neurokit":
        import neurokit2 as nk

        _neurokit_cache()
        stat = path.stat()
        file_version = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        return _detect_beats_cached(str(path), file_version, nk.__version__)
    raise ValueError(f"{DELINEATOR_ENV} must be 'runet' or 'neurokit'")


def clear_cache() -> None:
    if _cache is not None:
        _cache.clear(warn=False)
        return
    cache_path = Path.cwd() / ".eko-cache" / "measurements"
    if cache_path.exists():
        from joblib import Memory

        Memory(cache_path, verbose=0).clear(warn=False)
