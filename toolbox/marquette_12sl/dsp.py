"""12-lead Marquette 12SL DSP engine: beat detection, median complex, and Measurement Matrix.

Implements the deterministic signal-processing quantities defined in the GE HealthCare
Marquette 12SL Physician's Guide (v23, 2056246-002C, pp. 18-30) from 500 Hz 12-lead ECGs:
  - Zero-phase baseline wander removal (preserving ST segments)
  - 12-lead simultaneous QRS detection, template clustering, and synchronous median formation
  - Global simultaneous 12-lead P/QRS/T fiducial points
  - Per-lead wave segmentation (>= 160 uV*ms significant wave area), STJ/STM/STE, special_T
  - Frontal plane P/QRS/T axes and QRST-subtracted atrial rhythm analysis
"""

from __future__ import annotations

from functools import lru_cache
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

from ..leads import DEFAULT_MEASUREMENT_LEAD, LEADS
from ..record import load_record

DELINEATOR_SOCKET_ENV = "EKO_DELINEATOR"
MARQUETTE_DELINEATOR_ENV = "EKO_MARQUETTE_DELINEATOR"
MARQUETTE_DELINEATORS = ("marquette", "neurokit", "runet")

HP_CUTOFF_HZ = 0.5
QRS_BAND_HZ = (5.0, 25.0)
REFRACTORY_MS = 200.0
ALIGN_SEARCH_MS = 14.0
CLUSTER_CORR_MIN = 0.85
CLUSTER_AMP_BOUNDS = (0.55, 1.8)
SIGNIFICANT_WAVE_AREA_UV_MS = 160.0

LEAD_INDEX = {lead: idx for idx, lead in enumerate(LEADS)}


def _ms_to_samples(ms: float, fs: float) -> int:
    return max(1, int(round(ms * fs / 1000.0)))


def _samples_to_ms(samples: float, fs: float) -> float:
    return float(samples) * 1000.0 / fs


def _to_ge_axis(deg: float) -> float:
    """Map standard (-180, 180] degrees into GE 12SL's [-89, +270] convention."""
    while deg > 270.0:
        deg -= 360.0
    while deg <= -90.0:
        deg += 360.0
    return deg


def _frontal_axis(area_i: float, area_avf: float) -> float | None:
    """Compute frontal plane axis from lead I (0 deg) and lead aVF (+90 deg, scale sqrt(3)/2)."""
    x = area_i
    y = (2.0 / math.sqrt(3.0)) * area_avf
    if abs(x) < 1e-6 and abs(y) < 1e-6:
        return None
    return _to_ge_axis(math.degrees(math.atan2(y, x)))


def _load_uv_signal(ecg_path: str | Path) -> tuple[np.ndarray, float, str]:
    """Load (12, N) ECG in microvolts (uV) and return (baseline_corrected_uv, fs, measurement_lead)."""
    fields, fs = load_record(ecg_path)
    raw_mv = np.asarray(fields["feats"], dtype=np.float64)
    if raw_mv.ndim != 2 or raw_mv.shape[0] != len(LEADS):
        raise ValueError(f"Expected (12, N) ECG array, got {raw_mv.shape}")
    uv = raw_mv * 1000.0
    lead = str(np.asarray(fields.get("measurement_lead", DEFAULT_MEASUREMENT_LEAD)).item())

    # Zero-phase high-pass removes baseline wander without distorting ST segments (p. 19).
    sos_hp = butter(2, HP_CUTOFF_HZ, btype="highpass", fs=fs, output="sos")
    corrected = sosfiltfilt(sos_hp, uv, axis=1)
    return corrected, float(fs), lead


def _delineate_single_lead_runet(resolved_path: str, lead: str) -> dict[str, np.ndarray] | None:
    """Run host R-U-Net once on a single lead and return P/QRS/T [onset, offset] spans."""
    if DELINEATOR_SOCKET_ENV not in os.environ:
        raise RuntimeError(
            "marquette_delineator='runet' requires the R-U-Net delineation service "
            "(--delineator-checkpoint)"
        )
    from ..neural_networks import delineation

    try:
        result = delineation.ecg_delineator(resolved_path, lead=lead)
    except RuntimeError as error:
        if "Lead is constant" in str(error):
            return None
        raise
    spans = {
        wave: np.asarray(result["waves"].get(wave, []), dtype=np.int64).reshape(-1, 2)
        for wave in ("P", "QRS", "T")
    }
    return spans if len(spans["QRS"]) >= 2 else None


def _pair_spans(onsets: Any, offsets: Any, n_samples: int) -> np.ndarray:
    """Pair finite NeuroKit onset/offset arrays into inclusive [onset, offset] integer spans."""
    ons = np.asarray(onsets, dtype=float)
    offs = np.asarray(offsets, dtype=float)
    count = min(ons.size, offs.size)
    pairs = [
        [int(on), int(off)]
        for on, off in zip(ons[:count], offs[:count])
        if np.isfinite(on) and np.isfinite(off) and 0 <= int(on) < int(off) < n_samples
    ]
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def _delineate_single_lead_neurokit(uv: np.ndarray, lead: str, fs: float) -> dict[str, np.ndarray] | None:
    """Run NeuroKit2 DWT delineation once on a single lead and return P/QRS/T spans."""
    import neurokit2 as nk

    signal_mv = uv[LEAD_INDEX[lead]] / 1000.0
    if np.all(signal_mv == 0.0) or not np.isfinite(signal_mv).all():
        return None
    rate = int(round(fs))
    cleaned = nk.ecg_clean(signal_mv, sampling_rate=rate, method="neurokit")
    r_peaks = np.asarray(nk.ecg_peaks(cleaned, sampling_rate=rate)[1]["ECG_R_Peaks"], dtype=int)
    if r_peaks.size < 2:
        return None
    waves = nk.ecg_delineate(cleaned, r_peaks, sampling_rate=rate, method="dwt")[1]
    qrs_starts = [
        q if np.isfinite(q) else r_on
        for q, r_on in zip(waves.get("ECG_Q_Peaks", []), waves.get("ECG_R_Onsets", []))
    ]
    qrs_ends = [
        r_off if np.isfinite(r_off) else s
        for r_off, s in zip(waves.get("ECG_R_Offsets", []), waves.get("ECG_S_Peaks", []))
    ]
    n_samples = signal_mv.size
    spans = {
        "P": _pair_spans(waves.get("ECG_P_Onsets", []), waves.get("ECG_P_Offsets", []), n_samples),
        "QRS": _pair_spans(qrs_starts, qrs_ends, n_samples),
        "T": _pair_spans(waves.get("ECG_T_Onsets", []), waves.get("ECG_T_Offsets", []), n_samples),
    }
    return spans if len(spans["QRS"]) >= 2 else None


def _cluster_beats(
    bp: np.ndarray,
    centers: list[int],
    beat_widths_ms: list[float],
    fs: float,
) -> dict[str, Any]:
    """Cluster beats across all 12 leads by template cross-correlation and lag alignment (pp. 24-25)."""
    n_samples = bp.shape[1]
    pre_t = _ms_to_samples(80.0, fs)
    post_t = _ms_to_samples(100.0, fs)
    max_lag = _ms_to_samples(ALIGN_SEARCH_MS, fs)

    clusters: list[dict[str, Any]] = []
    beat_clusters: list[int] = []
    aligned_centers: list[int] = []
    lags: list[int] = []

    def _snippet(center: int) -> np.ndarray | None:
        if center - pre_t < 0 or center + post_t > n_samples:
            return None
        return bp[:, center - pre_t : center + post_t]

    for idx, center in enumerate(centers):
        snip = _snippet(center)
        if snip is None:
            beat_clusters.append(-1)
            aligned_centers.append(center)
            lags.append(0)
            continue

        snip_norm = float(np.linalg.norm(snip))
        if snip_norm < 1e-9:
            beat_clusters.append(-1)
            aligned_centers.append(center)
            lags.append(0)
            continue

        best_cid = -1
        best_corr = -1.0
        best_lag = 0

        for cid, cluster in enumerate(clusters):
            tmpl = cluster["template"]
            tmpl_norm = cluster["norm"]
            for lag in range(-max_lag, max_lag + 1):
                shifted = _snippet(center + lag)
                if shifted is None:
                    continue
                sh_norm = float(np.linalg.norm(shifted))
                if sh_norm < 1e-9:
                    continue
                amp_ratio = sh_norm / tmpl_norm
                if not (CLUSTER_AMP_BOUNDS[0] <= amp_ratio <= CLUSTER_AMP_BOUNDS[1]):
                    continue
                corr = float(np.sum(shifted * tmpl) / (sh_norm * tmpl_norm))
                if corr > best_corr:
                    best_corr = corr
                    best_cid = cid
                    best_lag = lag

        if best_cid >= 0 and best_corr >= CLUSTER_CORR_MIN:
            aligned = center + best_lag
            shifted = _snippet(aligned)
            assert shifted is not None
            cluster = clusters[best_cid]
            count = len(cluster["members"])
            new_tmpl = (cluster["template"] * count + shifted) / (count + 1)
            cluster["template"] = new_tmpl
            cluster["norm"] = float(np.linalg.norm(new_tmpl))
            cluster["members"].append(idx)
            beat_clusters.append(best_cid)
            aligned_centers.append(aligned)
            lags.append(best_lag)
        else:
            cid = len(clusters)
            clusters.append({"template": snip.copy(), "norm": snip_norm, "members": [idx]})
            beat_clusters.append(cid)
            aligned_centers.append(center)
            lags.append(0)

    if not clusters:
        raise ValueError("No complete QRS complexes inside recording boundaries")

    # Primary beat type: largest cluster with >= 3 beats (else largest cluster) (p. 25).
    eligible = [i for i, c in enumerate(clusters) if len(c["members"]) >= 3]
    pool = eligible if eligible else list(range(len(clusters)))
    primary_cid = max(pool, key=lambda i: len(clusters[i]["members"]))

    for idx, cid in enumerate(beat_clusters):
        if cid == -1:
            beat_clusters[idx] = primary_cid

    return {
        "centers": aligned_centers,
        "lags": lags,
        "clusters": beat_clusters,
        "primary_cluster": primary_cid,
        "cluster_sizes": [len(c["members"]) for c in clusters],
        "beat_widths_ms": beat_widths_ms,
        "bp": bp,
    }


def _beats_from_spans(uv: np.ndarray, spans: dict[str, np.ndarray], fs: float) -> dict[str, Any]:
    """Derive aligned 12-lead beat clusters from single-lead P/QRS/T spans."""
    sos_bp = butter(3, QRS_BAND_HZ, btype="bandpass", fs=fs, output="sos")
    bp = sosfiltfilt(sos_bp, uv, axis=1)
    rms = np.sqrt(np.mean(bp ** 2, axis=0))

    qrs = spans["QRS"]
    centers: list[int] = []
    widths_ms: list[float] = []
    for on, off in qrs:
        seg = rms[on : off + 1]
        center = int(on) + int(np.argmax(seg)) if seg.size else int((on + off) // 2)
        centers.append(center)
        widths_ms.append(_samples_to_ms(off - on + 1, fs))
    return _cluster_beats(bp, centers, widths_ms, fs)


def _detect_and_cluster_beats(uv: np.ndarray, fs: float) -> dict[str, Any]:
    """Detect all QRS complexes across 12 leads and cluster by template correlation (pp. 22-25)."""
    n_samples = uv.shape[1]
    sos_bp = butter(3, QRS_BAND_HZ, btype="bandpass", fs=fs, output="sos")
    bp = sosfiltfilt(sos_bp, uv, axis=1)

    # 12-lead simultaneous slope energy envelope.
    slope_sq = np.sum(np.diff(bp, axis=1, prepend=bp[:, :1]) ** 2, axis=0)
    win = _ms_to_samples(40.0, fs)
    energy = uniform_filter1d(slope_sq, size=win, mode="nearest")

    ref_level = float(np.percentile(energy, 98))
    noise_floor = float(np.median(energy))
    threshold = max(0.12 * ref_level, 4.0 * noise_floor, 1e-6)
    min_dist = _ms_to_samples(REFRACTORY_MS, fs)
    peaks, _ = find_peaks(energy, height=threshold, distance=min_dist)

    if peaks.size < 2:
        raise ValueError(f"Insufficient QRS complexes detected ({peaks.size})")

    # Refine each peak to local 12-lead bandpass RMS maximum for consistent alignment.
    rms = np.sqrt(np.mean(bp ** 2, axis=0))
    refine_half = _ms_to_samples(35.0, fs)
    centers: list[int] = []
    for peak in peaks:
        lo = max(0, int(peak) - refine_half)
        hi = min(n_samples, int(peak) + refine_half + 1)
        centers.append(lo + int(np.argmax(rms[lo:hi])))

    deduped: list[int] = []
    for c in centers:
        if deduped and (c - deduped[-1]) < min_dist:
            if rms[c] > rms[deduped[-1]]:
                deduped[-1] = c
        else:
            deduped.append(c)
    centers = deduped

    # Estimate per-beat QRS width (ms) via local 12-lead slope envelope for ectopic beats.
    beat_widths_ms: list[float] = []
    half_w = _ms_to_samples(110.0, fs)
    for center in centers:
        lo = max(0, center - half_w)
        hi = min(n_samples, center + half_w)
        seg_e = energy[lo:hi]
        peak_e = float(np.max(seg_e)) if seg_e.size else 0.0
        above = np.flatnonzero(seg_e >= 0.08 * peak_e) if peak_e > 0 else np.array([])
        width_ms = _samples_to_ms(above[-1] - above[0] + 1, fs) if above.size else 80.0
        beat_widths_ms.append(width_ms)

    return _cluster_beats(bp, centers, beat_widths_ms, fs)


def _build_median_complex(
    uv: np.ndarray,
    centers: list[int],
    clusters: list[int],
    primary_cluster: int,
    median_rr_ms: float,
    fs: float,
) -> tuple[np.ndarray, int]:
    """Form synchronous 12-lead median complex from aligned primary beats (pp. 25-26)."""
    n_samples = uv.shape[1]
    pre_ms = min(350.0, max(200.0, 0.42 * median_rr_ms))
    post_ms = min(550.0, max(350.0, 0.62 * median_rr_ms))
    pre = _ms_to_samples(pre_ms, fs)
    post = _ms_to_samples(post_ms, fs)

    primary = [c for c, cid in zip(centers, clusters) if cid == primary_cluster]
    beats = [uv[:, c - pre : c + post] for c in primary if c - pre >= 0 and c + post <= n_samples]

    # Shrink window if recording is short or heart rate is very slow.
    if not beats:
        pre = _ms_to_samples(180.0, fs)
        post = _ms_to_samples(320.0, fs)
        beats = [uv[:, c - pre : c + post] for c in primary if c - pre >= 0 and c + post <= n_samples]
    if not beats:
        raise ValueError("Unable to form median complex from primary beats")

    median_complex = np.median(np.stack(beats, axis=0), axis=0)
    return median_complex, pre


def _detect_global_fiducials(
    median: np.ndarray,
    anchor: int,
    avg_rr_ms: float,
    min_rr_ms: float,
    uv: np.ndarray,
    primary_centers: list[int],
    fs: float,
) -> dict[str, Any]:
    """Locate global simultaneous 12-lead QRS_on, QRS_off, T_off, P_on, P_off (p. 27)."""
    length = median.shape[1]
    dt_ms = 1000.0 / fs

    sos_25 = butter(2, 25.0, btype="lowpass", fs=fs, output="sos")
    sos_15 = butter(2, 15.0, btype="lowpass", fs=fs, output="sos")
    med_qrs = sosfiltfilt(sos_25, median, axis=1)
    med_pt = sosfiltfilt(sos_15, median, axis=1)

    d1 = np.gradient(med_qrs, axis=1) / dt_ms  # uV / ms
    slope_max = np.max(np.abs(d1), axis=0)
    slope_rms = np.sqrt(np.mean(d1 ** 2, axis=0))

    # Baseline slope noise from quietest 20 ms segment in pre-QRS region.
    quiet_lo = max(0, anchor - _ms_to_samples(200.0, fs))
    quiet_hi = max(quiet_lo + 10, anchor - _ms_to_samples(65.0, fs))
    quiet_win = _ms_to_samples(20.0, fs)
    if quiet_hi - quiet_lo > quiet_win:
        rolling = uniform_filter1d(slope_max[quiet_lo:quiet_hi], size=quiet_win, mode="nearest")
        slope_noise = float(np.min(rolling))
    else:
        slope_noise = float(np.median(slope_max[quiet_lo:quiet_hi])) if quiet_hi > quiet_lo else 1.0

    pk_lo = max(0, anchor - _ms_to_samples(45.0, fs))
    pk_hi = min(length, anchor + _ms_to_samples(45.0, fs))
    slope_peak = float(np.max(slope_max[pk_lo:pk_hi])) if pk_hi > pk_lo else 50.0

    # 1. Global QRS onset: earliest deflection across 12 leads.
    thr_on = max(3.5 * slope_noise, 0.055 * slope_peak, 2.5)
    flat_run = _ms_to_samples(12.0, fs)
    scan_lo = max(2, anchor - _ms_to_samples(125.0, fs))
    scan_start = max(scan_lo, anchor - _ms_to_samples(10.0, fs))
    qrs_on = max(scan_lo, anchor - _ms_to_samples(40.0, fs))
    below_count = 0
    for idx in range(scan_start, scan_lo - 1, -1):
        if slope_max[idx] < thr_on:
            below_count += 1
            if below_count >= flat_run:
                qrs_on = idx + flat_run - 1
                break
        else:
            below_count = 0

    # 2. Global QRS offset (J point): latest deflection across 12 leads.
    thr_off = max(3.5 * slope_noise, 0.065 * slope_peak, 3.0)
    off_start = min(length - 2, anchor + _ms_to_samples(16.0, fs))
    off_hi = min(length - 2, anchor + _ms_to_samples(140.0, fs), qrs_on + _ms_to_samples(220.0, fs))
    qrs_off = min(off_hi, anchor + _ms_to_samples(50.0, fs))
    below_count = 0
    found_off = False
    for idx in range(off_start, off_hi + 1):
        if slope_max[idx] < thr_off:
            below_count += 1
            if below_count >= flat_run:
                qrs_off = idx - flat_run + 1
                found_off = True
                break
        else:
            below_count = 0

    if not found_off and off_hi > off_start + 5:
        # Steep ST elevation fallback: locate slope trough after QRS downstroke.
        qrs_off = off_start + int(np.argmin(slope_rms[off_start : off_hi + 1]))

    min_qrs = _ms_to_samples(45.0, fs)
    max_qrs = _ms_to_samples(230.0, fs)
    if qrs_off - qrs_on < min_qrs:
        qrs_off = min(length - 2, qrs_on + min_qrs)
    elif qrs_off - qrs_on > max_qrs:
        qrs_off = qrs_on + max_qrs

    # Shift median so voltage at QRS onset = 0 uV in every lead (p. 28).
    shifted = median - median[:, qrs_on : qrs_on + 1]
    shifted_pt = med_pt - med_pt[:, qrs_on : qrs_on + 1]

    # 3. Global T offset (latest T deflection across 12 leads).
    t_lo = min(length - 5, qrs_off + _ms_to_samples(50.0, fs))
    t_hi = min(
        length - 2,
        qrs_on + _ms_to_samples(min(620.0, max(360.0, 0.72 * avg_rr_ms)), fs),
    )
    t_off = min(length - 2, qrs_off + _ms_to_samples(260.0, fs))
    t_confidence = 0
    if t_hi > t_lo + _ms_to_samples(60.0, fs):
        t_env = np.sqrt(np.mean(shifted_pt ** 2, axis=0))
        t_peak = t_lo + int(np.argmax(t_env[t_lo:t_hi]))
        t_peak_val = float(t_env[t_peak])
        tail_noise = float(np.percentile(t_env[t_lo:t_hi], 15))
        if t_peak_val > max(25.0, 2.0 * tail_noise):
            t_confidence = 1
            post_t = t_env[t_peak:t_hi]
            if post_t.size >= 10:
                dt_env = np.gradient(post_t)
                steep_rel = int(np.argmin(dt_env))
                slope_val = float(dt_env[steep_rel])
                if slope_val < -1e-6:
                    # Tangent intersection with baseline level.
                    tan_rel = steep_rel + int(round((post_t[steep_rel] - tail_noise) / (-slope_val)))
                    tan_idx = min(t_hi - 1, max(t_peak + _ms_to_samples(25.0, fs), t_peak + tan_rel))
                else:
                    tan_idx = min(t_hi - 1, t_peak + _ms_to_samples(80.0, fs))

                # Also check where 12-lead T amplitude falls below 12% of peak.
                below = np.flatnonzero(post_t[steep_rel:] <= max(tail_noise * 1.4, 0.12 * t_peak_val))
                thr_idx = (t_peak + steep_rel + int(below[0])) if below.size else tan_idx
                t_off = int(round(0.5 * (tan_idx + thr_idx)))
                t_off = min(t_hi - 1, max(t_peak + _ms_to_samples(25.0, fs), t_off))

    # 4. Synchronous P wave in median complex (p. 27).
    # Keep search window after the preceding beat's T-wave tail on fast rhythms.
    prev_t_clear_ms = max(120.0, min_rr_ms - _samples_to_ms(t_off - qrs_on, fs) + 40.0)
    p_win_ms = min(300.0, 0.40 * avg_rr_ms, prev_t_clear_ms)
    p_search_lo = max(2, qrs_on - _ms_to_samples(p_win_ms, fs))
    p_search_hi = max(p_search_lo + 4, qrs_on - _ms_to_samples(10.0, fs))
    p_leads = [LEAD_INDEX[name] for name in ("I", "II", "III", "aVF", "V1", "V2")]
    p_detected = False
    p_on = 0
    p_off = 0
    p_coupling_corr = 0.0

    if p_search_hi - p_search_lo >= _ms_to_samples(40.0, fs):
        p_seg = shifted_pt[p_leads, p_search_lo:p_search_hi]
        # Subtract linear trend across the P search window to avoid T-tail drift.
        t_grid = np.linspace(0.0, 1.0, p_seg.shape[1])
        p_detrend = p_seg - (p_seg[:, :1] * (1.0 - t_grid) + p_seg[:, -1:] * t_grid)
        p_env = np.max(np.abs(p_detrend), axis=0)
        p_pk_rel = int(np.argmax(p_env))
        p_pk_amp = float(p_env[p_pk_rel])
        p_noise = float(np.percentile(p_env, 25))
        # Reject monotonic left-edge T-wave tails that peak near the window start.
        raw_p_env = np.max(np.abs(p_seg - p_seg[:, -1:]), axis=0)
        not_left_tail = raw_p_env[0] < 0.70 * max(float(np.max(raw_p_env)), 1e-6)

        if not_left_tail and p_pk_amp >= 35.0 and p_pk_amp >= 2.2 * max(p_noise, 5.0):
            edge_thr = max(0.18 * p_pk_amp, p_noise * 1.3, 8.0)
            on_rel = p_pk_rel
            while on_rel > 0 and p_env[on_rel] > edge_thr:
                on_rel -= 1
            off_rel = p_pk_rel
            while off_rel < p_env.size - 1 and p_env[off_rel] > edge_thr:
                off_rel += 1

            cand_on = p_search_lo + on_rel
            cand_off = min(qrs_on, p_search_lo + off_rel)
            p_dur_ms = _samples_to_ms(cand_off - cand_on, fs)
            pr_cand_ms = _samples_to_ms(qrs_on - cand_on, fs)

            if 35.0 <= p_dur_ms <= 190.0 and 65.0 <= pr_cand_ms <= 380.0:
                # Verify rigid coupling across all 6 P-axis leads (excludes random AFib bumps).
                tmpl_p = shifted_pt[p_leads, cand_on:cand_off]
                tmpl_p = tmpl_p - np.mean(tmpl_p, axis=1, keepdims=True)
                tmpl_norm = float(np.linalg.norm(tmpl_p))
                corrs: list[float] = []
                n_total = uv.shape[1]
                for center in primary_centers:
                    s_lo = center - anchor + cand_on
                    s_hi = center - anchor + cand_off
                    if s_lo < 0 or s_hi > n_total:
                        continue
                    beat_p = uv[p_leads, s_lo:s_hi]
                    beat_p = beat_p - np.mean(beat_p, axis=1, keepdims=True)
                    b_norm = float(np.linalg.norm(beat_p))
                    if b_norm > 1e-6 and tmpl_norm > 1e-6:
                        corrs.append(float(np.sum(beat_p * tmpl_p) / (b_norm * tmpl_norm)))
                p_coupling_corr = float(np.median(corrs)) if corrs else 0.0
                if p_coupling_corr >= 0.62 and (p_pk_amp >= 45.0 or p_coupling_corr >= 0.72):
                    p_detected = True
                    p_on = cand_on
                    p_off = cand_off

    return {
        "median_uv": shifted,
        "qrs_on": qrs_on,
        "qrs_off": qrs_off,
        "t_off": t_off,
        "t_offset_confidence": t_confidence,
        "p_detected": p_detected,
        "p_on": p_on,
        "p_off": p_off,
        "p_coupling_corr": round(p_coupling_corr, 3),
    }


def _segment_significant_waves(segment: np.ndarray, dt_ms: float) -> list[dict[str, float]]:
    """Split a zero-referenced waveform into contiguous deflections with area >= 160 uV*ms (p. 28)."""
    if segment.size == 0:
        return []
    signs = np.where(segment >= 0.0, 1, -1)
    changes = np.flatnonzero(np.diff(signs)) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [segment.size]))

    waves: list[dict[str, float]] = []
    for s, e in zip(starts, ends):
        part = segment[s:e]
        area = float(np.sum(np.abs(part)) * dt_ms)
        if area < SIGNIFICANT_WAVE_AREA_UV_MS:
            continue
        sign = 1 if signs[s] > 0 else -1
        pk_rel = int(np.argmax(np.abs(part)))
        peak_val = float(part[pk_rel])
        waves.append({
            "sign": float(sign),
            "start": float(s),
            "end": float(e),
            "peak_idx": float(s + pk_rel),
            "amp": abs(peak_val),
            "signed_amp": peak_val,
            "dur": float((e - s) * dt_ms),
            "area": area,
        })

    # Merge adjacent same-sign waves left adjacent after dropping tiny intermediate noise.
    merged: list[dict[str, float]] = []
    for w in waves:
        if merged and merged[-1]["sign"] == w["sign"]:
            prev = merged[-1]
            prev["end"] = w["end"]
            prev["dur"] = (prev["end"] - prev["start"]) * dt_ms
            prev["area"] += w["area"]
            if w["amp"] > prev["amp"]:
                prev["amp"] = w["amp"]
                prev["signed_amp"] = w["signed_amp"]
                prev["peak_idx"] = w["peak_idx"]
        else:
            merged.append(w)
    return merged


def _measure_lead_waves(
    lead_uv: np.ndarray,
    fiducials: dict[str, Any],
    avg_rr_ms: float,
    fs: float,
) -> dict[str, float]:
    """Compute one lead's Marquette Measurement Matrix row (pp. 28-29)."""
    dt_ms = 1000.0 / fs
    length = lead_uv.size
    qrs_on = fiducials["qrs_on"]
    qrs_off = fiducials["qrs_off"]
    t_off = fiducials["t_off"]

    # ── QRS waves (Q, R, S, R', S') ──────────────────────────────────────────
    qrs_seg = lead_uv[qrs_on : qrs_off + 1]
    waves = _segment_significant_waves(qrs_seg, dt_ms)

    q_amp = q_dur = q_area = 0.0
    r_amp = r_dur = r_area = 0.0
    s_amp = s_dur = s_area = 0.0
    rp_amp = rp_dur = 0.0
    sp_amp = sp_dur = 0.0
    intrinsicoid_ms = 0.0

    idx = 0
    if idx < len(waves) and waves[idx]["sign"] < 0:
        w = waves[idx]
        q_amp, q_dur, q_area = w["amp"], w["dur"], w["area"]
        idx += 1
    if idx < len(waves) and waves[idx]["sign"] > 0:
        w = waves[idx]
        r_amp, r_dur, r_area = w["amp"], w["dur"], w["area"]
        intrinsicoid_ms = w["peak_idx"] * dt_ms
        idx += 1
    if idx < len(waves) and waves[idx]["sign"] < 0:
        w = waves[idx]
        s_amp, s_dur, s_area = w["amp"], w["dur"], w["area"]
        idx += 1
    if idx < len(waves) and waves[idx]["sign"] > 0:
        w = waves[idx]
        rp_amp, rp_dur = w["amp"], w["dur"]
        if rp_amp > r_amp:
            intrinsicoid_ms = w["peak_idx"] * dt_ms
        idx += 1
    if idx < len(waves) and waves[idx]["sign"] < 0:
        w = waves[idx]
        sp_amp, sp_dur = w["amp"], w["dur"]

    max_r = max(r_amp, rp_amp)
    max_s = max(q_amp, s_amp, sp_amp)
    qrs_balance = max_r - max_s
    qrs_deflection = max_r + max_s
    qrs_area = float(np.sum(qrs_seg) * dt_ms)

    # ── P and P' waves (linearly interpolated P_on -> P_off baseline, p. 28) ─
    p_amp = p_dur = p_area = 0.0
    pp_amp = pp_dur = pp_area = 0.0
    p_signed_area = 0.0
    if fiducials["p_detected"] and fiducials["p_off"] > fiducials["p_on"] + 1:
        p_on, p_off = fiducials["p_on"], fiducials["p_off"]
        raw_p = lead_uv[p_on : p_off + 1]
        baseline_p = np.linspace(raw_p[0], raw_p[-1], raw_p.size)
        p_rel = raw_p - baseline_p
        p_signed_area = float(np.sum(p_rel) * dt_ms)
        p_waves = _segment_significant_waves(p_rel, dt_ms)
        if p_waves:
            p_amp = p_waves[0]["signed_amp"]
            p_dur = p_waves[0]["dur"]
            p_area = p_waves[0]["area"]
            if len(p_waves) >= 2:
                pp_amp = p_waves[1]["signed_amp"]
                pp_dur = p_waves[1]["dur"]
                pp_area = p_waves[1]["area"]
        else:
            pk = int(np.argmax(np.abs(p_rel)))
            p_amp = float(p_rel[pk])
            p_dur = float(p_rel.size * dt_ms)
            p_area = float(np.sum(np.abs(p_rel)) * dt_ms)

    # ── ST levels and slopes (p. 28) ─────────────────────────────────────────
    rr_samples = avg_rr_ms * fs / 1000.0
    stm_idx = min(length - 1, qrs_off + int(round(rr_samples / 16.0)))
    ste_idx = min(length - 1, qrs_off + int(round(rr_samples / 8.0)))
    stj = float(lead_uv[qrs_off])
    stm = float(lead_uv[stm_idx])
    ste = float(lead_uv[ste_idx])
    min_st = min(stj, stm)
    max_st = max(stj, stm)
    max_st_3 = max(stj, stm, ste)

    # Brugada Test 2: voltage change 40 ms after ST_max in [J, STE].
    st_seg = lead_uv[qrs_off : max(qrs_off + 1, ste_idx + 1)]
    st_max_idx = qrs_off + int(np.argmax(st_seg))
    st_delta_40_idx = min(length - 1, st_max_idx + _ms_to_samples(40.0, fs))
    st_delta_40 = float(lead_uv[st_delta_40_idx] - lead_uv[st_max_idx])

    # ── T, T', and special_T (p. 29) ─────────────────────────────────────────
    t_start = min(length - 1, qrs_off + _ms_to_samples(20.0, fs))
    t_end = min(length - 1, max(t_start + 1, t_off))
    t_seg = lead_uv[t_start : t_end + 1]
    t_signed_area = float(np.sum(t_seg) * dt_ms)
    t_waves = _segment_significant_waves(t_seg, dt_ms)
    t_amp = tp_amp = 0.0
    if t_waves:
        # Keep the two largest significant T deflections in chronological order.
        if len(t_waves) > 2:
            top2 = sorted(sorted(t_waves, key=lambda w: w["area"], reverse=True)[:2], key=lambda w: w["start"])
            t_waves = top2
        t_amp = t_waves[0]["signed_amp"]
        if len(t_waves) >= 2:
            tp_amp = t_waves[1]["signed_amp"]
    elif t_seg.size:
        pk = int(np.argmax(np.abs(t_seg)))
        t_amp = float(t_seg[pk])

    amp_at_t_off = float(lead_uv[t_end])
    if tp_amp < 0.0:
        special_t = tp_amp
    elif -70.0 < t_amp < 0.0 and tp_amp >= 4.0 * abs(t_amp):
        special_t = tp_amp
    elif tp_amp == 0.0 and t_amp < 0.0:
        special_t = min(t_amp, t_amp - ste, t_amp - amp_at_t_off)
    else:
        special_t = min(t_amp, t_amp - ste)

    # Slopes for NST_ELEV: slope(QRS_on -> J) vs slope(ST_segment).
    qrs_dur_ms = max(1.0, (qrs_off - qrs_on) * dt_ms)
    st_dur_ms = max(1.0, (ste_idx - qrs_off) * dt_ms)
    slope_qrs_to_j = stj / qrs_dur_ms
    slope_st = (ste - stj) / st_dur_ms

    return {
        "q_amp": round(q_amp, 1),
        "q_dur": round(q_dur, 1),
        "r_amp": round(r_amp, 1),
        "r_dur": round(r_dur, 1),
        "s_amp": round(s_amp, 1),
        "s_dur": round(s_dur, 1),
        "rp_amp": round(rp_amp, 1),
        "rp_dur": round(rp_dur, 1),
        "sp_amp": round(sp_amp, 1),
        "sp_dur": round(sp_dur, 1),
        "max_r": round(max_r, 1),
        "max_s": round(max_s, 1),
        "qrs_balance": round(qrs_balance, 1),
        "qrs_deflection": round(qrs_deflection, 1),
        "qrs_area": round(qrs_area, 1),
        "intrinsicoid_ms": round(intrinsicoid_ms, 1),
        "p_amp": round(p_amp, 1),
        "p_dur": round(p_dur, 1),
        "p_area": round(p_area, 1),
        "pp_amp": round(pp_amp, 1),
        "pp_dur": round(pp_dur, 1),
        "pp_area": round(pp_area, 1),
        "p_signed_area": round(p_signed_area, 1),
        "stj": round(stj, 1),
        "stm": round(stm, 1),
        "ste": round(ste, 1),
        "min_st": round(min_st, 1),
        "max_st": round(max_st, 1),
        "max_st_3": round(max_st_3, 1),
        "st_delta_40": round(st_delta_40, 1),
        "t_amp": round(t_amp, 1),
        "tp_amp": round(tp_amp, 1),
        "t_signed_area": round(t_signed_area, 1),
        "special_t": round(special_t, 1),
        "p_onset_amp": round(float(lead_uv[fiducials["p_on"]]) if fiducials["p_detected"] else 0.0, 1),
        "slope_qrs_to_j": round(slope_qrs_to_j, 3),
        "slope_st": round(slope_st, 3),
    }


def _p_coupling_score(
    shifted_median: np.ndarray,
    anchor: int,
    p_on: int,
    p_off: int,
    uv: np.ndarray,
    primary_centers: list[int],
) -> tuple[float, float]:
    """Return (peak_p_uv, median_beat_correlation) across 6 P leads to reject absent/AFib P waves."""
    p_leads = [LEAD_INDEX[name] for name in ("I", "II", "III", "aVF", "V1", "V2")]
    tmpl = shifted_median[p_leads, p_on : p_off + 1]
    raw_env = np.max(np.abs(tmpl - tmpl[:, -1:]), axis=0)
    if raw_env.size == 0 or raw_env[0] >= 0.70 * max(float(np.max(raw_env)), 1e-6):
        return 0.0, 0.0
    t_grid = np.linspace(0.0, 1.0, tmpl.shape[1])
    tmpl_rel = tmpl - (tmpl[:, :1] * (1.0 - t_grid) + tmpl[:, -1:] * t_grid)
    peak_uv = float(np.max(np.abs(tmpl_rel))) if tmpl_rel.size else 0.0
    tmpl_c = tmpl - np.mean(tmpl, axis=1, keepdims=True)
    tmpl_norm = float(np.linalg.norm(tmpl_c))
    if tmpl_norm < 1e-6:
        return peak_uv, 0.0
    n_total = uv.shape[1]
    corrs: list[float] = []
    for center in primary_centers:
        s_lo = center - anchor + p_on
        s_hi = center - anchor + p_off + 1
        if s_lo < 0 or s_hi > n_total:
            continue
        beat_p = uv[p_leads, s_lo:s_hi]
        beat_c = beat_p - np.mean(beat_p, axis=1, keepdims=True)
        b_norm = float(np.linalg.norm(beat_c))
        if b_norm > 1e-6:
            corrs.append(float(np.sum(beat_c * tmpl_c) / (b_norm * tmpl_norm)))
    return peak_uv, (float(np.median(corrs)) if corrs else 0.0)


def _fiducials_from_spans(
    median: np.ndarray,
    anchor: int,
    beats: dict[str, Any],
    spans: dict[str, np.ndarray],
    uv: np.ndarray,
    fs: float,
    *,
    verify_p_signal: bool = False,
) -> dict[str, Any]:
    """Project single-lead P/QRS/T spans onto the 12-lead median complex for all 12 leads."""
    length = median.shape[1]
    qrs = spans["QRS"]
    p_spans = spans["P"]
    t_spans = spans["T"]
    centers = beats["centers"]
    clusters = beats["clusters"]
    primary_cid = beats["primary_cluster"]

    prev_offsets = np.concatenate(([-np.inf], qrs[:-1, 1]))
    next_onsets = np.concatenate((qrs[1:, 0], [np.inf]))

    qrs_on_rel: list[int] = []
    qrs_off_rel: list[int] = []
    t_off_rel: list[int] = []
    p_on_rel: list[int] = []
    p_off_rel: list[int] = []
    pr_ms_list: list[float] = []

    for idx, ((q_on, q_off), prev_off, next_on) in enumerate(zip(qrs, prev_offsets, next_onsets)):
        if clusters[idx] != primary_cid:
            continue
        center = centers[idx]
        qrs_on_rel.append(int(q_on) - center)
        qrs_off_rel.append(int(q_off) - center)

        matched_p = [(int(po), int(pf)) for po, pf in p_spans if po > prev_off and po < q_on]
        if matched_p:
            po, pf = matched_p[-1]
            p_on_rel.append(po - center)
            p_off_rel.append(pf - center)
            pr_ms_list.append(_samples_to_ms(int(q_on) - po, fs))

        matched_t = [(int(to), int(tf)) for to, tf in t_spans if to > q_off and tf < next_on]
        if matched_t:
            t_off_rel.append(matched_t[0][1] - center)

    n_primary = max(1, len(qrs_on_rel))
    qrs_on = max(1, min(length - 4, anchor + int(round(float(np.median(qrs_on_rel))))))
    qrs_off = max(qrs_on + _ms_to_samples(40.0, fs), min(length - 2, anchor + int(round(float(np.median(qrs_off_rel))))))

    # Shift median so voltage at QRS onset = 0 uV in every lead (p. 28).
    shifted = median - median[:, qrs_on : qrs_on + 1]

    t_confidence = int(len(t_off_rel) >= max(1, n_primary // 2))
    if t_off_rel:
        t_off = max(qrs_off + _ms_to_samples(60.0, fs), min(length - 1, anchor + int(round(float(np.median(t_off_rel))))))
    else:
        t_off = min(length - 1, qrs_off + _ms_to_samples(260.0, fs))

    p_detected = False
    p_on = 0
    p_off = 0
    p_coupling_corr = 0.0
    if len(pr_ms_list) >= max(2, int(math.ceil(0.6 * n_primary))):
        pr_med = float(np.median(pr_ms_list))
        pr_std = float(np.std(pr_ms_list))
        if 65.0 <= pr_med <= 380.0 and pr_std <= 45.0:
            cand_on = max(0, anchor + int(round(float(np.median(p_on_rel)))))
            cand_off = min(qrs_on, anchor + int(round(float(np.median(p_off_rel)))))
            if cand_off > cand_on + 2:
                if verify_p_signal:
                    primary_centers = [c for c, cid in zip(centers, clusters) if cid == primary_cid]
                    peak_uv, corr = _p_coupling_score(shifted, anchor, cand_on, cand_off, uv, primary_centers)
                    if peak_uv >= 35.0 and corr >= 0.62:
                        p_detected, p_on, p_off, p_coupling_corr = True, cand_on, cand_off, round(corr, 3)
                else:
                    p_detected = True
                    p_on = cand_on
                    p_off = cand_off
                    p_coupling_corr = round(len(pr_ms_list) / n_primary, 3)

    return {
        "median_uv": shifted,
        "qrs_on": qrs_on,
        "qrs_off": qrs_off,
        "t_off": t_off,
        "t_offset_confidence": t_confidence,
        "p_detected": p_detected,
        "p_on": p_on,
        "p_off": p_off,
        "p_coupling_corr": p_coupling_corr,
    }


def _analyze_atrial_and_beats(
    uv: np.ndarray,
    beats: dict[str, Any],
    fiducials: dict[str, Any],
    anchor: int,
    fs: float,
    external_p_spans: np.ndarray | None = None,
) -> dict[str, Any]:
    """Analyze RR regularity, QRST-subtracted atrial spectrum (flutter/AFib), and ectopy (p. 30)."""
    centers = beats["centers"]
    clusters = beats["clusters"]
    primary_cid = beats["primary_cluster"]
    widths = beats["beat_widths_ms"]
    n_samples = uv.shape[1]

    rr_ms = np.diff(centers) * (1000.0 / fs)
    avg_rr_ms = float(np.mean(rr_ms))
    median_rr_ms = float(np.median(rr_ms))
    # Exact GE ventricular rate formula (p. 25).
    span_ms = _samples_to_ms(centers[-1] - centers[0], fs)
    vent_rate_bpm = (len(centers) - 1) * 60000.0 / span_ms if span_ms > 0 else 0.0

    rr_range_ms = float(np.max(rr_ms) - np.min(rr_ms)) if rr_ms.size else 0.0
    rr_range_ratio = rr_range_ms / avg_rr_ms if avg_rr_ms > 0 else 0.0

    # Distinguish smooth respiratory sinus arrhythmia from unorganized AFib RR intervals.
    rr_std = float(np.std(rr_ms)) if rr_ms.size >= 2 else 0.0
    rr_rmssd = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2))) if rr_ms.size >= 3 else 0.0
    rr_unorganized = bool(rr_range_ratio > 0.15 and rr_std > 20.0 and (rr_rmssd / max(rr_std, 1e-6)) > 0.85)

    # ── QRST subtraction in leads II and V1 for flutter / fibrillatory PSD (p. 30) ──
    median_uv = fiducials["median_uv"]
    qrs_on = fiducials["qrs_on"]
    t_off = fiducials["t_off"]
    qrst_rel_lo = qrs_on - anchor
    qrst_rel_hi = t_off - anchor

    atrial_leads = (LEAD_INDEX["II"], LEAD_INDEX["V1"])
    residual = uv[list(atrial_leads), :].copy()
    tmpl_qrst = median_uv[list(atrial_leads), qrs_on : t_off + 1]
    for center, cid in zip(centers, clusters):
        if cid != primary_cid:
            continue
        s_lo = center + qrst_rel_lo
        s_hi = center + qrst_rel_hi + 1
        t_lo = 0
        t_hi = tmpl_qrst.shape[1]
        if s_lo < 0:
            t_lo = -s_lo
            s_lo = 0
        if s_hi > n_samples:
            t_hi -= s_hi - n_samples
            s_hi = n_samples
        if s_hi > s_lo and t_hi > t_lo:
            # Align local baseline at s_lo before subtracting the median QRST.
            offset = residual[:, s_lo : s_lo + 1] - tmpl_qrst[:, t_lo : t_lo + 1]
            residual[:, s_lo:s_hi] -= tmpl_qrst[:, t_lo:t_hi] + offset

    # Spectral analysis of atrial residual (2.0-12.0 Hz = 120-720 bpm).
    sos_atrial = butter(2, (1.5, 18.0), btype="bandpass", fs=fs, output="sos")
    atrial_filt = sosfiltfilt(sos_atrial, residual, axis=1)
    nperseg = min(n_samples, int(round(4.0 * fs)))
    freqs, psd = welch(atrial_filt, fs=fs, nperseg=nperseg, axis=1)
    psd_sum = np.sum(psd, axis=0)

    band = (freqs >= 2.0) & (freqs <= 12.0)
    total_band_power = float(np.sum(psd_sum[band])) + 1e-12

    flut_mask = (freqs >= 200.0 / 60.0) & (freqs <= 350.0 / 60.0)
    flut_freqs = freqs[flut_mask]
    flut_psd = psd_sum[flut_mask]
    flut_pk_idx = int(np.argmax(flut_psd))
    flut_peak_hz = float(flut_freqs[flut_pk_idx])
    flut_peak_bpm = flut_peak_hz * 60.0
    narrow_mask = (freqs >= flut_peak_hz - 0.35) & (freqs <= flut_peak_hz + 0.35)
    flutter_concentration = float(np.sum(psd_sum[narrow_mask]) / total_band_power)
    atrial_rms_uv = float(np.sqrt(np.mean(atrial_filt ** 2)))
    # Flutter precedes Sinus Rhythm even when phase-locked (e.g. 4:1) waves appear in median.
    flutter_detected = bool(
        flutter_concentration >= 0.42
        and atrial_rms_uv >= 28.0
        and abs(flut_peak_bpm - vent_rate_bpm) > 40.0
    )
    if flutter_detected:
        fiducials["p_detected"] = False

    fib_mask = (freqs >= 380.0 / 60.0) & (freqs <= 11.0)
    fib_power_ratio = float(np.sum(psd_sum[fib_mask]) / total_band_power)
    fib_waves_detected = bool(
        not fiducials["p_detected"]
        and not flutter_detected
        and fib_power_ratio >= 0.35
        and atrial_rms_uv >= 18.0
    )

    # Standalone P-wave detections: use external P spans when available (e.g. R-U-Net), else residual peaks.
    if external_p_spans is not None and len(external_p_spans) > 0:
        p_peaks = np.sort(((external_p_spans[:, 0] + external_p_spans[:, 1]) // 2).astype(np.int64))
    else:
        atrial_env = np.sqrt(np.mean(atrial_filt ** 2, axis=0))
        p_thr = max(25.0, 2.2 * float(np.median(atrial_env)))
        p_peaks, _ = find_peaks(atrial_env, height=p_thr, distance=_ms_to_samples(250.0, fs))
    p_count = int(p_peaks.size)

    atrial_rate_bpm = 0.0
    regular_atrial = False
    pr_variance_ms = 0.0
    if flutter_detected:
        atrial_rate_bpm = flut_peak_bpm
        regular_atrial = True
    elif p_count >= 4:
        pp_ms = np.diff(p_peaks) * (1000.0 / fs)
        pp_med = float(np.median(pp_ms))
        pp_cv = float(np.std(pp_ms) / max(pp_med, 1.0))
        regular_atrial = bool(pp_cv < 0.12 and 280.0 <= pp_med <= 1600.0)
        if regular_atrial:
            atrial_rate_bpm = 60000.0 / pp_med

    # Coupled P waves can coexist with additional, nonconducted P waves.
    p_per_rr = np.diff(np.searchsorted(p_peaks, centers))
    has_extra_p = bool(regular_atrial and atrial_rate_bpm > vent_rate_bpm and np.any(p_per_rr > 1))
    two_to_one = bool(has_extra_p and p_per_rr.size and np.all(p_per_rr == 2))
    if fiducials["p_detected"]:
        if not has_extra_p:
            atrial_rate_bpm = vent_rate_bpm
        regular_atrial = True
    elif not flutter_detected and p_count >= 4:
        # Estimate PR variance across QRS beats when independent regular P waves exist.
        prs = []
        for c in centers:
            preceding = p_peaks[p_peaks < c]
            if preceding.size:
                prs.append(_samples_to_ms(c - preceding[-1], fs))
        pr_variance_ms = float(np.max(prs) - np.min(prs)) if len(prs) >= 2 else 0.0

    # ── Per-beat ectopy, escape, fusion, and Mobitz indicators ───────────────
    pac_count = psvc_count = pvc_count = fusion_count = 0
    jesc_count = vesc_count = aber_count = 0
    consecutive_ectopic = False
    mobitz1_flag = mobitz2_flag = False

    is_premature_flags: list[bool] = [False] * len(centers)
    for i in range(1, len(centers)):
        cur_rr = float(rr_ms[i - 1])
        prev_rr = float(rr_ms[i - 2]) if i >= 2 else median_rr_ms
        ref_rr = max(prev_rr, median_rr_ms)
        normal_shape = clusters[i] == primary_cid
        prev_normal = clusters[i - 1] == primary_cid
        wide_beat = widths[i] > 120.0
        premature = cur_rr < 0.80 * median_rr_ms
        is_premature_flags[i] = premature

        # Preceding P waves in the interval (centers[i-1], centers[i]).
        seg_p = p_peaks[(p_peaks > centers[i - 1] + _ms_to_samples(160.0, fs)) & (p_peaks < centers[i] - _ms_to_samples(40.0, fs))]
        has_p_before = seg_p.size >= 1

        if not normal_shape:
            if premature and wide_beat:
                pvc_count += 1
            elif abs(cur_rr - median_rr_ms) <= 100.0:
                fusion_count += 1
            elif cur_rr > 1200.0 and wide_beat and prev_normal:
                vesc_count += 1
            else:
                aber_count += 1

            if i >= 2 and clusters[i - 1] != primary_cid:
                sep_ms = cur_rr
                if (vent_rate_bpm < 85.0 and sep_ms < 600.0) or (
                    vent_rate_bpm >= 85.0 and (median_rr_ms - sep_ms) >= 100.0
                ):
                    consecutive_ectopic = True
        else:
            if premature:
                if has_p_before:
                    pac_count += 1
                else:
                    psvc_count += 1
            elif cur_rr > 1.4 * ref_rr and prev_normal:
                if seg_p.size >= 2 and not fiducials["p_detected"]:
                    mobitz1_flag = True
                elif seg_p.size >= 2 and (cur_rr > 2.2 * ref_rr or (cur_rr > 1.8 * ref_rr and fiducials["p_detected"])):
                    mobitz2_flag = True
                elif not has_p_before:
                    jesc_count += 1

    # Strict alternating premature / non-premature bigeminy pattern (p. 44).
    bigeminy = bool(
        len(is_premature_flags) >= 4
        and any(is_premature_flags)
        and all(is_premature_flags[i] != is_premature_flags[i - 1] for i in range(2, len(is_premature_flags)))
    )

    longest_3_rr = sorted(rr_ms.tolist(), reverse=True)[:3]
    cjp_longest_rr_match = bool(
        len(longest_3_rr) == 3
        and min(longest_3_rr) > 800.0
        and (max(longest_3_rr) - min(longest_3_rr)) <= 40.0
    )

    return {
        "qrs_count": len(centers),
        "primary_beat_count": sum(cid == primary_cid for cid in clusters),
        "ectopic_beat_count": sum(cid != primary_cid for cid in clusters),
        "cluster_sizes": beats["cluster_sizes"],
        "vent_rate_bpm": round(vent_rate_bpm, 1),
        "atrial_rate_bpm": round(atrial_rate_bpm, 1),
        "avg_rr_ms": round(avg_rr_ms, 1),
        "median_rr_ms": round(median_rr_ms, 1),
        "rr_range_ms": round(rr_range_ms, 1),
        "rr_range_ratio": round(rr_range_ratio, 3),
        "rr_unorganized": rr_unorganized,
        "cjp_longest_rr_match": cjp_longest_rr_match,
        "regular_atrial": regular_atrial,
        "p_count_strip": p_count,
        "two_to_one": two_to_one,
        "pr_variance_ms": round(pr_variance_ms, 1),
        "flutter_peak_bpm": round(flut_peak_bpm, 1),
        "flutter_concentration": round(flutter_concentration, 3),
        "flutter_detected": flutter_detected,
        "fib_power_ratio": round(fib_power_ratio, 3),
        "fib_waves_detected": fib_waves_detected,
        "pac_count": pac_count,
        "psvc_count": psvc_count,
        "pvc_count": pvc_count,
        "fusion_count": fusion_count,
        "jesc_count": jesc_count,
        "vesc_count": vesc_count,
        "aber_count": aber_count,
        "consecutive_ectopic": consecutive_ectopic,
        "bigeminy": bigeminy,
        "mobitz1_flag": mobitz1_flag,
        "mobitz2_flag": mobitz2_flag,
    }


@lru_cache(maxsize=8)
def _analyze_cached(
    resolved_path: str,
    mtime_ns: int,
    size: int,
    delineator_sock: str,
    delineator_mode: str,
) -> dict[str, Any]:
    if delineator_mode not in MARQUETTE_DELINEATORS:
        raise ValueError(
            f"{MARQUETTE_DELINEATOR_ENV} must be one of {MARQUETTE_DELINEATORS}, got {delineator_mode!r}"
        )

    uv, fs, lead = _load_uv_signal(resolved_path)
    if delineator_mode == "runet":
        spans = _delineate_single_lead_runet(resolved_path, lead)
    elif delineator_mode == "neurokit":
        spans = _delineate_single_lead_neurokit(uv, lead, fs)
    else:
        spans = None

    active_delineator = delineator_mode if spans is not None else "marquette"
    if spans is not None:
        beats = _beats_from_spans(uv, spans, fs)
    else:
        beats = _detect_and_cluster_beats(uv, fs)

    rr_ms = np.diff(beats["centers"]) * (1000.0 / fs)
    avg_rr_ms = float(np.mean(rr_ms))
    median_rr_ms = float(np.median(rr_ms))
    min_rr_ms = float(np.min(rr_ms))

    median_uv, anchor = _build_median_complex(
        uv, beats["centers"], beats["clusters"], beats["primary_cluster"], median_rr_ms, fs
    )
    primary_centers = [c for c, cid in zip(beats["centers"], beats["clusters"]) if cid == beats["primary_cluster"]]
    if spans is not None:
        fiducials = _fiducials_from_spans(
            median_uv, anchor, beats, spans, uv, fs,
            verify_p_signal=(active_delineator == "neurokit"),
        )
    else:
        fiducials = _detect_global_fiducials(median_uv, anchor, avg_rr_ms, min_rr_ms, uv, primary_centers, fs)
    rhythm = _analyze_atrial_and_beats(
        uv, beats, fiducials, anchor, fs,
        external_p_spans=spans["P"] if active_delineator == "runet" else None,
    )

    leads_matrix: dict[str, dict[str, float]] = {}
    for lead_idx, lead_name in enumerate(LEADS):
        leads_matrix[lead_name] = _measure_lead_waves(fiducials["median_uv"][lead_idx], fiducials, avg_rr_ms, fs)

    dt_ms = 1000.0 / fs
    qrs_dur_ms = (fiducials["qrs_off"] - fiducials["qrs_on"]) * dt_ms
    qt_ms = (fiducials["t_off"] - fiducials["qrs_on"]) * dt_ms
    pr_ms = (fiducials["qrs_on"] - fiducials["p_on"]) * dt_ms if fiducials["p_detected"] else 0.0
    rr_sec = avg_rr_ms / 1000.0
    qtc_bazett = qt_ms / math.sqrt(rr_sec) if rr_sec > 0 else 0.0
    qtc_fridericia = qt_ms / (rr_sec ** (1.0 / 3.0)) if rr_sec > 0 else 0.0
    qtc_framingham = qt_ms + 154.0 * (1.0 - rr_sec)

    qrs_axis = _frontal_axis(leads_matrix["I"]["qrs_area"], leads_matrix["aVF"]["qrs_area"])
    t_axis = _frontal_axis(leads_matrix["I"]["t_signed_area"], leads_matrix["aVF"]["t_signed_area"])
    p_axis = (
        _frontal_axis(leads_matrix["I"]["p_signed_area"], leads_matrix["aVF"]["p_signed_area"])
        if fiducials["p_detected"]
        else None
    )

    global_metrics = {
        "sampling_rate_hz": fs,
        "delineator": active_delineator,
        "delineation_lead": lead if active_delineator != "marquette" else "all_12",
        "vent_rate_bpm": rhythm["vent_rate_bpm"],
        "atrial_rate_bpm": rhythm["atrial_rate_bpm"],
        "avg_rr_ms": rhythm["avg_rr_ms"],
        "rr_range_ratio": rhythm["rr_range_ratio"],
        "p_detected": fiducials["p_detected"],
        "p_coupling_corr": fiducials["p_coupling_corr"],
        "pr_ms": round(pr_ms, 1),
        "qrs_dur_ms": round(qrs_dur_ms, 1),
        "qt_ms": round(qt_ms, 1),
        "qtc_bazett_ms": round(qtc_bazett, 1),
        "qtc_fridericia_ms": round(qtc_fridericia, 1),
        "qtc_framingham_ms": round(qtc_framingham, 1),
        "t_offset_confidence": fiducials["t_offset_confidence"],
        "p_axis_deg": round(p_axis, 1) if p_axis is not None else None,
        "qrs_axis_deg": round(qrs_axis, 1) if qrs_axis is not None else None,
        "t_axis_deg": round(t_axis, 1) if t_axis is not None else None,
    }
    return {"global": global_metrics, "rhythm": rhythm, "leads": leads_matrix}


def analyze_ecg_12sl(ecg_path: str | Path) -> dict[str, Any]:
    """Run (and cache) the 12-lead Marquette DSP pipeline on a record.mat file."""
    path = Path(ecg_path).expanduser().resolve(strict=True)
    stat = path.stat()
    return _analyze_cached(
        str(path),
        stat.st_mtime_ns,
        stat.st_size,
        os.environ.get(DELINEATOR_SOCKET_ENV, ""),
        os.environ.get(MARQUETTE_DELINEATOR_ENV, MARQUETTE_DELINEATORS[0]),
    )


def measure_12sl(ecg_path: str, leads: list[str] | None = None) -> dict[str, Any]:
    """Return Marquette 12SL global intervals, frontal axes, and per-lead Measurement Matrix.

    Amplitudes are in uV (100 uV = 1 mm), durations in ms, areas in uV*ms, axes in degrees
    (GE convention -89..+270). Pass leads=['V1', 'V2'] to inspect a subset of leads.
    """
    analysis = analyze_ecg_12sl(ecg_path)
    selected = LEADS if leads is None else tuple(leads)
    unknown = [lead for lead in selected if lead not in LEAD_INDEX]
    if unknown:
        raise ValueError(f"Unknown lead(s): {', '.join(unknown)}. Valid leads: {', '.join(LEADS)}")

    compact_keys = (
        "q_amp", "q_dur", "r_amp", "r_dur", "s_amp", "s_dur", "rp_amp", "rp_dur",
        "max_r", "max_s", "qrs_balance", "qrs_deflection", "qrs_area", "intrinsicoid_ms",
        "p_amp", "p_dur", "p_area", "pp_amp", "pp_dur", "pp_area",
        "stj", "stm", "ste", "min_st", "max_st", "t_amp", "tp_amp", "special_t",
    )
    lead_table = {
        lead: {key: analysis["leads"][lead][key] for key in compact_keys}
        for lead in selected
    }
    return {"global": analysis["global"], "leads": lead_table}
