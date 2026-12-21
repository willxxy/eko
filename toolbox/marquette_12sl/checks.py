"""Modular deterministic GE Marquette 12SL domain checkers and statement validator.

Each checker runs on the cached 12-lead Marquette Measurement Matrix from dsp.py and
returns candidate statements, rule-level evidence, and upstream flags/suppressions so an
agent can orchestrate the 12SL flow, inspect borderline criteria against the ECG image,
and verify final statements before answering.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .dsp import analyze_ecg_12sl
from .rules import (
    CLASSIFICATION_RULES,
    CLASSIFICATION_STATEMENTS,
    CONNECTOR_TOKENS,
    STATEMENTS,
    normalize,
    parse_12sl,
)

_FRONTAL_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF")
_PRECORDIAL_LEADS = ("V1", "V2", "V3", "V4", "V5", "V6")
_LATERAL_S_LEADS = ("I", "aVL", "V4", "V5", "V6")


def _angle_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    diff = abs(a - b) % 360.0
    return min(diff, 360.0 - diff)


def _signed_angle_diff(a: float | None, b: float | None) -> float | None:
    """Signed angle (a - b) wrapped into (-180, 180]."""
    if a is None or b is None:
        return None
    diff = (a - b + 180.0) % 360.0 - 180.0
    return 180.0 if diff == -180.0 else diff


def _p_axis_retrograde(p_axis: float | None) -> bool:
    """True if P axis lies outside [-60, 240] deg (i.e. retrograde -120..-60 / 240..300)."""
    if p_axis is None:
        return False
    return p_axis < -60.0 or p_axis > 240.0


def _p_axis_abnormal(p_axis: float | None) -> bool:
    if p_axis is None:
        return False
    return p_axis < -30.0 or p_axis > 120.0


def _p_axis_normal(p_axis: float | None) -> bool:
    if p_axis is None:
        return False
    return -30.0 <= p_axis <= 120.0


def _ectopy_prefix(count: int, consecutive: bool) -> str:
    freq = "with frequent" if count > 2 else "with occasional"
    return f"{freq} and consecutive" if consecutive else freq


def _compact_check(result: dict[str, Any]) -> dict[str, Any]:
    """Keep only active flags in public tool output to avoid False-flag bloat."""
    out = dict(result)
    if "flags" in out:
        out["flags"] = [name for name, active in out["flags"].items() if active]
    return out


# ── 1. Rhythm & Rhythm Modifiers ─────────────────────────────────────────────

def _eval_rhythm(analysis: dict[str, Any]) -> dict[str, Any]:
    g = analysis["global"]
    r = analysis["rhythm"]

    vr = g["vent_rate_bpm"]
    ar = g["atrial_rate_bpm"]
    pr = g["pr_ms"]
    qrs = g["qrs_dur_ms"]
    p_det = g["p_detected"]
    p_axis = g["p_axis_deg"]
    rr_ratio = r["rr_range_ratio"]
    has_2nd_avb = bool(r["mobitz1_flag"] or r["mobitz2_flag"])

    # Predominant rhythm (adult priority order).
    category = "undetermined"
    predominant = "Undetermined rhythm"

    if r["flutter_detected"]:
        category = "flutter"
        predominant = "Atrial flutter"
    elif p_det and not has_2nd_avb and 0.0 < pr < 140.0 and _p_axis_retrograde(p_axis):
        category = "junctional_p"
        if vr < 50.0:
            predominant = "Unusual P axis and short PR, probable junctional bradycardia"
        elif vr <= 75.0:
            predominant = "Unusual P axis and short PR, probable junctional rhythm"
        else:
            predominant = "Unusual P axis and short PR, probable junctional tachycardia"
    elif p_det and not has_2nd_avb and _p_axis_abnormal(p_axis):
        category = "ectopic_atrial"
        rate = ar if ar > 0 else vr
        if rate < 60.0:
            predominant = "Unusual P axis, possible ectopic atrial bradycardia"
        elif rate <= 100.0:
            predominant = "Unusual P axis, possible ectopic atrial rhythm"
        else:
            predominant = "Unusual P axis, possible ectopic atrial tachycardia"
    elif (p_det and _p_axis_normal(p_axis)) or (r["regular_atrial"] and not p_det and ar >= 35.0):
        category = "sinus"
        rate = ar if ar > 0 else vr
        if rate < 45.0:
            predominant = "Marked sinus bradycardia"
        elif rate < 60.0:
            predominant = "Sinus bradycardia"
        elif rate <= 100.0:
            predominant = "Normal sinus rhythm"
        else:
            predominant = "Sinus tachycardia"
    elif not p_det and rr_ratio < 0.10 and qrs < 120.0 and vr < 90.0:
        category = "junctional_no_p"
        if vr < 45.0:
            predominant = "Junctional bradycardia"
        elif vr <= 65.0:
            predominant = "Junctional rhythm"
        else:
            predominant = "Accelerated Junctional rhythm"
    elif (r["rr_unorganized"] and not r["regular_atrial"]) or r["fib_waves_detected"]:
        category = "afib"
        predominant = "Atrial fibrillation"
    else:
        category = "undetermined"
        if rr_ratio < 0.20 and qrs > 120.0:
            if vr <= 40.0:
                predominant = "Idioventricular rhythm"
            elif vr <= 120.0:
                predominant = "Wide QRS rhythm"
            else:
                predominant = "Wide QRS tachycardia"
        elif rr_ratio < 0.20 and qrs < 120.0 and vr > 140.0:
            predominant = "Supraventricular tachycardia"
        else:
            predominant = "Undetermined rhythm"

    # Allowed rhythm modifiers.
    modifiers: list[str] = []
    av_block_high = False
    av_dissoc = False
    ectopy_present = (r["pac_count"] + r["psvc_count"] + r["pvc_count"]) > 0

    if category == "sinus":
        if p_det and not ectopy_present:
            if rr_ratio >= 0.40:
                modifiers.append("with marked sinus arrhythmia")
            elif rr_ratio >= 0.20:
                modifiers.append("with sinus arrhythmia")
        if p_det and 0.0 < pr <= 110.0:
            modifiers.append("with short PR")
        elif p_det and pr >= 210.0:
            modifiers.append("with 1st degree AV block")

    if category in ("ectopic_atrial", "junctional_p") and not ectopy_present and rr_ratio > 0.20:
        modifiers.append("with undetermined rhythm irregularity")

    if category in ("sinus", "ectopic_atrial", "junctional_p"):
        if r["mobitz1_flag"]:
            modifiers.append("with 2nd degree AV block (Mobitz I)")
            av_block_high = True
        elif r["mobitz2_flag"]:
            modifiers.append("with 2nd degree AV block (Mobitz II)")
            av_block_high = True
        elif p_det and vr < ar < 200.0 and abs(ar - 2.0 * vr) < 10.0:
            modifiers.append("with 2nd degree AV block")
            av_block_high = True
        elif not p_det and r["regular_atrial"]:
            rate_diff = ar - vr
            if rate_diff > 6.0 and (r["pr_variance_ms"] > 200.0 or rate_diff > 25.0):
                modifiers.append("with complete heart block")
                av_block_high = True
                av_dissoc = True
            elif rate_diff > 25.0 or r["pr_variance_ms"] > 200.0:
                modifiers.append("with AV dissociation")
                av_dissoc = True

        if av_block_high and p_det and r["two_to_one"] and abs(ar - 2.0 * vr) <= 5.0:
            modifiers.append("with 2:1 AV conduction")

    elif category == "afib":
        if vr > 100.0:
            modifiers.append("with rapid ventricular response")
        elif vr < 60.0:
            modifiers.append("with slow ventricular response")
        if rr_ratio < 0.05 or r["cjp_longest_rr_match"]:
            modifiers.append("with a competing junctional pacemaker")

    elif category == "flutter":
        if rr_ratio >= 0.10:
            modifiers.append("with variable AV block")
        else:
            for k in (2, 3, 4, 5):
                if abs(ar - k * vr) <= 10.0:
                    modifiers.append(f"with {k}:1 AV conduction")
                    break

    # Ectopy modifiers.
    if category in ("afib", "flutter"):
        if (r["pvc_count"] + r["aber_count"] + r["fusion_count"]) > 0:
            modifiers.append("with premature ventricular or aberrantly conducted complexes")
    else:
        if not av_block_high and not av_dissoc:
            if r["pac_count"] > 0:
                modifiers.append(f"{_ectopy_prefix(r['pac_count'], False)} premature atrial complexes")
            elif r["psvc_count"] > 0:
                modifiers.append(f"{_ectopy_prefix(r['psvc_count'], False)} premature supraventricular complexes")
        if r["pvc_count"] > 0 and r["fusion_count"] == 0:
            text = f"{_ectopy_prefix(r['pvc_count'], r['consecutive_ectopic'])} premature ventricular complexes"
            if r["bigeminy"]:
                text += " in a pattern of bigeminy"
            modifiers.append(text)
        if r["fusion_count"] > 0:
            modifiers.append("fusion complexes")
        if not av_block_high and r["jesc_count"] > 0:
            modifiers.append("with junctional escape complexes")
        if r["vesc_count"] > 0:
            modifiers.append("with ventricular escape complexes")

    # NSR becomes SRTH ('Sinus rhythm') if any modifier beyond 'with sinus arrhythmia' is present.
    if predominant == "Normal sinus rhythm" and any(m != "with sinus arrhythmia" for m in modifiers):
        predominant = "Sinus rhythm"

    candidates = [predominant, *modifiers]
    return {
        "category": category,
        "predominant": predominant,
        "modifiers": modifiers,
        "candidate_statements": candidates,
        "flags": {
            "sinus": category == "sinus",
            "afib": category == "afib",
            "flutter": category == "flutter",
            "av_block_high": av_block_high,
        },
        "metrics": {
            "vent_rate_bpm": vr,
            "atrial_rate_bpm": ar,
            "pr_ms": pr,
            "qrs_dur_ms": qrs,
            "p_detected": p_det,
            "p_coupling_corr": g["p_coupling_corr"],
            "p_axis_deg": p_axis,
            "rr_range_ratio": rr_ratio,
            "rr_unorganized": r["rr_unorganized"],
            "flutter_peak_bpm": r["flutter_peak_bpm"],
            "flutter_concentration": r["flutter_concentration"],
            "fib_power_ratio": r["fib_power_ratio"],
            "beats": {
                "total": r["qrs_count"],
                "primary": r["primary_beat_count"],
                "ectopic": r["ectopic_beat_count"],
                "pac": r["pac_count"],
                "psvc": r["psvc_count"],
                "pvc": r["pvc_count"],
                "fusion": r["fusion_count"],
                "jesc": r["jesc_count"],
                "vesc": r["vesc_count"],
                "bigeminy": r["bigeminy"],
            },
        },
    }


def check_rhythm_12sl(ecg_path: str) -> dict[str, Any]:
    """Evaluate GE Marquette 12SL predominant rhythm and rhythm-modifier rules."""
    return _compact_check(_eval_rhythm(analyze_ecg_12sl(ecg_path)))


# ── 2. Conduction, Axis, Atrial Enlargement, Low Voltage, PULD, Brugada ──────

def _eval_conduction_axis(analysis: dict[str, Any], rhythm: dict[str, Any]) -> dict[str, Any]:
    g = analysis["global"]
    L = analysis["leads"]

    vr = g["vent_rate_bpm"]
    pr = g["pr_ms"]
    qrs = g["qrs_dur_ms"]
    p_axis = g["p_axis_deg"]
    qrs_axis = g["qrs_axis_deg"]
    sinus = rhythm["flags"]["sinus"]

    triggered: list[str] = []
    suppressed: list[str] = []

    # Step 1: Arm lead reversal (ARM).
    arm = False
    if qrs_axis is not None:
        if (90.0 <= qrs_axis <= 270.0) and (p_axis is not None and 90.0 <= p_axis <= 210.0):
            arm = True
        elif (130.0 <= qrs_axis <= 270.0) and (p_axis is None) and (L["I"]["q_amp"] > L["I"]["r_amp"]):
            arm = True
    if arm:
        triggered.append("*** Suspect arm lead reversal, interpretation assumes no reversal")

    # Step 2: Atrial enlargement (RAE, LAE, BAE).
    skip_ae = vr > 150.0 or pr == 0.0 or not sinus or p_axis is None or p_axis < 0.0 or p_axis > 100.0
    rae = False
    lae_possible = False
    lae_definite_heuristic = False
    if not skip_ae:
        rae = any(L[ld]["p_amp"] > 250.0 for ld in ("II", "III", "aVF", "V1", "V2"))

        def _lae_t1(ld: str) -> tuple[bool, float, float]:
            m = L[ld]
            cands = []
            if m["p_amp"] < 0:
                cands.append((m["p_amp"], m["p_dur"], m["p_area"]))
            if m["pp_amp"] < 0:
                cands.append((m["pp_amp"], m["pp_dur"], m["pp_area"]))
            if not cands:
                return False, 0.0, 0.0
            best = max(cands, key=lambda x: x[2])
            passed = best[0] < -100.0 and best[1] > 60.0 and best[2] > 4000.0
            return passed, best[0], best[2]

        t1_v1, amp_v1, area_v1 = _lae_t1("V1")
        t1_v2, amp_v2, area_v2 = _lae_t1("V2")
        lae_possible = bool(
            (t1_v1 or t1_v2)
            and area_v1 > 4000.0
            and (amp_v1 < -200.0 or amp_v2 < -200.0 or area_v1 > 4900.0 or area_v2 > 4900.0 or (t1_v1 and t1_v2))
        )
        # GE adult manual omits separate numeric definite-LAE threshold; flag strong terminal force for review.
        lae_definite_heuristic = bool(lae_possible and (area_v1 > 6000.0 or (amp_v1 < -200.0 and L["II"]["p_dur"] >= 120.0)))

        if rae and lae_possible:
            triggered.append("Biatrial enlargement")
        elif rae:
            triggered.append("Right atrial enlargement")
        elif lae_definite_heuristic:
            triggered.append("Left atrial enlargement")
        elif lae_possible:
            triggered.append("Possible Left atrial enlargement")

    # Step 3: Frontal plane axis.
    lad = bool(qrs_axis is not None and -89.0 <= qrs_axis <= -30.0)
    rad_stmt: str | None = None
    if qrs_axis is not None:
        if 90.0 <= qrs_axis <= 109.0:
            rad_stmt = "Rightward axis"
        elif 110.0 <= qrs_axis <= 180.0:
            rad_stmt = "Right axis deviation"
        elif 181.0 <= qrs_axis <= 269.0:
            rad_stmt = "Right superior axis deviation"
    indax = all(
        (L[ld]["r_amp"] - L[ld]["s_amp"] <= 50.0)
        or (L[ld]["r_amp"] - L[ld]["s_amp"] <= 0.10 * L[ld]["qrs_deflection"])
        for ld in ("I", "II", "III")
    )
    if indax:
        lad = False
        rad_stmt = None
        triggered.append("Indeterminate axis")

    # Step 4: Low voltage & Pulmonary disease pattern.
    lowv = False
    s1s2s3 = False
    puld = False
    puld_points = 0
    if qrs <= 120.0:
        lowv = (
            all(L[ld]["qrs_deflection"] < 1000.0 for ld in (*_FRONTAL_LEADS, *_PRECORDIAL_LEADS))
            or all(L[ld]["qrs_deflection"] < 500.0 for ld in _FRONTAL_LEADS)
        )
        no_rp_123 = all(L[ld]["rp_amp"] == 0.0 for ld in ("I", "II", "III"))
        s_gt_200 = all(L[ld]["s_amp"] > 200.0 for ld in ("I", "II", "III"))
        if no_rp_123 and s_gt_200:
            cond1 = sum(L[ld]["r_amp"] < 4.0 * L[ld]["s_amp"] for ld in ("I", "II", "III")) >= 2
            cond2 = L["I"]["s_amp"] > 300.0 and L["II"]["s_amp"] > 400.0 and L["III"]["s_amp"] > 700.0
            s1s2s3 = cond1 or cond2

        puld_points = (
            int(s1s2s3)
            + int(all(L[ld]["qrs_deflection"] < 500.0 for ld in _FRONTAL_LEADS))
            + int(p_axis is not None and 80.0 < p_axis < 270.0)
            + int(indax or (qrs_axis is not None and (qrs_axis < -30.0 or qrs_axis > 90.0)))
            + int(L["V5"]["r_amp"] < L["V5"]["s_amp"] or L["V6"]["r_amp"] < L["V6"]["s_amp"])
        )
        puld = puld_points >= 4

    # Step 5: Brugada Type 1.
    brug1 = False
    if qrs <= 150.0 and vr <= 150.0:
        coved = any(
            L[ld]["stj"] > 200.0 and L[ld]["ste"] < 400.0 and L[ld]["stj"] > L[ld]["stm"] > L[ld]["ste"] and L[ld]["t_amp"] < 0.0
            for ld in ("V1", "V2")
        )
        if coved:
            non_v13 = ("I", "II", "III", "aVL", "aVF", "V4", "V5", "V6")
            widespread_st = sum(abs(L[ld]["min_st"]) > 100.0 for ld in non_v13) >= 2
            lat_t_inv = any(L[ld]["t_amp"] < -100.0 for ld in ("I", "aVL", "V5", "V6"))
            ant_q = sum(L[ld]["q_dur"] > 25.0 and L[ld]["q_amp"] > 75.0 for ld in ("V1", "V2", "V3", "V4"))
            t1_ok = not widespread_st and not lat_t_inv and ant_q < 2
            t2_ok = (
                (-400.0 < L["V1"]["st_delta_40"] < 0.0 and -400.0 < L["V2"]["st_delta_40"] < 0.0)
                or sum(L[ld]["s_dur"] >= 40.0 for ld in _LATERAL_S_LEADS) <= 3
            )
            brug1 = t1_ok and t2_ok

    # Step 6: Conduction defects.
    lat_s40 = sum(L[ld]["s_dur"] > 40.0 for ld in _LATERAL_S_LEADS)
    lat_s60 = sum(L[ld]["s_dur"] > 60.0 for ld in _LATERAL_S_LEADS)

    # RBBB (Tests 1-3).
    rbbb = False
    if not brug1:
        v1 = L["V1"]
        no_term_s_v1 = (v1["sp_amp"] == 0.0) if v1["rp_amp"] > 0 else (v1["s_amp"] == 0.0)
        eff_s = v1["s_amp"] + v1["min_st"]
        r_v1 = max(v1["r_amp"], 1e-6)
        rbbb_t1 = (
            qrs > 120.0
            and lat_s40 >= 2
            and v1["qrs_area"] > 0.0
            and (
                no_term_s_v1
                or (eff_s < 100.0 and eff_s < v1["r_amp"])
                or (eff_s / r_v1 < 0.30)
                or (eff_s / r_v1 < 0.50 and (qrs > 130.0 or (qrs_axis is not None and qrs_axis < 100.0)))
            )
        )
        rbbb_t2 = (
            qrs > 108.0
            and v1["qrs_area"] > 0.0
            and (v1["r_dur"] > 60.0 or v1["rp_dur"] > 60.0)
            and lat_s60 >= 3
        )
        rbbb_t3 = (
            qrs > 130.0
            and L["V2"]["qrs_area"] > 0.0
            and lat_s40 >= 2
            and (v1["r_amp"] > 0.0 or v1["rp_amp"] > 0.0)
            and no_term_s_v1
        )
        rbbb = rbbb_t1 or rbbb_t2 or rbbb_t3

    # LBBB & silent-LBBB.
    lbbb = False
    if not rbbb:
        area_ok = any(L[ld]["qrs_area"] > 0.25 * (qrs * L[ld]["max_r"]) for ld in ("I", "V6"))
        area40_cnt = sum(L[ld]["qrs_area"] > 0.40 * (qrs * L[ld]["max_r"]) for ld in ("I", "aVL", "V6"))
        v12_neg = L["V1"]["qrs_balance"] < 0.0 and L["V2"]["qrs_balance"] < 0.0
        v12_qs80 = (L["V1"]["q_dur"] > 80.0 or L["V1"]["s_dur"] > 80.0) and (L["V2"]["q_dur"] > 80.0 or L["V2"]["s_dur"] > 80.0)
        no_lat_q = sum(L[ld]["q_amp"] == 0.0 for ld in ("I", "V5", "V6")) >= 2
        broad_r_any = any(L[ld]["r_dur"] + L[ld]["rp_dur"] > 100.0 for ld in ("I", "V5", "V6"))
        sum_r_lat = sum(L[ld]["r_dur"] + L[ld]["rp_dur"] for ld in ("I", "aVL", "V6"))
        lbbb = bool(
            qrs > 120.0
            and area_ok
            and v12_neg
            and v12_qs80
            and no_lat_q
            and broad_r_any
            and (qrs > 160.0 or (qrs > 140.0 and sum_r_lat > 240.0) or (sum_r_lat > 240.0 and area40_cnt >= 2))
        )
    silent_lbbb = bool(not lbbb and not rbbb and L["V1"]["qrs_balance"] < 0.0 and qrs > 140.0)
    complete_lbbb = lbbb or silent_lbbb

    # IVCB.
    ivcb = bool(qrs >= 125.0 and not rbbb and not lbbb)

    # Incomplete blocks & RSR (skipped if RBBB, LBBB, or IVCB).
    rsr = irbbb = ilbbb = False
    if not (rbbb or lbbb or ivcb):
        if not brug1:
            v1 = L["V1"]
            rsr = bool(
                qrs > 88.0
                and v1["q_dur"] > 0.0
                and (
                    (v1["r_dur"] > 20.0 and (v1["r_amp"] - v1["stj"]) > 200.0 and v1["s_amp"] == 0.0)
                    or (v1["rp_dur"] > 20.0 and (v1["rp_amp"] - v1["stj"]) > 200.0 and v1["sp_amp"] == 0.0)
                )
            )
            irbbb = bool(
                91.0 <= qrs <= 120.0
                and lat_s40 >= 2
                and any(
                    (L[ld]["r_dur"] > 30.0 and L[ld]["r_amp"] > 100.0 and L[ld]["s_amp"] == 0.0)
                    or (L[ld]["rp_dur"] > 30.0 and L[ld]["rp_amp"] > 100.0 and L[ld]["sp_amp"] == 0.0)
                    for ld in ("V1", "V2")
                )
            )
        ilbbb = bool(
            105.0 < qrs < 120.0
            and L["V1"]["qrs_balance"] < 0.0
            and L["V2"]["qrs_balance"] < 0.0
            and (L["V1"]["q_dur"] > 80.0 or L["V1"]["s_dur"] > 80.0)
            and (L["V2"]["q_dur"] > 80.0 or L["V2"]["s_dur"] > 80.0)
            and sum(L[ld]["q_amp"] == 0.0 for ld in ("I", "V5", "V6")) >= 2
            and sum(L[ld]["r_dur"] > 60.0 for ld in ("I", "aVL", "V5", "V6")) >= 2
        )

    # Fascicular blocks & BIFB.
    afb = bool(
        not lbbb
        and not ivcb
        and not indax
        and qrs_axis is not None
        and qrs_axis < -45.0
        and L["I"]["r_amp"] > L["I"]["q_amp"]
        and L["aVL"]["r_amp"] > L["aVL"]["q_amp"]
        and L["I"]["q_amp"] > 0.0
        and max(L["II"]["s_amp"], L["II"]["sp_amp"]) > L["II"]["max_r"]
    )
    pfb = bool(
        not lbbb
        and not ivcb
        and not s1s2s3
        and not puld
        and not indax
        and qrs_axis is not None
        and 110.0 <= qrs_axis <= 180.0
        and L["III"]["r_amp"] > L["III"]["q_amp"]
        and L["aVF"]["r_amp"] > L["aVF"]["q_amp"]
        and L["III"]["q_amp"] > 0.0
        and L["aVF"]["q_amp"] > 0.0
    )
    bifb = bool(rbbb and (afb or pfb))
    ivcd = bool(
        118.0 < qrs < 124.0
        and not any((rbbb, complete_lbbb, irbbb, ilbbb, afb, pfb, rsr, ivcb))
    )

    # RBBB / IRBBB + RVE+.
    rbbb_rve = bool(rbbb and L["V1"]["max_r"] > 1500.0 and qrs_axis is not None and qrs_axis > 110.0)
    irbbb_rve = bool(irbbb and L["V1"]["max_r"] > 1000.0 and qrs_axis is not None and qrs_axis > 110.0)

    # Within-domain suppressions.
    if lad:
        if afb:
            suppressed.append("Left axis deviation (suppressed by AFB)")
        else:
            triggered.append("Left axis deviation")
    if rad_stmt:
        if rbbb or pfb:
            suppressed.append(f"{rad_stmt} (suppressed by {'RBBB' if rbbb else 'PFB'})")
        else:
            triggered.append(rad_stmt)
    if puld:
        triggered.append("Pulmonary disease pattern")
        if lowv:
            suppressed.append("Low voltage QRS (suppressed by PULD)")
    elif lowv:
        triggered.append("Low voltage QRS")
    if brug1:
        triggered.append("Brugada pattern, type 1")

    if rbbb_rve:
        triggered.append("Right bundle branch block, plus right ventricular hypertrophy")
    elif rbbb:
        triggered.append("Right bundle branch block")
    elif lbbb:
        triggered.append("Left bundle branch block")
    elif ivcb:
        triggered.append("Nonspecific intraventricular block")
    else:
        if irbbb_rve:
            triggered.append("Incomplete right bundle branch block, plus right ventricular hypertrophy")
        elif irbbb:
            triggered.append("Incomplete right bundle branch block")
        elif rsr:
            triggered.append("RSR' or QR pattern in V1 suggests right ventricular conduction delay")
        if ilbbb:
            if afb:
                suppressed.append("Incomplete left bundle branch block (suppressed by AFB)")
            else:
                triggered.append("Incomplete left bundle branch block")

    if afb:
        triggered.append("Left anterior fascicular block")
    if pfb:
        triggered.append("Left posterior fascicular block")
    if bifb:
        triggered.append("*** Bifascicular block ***")
    if ivcd:
        triggered.append("Nonspecific intraventricular conduction delay")

    return {
        "candidate_statements": triggered,
        "suppressed": suppressed,
        "flags": {
            "rae": rae,
            "lae_possible": lae_possible,
            "lae_definite": lae_definite_heuristic,
            "indax": indax,
            "lowv": lowv,
            "s1s2s3": s1s2s3,
            "puld": puld,
            "brug1": brug1,
            "rsr": rsr,
            "irbbb": irbbb,
            "irbbb_rve": irbbb_rve,
            "rbbb": rbbb,
            "rbbb_rve": rbbb_rve,
            "ilbbb": ilbbb,
            "lbbb": lbbb,
            "silent_lbbb": silent_lbbb,
            "complete_lbbb": complete_lbbb,
            "afb": afb,
            "pfb": pfb,
            "bifb": bifb,
            "ivcd": ivcd,
            "ivcb": ivcb,
        },
        "metrics": {
            "qrs_dur_ms": qrs,
            "p_axis_deg": p_axis,
            "qrs_axis_deg": qrs_axis,
            "puld_points": puld_points,
            "lateral_s_gt_40ms_count": lat_s40,
            "v1_qrs_area": L["V1"]["qrs_area"],
            "v1_qrs_balance": L["V1"]["qrs_balance"],
            "v1_max_r": L["V1"]["max_r"],
        },
    }


def check_conduction_axis_12sl(ecg_path: str) -> dict[str, Any]:
    """Evaluate GE 12SL Adult Contour steps 1-6 (ARM, AE, axis, low voltage, PULD, Brugada, conduction)."""
    analysis = analyze_ecg_12sl(ecg_path)
    rhythm = _eval_rhythm(analysis)
    return _compact_check(_eval_conduction_axis(analysis, rhythm))


# ── 3. Ventricular Hypertrophy (RVH, LVH, BIVH) ──────────────────────────────

def _eval_hypertrophy(analysis: dict[str, Any], cond: dict[str, Any]) -> dict[str, Any]:
    g = analysis["global"]
    L = analysis["leads"]
    cf = cond["flags"]

    qrs = g["qrs_dur_ms"]
    qrs_axis = g["qrs_axis_deg"]
    rbbb = cf["rbbb"]
    lbbb = cf["lbbb"]

    triggered: list[str] = []
    suppressed: list[str] = []

    if lbbb:
        return {
            "skipped": "LBBB stated — GE 12SL skips hypertrophy analysis",
            "candidate_statements": [],
            "suppressed": [],
            "flags": {"rvh": False, "rvh_2st": False, "lvh_any": False, "lvh_definite": False, "lvhr": False, "lvh_qrsw": False, "qrsv": False, "bivh": False},
            "metrics": {},
        }

    # RVH.
    skip_rvh = (
        cf["brug1"]
        or rbbb
        or cf["irbbb_rve"]
        or L["V1"]["qrs_balance"] < 0.0
        or L["V1"]["s_amp"] > 1000.0
        or qrs_axis is None
        or qrs_axis < 60.0
    )
    rvh_points = 0
    rvh_possible = rvh_def = rvh_2st = False
    if not skip_rvh:
        assert qrs_axis is not None
        v1_r = L["V1"]["max_r"]
        pts_v1 = min(3, int(v1_r // 500.0)) if v1_r > 500.0 else 0
        pts_v56 = int(
            (L["V5"]["qrs_balance"] < 0.0 and L["V5"]["s_amp"] > 500.0)
            or (L["V6"]["qrs_balance"] < 0.0 and L["V6"]["s_amp"] > 500.0)
        )
        pts_axis = max(0, min(5, int((min(qrs_axis, 110.0) - 60.0) // 10.0))) if qrs_axis >= 90.0 else 0
        rvh_points = pts_v1 + pts_v56 + int(cf["rae"]) + 1 + pts_axis + int(cf["s1s2s3"])
        rvh_possible = rvh_points >= 3
        rvh_def = rvh_points >= 5

    if (rvh_possible or rvh_def) and qrs < 120.0:
        v123_ok = all(
            (L[ld]["stj"] > L[ld]["stm"] or L[ld]["stj"] > L[ld]["ste"])
            or (L[ld]["stm"] < -100.0 or L[ld]["ste"] < -100.0 or L[ld]["t_amp"] < -100.0)
            for ld in ("V1", "V2", "V3")
        )
        v456_ok = sum(
            L[ld]["stm"] < -100.0 or L[ld]["ste"] < -100.0 or L[ld]["t_amp"] < -100.0
            for ld in ("V4", "V5", "V6")
        ) <= 1
        rvh_2st = v123_ok and v456_ok

    # LVH sub-tests.
    r_avl = L["aVL"]["max_r"]
    vt1_ravl = r_avl > 1100.0

    sokolow = L["V1"]["max_s"] + max(L["V5"]["max_r"], L["V6"]["max_r"])
    vt2_sokolow = sokolow > 3500.0

    cornell_v = L["V3"]["max_s"] + r_avl
    cornell_prod_male = cornell_v * (qrs / 1000.0)
    cornell_prod_female = (cornell_v + 600.0) * (qrs / 1000.0)
    vt3_cornell = bool(cornell_prod_male > 244.0 and not rbbb)

    # LV strain pattern heuristic (GE adult manual omits exact numeric thresholds).
    strain_leads = [
        ld for ld in ("V5", "V6", "I", "aVL")
        if L[ld]["qrs_balance"] > 0.0 and L[ld]["stm"] <= -50.0 and L[ld]["ste"] <= L[ld]["stj"] and L[ld]["t_amp"] <= -100.0
    ]
    lv_strain = len(strain_leads) >= 1

    # Romhilt-Estes.
    re_voltage = bool(
        L["I"]["max_r"] > 2000.0
        or r_avl > 2000.0
        or L["III"]["max_s"] > 2000.0
        or L["V5"]["max_r"] > 3000.0
        or L["V6"]["max_r"] > 3000.0
        or L["V1"]["max_s"] > 3000.0
        or L["V2"]["max_s"] > 3000.0
    )
    re_points = (
        (3 if re_voltage else 0)
        + (3 if lv_strain else 0)
        + (3 if cf["lae_definite"] else 0)
        + (2 if (qrs_axis is not None and qrs_axis <= -30.0) else 0)
        + (1 if (qrs >= 90.0 and not rbbb) else 0)
        + (1 if (L["V5"]["intrinsicoid_ms"] >= 50.0 or L["V6"]["intrinsicoid_ms"] >= 50.0) else 0)
    )
    re_pass = re_voltage and re_points > 5

    wide_qrs = bool(qrs > 115.0 and not rbbb)
    vt_count = int(vt1_ravl) + int(vt2_sokolow) + int(vt3_cornell)

    passing_criteria: list[str] = []
    if vt1_ravl:
        passing_criteria.append("R in aVL")
    if vt2_sokolow:
        passing_criteria.append("Sokolow-Lyon")
    if vt3_cornell:
        passing_criteria.append("Cornell Product")
    if re_pass:
        passing_criteria.append("Romhilt-Estes")

    lvh_definite = bool(
        re_pass
        or (vt_count >= 1 and (lv_strain or cf["lae_definite"]))
        or (vt_count >= 1 and cf["lae_possible"] and wide_qrs)
        or (vt_count >= 2 and (cf["lae_possible"] or wide_qrs))
    )
    lvh_any = lvh_definite or vt_count >= 1
    qrsv = bool(not lvh_definite and vt_count == 1)
    lvhr = bool(lvh_definite and lv_strain)
    lvh_qrsw = bool(lvh_definite and wide_qrs)

    # BIVH.
    bivh = False
    if not rbbb:
        rvh_any = rvh_possible or rvh_def or rvh_2st
        bivh = bool(
            (rvh_any and lvh_any)
            or (qrs_axis is not None and qrs_axis > 90.0 and max(L["V5"]["max_r"], L["V6"]["max_r"]) > 2600.0)
            or (
                L["V1"]["q_amp"] < 500.0
                and L["V1"]["s_amp"] < 500.0
                and L["V1"]["sp_amp"] < 500.0
                and L["V6"]["max_r"] > 2600.0
            )
        )

    def _with_lvh_mods(base: str) -> str:
        if wide_qrs and lv_strain:
            return f"{base} with QRS widening and repolarization abnormality"
        if wide_qrs:
            return f"{base} with QRS widening"
        if lv_strain:
            return f"{base} with repolarization abnormality"
        return base

    if bivh:
        triggered.append(_with_lvh_mods("Biventricular hypertrophy"))
        if rvh_possible or rvh_def or rvh_2st:
            suppressed.append("RVH (suppressed by BIVH)")
        if lvh_any:
            suppressed.append("LVH (suppressed by BIVH)")
    else:
        if rvh_2st:
            triggered.append("Right ventricular hypertrophy with repolarization abnormality")
        elif rvh_def:
            triggered.append("Right ventricular hypertrophy")
        elif rvh_possible:
            triggered.append("Possible Right ventricular hypertrophy")

        crit_suffix = f" ({', '.join(passing_criteria)})" if passing_criteria else ""
        if lvh_definite:
            triggered.append(f"{_with_lvh_mods('Left ventricular hypertrophy')}{crit_suffix}")
        elif vt_count == 3:
            triggered.append(f"Voltage criteria for left ventricular hypertrophy{crit_suffix}")
        elif vt_count == 2:
            triggered.append(f"Moderate voltage criteria for LVH, may be normal variant{crit_suffix}")
        elif vt_count == 1:
            triggered.append(f"Minimal voltage criteria for LVH, may be normal variant{crit_suffix}")

    if lvh_any or rvh_possible or rvh_def or rvh_2st or bivh:
        if cf["lowv"]:
            suppressed.append("Low voltage QRS (suppressed by hypertrophy)")
    if lvh_qrsw:
        for name, flag in (("IRBBB", "irbbb"), ("IVCD", "ivcd"), ("IVCB", "ivcb"), ("ILBBB", "ilbbb")):
            if cf[flag]:
                suppressed.append(f"{name} (suppressed by LVH with QRS widening)")

    return {
        "candidate_statements": triggered,
        "suppressed": suppressed,
        "flags": {
            "rvh": rvh_possible or rvh_def or rvh_2st,
            "rvh_2st": rvh_2st,
            "lvh_any": lvh_any,
            "lvh_definite": lvh_definite,
            "lvhr": lvhr,
            "lvh_qrsw": lvh_qrsw,
            "qrsv": qrsv,
            "bivh": bivh,
        },
        "metrics": {
            "rvh_points": rvh_points,
            "r_in_avl_uv": r_avl,
            "sokolow_lyon_uv": round(sokolow, 1),
            "cornell_product_male_uv_s": round(cornell_prod_male, 1),
            "cornell_product_female_uv_s": round(cornell_prod_female, 1),
            "romhilt_estes_points": re_points,
            "romhilt_estes_voltage_met": re_voltage,
            "wide_qrs_test": wide_qrs,
            "lv_strain_heuristic_leads": strain_leads,
            "passing_lvh_criteria": passing_criteria,
        },
    }


def check_hypertrophy_12sl(ecg_path: str) -> dict[str, Any]:
    """Evaluate GE 12SL Adult Contour step 7 (RVH, LVH voltage/definite, Romhilt-Estes, BIVH)."""
    analysis = analyze_ecg_12sl(ecg_path)
    rhythm = _eval_rhythm(analysis)
    cond = _eval_conduction_axis(analysis, rhythm)
    return _compact_check(_eval_hypertrophy(analysis, cond))


# ── 4. Infarction, ST Elevation/Depression, T Wave, QT, STEMI/CRVI ──────────

def _eval_infarction_repol(
    analysis: dict[str, Any],
    rhythm: dict[str, Any],
    cond: dict[str, Any],
    hyp: dict[str, Any],
) -> dict[str, Any]:
    g = analysis["global"]
    L = analysis["leads"]
    cf = cond["flags"]
    hf = hyp["flags"]

    vr = g["vent_rate_bpm"]
    pr = g["pr_ms"]
    qrs = g["qrs_dur_ms"]
    qtc = g["qtc_bazett_ms"]
    qrs_axis = g["qrs_axis_deg"]
    t_axis = g["t_axis_deg"]

    if cf["lbbb"]:
        return {
            "skipped": "LBBB stated — GE 12SL skips infarction, ST, T, and QT analysis",
            "candidate_statements": [],
            "suppressed": [],
            "metrics": {},
        }

    triggered: list[str] = []
    suppressed: list[str] = []
    rbbb = cf["rbbb"]
    brug1 = cf["brug1"]
    lvh_any = hf["lvh_any"]
    lvhr = hf["lvhr"]
    rvh_2st = hf["rvh_2st"]

    # ── AMI sub-tests 1-8 ────────────────────────────────────────────────────
    v1, v2, v3, v4, v5, v6 = L["V1"], L["V2"], L["V3"], L["V4"], L["V5"], L["V6"]
    q_thr_v4 = 30.0
    if qrs < 120.0 and v4["r_amp"] > 1200.0:
        q_thr_v4 = min(40.0, 30.0 + (v4["r_amp"] - 1200.0) / 100.0)
    elif qrs > 120.0:
        if v1["r_amp"] > 0 and v1["s_amp"] > 0 and v1["r_dur"] > 35.0:
            q_thr_v4 = min(45.0, v1["r_dur"] + 3.0)
        elif v4["r_amp"] > 800.0:
            q_thr_v4 = 35.0

    ami_t1 = v3["q_dur"] > 30.0 and v3["q_amp"] > 75.0
    ami_t2 = v4["q_dur"] > q_thr_v4 and v4["q_amp"] > 75.0
    ami_t3 = v3["q_amp"] >= 100.0 and v3["qrs_balance"] < 0.0
    ami_t4 = v4["q_amp"] >= 100.0 and v4["qrs_balance"] < 0.0
    ami_t5 = v2["q_dur"] > 20.0 and v2["q_amp"] > 200.0 and v3["q_dur"] > 20.0 and v3["q_amp"] > 200.0

    v3_qrs_sum = v3["q_dur"] + v3["r_dur"] + v3["s_dur"]
    v4_qrs_sum = v4["q_dur"] + v4["r_dur"] + v4["s_dur"]
    ami_t6 = bool(
        v3["qrs_deflection"] > 50.0
        and not lvh_any
        and v1["qrs_balance"] < 0.0
        and v2["qrs_balance"] < 0.0
        and (
            (v3_qrs_sum < 50.0 and v3["max_r"] < 200.0 and v3["max_r"] + 25.0 < v2["r_amp"])
            or (v3_qrs_sum > 50.0 and v3["r_amp"] < 200.0 and v3["r_amp"] + 25.0 < v2["r_amp"])
        )
    )
    ami_t7 = bool(
        v3["qrs_deflection"] > 50.0
        and not lvh_any
        and qrs < 120.0
        and v2["q_amp"] == 0.0
        and ((v3_qrs_sum < 50.0 and v3["max_r"] < 100.0) or (v3_qrs_sum > 50.0 and v3["r_amp"] < 100.0))
    )
    ami_t8 = bool(
        v4["qrs_deflection"] >= 50.0
        and not lvh_any
        and v1["qrs_balance"] < 0.0
        and v2["qrs_balance"] < 0.0
        and (
            (v4_qrs_sum < 50.0 and v4["max_r"] + 25.0 < v3["r_amp"])
            or (v4_qrs_sum > 50.0 and v4["r_amp"] < 200.0 and v4["r_amp"] + 25.0 < v3["r_amp"])
        )
    )
    ami_t1_5 = any((ami_t1, ami_t2, ami_t3, ami_t4, ami_t5))
    ami_any_test = ami_t1_5 or ami_t6 or ami_t7 or ami_t8

    silent_lbbb_ami_gate = True
    if qrs > 145.0 and v1["qrs_balance"] < 0.0 and not rbbb:
        silent_lbbb_ami_gate = bool(
            ami_t1_5
            and any(L[ld]["qrs_balance"] > 0.0 and L[ld]["q_dur"] > 30.0 and L[ld]["q_amp"] > 100.0 for ld in _PRECORDIAL_LEADS)
        )

    ami_level: str | None = None  # "cro" | "possible" | "definite"
    if ami_any_test:
        ami_level = "cro"
        if not cf["lowv"] and not cf["ivcb"] and silent_lbbb_ami_gate:
            po_ami = (
                (((v3["r_dur"] < 30 and v3["q_dur"] == 0 and v3["s_dur"] > 40) or v3["q_dur"] > 30)
                 and ((v4["r_dur"] < 45 and v4["q_dur"] == 0 and v4["s_dur"] > 40) or v4["q_dur"] > 35))
                or (v3["r_dur"] < 20 and v3["s_dur"] > 40 and v3["q_dur"] == 0)
                or v3["q_dur"] > 35
                or (v4["r_dur"] < 25 and v4["s_dur"] > 40 and v4["q_dur"] == 0)
                or v4["q_dur"] > 40
            )
            def_ami = (
                (((v3["r_dur"] < 25 and v3["q_dur"] == 0 and v3["s_dur"] > 40) or v3["q_dur"] > 30)
                 and ((v4["r_dur"] < 30 and v4["q_dur"] == 0 and v4["s_dur"] > 40) or v4["q_dur"] > 40))
                or (v3["r_dur"] < 15 and v3["s_dur"] > 40 and v3["q_dur"] == 0)
                or v3["q_dur"] > 40
                or (v4["r_dur"] < 20 and v4["s_dur"] > 40 and v4["q_dur"] == 0)
                or v4["q_dur"] > 50
                or v3["special_t"] < -150.0
            )
            if def_ami:
                ami_level = "definite"
            elif po_ami:
                ami_level = "possible"

    # ── SMI ──────────────────────────────────────────────────────────────────
    smi_level: str | None = None
    if not cf["complete_lbbb"]:
        smi_t1 = v1["q_amp"] > 0 and v1["r_amp"] > 0 and v2["q_dur"] > 30.0
        smi_t2 = v2["q_dur"] > 30.0
        smi_t3 = v2["q_amp"] > 100.0 and (v2["qrs_balance"] < 0.0 or rbbb)
        smi_t4 = (
            v1["q_amp"] == 0.0
            and v2["r_amp"] < v1["r_amp"] - 50.0
            and v2["r_amp"] < 200.0
            and ami_level is None
            and v2["qrs_deflection"] > 50.0
        )
        if any((smi_t1, smi_t2, smi_t3, smi_t4)):
            def_smi = (v2["stm"] > 50.0 and v2["t_amp"] < 0.0 and v2["tp_amp"] < 0.0) or (not cf["ivcb"] and not lvh_any)
            smi_level = "definite" if def_smi else "cro"

    # ── LMI ──────────────────────────────────────────────────────────────────
    lmi_pts = 0
    for ld in ("V5", "V6"):
        m = L[ld]
        qrs_sum = m["q_dur"] + m["r_dur"] + m["s_dur"]
        if not ami_t1_5 and (
            (qrs_sum < 50.0 and m["qrs_deflection"] > 50.0 and m["max_r"] < 100.0)
            or (qrs_sum > 50.0 and m["r_amp"] < 100.0)
        ):
            lmi_pts += 2
    lat_q25 = sum(
        L[ld]["q_dur"] > 25.0
        and L[ld]["q_amp"] > 75.0
        and ((5.0 * L[ld]["q_amp"] > L[ld]["r_amp"]) if ld in ("V5", "V6") else (4.0 * L[ld]["q_amp"] > L[ld]["r_amp"]))
        for ld in ("I", "aVL", "V5", "V6")
    )
    lat_q30 = sum(
        L[ld]["q_dur"] > 30.0
        and L[ld]["q_amp"] > 75.0
        and ((5.0 * L[ld]["q_amp"] > L[ld]["r_amp"]) if ld in ("V5", "V6") else (4.0 * L[ld]["q_amp"] > L[ld]["r_amp"]))
        for ld in ("I", "aVL", "V5", "V6")
    )
    lmi_pts += lat_q25
    lmi_level: str | None = None
    if lat_q30 >= 2:
        lmi_level = "definite"
    elif lmi_pts > 2:
        lmi_level = "possible"

    if lmi_level is not None and v3["q_amp"] == 0.0 and v3["r_amp"] > 200.0 and ami_level is not None:
        suppressed.append("Anterior infarct (suppressed by LMI with R(V3) > 200 uV and no Q)")
        ami_level = None

    # ── IMI (evaluated after preliminary repol flag check) ───────────────────
    # Preliminary repol abnormality check for IMI Test 1.
    prelim_repol_abn = any(
        abs(L[ld]["min_st"]) > 50.0 or L[ld]["special_t"] < -100.0
        for ld in ("I", "II", "aVL", "aVF", "V2", "V3", "V4", "V5", "V6")
    )
    imi_t1 = not prelim_repol_abn
    qrs_t_diff = _angle_diff(qrs_axis, t_axis)
    t_thresh = 50.0 if (qrs_t_diff is not None and qrs_t_diff < 30.0) else 100.0
    imi_t2 = bool(
        qrs_axis is not None
        and qrs_axis > 0.0
        and qrs_t_diff is not None
        and qrs_t_diff < 45.0
        and v5["qrs_balance"] > 0.0
        and all(L[ld]["t_amp"] > t_thresh and L[ld]["max_st"] > -20.0 for ld in ("aVF", "V3", "V4", "V5", "V6"))
        and L["aVF"]["min_st"] < 50.0
        and all(L[ld]["min_st"] < 200.0 for ld in ("V3", "V4", "V5", "V6"))
        and ((L["II"]["r_amp"] > 500.0 and L["II"]["q_amp"] / max(L["II"]["r_amp"], 1.0) < 0.20) or L["aVF"]["r_amp"] > 500.0)
    )
    imi_t3 = bool(imi_t1 and qrs_axis is not None and qrs_axis > 10.0 and qrs < 120.0)
    imi_t4 = False
    if imi_t3:
        avf = L["aVF"]
        qr_dur_ratio = avf["q_dur"] / max(avf["r_dur"], 1.0)
        qr_amp_ratio = avf["q_amp"] / max(avf["r_amp"], 1.0)
        d1 = 40.0 if imi_t2 else 30.0
        d2 = 40.0 if imi_t2 else 35.0
        d3 = 40.0 if imi_t2 else 25.0
        imi_t4 = bool(
            (qrs < 100.0 and avf["q_amp"] > 100.0 and ((avf["q_dur"] > d1 and qr_dur_ratio > 0.20) or avf["q_dur"] > 40.0))
            or (avf["q_amp"] > 75.0 and avf["q_dur"] > 40.0 and qr_amp_ratio > 0.20)
            or (100.0 < qrs < 120.0 and avf["q_amp"] > 75.0 and (avf["q_dur"] > d2 or (avf["q_dur"] > d3 and qr_amp_ratio > 0.20)))
            or (qrs < 120.0 and avf["q_amp"] > 200.0 and avf["q_dur"] > 30.0 and qr_dur_ratio > (1.0 / 3.0))
        )

    skip_imi = imi_t3 and not imi_t4
    imi_mafb = False
    imi_level: str | None = None
    if not skip_imi:
        avf = L["aVF"]
        imi_mafb = bool(avf["q_dur"] + avf["r_dur"] < 20.0 and avf["r_amp"] < 50.0 and cf["afb"])
        cro_imi = any(
            (L[ld]["q_amp"] > 50.0 and L[ld]["q_dur"] > 25.0 and (L[ld]["q_amp"] - min(L[ld]["t_amp"], L[ld]["tp_amp"])) > 0.20 * L[ld]["r_amp"])
            or (L[ld]["q_amp"] > 50.0 and L[ld]["q_dur"] > 20.0 and qrs_axis is not None and (qrs_axis < -45.0 or qrs_axis > 240.0) and avf["max_r"] < 100.0)
            for ld in ("II", "aVF")
        )
        po_imi = any(
            L[ld]["q_amp"] > 75.0
            and (
                (L[ld]["q_dur"] > 35.0 and (L[ld]["q_amp"] - min(L[ld]["t_amp"], L[ld]["tp_amp"])) > 0.20 * L[ld]["r_amp"])
                or (L[ld]["q_dur"] > 30.0 and (L[ld]["q_amp"] - min(L[ld]["t_amp"], L[ld]["tp_amp"])) > 0.25 * L[ld]["r_amp"])
                or (L[ld]["q_dur"] > 25.0 and (L[ld]["q_amp"] - min(L[ld]["t_amp"], L[ld]["tp_amp"])) > (1.0 / 3.0) * L[ld]["r_amp"])
                or (L[ld]["q_dur"] > 20.0 and L[ld]["stj"] > 50.0 and L[ld]["stm"] > 50.0 and L[ld]["special_t"] < -50.0)
                or (L[ld]["q_dur"] > 20.0 and L[ld]["stj"] > 100.0 and L[ld]["stm"] > 100.0 and L[ld]["ste"] + 100.0 > L[ld]["t_amp"])
            )
            for ld in ("II", "aVF")
        )
        # Heuristic definite-IMI upgrade (GE manual omits explicit definite-IMI block).
        inf_path_q = sum(
            L[ld]["q_dur"] >= 40.0 and L[ld]["q_amp"] >= 100.0 and L[ld]["q_amp"] >= 0.25 * max(L[ld]["r_amp"], 1.0)
            for ld in ("II", "III", "aVF")
        )
        def_imi_heuristic = bool(po_imi and inf_path_q >= 2)
        if def_imi_heuristic:
            imi_level = "definite"
        elif po_imi:
            imi_level = "possible"
        elif cro_imi:
            imi_level = "cro"

    # ── IPMI & POSTMI ────────────────────────────────────────────────────────
    ipmi = False
    postmi = False
    qespmi = False
    pmi2 = False
    if imi_level is not None and v1["q_amp"] == 0.0 and v2["q_amp"] == 0.0 and qrs < 120.0 and not rbbb:
        ipmi = bool(
            (v1["r_dur"] > 35.0 and v2["r_dur"] > 35.0 and v1["qrs_balance"] > 0.0 and v2["qrs_balance"] > 0.0)
            or (v2["qrs_balance"] > 0.0 and v2["max_st"] < -50.0)
            or any(L[ld]["r_dur"] > 40.0 and L[ld]["r_amp"] > 200.0 and L[ld]["max_st"] < -100.0 for ld in ("V1", "V2"))
            or (v3["qrs_balance"] > 0.0 and v3["max_st"] < -100.0 and v2["max_st"] < -50.0)
            or (v1["max_st"] < -50.0 and v2["max_st"] < -50.0 and v3["max_st"] < -50.0)
        )
    if not ipmi and qrs < 120.0 and not (rbbb or cf["irbbb"] or hf["rvh"]):
        pt1 = v2["r_amp"] > 700.0 and v3["r_amp"] > 700.0 and v2["r_amp"] > 3.0 * v2["s_amp"] and v3["r_amp"] > 3.0 * v3["s_amp"]
        pt2 = (v1["qrs_balance"] > 0.0 and v2["qrs_balance"] > 0.0) or (v2["qrs_balance"] > 0.0 and v3["qrs_balance"] > 0.0)
        pt3 = v1["max_st"] < -100.0 or v2["max_st"] < -100.0
        pt4 = v1["t_amp"] > 0.0 or v2["t_amp"] > 0.0
        v1_rs = v1["r_amp"] / max(v1["s_amp"], 1.0)
        pmi1 = bool(
            (pt2 or (pt1 and pt4))
            and not pt3
            and (
                (v1_rs > 0.5 and v1["r_amp"] > 100.0 and v1["r_dur"] > 20.0)
                or (v1_rs > (1.0 / 3.0) and v1["r_amp"] > 100.0 and v1["r_dur"] > 40.0)
            )
            and v1["t_amp"] > 0.0
            and v2["t_amp"] > 200.0
            and v3["t_amp"] > 200.0
            and not lvh_any
        )
        pmi2 = pt2 and pt3 and pt4
        if (pmi1 or pmi2) and imi_level is not None:
            ipmi = True
        elif pmi2:
            postmi = True
        elif pmi1:
            qespmi = True

    any_mi = any((ami_level, smi_level, lmi_level, imi_level, imi_mafb, ipmi, postmi))

    # ── Step 9: ST Elevation (NST_ELEV, SERYR1, Pericarditis, Injury) ───────
    skip_ste = rbbb and vr > 120.0
    nst_elev = False
    seryr1 = False
    pcard_level: str | None = None
    ant_inj = lat_inj = inf_inj = False

    if not skip_ste:
        if not (brug1 or rbbb or any_mi) and qrs < 120.0:
            nst_elev = sum(
                L[ld]["stj"] > 50.0 and L[ld]["stm"] > 50.0 and L[ld]["ste"] > 50.0 and L[ld]["slope_qrs_to_j"] > L[ld]["slope_st"]
                for ld in ("I", "II", "III", "aVF", "V3", "V4", "V5", "V6")
            ) >= 2

        # EREP helpers 1, 1A, 3, 4, 5, 6 -> SERYR1.
        erep_v = [ld for ld in _PRECORDIAL_LEADS if L[ld]["qrs_balance"] > 0.0 and L[ld]["stj"] >= 75.0 and L[ld]["stm"] >= 75.0]
        erep_f = [ld for ld in ("I", "II", "III", "aVL", "aVF") if L[ld]["qrs_balance"] > 0.0 and L[ld]["min_st"] >= 50.0]
        erep_leads = erep_v + erep_f
        erep_sum = sum(L[ld]["min_st"] for ld in erep_leads)
        erep_1a = len(erep_leads) >= 3 and erep_sum >= 450.0
        erep_3 = bool(
            erep_1a
            and 370.0 <= qtc <= 460.0
            and not any((brug1, cf["irbbb"], cf["ilbbb"], rbbb, hf["rvh"], lvh_any, any_mi))
            and qrs < 120.0
        )
        erep_4 = bool(
            erep_1a
            and not any((brug1, rbbb, any_mi))
            and any(
                L[ld]["qrs_balance"] > 0.0 and L[ld]["min_st"] > (100.0 if ld in _FRONTAL_LEADS else 200.0)
                for ld in ("I", "II", "III", "aVL", "aVF", "V2", "V3", "V4", "V5", "V6")
            )
        )
        non_avr_v1 = ("I", "II", "III", "aVL", "aVF", "V2", "V3", "V4", "V5", "V6")
        erep_5 = bool(
            (sum(L[ld]["max_st"] < -50.0 for ld in non_avr_v1) >= 1 and sum(L[ld]["max_st"] < 20.0 for ld in non_avr_v1) >= 2)
            or sum(L[ld]["max_st"] < 0.0 for ld in non_avr_v1) >= 2
        )
        erep_6 = bool(
            any(L[ld]["t_amp"] < 0.0 or L[ld]["tp_amp"] < -50.0 for ld in ("I", "II", "aVF", "V3", "V4", "V5", "V6"))
            or (
                min(L["aVL"]["t_amp"], L["aVL"]["tp_amp"]) < -100.0
                and (
                    (qrs_axis is not None and qrs_axis < 50.0)
                    or (
                        any(L[ld]["min_st"] > 100.0 for ld in ("II", "III", "aVF"))
                        and any(L[ld]["min_st"] < 50.0 for ld in ("V5", "V6"))
                    )
                )
            )
        )
        if erep_1a and (erep_3 or erep_4) and (erep_5 or erep_6):
            seryr1 = True

        # Pericarditis.
        if not any_mi and qrs <= 120.0:
            pc_cnt_po = (
                sum(L[ld]["stj"] > 75.0 and L[ld]["stm"] > 75.0 for ld in ("I", "II", "aVF"))
                + sum(L[ld]["stj"] > 90.0 and L[ld]["stm"] > 90.0 for ld in ("V2", "V3", "V4", "V5", "V6"))
            )
            pc_ratio = sum(L[ld]["t_amp"] > 0.0 and L[ld]["stj"] > 0.25 * L[ld]["t_amp"] for ld in ("I", "II", "V4", "V5", "V6"))
            pc_no_dep = all(L[ld]["stj"] > -100.0 and L[ld]["stm"] > -100.0 and L[ld]["t_amp"] > 0.0 for ld in non_avr_v1)
            if pc_cnt_po >= 5 and pc_ratio >= 4 and pc_no_dep:
                pc_cnt_def = (
                    sum(L[ld]["stj"] >= 90.0 and L[ld]["stm"] >= 90.0 for ld in ("I", "II", "aVF"))
                    + sum(L[ld]["stj"] >= 110.0 and L[ld]["stm"] >= 110.0 for ld in ("V2", "V3", "V4", "V5", "V6"))
                )
                pcard_level = "definite" if pc_cnt_def >= 5 else "possible"

        # Injury pattern tests 1-6 (skipped if pericarditis).
        if pcard_level is None:
            def _st_limit(ld: str) -> float:
                if ld in _FRONTAL_LEADS or (ld in ("V5", "V6") and (L[ld]["r_amp"] - L[ld]["s_amp"]) >= 0.0):
                    return 100.0
                return 200.0

            inj_t1 = (
                all(L[ld]["qrs_balance"] < 1000.0 for ld in _FRONTAL_LEADS)
                and all(L[ld]["qrs_balance"] < 2000.0 for ld in _PRECORDIAL_LEADS)
            )
            elevated_leads: set[str] = set()
            inj_t2_any = False
            inj_flag = False
            for ld in non_avr_v1:
                m = L[ld]
                lim = _st_limit(ld)
                is_elev = m["min_st"] > lim
                if not is_elev:
                    continue
                is_frontal = ld in _FRONTAL_LEADS
                t2 = (
                    m["qrs_balance"] > 0.0
                    or (not is_frontal and m["qrs_deflection"] < 1500.0)
                    or (is_frontal and m["qrs_deflection"] < 1000.0)
                    or (m["qrs_balance"] < 0.0 and m["max_s"] / max(m["qrs_deflection"], 1.0) < 0.75)
                )
                if t2:
                    inj_t2_any = True
                skip_t3 = (brug1 and ld in ("V2", "V3", "V4")) or (rhythm["flags"]["flutter"] and ld in ("II", "III", "aVF"))
                t3 = False
                if not skip_t3:
                    bal_ratio = m["qrs_balance"] / max(m["qrs_deflection"], 1.0)
                    t3 = bool(
                        (120.0 < qrs < 130.0 and m["qrs_balance"] > 0.0 and bal_ratio > 0.15)
                        or (130.0 < qrs < 150.0 and bal_ratio > 0.25)
                        or (qrs > 150.0 and bal_ratio > 0.50)
                        or (qrs < 120.0 and m["qrs_balance"] != 0.0 and m["min_st"] > (100.0 if is_frontal else 200.0))
                    )
                if t2 or t3:
                    elevated_leads.add(ld)
                if inj_t1:
                    if (
                        (not is_frontal and m["min_st"] > 300.0)
                        or (not is_frontal and m["qrs_deflection"] < 1000.0 and m["min_st"] > 200.0)
                        or (is_frontal and m["min_st"] > 200.0)
                        or (is_frontal and m["qrs_deflection"] < 750.0 and m["min_st"] > 100.0)
                        or (m["t_amp"] > 0.0 and m["min_st"] > 0.5 * m["t_amp"])
                    ):
                        inj_flag = True
                if t3:
                    if (
                        ((not is_frontal and m["stj"] > 100.0 and m["stm"] > 100.0) or (is_frontal and m["stj"] > 50.0 and m["stm"] > 50.0))
                        and ((m["tp_amp"] < -150.0 and abs(m["tp_amp"]) > abs(m["t_amp"]) / 8.0) or m["t_amp"] < 0.0)
                    ):
                        inj_flag = True

            # Test 5: reciprocal depression.
            c5a = sum(L[ld]["max_st"] < -100.0 for ld in non_avr_v1)
            c5b = sum(L[ld]["max_st"] < -50.0 for ld in non_avr_v1)
            c5c = sum(L[ld]["max_st"] < 0.0 for ld in non_avr_v1)
            inj_t5 = (inj_t1 or inj_t2_any) and (c5a > 0 or c5b > 2 or (c5b > 1 and c5c > 3))
            if inj_t5:
                inj_flag = True

            if lvhr:
                inj_flag = False
            elif not inj_t5 and inj_flag and not any_mi and hf["qrsv"]:
                seryr1 = True
                inj_flag = False

            if inj_flag:
                ant_inj = any(ld in elevated_leads for ld in ("V2", "V3", "V4"))
                lat_inj = any(ld in elevated_leads for ld in ("I", "aVL", "V5", "V6"))
                inf_inj = any(ld in elevated_leads for ld in ("II", "aVF"))

            # Sensitive Concomitant-Repolarization Anterior Injury (pp. 95-96).
            if not ant_inj and not brug1 and not any((lvh_any, rbbb, cf["irbbb"], cf["ivcb"])) and qrs < 140.0 and vr < 100.0:
                inf_t_inv = any(L[ld]["t_amp"] < -100.0 or L[ld]["tp_amp"] < -100.0 for ld in ("II", "aVF"))
                inf_std_leads = [ld for ld in ("II", "III", "aVF") if min(L[ld]["stj"], L[ld]["stm"], L[ld]["ste"]) < -20.0]
                inf_down_cnt = sum(
                    L[ld]["ste"] < L[ld]["stm"] < L[ld]["stj"] and L[ld]["ste"] < -20.0
                    for ld in ("II", "III", "aVF")
                )
                pts = 0
                for ld in ("V2", "V3", "V4"):
                    d = L[ld]["qrs_deflection"]
                    thr = 100.0 if d <= 500 else 150.0 if d <= 1000 else 200.0 if d <= 1500 else 250.0 if d <= 2000 else 300.0
                    if inf_std_leads and inf_t_inv and inf_down_cnt >= 1:
                        thr -= 25.0
                    lp = 0
                    if L[ld]["min_st"] > thr:
                        lp += 1
                    if inf_down_cnt >= 2 and inf_t_inv:
                        lp += 1
                    if d < 500.0 and L[ld]["min_st"] > 200.0:
                        lp += 1
                    if thr < 250.0 and L[ld]["min_st"] > 300.0:
                        lp += 1
                    pts += min(4, lp)
                if pts >= 2 and (bool(inf_std_leads) or inf_t_inv):
                    ant_inj = True

    # Apply injury-based upgrades & acute dating to MIs.
    if ami_level is not None and ant_inj:
        ami_level = "definite"
    if lmi_level == "possible" and lat_inj:
        lmi_level = "definite"

    ami_acute = bool(
        ami_level is not None
        and (ant_inj or any(L[ld]["min_st"] > 200.0 and L[ld]["t_amp"] > 0.0 and L[ld]["ste"] < L[ld]["t_amp"] for ld in ("V2", "V3", "V4")))
    )
    smi_acute = bool(
        smi_level is not None
        and (ant_inj or (v2["min_st"] > 200.0 and v2["t_amp"] > 0.0 and v2["ste"] < v2["t_amp"]))
    )
    lmi_acute = bool(lmi_level is not None and lat_inj)
    imi_acute = bool(imi_level is not None and inf_inj)
    ipmi_acute = bool(ipmi and (imi_acute or v2["max_st"] < -100.0 or (pmi2 and v2["max_st"] < -50.0)))
    postmi_acute = bool(postmi and pmi2 and v2["max_st"] < -50.0)

    def _mi_text(name: str, level: str, acute: bool) -> str:
        prefix = "Cannot rule out " if level == "cro" else "Possible " if level == "possible" else ""
        date = ", possibly acute" if acute else ", age undetermined"
        return f"{prefix}{name}{date}"

    # Emit combined / standalone MI statements.
    emitted_mi_acute = False
    emitted_mi_au = False
    if ami_level and lmi_level:
        lvl = "possible" if (ami_level in ("cro", "possible") and lmi_level == "possible") else "definite"
        ac = ami_acute or lmi_acute
        triggered.append(_mi_text("Anterolateral infarct", lvl, ac))
        emitted_mi_acute |= ac
        emitted_mi_au |= not ac
    elif ami_level and smi_level:
        lvl = "definite" if ("definite" in (ami_level, smi_level)) else "possible" if ami_level == "possible" else "cro"
        ac = ami_acute or smi_acute
        triggered.append(_mi_text("Anteroseptal infarct", lvl, ac))
        emitted_mi_acute |= ac
        emitted_mi_au |= not ac
    else:
        if smi_level:
            triggered.append(_mi_text("Septal infarct", smi_level, smi_acute))
            emitted_mi_acute |= smi_acute
            emitted_mi_au |= not smi_acute
        if ami_level:
            triggered.append(_mi_text("Anterior infarct", ami_level, ami_acute))
            emitted_mi_acute |= ami_acute
            emitted_mi_au |= not ami_acute
        if lmi_level:
            triggered.append(_mi_text("Lateral infarct", lmi_level, lmi_acute))
            emitted_mi_acute |= lmi_acute
            emitted_mi_au |= not lmi_acute

    if ipmi:
        triggered.append(_mi_text("Inferior-posterior infarct", "definite", ipmi_acute))
        emitted_mi_acute |= ipmi_acute
        emitted_mi_au |= not ipmi_acute
    elif imi_level:
        triggered.append(_mi_text("Inferior infarct", imi_level, imi_acute))
        emitted_mi_acute |= imi_acute
        emitted_mi_au |= not imi_acute
    elif imi_mafb:
        triggered.append("Cannot rule out Inferior infarct (masked by fascicular block?)")

    if postmi:
        triggered.append(_mi_text("Posterior infarct", "definite", postmi_acute))
        emitted_mi_acute |= postmi_acute
        emitted_mi_au |= not postmi_acute
    elif qespmi:
        triggered.append("Increased R/S ratio in V1, consider early transition or posterior infarct")

    # Separate injury statements (when no MI in that territory already absorbed it).
    sep_ant = ant_inj and not (ami_level or smi_level)
    sep_lat = lat_inj and not lmi_level
    sep_inf = inf_inj and not (imi_level or ipmi)
    injury_emitted: list[str] = []
    if sep_ant and sep_lat and sep_inf:
        injury_emitted.extend([
            "ST elevation, consider anterolateral injury or acute infarct",
            "ST elevation, consider inferior injury or acute infarct",
        ])
    elif sep_ant and sep_lat:
        injury_emitted.append("ST elevation, consider anterolateral injury or acute infarct")
    elif sep_inf and sep_lat:
        injury_emitted.append("ST elevation, consider inferolateral injury or acute infarct")
    else:
        if sep_ant:
            injury_emitted.append("ST elevation, consider anterior injury or acute infarct")
        if sep_lat:
            injury_emitted.append("ST elevation, consider lateral injury or acute infarct")
        if sep_inf:
            injury_emitted.append("ST elevation, consider inferior injury or acute infarct")

    if pcard_level == "definite":
        triggered.append("Acute pericarditis")
    elif pcard_level == "possible":
        triggered.append("Possible Acute pericarditis")
    elif injury_emitted:
        triggered.extend(injury_emitted)
    elif seryr1:
        triggered.append("ST elevation, consider early repolarization, pericarditis, or injury")

    # ── Step 10: ST Depression ───────────────────────────────────────────────
    max_ste_all = max(L[ld]["max_st"] for ld in (*_FRONTAL_LEADS, *_PRECORDIAL_LEADS) if ld != "aVR")
    max_std_all = max(-L[ld]["min_st"] for ld in (*_FRONTAL_LEADS, *_PRECORDIAL_LEADS) if ld != "aVR")
    any_injury = bool(injury_emitted or ant_inj or lat_inj or inf_inj)
    skip_stdep_global = bool(qrs > 125.0 or (vr > 120.0 and rbbb) or ((emitted_mi_acute or any_injury) and max_ste_all > max_std_all))

    jst_stmt: str | None = None
    nst_dep = False
    stdep2 = False
    subendo_stmts: list[str] = []

    if not skip_stdep_global:
        if not any((lvhr, rvh_2st, nst_elev, rbbb, brug1, any_mi, any_injury)):
            non_avr = [ld for ld in (*_FRONTAL_LEADS, *_PRECORDIAL_LEADS) if ld != "aVR"]
            if sum(L[ld]["stj"] < -100.0 and L[ld]["ste"] >= 0.0 for ld in non_avr) >= 2:
                jst_stmt = "Junctional ST depression, probably normal"
            elif sum(L[ld]["stj"] < -100.0 and L[ld]["ste"] >= 0.5 * L[ld]["stj"] for ld in non_avr) >= 2:
                jst_stmt = "Junctional ST depression, probably abnormal"

        if not any((lvhr, rvh_2st, nst_elev, rbbb, brug1)):
            t1_leads = ("I", "II", "aVL", "V2", "V3", "V4", "V5", "V6")
            nst_t1 = (
                sum(min(L[ld]["stm"], L[ld]["ste"]) < min(L[ld]["stj"], -50.0) for ld in t1_leads) >= 2
                or (
                    vr < 100.0
                    and pr < 200.0
                    and sum(
                        min(L[ld]["stm"], L[ld]["ste"]) < min(L[ld]["stj"], L[ld]["p_onset_amp"] - 50.0, -25.0)
                        and L[ld]["t_amp"] > L[ld]["stm"] + 100.0
                        for ld in t1_leads
                    ) >= 2
                )
            )
            t2_leads = ("I", "II", "aVL", "aVF", "V4", "V5", "V6")
            nst_t2 = sum(
                (L[ld]["stj"] < -50.0 and L[ld]["ste"] < 0.0) or (L[ld]["ste"] < min(L[ld]["stj"], L[ld]["stm"]) - 25.0)
                for ld in t2_leads
            ) >= 2
            nst_dep = nst_t1 or nst_t2

        if not (lvhr or rvh_2st):
            dep2_leads = ("I", "II", "aVL", "aVF", "V5", "V6") if rbbb else ("I", "II", "aVL", "aVF", "V2", "V3", "V4", "V5", "V6")
            stdep2 = sum(L[ld]["stj"] <= -100.0 and L[ld]["stm"] <= -100.0 for ld in dep2_leads) >= 2

        # Regional subendocardial injury.
        sub_sep = not (smi_level or postmi) and any(L[ld]["stj"] < -200.0 and L[ld]["stm"] < -200.0 for ld in ("V1", "V2"))
        sub_ant = not (ami_level or postmi or lvhr) and any(L[ld]["stj"] < -200.0 and L[ld]["stm"] < -200.0 for ld in ("V3", "V4"))
        sub_lat = not (lmi_level or lvhr) and (
            any(L[ld]["stj"] < -200.0 and L[ld]["stm"] < -200.0 for ld in ("V5", "V6"))
            or any(L[ld]["stj"] < -100.0 and L[ld]["stm"] < -100.0 for ld in ("I", "aVL"))
        )
        if imi_level and L["III"]["stj"] > 100.0:
            sub_lat = False
        sub_inf = not (imi_level or lvhr) and any(L[ld]["stj"] < -100.0 and L[ld]["stm"] < -100.0 for ld in ("II", "aVF"))

        if sub_sep and sub_ant:
            subendo_stmts.append("Marked ST abnormality, possible anteroseptal subendocardial injury")
            if sub_lat:
                subendo_stmts.append("Marked ST abnormality, possible lateral subendocardial injury")
            if sub_inf:
                subendo_stmts.append("Marked ST abnormality, possible inferior subendocardial injury")
        elif sub_ant and sub_lat and not sub_sep:
            subendo_stmts.append("Marked ST abnormality, possible anterolateral subendocardial injury")
            if sub_inf:
                subendo_stmts.append("Marked ST abnormality, possible inferior subendocardial injury")
        elif sub_inf and sub_lat and not (sub_sep or sub_ant):
            subendo_stmts.append("Marked ST abnormality, possible inferolateral subendocardial injury")
        else:
            if sub_sep:
                subendo_stmts.append("Marked ST abnormality, possible septal subendocardial injury")
            if sub_ant:
                subendo_stmts.append("Marked ST abnormality, possible anterior subendocardial injury")
            if sub_lat:
                subendo_stmts.append("Marked ST abnormality, possible lateral subendocardial injury")
            if sub_inf:
                subendo_stmts.append("Marked ST abnormality, possible inferior subendocardial injury")

    # ── Step 11: T Wave Abnormalities ────────────────────────────────────────
    nst = nst_elev or nst_dep
    skip_t_global = bool(lvhr or any_injury or cf["complete_lbbb"] or subendo_stmts)
    nt = False
    aqrst = False
    ischemia_stmts: list[str] = []

    if not skip_t_global:
        # Regional ischemia.
        at = mat = lt = mlt = it = mit = False
        if not any((ami_level, postmi, rbbb, brug1, rvh_2st)):
            at = sum(L[ld]["special_t"] <= -100.0 for ld in ("V2", "V3", "V4")) >= 2
            mat = sum(L[ld]["special_t"] <= -500.0 for ld in ("V2", "V3", "V4")) >= 2
        if lmi_level is None:
            lat_leads = [ld for ld in ("I", "aVL", "V4", "V5", "V6") if not (ld == "aVL" and L["aVL"]["qrs_balance"] < 0.0)]
            lt = sum(L[ld]["special_t"] < -100.0 for ld in lat_leads) >= 2
            mlt = sum(L[ld]["special_t"] < -500.0 for ld in ("I", "aVL", "V5", "V6") if ld in lat_leads) >= 1
        if imi_level is None and not ipmi:
            inf_leads = ["II"] + (["aVF"] if L["aVF"]["qrs_balance"] > 0.0 else [])
            it = any(L[ld]["special_t"] < -100.0 for ld in inf_leads)
            mit = any(L[ld]["special_t"] <= -500.0 for ld in inf_leads)

        st_prefix = "ST & " if nst else ""
        if at and lt:
            marked = "Marked " if (mat or mlt) else ""
            ischemia_stmts.append(f"{st_prefix}{marked}T wave abnormality, consider anterolateral ischemia")
            if it:
                m_i = "Marked " if mit else ""
                ischemia_stmts.append(f"{st_prefix}{m_i}T wave abnormality, consider inferior ischemia")
        elif it and lt and not at:
            marked = "Marked " if (mit or mlt) else ""
            ischemia_stmts.append(f"{st_prefix}{marked}T wave abnormality, consider inferolateral ischemia")
        else:
            if at:
                ischemia_stmts.append(f"{st_prefix}{'Marked ' if mat else ''}T wave abnormality, consider anterior ischemia")
            if lt:
                ischemia_stmts.append(f"{st_prefix}{'Marked ' if mlt else ''}T wave abnormality, consider lateral ischemia")
            if it:
                ischemia_stmts.append(f"{st_prefix}{'Marked ' if mit else ''}T wave abnormality, consider inferior ischemia")

        # Nonspecific T wave abnormality (NT) and AQRST.
        if not any((any_mi, rbbb, brug1)):
            nt_cnt = 0
            v3_passed = False
            for ld in ("V6", "V5", "V4", "V3"):
                m = L[ld]
                lim = (m["qrs_balance"] / 20.0 + 25.0) if m["qrs_balance"] > 0.0 else 25.0
                if m["special_t"] <= lim and (m["special_t"] < 0.0 or m["t_amp"] < 200.0):
                    nt_cnt += 1
                    if ld == "V3":
                        v3_passed = True
            if v3_passed:
                lim = (v2["qrs_balance"] / 20.0 + 25.0) if v2["qrs_balance"] > 0.0 else 25.0
                if v2["special_t"] <= lim and (v2["special_t"] < 0.0 or v2["t_amp"] < 200.0):
                    nt_cnt += 1
            for ld in ("I", "II", "aVL"):
                m = L[ld]
                if m["special_t"] > 150.0 or (ld == "aVL" and m["qrs_balance"] < 0.0):
                    continue
                lim = (m["qrs_balance"] / 20.0 + 25.0) if m["qrs_balance"] > 0.0 else 25.0
                if m["special_t"] <= lim and (m["special_t"] < 0.0 or m["t_amp"] < 200.0):
                    nt_cnt += 1
            nt = nt_cnt >= 3

            if not ischemia_stmts and not nt:
                sdiff = _signed_angle_diff(qrs_axis, t_axis)
                if sdiff is not None and t_axis is not None:
                    aqrst = (sdiff > 60.0 and t_axis < 0.0) or (sdiff < -60.0 and t_axis > 90.0)

    # Combine ST/T statements with GE suppressions.
    if subendo_stmts:
        triggered.extend(subendo_stmts)
    elif ischemia_stmts:
        triggered.extend(ischemia_stmts)
    elif stdep2:
        triggered.append("ST depression, consider subendocardial injury")
    elif nst and nt and pcard_level is None:
        triggered.append("Nonspecific ST and T wave abnormality")
    else:
        if nst and not any_mi:
            triggered.append("Nonspecific ST abnormality")
        elif jst_stmt:
            triggered.append(jst_stmt)
        if nt:
            triggered.append("Nonspecific T wave abnormality")
        elif aqrst:
            triggered.append("Abnormal QRS-T angle, consider primary T wave abnormality")

    # ── Step 12: Prolonged QT ────────────────────────────────────────────────
    if not any((cf["ivcb"], rbbb, cf["lbbb"])) and qrs <= 120.0 and vr <= 120.0 and g["t_offset_confidence"] > 0:
        if vr > 100.0:
            qt_thr = 520.0
        elif any_mi or bool(ischemia_stmts):
            qt_thr = 500.0
        elif nt:
            qt_thr = 460.0
        else:
            qt_thr = 480.0
        if qtc >= qt_thr:
            triggered.append("Prolonged QT")

    # ── Step 13: STEMI & CRVI ────────────────────────────────────────────────
    stemi = bool((bool(injury_emitted) and emitted_mi_au) or emitted_mi_acute)
    if stemi:
        triggered.append("** ** ACUTE MI / STEMI ** **")
        if (sep_inf or imi_acute or ipmi_acute) and (L["III"]["stm"] > L["II"]["stm"] or rhythm["flags"]["av_block_high"]):
            triggered.append("Consider right ventricular involvement in acute inferior infarct")

    return {
        "candidate_statements": triggered,
        "suppressed": suppressed,
        "metrics": {
            "qtc_bazett_ms": qtc,
            "t_offset_confidence": g["t_offset_confidence"],
            "imi_gate_skipped": skip_imi,
            "ami_tests_passed": [i for i, ok in enumerate((ami_t1, ami_t2, ami_t3, ami_t4, ami_t5, ami_t6, ami_t7, ami_t8), 1) if ok],
            "lmi_points": lmi_pts,
            "st_elev_max_uv": round(max_ste_all, 1),
            "st_dep_max_uv": round(max_std_all, 1),
            "injury_territories": [name for name, ok in (("anterior", ant_inj), ("lateral", lat_inj), ("inferior", inf_inj)) if ok],
            "stemi": stemi,
        },
    }


def check_infarction_repol_12sl(ecg_path: str) -> dict[str, Any]:
    """Evaluate GE 12SL Adult Contour steps 8-13 (infarction, ST elevation/depression, T wave, QT, STEMI)."""
    analysis = analyze_ecg_12sl(ecg_path)
    rhythm = _eval_rhythm(analysis)
    cond = _eval_conduction_axis(analysis, rhythm)
    hyp = _eval_hypertrophy(analysis, cond)
    return _eval_infarction_repol(analysis, rhythm, cond, hyp)


# ── 5. Statement Validator & Deterministic Classification ────────────────────

# Main findings in adult contour order. Qualifiers cannot stand on their own.
_CONTOUR_STEPS = (
    "ARM",
    "RAE LAE BAE",
    "LAD3 RAD RAD4 RAD5 INDAX",
    "LOWV PULD",
    "BRUG1",
    "RSR IRBBB RBBB ILBBB LBBB AFB PFB BIFB IVCD IVCB",
    "RVH LVH LVH2 QRSV LVH3 BIVH",
    "SMI AMI LMI IMI IPMI POSTMI QESPMI ASMI ALMI",
    "NST PCARD SERYR1 AINJ LINJ IINJ ALINJ ILINJ IIOHAI AIOHAI LIOHAI ALIHAI ILIHAI",
    "JSTN JST STDEP2 SSBINJ ASBINJ LSBINJ ISBINJ MSTDIL MSTDAS MSTDAL",
    "NT NSTT QRST ILT AT MAT LT MLT IT MIT MILT ALT MALT",
    "LNGQT",
    "STEMI CRVI",
)
_STEP = {code: step for step, group in enumerate(_CONTOUR_STEPS, 1) for code in group.split()}
_INFARCTS = {"AMI", "SMI", "LMI", "IMI", "IPMI", "POSTMI", "ASMI", "ALMI"}
_LVH = {"LVH", "LVH2", "LVH3", "QRSV"}
_RADS = {"RAD", "RAD4", "RAD5"}
_INJURIES = {"AINJ", "LINJ", "IINJ", "ALINJ", "ILINJ", "IIOHAI", "AIOHAI", "LIOHAI", "ALIHAI", "ILIHAI"}
_SUBENDO = {"SSBINJ", "ASBINJ", "LSBINJ", "ISBINJ", "MSTDIL", "MSTDAS", "MSTDAL"}
_ISCHEMIAS = {"ILT", "AT", "MAT", "LT", "MLT", "IT", "MIT", "MILT", "ALT", "MALT"}
_PREFIXES = {
    "PO": {"LAE", "RVH", "PCARD", "AMI", "LMI", "IMI", "ASMI", "ALMI"},
    "CRO": {"AMI", "SMI", "IMI", "ASMI", "ALMI"},
    "ST&": _ISCHEMIAS,
}
_SUFFIXES = {
    "AC": _INFARCTS, "AU": _INFARCTS, "MAFB": {"IMI"}, "RVE+": {"RBBB", "IRBBB"},
    "QRSW": {"LVH2", "BIVH"}, "2ST": {"LVH2", "BIVH", "RVH"}, "QRSW-2ST": {"LVH2", "BIVH"},
}


def _contour_finding(codes: list[str]) -> tuple[str, str | None] | None:
    """Recognize one finding with its permitted qualifiers and LVH criteria."""
    prefix = None
    if codes[0] in _PREFIXES:
        if len(codes) < 2 or codes[1] not in _PREFIXES[codes[0]]:
            return None
        prefix, codes = codes[0], codes[1:]
    main, *tail = codes
    if main not in _STEP:
        return None
    suffix = None
    if tail and tail[0] in _SUFFIXES:
        if main not in _SUFFIXES[tail[0]] or (prefix == "PO" and tail[0] == "2ST"):
            return None
        suffix, tail = tail[0], tail[1:]
    if not tail:
        return main, suffix
    if main not in _LVH or tail[0] != "(" or tail[-1] != ")" or len(tail) % 2 == 0:
        return None
    criteria = tail[1:-1:2]
    if not set(criteria) <= {"RAVL", "SOKOLYON", "CORNPROD", "ROMESTES"}:
        return None
    if len(set(criteria)) != len(criteria) or any(c != "," for c in tail[2:-1:2]):
        return None
    return main, suffix


_RHYTHMS = {code for category, _, code in STATEMENTS.values() if category == "Predominant Rhythm"}
_SINUS = {"SRTH", "SBRAD", "MSBRAD", "STACH"}
_ECTOPIC = {"JBRAD", "JR", "JTACH", "EABRAD", "EAR", "EATACH"}
_SECOND_DEGREE = {"MBZI", "MBZII", "SAV"}
_ECTOPY = {"PAC", "PSVC", "PVC", "JESC", "VESC", "FUS"}
_BARE_ECTOPY = {"PAC", "PSVC", "PVC", "FUS"}
_EXCLUSIVE = (
    {"SAR", "MSAR"}, {"SPR", "FAV"}, {"RVR", "SVR"}, {"PVC", "FUS"},
    _SECOND_DEGREE | {"CHB", "AVDIS"}, {"VAVB", "W2T1", "W3T1", "W4T1", "W5T1"},
    {"RAE", "LAE", "BAE"}, {"LAD3", "RAD", "RAD4", "RAD5", "INDAX"},
    {"RBBB", "IRBBB", "LBBB", "ILBBB", "IVCB"}, {"AFB", "PFB"}, _LVH,
    {"AMI", "SMI"}, {"AMI", "LMI"}, {"ASMI", "ALMI"},
    {"IMI", "POSTMI"}, {"IPMI", "POSTMI", "QESPMI"},
    {"JSTN", "JST"}, {"NT", "QRST"},
    {"AT", "MAT", "ALT", "MALT"},
    {"LT", "MLT", "ALT", "MALT", "ILT", "MILT"},
    {"IT", "MIT", "ILT", "MILT"},
)


def _allowed_modifiers(rhythm: str, seen: set[str]) -> set[str]:
    if rhythm == "AFIB":
        return {"RVR", "SVR", "CJP", "ABER"}
    if rhythm == "FLUT":
        return {"VAVB", "W2T1", "W3T1", "W4T1", "W5T1", "ABER"}
    if rhythm == "NSR":
        return {"SAR"}
    if rhythm not in _SINUS | _ECTOPIC:
        return _ECTOPY
    allowed = _ECTOPY | _SECOND_DEGREE | {"CHB", "AVDIS"}
    allowed.update({"SAR", "MSAR", "SPR", "FAV"} if rhythm in _SINUS else {"IRREG"})
    if seen & _SECOND_DEGREE:
        allowed.add("W2T1")
    if "SAV" in seen:
        allowed.update({"W3T1", "W4T1"})
    return allowed


def _valid_modifiers(codes: list[str], rhythm: str, seen: set[str], *, after_rhythm: bool) -> bool:
    """Check complete modifier phrases, including ectopy prefixes and suffixes."""
    for i, code in enumerate(codes):
        following = codes[i + 1] if i + 1 < len(codes) else None
        previous = codes[i - 1] if i else None
        if code == "with":
            if following not in _BARE_ECTOPY:
                return False
        elif code in {"and", ","}:
            if not following or following in CONNECTOR_TOKENS or (not i and not (after_rhythm and code == ",")):
                return False
        elif code in {"OCC", "FREQ"}:
            if following not in {"PAC", "PSVC", "PVC", "CSEC"}:
                return False
        elif code == "CSEC":
            if previous not in {"OCC", "FREQ"} or following != "PVC":
                return False
        elif code == "BIGEM":
            if previous not in {"PAC", "PSVC", "PVC"}:
                return False
        elif code in seen or code not in _allowed_modifiers(rhythm, seen):
            return False
        else:
            seen.add(code)
    return True


# (suppressors, suppressed) sets from GE 12SL skip and post-processing rules.
_SUPPRESSION_RULES: tuple[tuple[set[str], set[str]], ...] = (
    ({"AFB"}, {"LAD3", "ILBBB", "IVCD"}),
    ({"PFB"}, _RADS | {"IVCD"}),
    ({"RBBB"}, _RADS | {"RSR", "IVCD", "RVH", "NST", "JSTN", "JST", "NT", "NSTT", "QRST", "AT", "MAT", "LNGQT"}),
    ({"IRBBB"}, {"RSR", "IVCD"}),
    ({"RVE+"}, {"RVH"}),
    ({"LBBB"}, {"AFB", "PFB", "BIFB", "RSR", "IVCD", "LNGQT"}),
    ({"ILBBB"}, {"IVCD"}),
    ({"IVCB"}, {"AFB", "PFB", "BIFB", "RSR", "IVCD", "LNGQT"}),
    ({"RSR"}, {"IVCD"}),
    ({"BRUG1"}, {"RSR", "IRBBB", "RBBB", "RVH", "JSTN", "JST", "NT", "NSTT", "QRST", "AT", "MAT"}),
    ({"PULD"}, {"LOWV"}),
    ({"RVH"}, _RADS | {"LOWV", "PFB", "RSR", "IVCD"}),
    (_LVH | {"BIVH"}, {"LOWV"}),
    ({"QRSW", "QRSW-2ST"}, {"IRBBB", "IVCD", "IVCB", "ILBBB"}),
    ({"BIVH"}, _LVH | {"RVH"}),
    ({"AMI"}, {"PULD"}),
    ({"LMI"}, _RADS | {"PULD", "PFB"}),
    ({"ALMI"}, {"AMI", "SMI", "LMI", "PULD", "ILBBB", "IVCD"}),
    ({"ASMI"}, {"AMI", "SMI"}),
    ({"IPMI"}, {"IMI", "RVH", "IRBBB", "BIVH"}),
    ({"POSTMI", "QESPMI"}, {"RSR"}),
    ({"PCARD"}, {"SERYR1", "NSTT"} | _INJURIES),
    (_INJURIES, {"SERYR1", "NT", "NSTT", "QRST"} | _ISCHEMIAS),
    (_SUBENDO, {"NST", "JSTN", "JST", "STDEP2", "NT", "NSTT", "QRST"} | _ISCHEMIAS),
    (_ISCHEMIAS, {"NST", "JSTN", "JST", "NT", "QRST", "STDEP2", "NSTT"}),
    ({"STDEP2"}, {"NST", "JSTN", "JST", "NSTT"}),
    ({"NST"}, {"JSTN", "JST"}),
    ({"NSTT"}, {"NST", "NT", "JST", "JSTN", "QRST"}),
)


def validate_12sl_statements(statements: Sequence[str]) -> dict[str, Any]:
    """Validate an ordered candidate list and compute its optional final classification."""
    if isinstance(statements, str):
        statements = statements.splitlines()
    lines = [line.strip() for line in statements if line.strip()]

    invalid: list[str] = []
    seen: set[str] = set()
    findings: list[str] = []
    classes: list[str] = []
    rhythm = None
    step = 0
    severity_order = CLASSIFICATION_RULES["severity_order"]
    severity = severity_order[0]

    for line in lines:
        tokens = parse_12sl(line)
        if tokens is None:
            invalid.append(line)
            continue
        if len(tokens) == 1 and tokens[0] in CLASSIFICATION_STATEMENTS:
            classes.append(line)
            continue

        codes = [STATEMENTS[t][2] if t in STATEMENTS else t for t in tokens]
        next_seen = set(seen)
        next_rhythm = rhythm
        next_step = step
        after_rhythm = False

        if next_rhythm is None:
            if codes[0] == "ACCEL" and codes[1:2] == ["JUNCT-R"]:
                codes = codes[1:]
            if codes[0] not in _RHYTHMS:
                invalid.append(line)
                continue
            next_rhythm, *codes = codes
            next_seen.add(next_rhythm)
            after_rhythm = True
        elif len(codes) == 1 and codes[0] in {"JUNCT-R", "JUNBRAD", "IVR", "WQR", "WQTACH"} and next_seen & {"CHB", "AVDIS"}:
            # Complete block or dissociation can append a ventricular escape rhythm.
            if next_step or next_seen & _RHYTHMS != {next_rhythm}:
                invalid.append(line)
                continue
            next_seen.add(codes[0])
            codes = []
        elif contour := _contour_finding(codes):
            main, suffix = contour
            if main in next_seen or _STEP[main] < next_step or ("LBBB" in next_seen and _STEP[main] > _STEP["LBBB"]):
                invalid.append(line)
                continue
            next_step = _STEP[main]
            next_seen.add(main)
            if suffix == "RVE+" or (main == "LVH2" and suffix in {"QRSW", "QRSW-2ST"}):
                next_seen.add(suffix)
            codes = []

        if codes and (next_step or not _valid_modifiers(codes, next_rhythm, next_seen, after_rhythm=after_rhythm)):
            invalid.append(line)
            continue

        rhythm, step, seen = next_rhythm, next_step, next_seen
        findings.append(line)
        for token in tokens:
            if token in STATEMENTS:
                severity = max(severity, STATEMENTS[token][1], key=severity_order.index)

    warnings = [
        f"{sup} suppresses {tgt} in GE 12SL"
        for suppressors, targets in _SUPPRESSION_RULES
        for sup in sorted(suppressors & seen)
        for tgt in sorted(targets & seen)
        if sup != tgt
    ]
    for group in _EXCLUSIVE:
        if len(group & seen) > 1:
            warnings.append(f"Conflicting statements: {', '.join(sorted(group & seen))}")
    if "BIFB" in seen and not ("RBBB" in seen and seen & {"AFB", "PFB"}):
        warnings.append("BIFB requires RBBB with AFB or PFB in GE 12SL")
    if "CRVI" in seen and "STEMI" not in seen:
        warnings.append("CRVI requires STEMI in GE 12SL")

    findings_valid = bool(findings) and not invalid and not warnings
    classification = CLASSIFICATION_RULES["mapping"][severity]
    if classes and (classes != lines[-1:] or normalize(classes[0]) != normalize(classification)):
        invalid.extend(classes)
    valid = findings_valid and not invalid
    return {
        "valid": valid,
        "findings_valid": findings_valid,
        "invalid_lines": invalid,
        "suppression_warnings": warnings,
        "severity_class": severity,
        "overall_classification": classification,
        "final_statements": [*findings, classification] if valid else [],
    }
