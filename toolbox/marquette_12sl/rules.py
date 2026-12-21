"""GE HealthCare Marquette 12SL ECG Analysis Program (v23, 2056246-002C) adult 12-lead rules.

Scoped to adult 12-lead 500 Hz waveform interpretation (default adult demographics when
age/sex are absent). Excludes pediatric rules, serial comparison, Hi-Spec screening,
ACS Tool, 15-lead V4r rules, undocumented/retired codes, and statements relying on
missing hardware or unspecified manual criteria (electronic pacing [75 kHz hardware],
WPW/delta wave, retrograde conduction, and tall-T-gated early repolarization).
"""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Any

UNITS: dict[str, str] = {
    "amplitude": "microvolts (uV); 100 uV = 0.1 mV = 1 mm at 10 mm/mV",
    "duration_and_intervals": "milliseconds (ms)",
    "heart_rate": "beats per minute (bpm)",
    "axis": "degrees (frontal plane)",
    "area": "uV * ms (1 small ECG box = 100 uV * 40 ms = 4000 uV*ms)",
    "rr_in_qtc": "seconds (s)",
}

MEASUREMENTS: dict[str, str] = {
    "sampling_rate": "QRS detection and global onsets/offsets use 500 Hz.",
    "primary_beat": "Dominant normally-shaped beat type. Representative (median) complex per lead takes the median voltage at each time-aligned sample across primary beats.",
    "global_fiducial_points": "Determined from simultaneous slopes across all 12 leads in order: QRS onset -> QRS offset -> T offset -> P onset/offset. Onset = earliest deflection in any lead; offset = latest deflection in any lead. PR reported only if synchronous P waves exist; PR = 0 otherwise.",
    "significant_wave_area": "Within each demarcated complex per lead, baseline crossings define a significant wave iff area >= 160 uV*ms. Insignificant segments (<160 uV*ms) merge into the adjacent significant wave; leading/trailing isoelectric segments merge into the adjacent wave.",
    "baseline_and_sign": "Median complex is shifted so voltage at QRS onset = 0 uV. All QRS, ST, and T amplitudes reference QRS onset. P and P' reference a baseline linearly interpolated between P onset and P offset. P, P', T, T', STJ, STM, STE are signed (+/- uV). Q, S, S' are stored as POSITIVE magnitudes representing negative deflections.",
    "STJ": "ST voltage at QRS offset (J point) relative to QRS onset, in uV.",
    "STM": "ST voltage at QRS offset + (1/16 * average_RR) relative to QRS onset, in uV.",
    "STE": "ST voltage at QRS offset + (1/8 * average_RR) relative to QRS onset, in uV.",
    "ST_delta_40": "Brugada Test 2 in V1/V2: ST voltage change 40 ms after ST_max (negative for downward-sloping coved ST).",
    "max_R_amplitude": "max(R_amp, R'_amp); maximum positive QRS deflection.",
    "max_S_amplitude": "max(Q_amp, S_amp, S'_amp); maximum negative QRS deflection (positive magnitude).",
    "QRS_balance": "max_R_amplitude - max_S_amplitude (positive if predominantly positive, negative if predominantly negative).",
    "QRS_deflection": "max_R_amplitude + max_S_amplitude (peak-to-peak QRS amplitude).",
    "min_ST_amplitude": "min(STJ, STM).",
    "max_ST_amplitude": "max(STJ, STM); use max(STJ, STM, STE) where explicitly specified (e.g. Brugada Test 1).",
    "special_T_amplitude": "Removes ST offset from T amplitude: base = min(T_amp, T_amp - STE). If T'_amp < 0: special_T = T'_amp. If -70 uV < T_amp < 0 and T'_amp >= 4 * |T_amp|: special_T = T'_amp. If T'_amp == 0 and T_amp < 0: special_T = min(T_amp, T_amp - STE, T_amp - amp_at_T_offset).",
    "QTc_Bazett": "QT_ms / sqrt(RR_sec).",
    "QRS_axis_convention": "-89..-30 = LAD, +90..+109 = rightward, +110..+180 = RAD, +181..+269 = right superior (e.g. +240 deg = -120 deg; +270 deg = -90 deg).",
}

EXECUTION_ORDER: dict[str, list[str]] = {
    "top_level": [
        "1. Rhythm analysis: Predominant rhythm -> Allowed rhythm modifiers",
        "2. Adult contour analysis (steps 1-13)",
        "3. Post-processing: Statement suppressions",
        "4. Overall ECG classification: max severity across remaining statements (N < O < B < A)",
    ],
    "predominant_rhythm_priority": [
        "1. Atrial Flutter (FLUT)",
        "2. Junctional Rhythm with Visible P (JBRAD, JR, JTACH) — adult short PR (<140 ms) + retrograde P axis takes precedence over Ectopic Atrial",
        "3. Ectopic Atrial Rhythm (EABRAD, EAR, EATACH)",
        "4. Sinus Rhythm (MSBRAD, SBRAD, NSR, SRTH, STACH)",
        "5. Junctional Rhythm without Visible P (JUNBRAD, JUNCT-R, ACCEL+JUNCT-R)",
        "6. Atrial Fibrillation (AFIB)",
        "7. Undetermined Rhythm fallback (IVR, WQR, WQTACH, SVT, UR)",
    ],
    "adult_contour_order": [
        "1. Arm Lead Electrode Reversal (ARM)",
        "2. Atrial Enlargement (RAE, PO+LAE, LAE, BAE)",
        "3. Frontal Plane Axis (LAD3, RAD, RAD4, RAD5, INDAX)",
        "4. Low Voltage QRS & Pulmonary Disease Pattern (LOWV, PULD)",
        "5. Brugada Type 1 (BRUG1)",
        "6. Conduction Defects (RSR, IRBBB, IRBBB+RVE+, RBBB, RBBB+RVE+, ILBBB, LBBB, AFB, PFB, BIFB, IVCD, IVCB) -> if LBBB true, skips downstream contour tests",
        "7. Ventricular Hypertrophy (RVH, RVH+2ST, LVH voltage & full LVH + modifiers, BIVH)",
        "8. Infarction (AMI, SMI, LMI, ASMI, ALMI, IMI, IPMI, POSTMI, QESPMI) + infarct dating (AC/AU)",
        "9. ST Elevation (NST elevation, SERYR1, Pericarditis, Injury Patterns)",
        "10. ST Depression (JSTN, JST, NST depression, STDEP2, regional subendocardial injury, Special LVHR+ASBINJ)",
        "11. T Wave Abnormalities (AQRST, NT, regional ischemia / marked ischemia, ST&, NSTT)",
        "12. Prolonged QT (LNGQT)",
        "13. Acute MI / STEMI & RV Involvement (STEMI, CRVI)",
    ],
}

RHYTHM_MODIFIER_MAP: dict[str, list[str]] = {
    "Sinus Rhythm": ["Sinus arrhythmia", "PR interval", "AV block", "Ectopy"],
    "Ectopic Atrial Rhythm (including Junctional with P waves)": ["Irregular rhythm", "AV block", "Ectopy"],
    "Atrial Fibrillation": ["AV block (AFib)", "Ectopy (AFib/Flutter)"],
    "Atrial Flutter": ["AV block (Flutter)", "Ectopy (AFib/Flutter)"],
    "Junctional (no P) and Undetermined rhythms (WQR, IVR, etc.)": ["Ectopy"],
}

CLASSIFICATION_RULES: dict[str, Any] = {
    "severity_order": ("N", "O", "B", "A"),
    "mapping": {
        "N": "Normal ECG",
        "O": "Otherwise normal ECG",
        "B": "Borderline ECG",
        "A": "Abnormal ECG",
    },
    "rule": "Overall ECG classification = highest severity_class (N < O < B < A) among emitted statements (class N modifiers do not elevate severity).",
}

CLASSIFICATION_STATEMENTS: frozenset[str] = frozenset(CLASSIFICATION_RULES["mapping"].values())
CONNECTOR_TOKENS: frozenset[str] = frozenset({"with", "or", "and", ",", "(", ")"})

# 144 active adult 12-lead GE Marquette 12SL statements: text -> (category, severity_class, acronym).
STATEMENTS: dict[str, tuple[str, str, str]] = {
    # Predominant Rhythm
    "Sinus rhythm": ("Predominant Rhythm", "N", "SRTH"),
    "Sinus bradycardia": ("Predominant Rhythm", "O", "SBRAD"),
    "Normal sinus rhythm": ("Predominant Rhythm", "N", "NSR"),
    "Sinus tachycardia": ("Predominant Rhythm", "O", "STACH"),
    "Marked sinus bradycardia": ("Predominant Rhythm", "A", "MSBRAD"),
    "Junctional bradycardia": ("Predominant Rhythm", "A", "JUNBRAD"),
    "Unusual P axis and short PR, probable junctional bradycardia": ("Predominant Rhythm", "A", "JBRAD"),
    "Unusual P axis and short PR, probable junctional rhythm": ("Predominant Rhythm", "A", "JR"),
    "Unusual P axis and short PR, probable junctional tachycardia": ("Predominant Rhythm", "A", "JTACH"),
    "Unusual P axis, possible ectopic atrial bradycardia": ("Predominant Rhythm", "A", "EABRAD"),
    "Unusual P axis, possible ectopic atrial rhythm": ("Predominant Rhythm", "A", "EAR"),
    "Unusual P axis, possible ectopic atrial tachycardia": ("Predominant Rhythm", "A", "EATACH"),
    "Atrial fibrillation": ("Predominant Rhythm", "A", "AFIB"),
    "Atrial flutter": ("Predominant Rhythm", "A", "FLUT"),
    "Wide QRS tachycardia": ("Predominant Rhythm", "A", "WQTACH"),
    "Wide QRS rhythm": ("Predominant Rhythm", "O", "WQR"),
    "Idioventricular rhythm": ("Predominant Rhythm", "A", "IVR"),
    "Junctional rhythm": ("Predominant Rhythm", "A", "JUNCT-R"),
    "Supraventricular tachycardia": ("Predominant Rhythm", "O", "SVT"),
    "Undetermined rhythm": ("Predominant Rhythm", "O", "UR"),
    # Rhythm Modifiers
    "with 1st degree AV block": ("Rhythm Modifiers", "O", "FAV"),
    "with short PR": ("Rhythm Modifiers", "O", "SPR"),
    "with 2nd degree AV block (Mobitz I)": ("Rhythm Modifiers", "A", "MBZI"),
    "with 2nd degree AV block (Mobitz II)": ("Rhythm Modifiers", "A", "MBZII"),
    "with 2nd degree AV block": ("Rhythm Modifiers", "A", "SAV"),
    "with complete heart block": ("Rhythm Modifiers", "A", "CHB"),
    "with variable AV block": ("Rhythm Modifiers", "A", "VAVB"),
    "with AV dissociation": ("Rhythm Modifiers", "A", "AVDIS"),
    "with 2:1 AV conduction": ("Rhythm Modifiers", "A", "W2T1"),
    "with 3:1 AV conduction": ("Rhythm Modifiers", "A", "W3T1"),
    "with 4:1 AV conduction": ("Rhythm Modifiers", "A", "W4T1"),
    "with 5:1 AV conduction": ("Rhythm Modifiers", "A", "W5T1"),
    "with rapid ventricular response": ("Rhythm Modifiers", "N", "RVR"),
    "with slow ventricular response": ("Rhythm Modifiers", "N", "SVR"),
    "with a competing junctional pacemaker": ("Rhythm Modifiers", "A", "CJP"),
    "with undetermined rhythm irregularity": ("Rhythm Modifiers", "O", "IRREG"),
    "with premature ventricular or aberrantly conducted complexes": ("Rhythm Modifiers", "O", "ABER"),
    "with occasional": ("Rhythm Modifiers", "N", "OCC"),
    "with frequent": ("Rhythm Modifiers", "N", "FREQ"),
    "premature supraventricular complexes": ("Rhythm Modifiers", "O", "PSVC"),
    "premature atrial complexes": ("Rhythm Modifiers", "O", "PAC"),
    "premature ventricular complexes": ("Rhythm Modifiers", "O", "PVC"),
    "and consecutive": ("Rhythm Modifiers", "A", "CSEC"),
    "in a pattern of bigeminy": ("Rhythm Modifiers", "O", "BIGEM"),
    "with junctional escape complexes": ("Rhythm Modifiers", "O", "JESC"),
    "with ventricular escape complexes": ("Rhythm Modifiers", "O", "VESC"),
    "fusion complexes": ("Rhythm Modifiers", "O", "FUS"),
    "with sinus arrhythmia": ("Rhythm Modifiers", "N", "SAR"),
    "with marked sinus arrhythmia": ("Rhythm Modifiers", "O", "MSAR"),
    # Technical Problems
    "*** Suspect arm lead reversal, interpretation assumes no reversal": ("Technical Problems", "N", "ARM"),
    # Intraventricular Conduction
    "Right bundle branch block": ("Intraventricular Conduction", "A", "RBBB"),
    "Incomplete right bundle branch block": ("Intraventricular Conduction", "B", "IRBBB"),
    "RSR' or QR pattern in V1 suggests right ventricular conduction delay": ("Intraventricular Conduction", "B", "RSR"),
    "Left bundle branch block": ("Intraventricular Conduction", "A", "LBBB"),
    "Incomplete left bundle branch block": ("Intraventricular Conduction", "B", "ILBBB"),
    "Left anterior fascicular block": ("Intraventricular Conduction", "A", "AFB"),
    "Left posterior fascicular block": ("Intraventricular Conduction", "A", "PFB"),
    "*** Bifascicular block ***": ("Intraventricular Conduction", "A", "BIFB"),
    "Nonspecific intraventricular block": ("Intraventricular Conduction", "A", "IVCB"),
    "Nonspecific intraventricular conduction delay": ("Intraventricular Conduction", "B", "IVCD"),
    "(masked by fascicular block?)": ("Intraventricular Conduction", "N", "MAFB"),
    # Chamber Hypertrophy or Enlargement
    "Right atrial enlargement": ("Chamber Hypertrophy or Enlargement", "B", "RAE"),
    "Left atrial enlargement": ("Chamber Hypertrophy or Enlargement", "B", "LAE"),
    "Biatrial enlargement": ("Chamber Hypertrophy or Enlargement", "A", "BAE"),
    ", plus right ventricular hypertrophy": ("Chamber Hypertrophy or Enlargement", "A", "RVE+"),
    "Right ventricular hypertrophy": ("Chamber Hypertrophy or Enlargement", "A", "RVH"),
    "R in aVL": ("Chamber Hypertrophy or Enlargement", "N", "RAVL"),
    "Sokolow-Lyon": ("Chamber Hypertrophy or Enlargement", "N", "SOKOLYON"),
    "Cornell Product": ("Chamber Hypertrophy or Enlargement", "N", "CORNPROD"),
    "Romhilt-Estes": ("Chamber Hypertrophy or Enlargement", "N", "ROMESTES"),
    "Voltage criteria for left ventricular hypertrophy": ("Chamber Hypertrophy or Enlargement", "A", "LVH"),
    "Left ventricular hypertrophy": ("Chamber Hypertrophy or Enlargement", "A", "LVH2"),
    "Minimal voltage criteria for LVH, may be normal variant": ("Chamber Hypertrophy or Enlargement", "B", "QRSV"),
    "with QRS widening": ("Chamber Hypertrophy or Enlargement", "A", "QRSW"),
    "with repolarization abnormality": ("Chamber Hypertrophy or Enlargement", "A", "2ST"),
    "with QRS widening and repolarization abnormality": ("Chamber Hypertrophy or Enlargement", "A", "QRSW-2ST"),
    "Moderate voltage criteria for LVH, may be normal variant": ("Chamber Hypertrophy or Enlargement", "B", "LVH3"),
    "Biventricular hypertrophy": ("Chamber Hypertrophy or Enlargement", "A", "BIVH"),
    # QRS Axis and Voltage
    "Left axis deviation": ("QRS Axis and Voltage", "A", "LAD3"),
    "Rightward axis": ("QRS Axis and Voltage", "B", "RAD"),
    "Right axis deviation": ("QRS Axis and Voltage", "A", "RAD4"),
    "Right superior axis deviation": ("QRS Axis and Voltage", "A", "RAD5"),
    "Indeterminate axis": ("QRS Axis and Voltage", "B", "INDAX"),
    "Low voltage QRS": ("QRS Axis and Voltage", "B", "LOWV"),
    "Pulmonary disease pattern": ("QRS Axis and Voltage", "A", "PULD"),
    # Infarction
    "Septal infarct": ("Infarction", "A", "SMI"),
    "Anterior infarct": ("Infarction", "A", "AMI"),
    "Lateral infarct": ("Infarction", "A", "LMI"),
    "Inferior infarct": ("Infarction", "A", "IMI"),
    "Inferior-posterior infarct": ("Infarction", "A", "IPMI"),
    "Posterior infarct": ("Infarction", "A", "POSTMI"),
    "Increased R/S ratio in V1, consider early transition or posterior infarct": ("Infarction", "A", "QESPMI"),
    "Consider right ventricular involvement in acute inferior infarct": ("Infarction", "N", "CRVI"),
    "Anteroseptal infarct": ("Infarction", "A", "ASMI"),
    "Anterolateral infarct": ("Infarction", "A", "ALMI"),
    "** ** ACUTE MI / STEMI ** **": ("Infarction", "A", "STEMI"),
    ", possibly acute": ("Infarction", "N", "AC"),
    ", age undetermined": ("Infarction", "N", "AU"),
    # Repolarization Abnormalities
    "Brugada pattern, type 1": ("Repolarization Abnormalities", "A", "BRUG1"),
    "Nonspecific ST abnormality": ("Repolarization Abnormalities", "A", "NST"),
    "Acute pericarditis": ("Repolarization Abnormalities", "A", "PCARD"),
    "ST elevation, consider early repolarization, pericarditis, or injury": ("Repolarization Abnormalities", "A", "SERYR1"),
    "Anterior injury pattern": ("Repolarization Abnormalities", "A", "AINJ"),
    "Lateral injury pattern": ("Repolarization Abnormalities", "A", "LINJ"),
    "Inferior injury pattern": ("Repolarization Abnormalities", "A", "IINJ"),
    "Anterolateral injury pattern": ("Repolarization Abnormalities", "A", "ALINJ"),
    "Inferolateral injury pattern": ("Repolarization Abnormalities", "A", "ILINJ"),
    "ST elevation, consider inferior injury or acute infarct": ("Repolarization Abnormalities", "A", "IIOHAI"),
    "ST elevation, consider anterior injury or acute infarct": ("Repolarization Abnormalities", "A", "AIOHAI"),
    "ST elevation, consider lateral injury or acute infarct": ("Repolarization Abnormalities", "A", "LIOHAI"),
    "ST elevation, consider anterolateral injury or acute infarct": ("Repolarization Abnormalities", "A", "ALIHAI"),
    "ST elevation, consider inferolateral injury or acute infarct": ("Repolarization Abnormalities", "A", "ILIHAI"),
    "Junctional ST depression, probably normal": ("Repolarization Abnormalities", "B", "JSTN"),
    "Junctional ST depression, probably abnormal": ("Repolarization Abnormalities", "A", "JST"),
    "ST depression, consider subendocardial injury": ("Repolarization Abnormalities", "A", "STDEP2"),
    "Marked ST abnormality, possible septal subendocardial injury": ("Repolarization Abnormalities", "A", "SSBINJ"),
    "Marked ST abnormality, possible anterior subendocardial injury": ("Repolarization Abnormalities", "A", "ASBINJ"),
    "Marked ST abnormality, possible lateral subendocardial injury": ("Repolarization Abnormalities", "A", "LSBINJ"),
    "Marked ST abnormality, possible inferior subendocardial injury": ("Repolarization Abnormalities", "A", "ISBINJ"),
    "Marked ST abnormality, possible inferolateral subendocardial injury": ("Repolarization Abnormalities", "A", "MSTDIL"),
    "Marked ST abnormality, possible anteroseptal subendocardial injury": ("Repolarization Abnormalities", "A", "MSTDAS"),
    "Marked ST abnormality, possible anterolateral subendocardial injury": ("Repolarization Abnormalities", "A", "MSTDAL"),
    "ST &": ("Repolarization Abnormalities", "A", "ST&"),
    "Nonspecific T wave abnormality": ("Repolarization Abnormalities", "A", "NT"),
    "Nonspecific ST and T wave abnormality": ("Repolarization Abnormalities", "A", "NSTT"),
    "Abnormal QRS-T angle, consider primary T wave abnormality": ("Repolarization Abnormalities", "A", "QRST"),
    "Prolonged QT": ("Repolarization Abnormalities", "A", "LNGQT"),
    "T wave abnormality, consider inferolateral ischemia": ("Repolarization Abnormalities", "A", "ILT"),
    "T wave abnormality, consider anterior ischemia": ("Repolarization Abnormalities", "A", "AT"),
    "Marked T wave abnormality, consider anterior ischemia": ("Repolarization Abnormalities", "A", "MAT"),
    "T wave abnormality, consider lateral ischemia": ("Repolarization Abnormalities", "A", "LT"),
    "Marked T wave abnormality, consider lateral ischemia": ("Repolarization Abnormalities", "A", "MLT"),
    "T wave abnormality, consider inferior ischemia": ("Repolarization Abnormalities", "A", "IT"),
    "Marked T wave abnormality, consider inferior ischemia": ("Repolarization Abnormalities", "A", "MIT"),
    "Marked T wave abnormality, consider inferolateral ischemia": ("Repolarization Abnormalities", "A", "MILT"),
    "T wave abnormality, consider anterolateral ischemia": ("Repolarization Abnormalities", "A", "ALT"),
    "Marked T wave abnormality, consider anterolateral ischemia": ("Repolarization Abnormalities", "A", "MALT"),
    # Qualifiers / Prefixes
    "Accelerated": ("Qualifiers", "N", "ACCEL"),
    "Possible": ("Qualifiers", "N", "PO"),
    "Cannot rule out": ("Qualifiers", "N", "CRO"),
    # Overall ECG Classification
    "Normal ECG": ("ECG Classification", "N", "NML"),
    "Otherwise normal ECG": ("ECG Classification", "O", "ABR"),
    "Borderline ECG": ("ECG Classification", "B", "BORDE"),
    "Abnormal ECG": ("ECG Classification", "A", "AB"),
}

# Active adult 12-lead rules (109 rules).
RULES: tuple[dict[str, Any], ...] = (
    {
        "id": "RHY_FLUT",
        "section": "Predominant Rhythm: Atrial Flutter",
        "statement": "Atrial flutter",
        "criteria": "Detected atrial/flutter rate in [200, 350] bpm (via QRST subtraction + time/PSD analysis).",
    },
    {
        "id": "RHY_EAR_GATE",
        "section": "Predominant Rhythm: Ectopic Atrial Rhythm (Category Gate)",
        "statement": "(Category gate for Ectopic Atrial Rhythm)",
        "criteria": "Not flutter/junctional-with-P AND rigidly coupled P wave for primary beat AND no flutter AND no 2nd-degree AV block AND (P_axis < -30 deg OR P_axis > 120 deg).",
    },
    {
        "id": "RHY_EABRAD",
        "section": "Predominant Rhythm: Ectopic Atrial Rhythm",
        "statement": "Unusual P axis, possible ectopic atrial bradycardia",
        "criteria": "EAR_GATE passed AND atrial_rate < 60 bpm.",
    },
    {
        "id": "RHY_EAR",
        "section": "Predominant Rhythm: Ectopic Atrial Rhythm",
        "statement": "Unusual P axis, possible ectopic atrial rhythm",
        "criteria": "EAR_GATE passed AND 60 <= atrial_rate <= 100 bpm.",
    },
    {
        "id": "RHY_EATACH",
        "section": "Predominant Rhythm: Ectopic Atrial Rhythm",
        "statement": "Unusual P axis, possible ectopic atrial tachycardia",
        "criteria": "EAR_GATE passed AND atrial_rate > 100 bpm.",
    },
    {
        "id": "RHY_SINUS_GATE",
        "section": "Predominant Rhythm: Sinus Rhythm (Category Gate)",
        "statement": "(Category gate for Sinus Rhythm)",
        "criteria": "Not flutter/junctional-with-P/ectopic-atrial AND normal P axis (-30..120 deg) AND (rigidly coupled P wave for primary beat OR regular independent P waves). Rate classification uses ATRIAL rate, including in AV block.",
    },
    {
        "id": "RHY_MSBRAD",
        "section": "Predominant Rhythm: Sinus Rhythm",
        "statement": "Marked sinus bradycardia",
        "criteria": "SINUS_GATE passed AND atrial_rate < 45 bpm.",
    },
    {
        "id": "RHY_SBRAD",
        "section": "Predominant Rhythm: Sinus Rhythm",
        "statement": "Sinus bradycardia",
        "criteria": "SINUS_GATE passed AND 45 <= atrial_rate <= 59 bpm.",
    },
    {
        "id": "RHY_NSR",
        "section": "Predominant Rhythm: Sinus Rhythm",
        "statement": "Normal sinus rhythm",
        "criteria": "SINUS_GATE passed AND 60 <= atrial_rate <= 100 bpm AND (no rhythm modifiers appended OR only 'with sinus arrhythmia' appended).",
    },
    {
        "id": "RHY_SRTH",
        "section": "Predominant Rhythm: Sinus Rhythm",
        "statement": "Sinus rhythm",
        "criteria": "SINUS_GATE passed AND 60 <= atrial_rate <= 100 bpm AND any rhythm modifier beyond 'with sinus arrhythmia' is appended.",
    },
    {
        "id": "RHY_STACH",
        "section": "Predominant Rhythm: Sinus Rhythm",
        "statement": "Sinus tachycardia",
        "criteria": "SINUS_GATE passed AND atrial_rate > 100 bpm.",
    },
    {
        "id": "RHY_JUNCT_WITH_P",
        "section": "Predominant Rhythm: Junctional Rhythm (Visible P Waves)",
        "statement": "Unusual P axis and short PR, probable junctional bradycardia / rhythm / tachycardia",
        "criteria": "Rigidly coupled P wave for primary beats AND no flutter/2nd-deg AV block AND PR < 140 ms AND P_axis outside [-60, 240] deg: bradycardia if vent_rate < 50 bpm; rhythm if 50 <= vent_rate <= 75 bpm; tachycardia if vent_rate > 75 bpm.",
    },
    {
        "id": "RHY_JUNCT_NO_P",
        "section": "Predominant Rhythm: Junctional Rhythm (No Visible P Waves)",
        "statement": "Junctional bradycardia / Junctional rhythm / Accelerated junctional rhythm",
        "criteria": "No P waves found AND regular RR (RR_range < 0.10 * avg_RR) AND narrow primary QRS (QRS_dur < 120 ms) AND vent_rate < 90 bpm: Junctional bradycardia if rate < 45 bpm; Junctional rhythm if 45 <= rate <= 65 bpm; Accelerated junctional rhythm if 65 < rate < 90 bpm.",
    },
    {
        "id": "RHY_AFIB",
        "section": "Predominant Rhythm: Atrial Fibrillation",
        "statement": "Atrial fibrillation",
        "criteria": "No prior category chosen AND (Test 1: irregularly irregular RR [RR_range > 0.15 * avg_RR AND unorganized RR] AND no regular atrial rhythm; OR Test 2: detected atrial/fibrillatory rate > 400 bpm).",
    },
    {
        "id": "RHY_IVR",
        "section": "Predominant Rhythm: Undetermined Rhythm",
        "statement": "Idioventricular rhythm",
        "criteria": "Fallback category AND vent_rate <= 40 bpm AND QRS_dur > 120 ms AND regular RR (RR_range < 0.20 * avg_RR).",
    },
    {
        "id": "RHY_WQR",
        "section": "Predominant Rhythm: Undetermined Rhythm",
        "statement": "Wide QRS rhythm",
        "criteria": "Fallback category AND 40 < vent_rate <= 120 bpm AND QRS_dur > 120 ms AND regular RR (RR_range < 0.20 * avg_RR).",
    },
    {
        "id": "RHY_WQTACH",
        "section": "Predominant Rhythm: Undetermined Rhythm",
        "statement": "Wide QRS tachycardia",
        "criteria": "Fallback category AND vent_rate > 120 bpm AND QRS_dur > 120 ms AND regular RR (RR_range < 0.20 * avg_RR).",
    },
    {
        "id": "RHY_SVT",
        "section": "Predominant Rhythm: Undetermined Rhythm",
        "statement": "Supraventricular tachycardia",
        "criteria": "Fallback category AND vent_rate > 140 bpm AND QRS_dur < 120 ms AND regular RR (RR_range < 0.20 * avg_RR).",
    },
    {
        "id": "RHY_UR",
        "section": "Predominant Rhythm: Undetermined Rhythm",
        "statement": "Undetermined rhythm",
        "criteria": "Default if none of the above predominant rhythm criteria are met.",
    },
    {
        "id": "MOD_SAR",
        "section": "Rhythm Modifier: Sinus Arrhythmia",
        "statement": "with sinus arrhythmia",
        "criteria": "Predominant=Sinus AND rigidly coupled P wave for primary beat AND no premature supraventricular or ectopic beats AND 0.20 * avg_RR <= RR_range <= 0.39 * avg_RR.",
    },
    {
        "id": "MOD_MSAR",
        "section": "Rhythm Modifier: Sinus Arrhythmia",
        "statement": "with marked sinus arrhythmia",
        "criteria": "Predominant=Sinus AND rigidly coupled P wave for primary beat AND no premature supraventricular or ectopic beats AND RR_range >= 0.40 * avg_RR.",
    },
    {
        "id": "MOD_IRREG",
        "section": "Rhythm Modifier: Irregular Rhythm",
        "statement": "with undetermined rhythm irregularity",
        "criteria": "Predominant in {Ectopic atrial, Junctional with P} AND no ectopy detected AND RR_range > 0.20 * avg_RR.",
    },
    {
        "id": "MOD_SPR",
        "section": "Rhythm Modifier: PR Interval",
        "statement": "with short PR",
        "criteria": "Predominant=Sinus AND PR <= 110 ms.",
    },
    {
        "id": "MOD_FAV",
        "section": "Rhythm Modifier: PR Interval",
        "statement": "with 1st degree AV block",
        "criteria": "Predominant=Sinus AND PR >= 210 ms.",
    },
    {
        "id": "MOD_MBZI",
        "section": "Rhythm Modifier: AV Block",
        "statement": "with 2nd degree AV block (Mobitz I)",
        "criteria": "Predominant in {Sinus, Ectopic atrial, Junctional with P}. At least one beat that: (1) follows RR > 1.4 * max(prev_RR, median_RR), (2) has no rigidly coupled P wave, (3) has 2 P waves preceding it, (4) has PR shorter than average, AND (5) follows a normally shaped beat.",
    },
    {
        "id": "MOD_MBZII",
        "section": "Rhythm Modifier: AV Block",
        "statement": "with 2nd degree AV block (Mobitz II)",
        "criteria": "Predominant in {Sinus, Ectopic atrial, Junctional with P}. At least one beat that: (1) has >= 2 P waves preceding it, (2) follows a normally shaped beat, AND (3) follows RR > 2.2 * max(prev_RR, median_RR) OR (RR > 1.8 * max(prev_RR, median_RR) AND rigidly coupled P wave for this beat).",
    },
    {
        "id": "MOD_W2T1_MOBITZ",
        "section": "Rhythm Modifier: AV Block",
        "statement": "with 2:1 AV conduction (for Mobitz I / II)",
        "criteria": "(MBZI or MBZII) stated AND synchronous blocked P + conducted P in median complex AND alternating (blocked P, conducted P) pattern in rhythm.",
    },
    {
        "id": "MOD_SAV",
        "section": "Rhythm Modifier: AV Block",
        "statement": "with 2nd degree AV block",
        "criteria": "Predominant in {Sinus, Ectopic atrial, Junctional with P} AND rigidly coupled P wave for primary beats AND atrial_rate < 200 bpm AND |atrial_rate - 2 * vent_rate| < 10 bpm.",
    },
    {
        "id": "MOD_W2T1_SAV",
        "section": "Rhythm Modifier: AV Block",
        "statement": "with 2:1 AV conduction (for SAV)",
        "criteria": "SAV stated AND synchronous blocked P + conducted P in median complex AND alternating (blocked P, conducted P) pattern AND |atrial_rate - 2 * vent_rate| <= 5 bpm.",
    },
    {
        "id": "MOD_W3T1_SAV",
        "section": "Rhythm Modifier: AV Block",
        "statement": "with 3:1 AV conduction (for SAV)",
        "criteria": "SAV stated AND |atrial_rate - 3 * vent_rate| <= 10 bpm.",
    },
    {
        "id": "MOD_W4T1_SAV",
        "section": "Rhythm Modifier: AV Block",
        "statement": "with 4:1 AV conduction (for SAV)",
        "criteria": "SAV stated AND |atrial_rate - 4 * vent_rate| <= 15 bpm.",
    },
    {
        "id": "MOD_CHB",
        "section": "Rhythm Modifier: AV Block",
        "statement": "with complete heart block",
        "criteria": "Predominant in {Sinus, Ectopic atrial, Junctional with P} AND no Mobitz I/II AND regular atrial rhythm AND no rigidly coupled P wave for primary beats AND (atrial_rate - vent_rate) > 6 bpm AND (PR_variance > 200 ms OR (atrial_rate - vent_rate) > 25 bpm).",
        "effects": "Appends ventricular escape rhythm statement (JUNCT-R, JUNBRAD, IVR, WQR, or WQTACH).",
    },
    {
        "id": "MOD_AVDIS",
        "section": "Rhythm Modifier: AV Block",
        "statement": "with AV dissociation",
        "criteria": "Predominant in {Sinus, Ectopic atrial, Junctional with P} AND no Mobitz I/II AND no flutter AND regular atrial rhythm AND no rigidly coupled P wave for primary beats AND ((atrial_rate - vent_rate) > 25 bpm OR PR_variance > 200 ms).",
        "effects": "Appends ventricular rhythm statement (JUNCT-R, JUNBRAD, IVR, WQR, or WQTACH).",
    },
    {
        "id": "MOD_RVR",
        "section": "Rhythm Modifier: AV Block (AFib)",
        "statement": "with rapid ventricular response",
        "criteria": "Predominant=AFIB AND vent_rate > 100 bpm.",
    },
    {
        "id": "MOD_SVR",
        "section": "Rhythm Modifier: AV Block (AFib)",
        "statement": "with slow ventricular response",
        "criteria": "Predominant=AFIB AND vent_rate < 60 bpm.",
    },
    {
        "id": "MOD_CJP",
        "section": "Rhythm Modifier: AV Block (AFib)",
        "statement": "with a competing junctional pacemaker",
        "criteria": "Predominant=AFIB AND (RR_range < 0.05 * avg_RR OR (3 longest RR intervals are all > 800 ms AND within 40 ms of each other)).",
    },
    {
        "id": "MOD_VAVB",
        "section": "Rhythm Modifier: AV Block (Flutter)",
        "statement": "with variable AV block",
        "criteria": "Predominant=FLUT AND RR_range >= 0.10 * avg_RR.",
    },
    {
        "id": "MOD_FLUT_XTO1",
        "section": "Rhythm Modifier: AV Block (Flutter)",
        "statement": "with 2:1 / 3:1 / 4:1 / 5:1 AV conduction",
        "criteria": "Predominant=FLUT AND RR_range < 0.10 * avg_RR AND |atrial_rate - k * vent_rate| <= 10 bpm for k in {2, 3, 4, 5}.",
    },
    {
        "id": "MOD_ECTOPY_FREQ",
        "section": "Rhythm Modifier: Ectopy Prefixes",
        "statement": "with occasional / with frequent / and consecutive",
        "criteria": "OCC ('with occasional'): 1 or 2 premature beats. FREQ ('with frequent'): > 2 premature beats. CSEC ('and consecutive'): >= 1 consecutive pair of ectopic-shaped beats AND ((rate < 85 bpm AND pair separation < 600 ms) OR (rate >= 85 bpm AND >= 100 ms premature)).",
    },
    {
        "id": "MOD_PSVC",
        "section": "Rhythm Modifier: Ectopy",
        "statement": "[with occasional/frequent] premature supraventricular complexes",
        "criteria": "No Mobitz I/II AND no AV dissociation AND >= 1 premature normally-shaped QRS AND no preceding P wave.",
    },
    {
        "id": "MOD_PAC",
        "section": "Rhythm Modifier: Ectopy",
        "statement": "[with occasional/frequent] premature atrial complexes",
        "criteria": "No Mobitz I/II AND no AV dissociation AND >= 1 premature normally-shaped QRS AND preceding P wave.",
    },
    {
        "id": "MOD_PVC",
        "section": "Rhythm Modifier: Ectopy",
        "statement": "[with occasional/frequent] premature ventricular complexes",
        "criteria": ">= 1 premature ectopic-shaped QRS AND QRS_dur > 120 ms AND no fusion beats detected.",
    },
    {
        "id": "MOD_BIGEM",
        "section": "Rhythm Modifier: Ectopy",
        "statement": "in a pattern of bigeminy",
        "criteria": "Strict 10s alternating pattern of premature and non-premature beats AND (>= 1 premature ectopic-shaped QRS OR >= 1 PAC/PSVC).",
    },
    {
        "id": "MOD_SFUS",
        "section": "Rhythm Modifier: Ectopy (Fusion)",
        "statement": "fusion complexes",
        "criteria": "Ectopic-shaped QRS different from dominant beat, neither premature nor late (not first QRS in 10s strip, within 100 ms of expected RR). Not preceded by OCC/FREQ.",
    },
    {
        "id": "MOD_JESC",
        "section": "Rhythm Modifier: Ectopy (Escape)",
        "statement": "with junctional escape complexes",
        "criteria": "No Mobitz I/II AND >= 1 beat following RR > 1.4 * max(prev_RR, median_RR) AND no preceding P wave AND follows a normally shaped beat.",
    },
    {
        "id": "MOD_VESC",
        "section": "Rhythm Modifier: Ectopy (Escape)",
        "statement": "with ventricular escape complexes",
        "criteria": ">= 1 ectopic-shaped beat AND QRS_dur > 120 ms AND follows RR > 1200 ms AND follows a normally shaped beat.",
    },
    {
        "id": "MOD_ABER",
        "section": "Rhythm Modifier: Ectopy (AFib / Flutter)",
        "statement": "with premature ventricular or aberrantly conducted complexes",
        "criteria": "Predominant in {AFIB, FLUT} AND any complex with morphology different from dominant beat shape not classified as VESC.",
    },
    {
        "id": "ADULT_ARM",
        "section": "Adult Contour: Technical",
        "statement": "*** Suspect arm lead reversal, interpretation assumes no reversal",
        "criteria": "((90 <= QRS_axis <= 270) AND (90 <= P_axis <= 210)) OR ((130 <= QRS_axis <= 270) AND P_axis_not_measurable AND Q_amp(I) > R_amp(I)).",
    },
    {
        "id": "ADULT_RAE",
        "section": "Adult Contour: Atrial Enlargement",
        "statement": "Right atrial enlargement",
        "skip_if": "vent_rate > 150 bpm OR PR == 0 OR not sinus OR P_axis < 0 deg OR P_axis > 100 deg.",
        "criteria": "P_amp > 250 uV in any of {II, III, aVF, V1, V2}.",
    },
    {
        "id": "ADULT_LAE",
        "section": "Adult Contour: Atrial Enlargement",
        "statement": "Possible Left atrial enlargement / Left atrial enlargement",
        "skip_if": "Same skip list as ADULT_RAE.",
        "criteria": "Test 1 per lead in {V1, V2}: P or P' has amp < -100 uV AND dur > 60 ms AND area > 4000 uV*ms. Possible LAE passes if Test 1 passed in >= 1 lead AND P/P'_area(V1) > 4000 uV*ms AND (P/P'_amp < -200 uV in V1 or V2 OR P/P'_area > 4900 uV*ms in V1 or V2 OR Test 1 passed in both V1 and V2). Note: GE adult manual omits separate numeric thresholds for definite LAE; upgrade to definite LAE when terminal negative P/P' force in V1 is pronounced (and/or broad P in II >= 120 ms).",
    },
    {
        "id": "ADULT_BAE",
        "section": "Adult Contour: Atrial Enlargement",
        "statement": "Biatrial enlargement",
        "skip_if": "Same skip list as ADULT_RAE.",
        "criteria": "LAE passed AND RAE passed.",
    },
    {
        "id": "ADULT_LAD",
        "section": "Adult Contour: Frontal Plane Axis",
        "statement": "Left axis deviation",
        "criteria": "-89 <= QRS_axis <= -30 deg.",
        "effects": "Suppressed if AFB passed.",
    },
    {
        "id": "ADULT_RAD_FAMILY",
        "section": "Adult Contour: Frontal Plane Axis",
        "statement": "Rightward axis / Right axis deviation / Right superior axis deviation",
        "criteria": "Rightward axis: 90 <= QRS_axis <= 109 deg. Right axis deviation: 110 <= QRS_axis <= 180 deg. Right superior axis deviation: 181 <= QRS_axis <= 269 deg.",
        "effects": "Suppressed if RBBB, PFB, RVH, or LMI passed.",
    },
    {
        "id": "ADULT_INDAX",
        "section": "Adult Contour: Frontal Plane Axis",
        "statement": "Indeterminate axis",
        "criteria": "In ALL of {I, II, III}: R_amp - S_amp <= 50 uV OR R_amp - S_amp <= 0.10 * QRS_deflection.",
    },
    {
        "id": "ADULT_LOWV",
        "section": "Adult Contour: Low Voltage",
        "statement": "Low voltage QRS",
        "skip_if": "QRS_dur > 120 ms.",
        "criteria": "(QRS_deflection < 1000 uV in ALL 12 leads) OR (QRS_deflection < 500 uV in ALL 6 frontal leads).",
        "effects": "Suppressed if PULD, RVH, or any LVH statement is made.",
    },
    {
        "id": "ADULT_S1S2S3_HELPER",
        "section": "Adult Contour: Pulmonary Disease (Helper)",
        "statement": "(Helper test: S1, S2, S3 pattern)",
        "skip_if": "QRS_dur > 120 ms.",
        "criteria": "(R_amp < 4 * S_amp in >= 2 of {I, II, III} AND S_amp > 200 uV in I, II, III AND no R' in I, II, III) OR (S_amp > 200 uV in I, II, III AND no R' in I, II, III AND S_amp(I) > 300 uV AND S_amp(II) > 400 uV AND S_amp(III) > 700 uV).",
    },
    {
        "id": "ADULT_PULD",
        "section": "Adult Contour: Pulmonary Disease",
        "statement": "Pulmonary disease pattern",
        "skip_if": "QRS_dur > 120 ms.",
        "criteria": "1 pt each: (1) S1S2S3 passed; (2) QRS_deflection < 500 uV in all frontal leads; (3) 80 < P_axis < 270 deg; (4) QRS_axis < -30 OR QRS_axis > 90 deg OR INDAX passed; (5) R_amp(V5) < S_amp(V5) OR R_amp(V6) < S_amp(V6). Passes if points >= 4.",
        "effects": "Suppresses LOWV. Suppressed if AMI/LMI/ALMI passed (reconsider LOWV after suppression).",
    },
    {
        "id": "ADULT_BRUG1",
        "section": "Adult Contour: Brugada",
        "statement": "Brugada pattern, type 1",
        "skip_if": "QRS_dur > 150 ms OR vent_rate > 150 bpm.",
        "criteria": "In V1 or V2: coved ST elevation pattern (STJ > 200 uV, STE < 400 uV, STJ > STM > STE, T_amp < 0 uV) AND Test 1 (no widespread non-V1..V3 ST elevation/depression, no lateral T inversion < -100 uV, < 2 anterior Q waves in V1..V4) AND Test 2 ((0 > ST_delta_40 > -400 uV in V1 and V2) OR count(lateral {V4,V5,V6,I,aVL} with S_dur >= 40 ms) <= 3).",
        "effects": "Skips RSR, IRBBB, IRBBB+RVE+, RBBB, RBBB+RVE+, RVH, NST(elev), EREP Tests 3-4, anterior injury, JST, NST(dep), AQRST, NT, anterior ischemia.",
    },
    {
        "id": "ADULT_RSR",
        "section": "Adult Contour: Conduction Defects",
        "statement": "RSR' or QR pattern in V1 suggests right ventricular conduction delay",
        "skip_if": "BRUG1 passed.",
        "criteria": "In V1: QRS_dur > 88 ms (default adult/unknown sex; > 94 ms in men) AND Q_dur > 0 ms AND ((R_dur > 20 ms AND R_amp - STJ > 200 uV AND no S wave) OR (R'_dur > 20 ms AND R'_amp - STJ > 200 uV AND no S' wave)).",
        "effects": "Suppressed if IVCB, RVH, PMI1, or PMI2 passed.",
    },
    {
        "id": "ADULT_IRBBB",
        "section": "Adult Contour: Conduction Defects",
        "statement": "Incomplete right bundle branch block",
        "skip_if": "BRUG1, RBBB, LBBB, or IVCB passed.",
        "criteria": "91 <= QRS_dur <= 120 ms AND S_dur > 40 ms in >= 2 of {I, aVL, V4, V5, V6} AND in V1 or V2: ((R_dur > 30 ms AND R_amp > 100 uV AND no S) OR (R'_dur > 30 ms AND R'_amp > 100 uV AND no S')).",
        "effects": "Suppressed if LVH+QRSW or IPMI passed.",
    },
    {
        "id": "ADULT_IRBBB_RVE",
        "section": "Adult Contour: Conduction Defects",
        "statement": "Incomplete right bundle branch block, plus right ventricular hypertrophy",
        "skip_if": "BRUG1 passed.",
        "criteria": "IRBBB passed AND max(R_amp, R'_amp)(V1) > 1000 uV AND QRS_axis > 110 deg.",
        "effects": "Suppresses standalone RVH.",
    },
    {
        "id": "ADULT_RBBB",
        "section": "Adult Contour: Conduction Defects",
        "statement": "Right bundle branch block",
        "skip_if": "BRUG1 passed.",
        "criteria": "Test 1 OR Test 2 OR Test 3. Test 1: QRS_dur > 120 ms AND S_dur > 40 ms in >= 2 of {I, aVL, V4, V5, V6} AND QRS_area(V1) > 0 AND (no terminal S in V1 OR (S_amp + min(STJ,STM) < 100 uV AND < R_amp in V1) OR (S_amp + min(STJ,STM))/R_amp < 0.30 in V1 OR ((S_amp + min(STJ,STM))/R_amp < 0.50 in V1 AND (QRS_dur > 130 ms OR QRS_axis < 100 deg))). Test 2: QRS_dur > 108 ms AND QRS_area(V1) > 0 AND (R_dur or R'_dur > 60 ms in V1) AND S_dur > 60 ms in >= 3 of {I, aVL, V4, V5, V6}. Test 3: QRS_dur > 130 ms AND QRS_area(V2) > 0 AND S_dur > 40 ms in >= 2 of {I, aVL, V4, V5, V6} AND (R or R' in V1 AND no terminal S).",
        "effects": "Suppresses all RAD statements; skips remaining bundle/incomplete conduction tests (still checks AFB/PFB for BIFB).",
    },
    {
        "id": "ADULT_RBBB_RVE",
        "section": "Adult Contour: Conduction Defects",
        "statement": "Right bundle branch block, plus right ventricular hypertrophy",
        "skip_if": "BRUG1 passed.",
        "criteria": "RBBB passed AND max(R_amp, R'_amp)(V1) > 1500 uV AND QRS_axis > 110 deg.",
        "effects": "Suppresses standalone RVH.",
    },
    {
        "id": "ADULT_ILBBB",
        "section": "Adult Contour: Conduction Defects",
        "statement": "Incomplete left bundle branch block",
        "skip_if": "RBBB, LBBB, or IVCB passed.",
        "criteria": "105 < QRS_dur < 120 ms AND QRS_balance < 0 in V1 and V2 AND (Q_dur or S_dur > 80 ms in V1 and V2) AND no Q wave in >= 2 of {I, V5, V6} AND R_dur > 60 ms in >= 2 of {I, aVL, V5, V6}.",
        "effects": "Suppressed if AFB, LVH+QRSW, or ALMI passed.",
    },
    {
        "id": "ADULT_LBBB",
        "section": "Adult Contour: Conduction Defects",
        "statement": "Left bundle branch block",
        "criteria": "QRS_dur > 120 ms AND QRS_area > 0.25 * (QRS_dur * max_R_amp) in I or V6 AND QRS_balance < 0 in V1 and V2 AND (Q_dur or S_dur > 80 ms in V1 and V2) AND no Q wave in >= 2 of {I, V5, V6} AND (R_dur + R'_dur > 100 ms in >= 1 of {I, V5, V6}) AND (QRS_dur > 160 ms OR (QRS_dur > 140 ms AND sum_{I,aVL,V6}(R_dur + R'_dur) > 240 ms) OR (QRS_dur > 120 ms AND sum_{I,aVL,V6}(R_dur + R'_dur) > 240 ms AND QRS_area > 0.40 * (QRS_dur * max_R_amp) in >= 2 of {I, aVL, V6})). Silent-LBBB flag: if LBBB not printed, but QRS_balance(V1) < 0 AND QRS_dur > 140 ms AND RBBB failed, set internal_complete_LBBB=True for downstream skips.",
        "effects": "Suppresses AFB and PFB; skips downstream hypertrophy, MI, ST, T, and QT analysis.",
    },
    {
        "id": "ADULT_AFB",
        "section": "Adult Contour: Conduction Defects",
        "statement": "Left anterior fascicular block",
        "skip_if": "LBBB passed.",
        "criteria": "QRS_axis < -45 deg AND NOT INDAX AND R_amp > Q_amp in I and aVL AND Q wave present in I AND max(S_amp, S'_amp) > max(R_amp, R'_amp) in II.",
        "effects": "Suppresses LAD3 and ILBBB. Suppressed by LBBB or IVCB.",
    },
    {
        "id": "ADULT_PFB",
        "section": "Adult Contour: Conduction Defects",
        "statement": "Left posterior fascicular block",
        "skip_if": "LBBB passed.",
        "criteria": "S1S2S3 failed AND PULD failed AND 110 <= QRS_axis <= 180 deg AND NOT INDAX AND R_amp > Q_amp in III and aVF AND Q wave present in III and aVF (default adult > 30y).",
        "effects": "Suppresses all RAD statements. Suppressed by LBBB, IVCB, RVH, or LMI (unless AFB passed).",
    },
    {
        "id": "ADULT_BIFB",
        "section": "Adult Contour: Conduction Defects",
        "statement": "*** Bifascicular block ***",
        "criteria": "(RBBB passed AND AFB passed) OR (RBBB passed AND PFB passed).",
        "effects": "Suppressed by LMI if AFB did not pass.",
    },
    {
        "id": "ADULT_IVCD",
        "section": "Adult Contour: Conduction Defects",
        "statement": "Nonspecific intraventricular conduction delay",
        "criteria": "118 < QRS_dur < 124 ms AND RBBB, complete LBBB, IRBBB, ILBBB, AFB, PFB, and RSR all failed.",
        "effects": "Suppressed if RVH, LVH+QRSW, or ALMI passed.",
    },
    {
        "id": "ADULT_IVCB",
        "section": "Adult Contour: Conduction Defects",
        "statement": "Nonspecific intraventricular block",
        "criteria": "QRS_dur >= 125 ms AND RBBB failed AND LBBB failed.",
        "effects": "Suppresses AFB, PFB, and RSR; skips incomplete block tests. Suppressed if LVH+QRSW passed.",
    },
    {
        "id": "ADULT_RVH",
        "section": "Adult Contour: Ventricular Hypertrophy",
        "statement": "Possible Right ventricular hypertrophy / Right ventricular hypertrophy",
        "skip_if": "BRUG1, RBBB, or IRBBB+RVE+ passed OR QRS_balance(V1) < 0 OR S_amp(V1) > 1000 uV OR QRS_axis < 60 deg.",
        "criteria": "Points: (1) R or R' > 500 uV in V1: +1 pt per 500 uV up to 1500 uV (1-3 pts); (2) QRS_balance < 0 AND S_amp > 500 uV in V5 or V6: +1 pt; (3) RAE passed: +1 pt; (4) default adult (>30y): +1 pt; (5) QRS_axis rightward: +1 pt per 10 deg up to 110 deg; (6) S1S2S3 passed: +1 pt. Points >= 3: Possible RVH; points >= 5: RVH.",
        "effects": "Suppresses RAD, PFB, LOWV, RSR, and IVCD.",
    },
    {
        "id": "ADULT_RVH_2ST",
        "section": "Adult Contour: Ventricular Hypertrophy",
        "statement": "Right ventricular hypertrophy with repolarization abnormality",
        "criteria": "(Possible RVH or RVH) passed AND QRS_dur < 120 ms AND in ALL of {V1, V2, V3}: ((STJ > STM OR STJ > STE) OR (STM < -100 OR STE < -100 OR T_amp < -100 uV)) AND in <= 1 of {V4, V5, V6}: (STM < -100 OR STE < -100 OR T_amp < -100 uV).",
        "effects": "Upgrades Possible RVH to definite RVH with repolarization abnormality.",
    },
    {
        "id": "ADULT_LVH_HELPERS",
        "section": "Adult Contour: Ventricular Hypertrophy (LVH Sub-Tests)",
        "statement": "(LVH Voltage Tests 1-3, Romhilt-Estes, Wide QRS; positive tests appended in parentheses)",
        "skip_if": "LBBB stated.",
        "criteria": "Voltage Test 1 (R in aVL): max(R_amp, R'_amp)(aVL) > 1100 uV. Voltage Test 2 (Sokolow-Lyon): max_S_amp(V1) + max(max_R_amp(V5), max_R_amp(V6)) > 3500 uV. Voltage Test 3 (Cornell Product): Cornell_Voltage = max_S_amp(V3) + max_R_amp(aVL); Cornell_Product = Cornell_Voltage * QRS_dur_sec > 244 uV*sec (244,000 uV*ms; female convention adds 600 uV to Cornell_Voltage) AND RBBB failed. Romhilt-Estes: 3 pts if (max_R(I or aVL) > 2000 uV OR max_S(III) > 2000 uV OR max_R(V5 or V6) > 3000 uV OR max_S(V1 or V2) > 3000 uV) [voltage_cond]; +3 pts if LV strain pattern in >= 1 of {V5, V6, I, aVL} (GE adult manual omits exact thresholds; clinical criterion: downsloping ST depression with asymmetric T-wave inversion in positive-QRS lateral leads); +3 pts if LAE passed; +2 pts if QRS_axis <= -30 deg; +1 pt if QRS_dur >= 90 ms AND RBBB failed; +1 pt if intrinsicoid_deflection(V5 or V6) >= 50 ms; passes if voltage_cond AND pts > 5 (default adult). Test Wide QRS: QRS_dur > 115 ms AND RBBB failed.",
        "effects": "Names of passing tests ('R in aVL', 'Sokolow-Lyon', 'Cornell Product', 'Romhilt-Estes') listed in parentheses after any LVH statement.",
    },
    {
        "id": "ADULT_LVH_VOLTAGE",
        "section": "Adult Contour: Ventricular Hypertrophy",
        "statement": "Minimal / Moderate voltage criteria for LVH, may be normal variant / Voltage criteria for left ventricular hypertrophy",
        "skip_if": "LBBB stated OR full LVH stated.",
        "criteria": "When full LVH is NOT met (default adult >= 35y): 1 passing Voltage Test -> 'Minimal voltage criteria for LVH, may be normal variant'; 2 passing -> 'Moderate voltage criteria for LVH, may be normal variant'; all 3 passing -> 'Voltage criteria for left ventricular hypertrophy'.",
        "effects": "Suppresses LOWV. Appends passing test names in parentheses.",
    },
    {
        "id": "ADULT_LVH_DEFINITE",
        "section": "Adult Contour: Ventricular Hypertrophy",
        "statement": "Left ventricular hypertrophy [with QRS widening] [with repolarization abnormality]",
        "skip_if": "LBBB stated.",
        "criteria": "Full LVH passes if: Romhilt-Estes passes OR (>= 1 Voltage Test AND (LV strain OR LAE)) OR (>= 1 Voltage Test AND Possible LAE AND Test Wide QRS) OR (>= 2 Voltage Tests AND (Possible LAE OR Test Wide QRS)). Modifiers: 'with QRS widening' if Test Wide QRS; 'with repolarization abnormality' (LVHR) if LV strain; 'with QRS widening and repolarization abnormality' (LVHR) if both.",
        "effects": "Suppresses LOWV. If Test Wide QRS passes, suppresses IRBBB, IVCD, IVCB, ILBBB. Appends passing test names in parentheses.",
    },
    {
        "id": "ADULT_BIVH",
        "section": "Adult Contour: Ventricular Hypertrophy",
        "statement": "Biventricular hypertrophy [with QRS widening] [with repolarization abnormality]",
        "skip_if": "RBBB passed.",
        "criteria": "(RVH passed AND any LVH passed) OR (QRS_axis > 90 deg AND max(R,R')(V5 or V6) > 2600 uV) OR (Q, S, S' all < 500 uV in V1 AND max(R,R')(V6) > 2600 uV). Appends widening/repolarization modifiers if met.",
        "effects": "Suppresses all LVH and RVH statements.",
    },
    {
        "id": "ADULT_AMI_TESTS",
        "section": "Adult Contour: Infarction (Anterior Sub-Tests 1-8)",
        "statement": "(Helper tests AMI 1-8)",
        "skip_if": "LBBB stated.",
        "criteria": "Test 1: Q_dur(V3) > 30 ms AND Q_amp(V3) > 75 uV. Test 2: Q_dur(V4) > Q_thresh_V4 AND Q_amp(V4) > 75 uV (default Q_thresh_V4 = 30 ms; if QRS_dur < 120 ms & R_amp(V4) > 1200 uV: +1 ms per 100 uV above 1200 up to 40 ms; if QRS_dur > 120 ms: 35 ms if R_amp(V4) > 800 uV, and min(45, R_dur(V1)+3) ms if RS in V1 & R_dur(V1) > 35 ms). Test 3: Q_amp(V3) >= 100 uV AND QRS_balance(V3) < 0. Test 4: Q_amp(V4) >= 100 uV AND QRS_balance(V4) < 0. Test 5: Q_dur > 20 ms AND Q_amp > 200 uV in BOTH V2 and V3. Tests 6-7 skipped if QRS_deflection(V3) <= 50 uV: Test 6: NOT LVH AND QRS_balance(V1,V2) < 0 AND ((Q+R+S dur(V3) < 50 ms & max_R(V3) < 200 uV & max_R(V3)+25 < R_amp(V2)) OR (Q+R+S dur(V3) > 50 ms & R_amp(V3) < 200 uV & R_amp(V3)+25 < R_amp(V2))). Test 7: NOT LVH AND QRS_dur < 120 ms AND Q_amp(V2) == 0 AND ((Q+R+S dur(V3) < 50 ms & max_R(V3) < 100 uV) OR (Q+R+S dur(V3) > 50 ms & R_amp(V3) < 100 uV)). Test 8 (skipped if QRS_deflection(V4) < 50 uV): NOT LVH AND QRS_balance(V1,V2) < 0 AND ((Q+R+S dur(V4) < 50 ms & max_R(V4)+25 < R_amp(V3)) OR (Q+R+S dur(V4) > 50 ms & R_amp(V4) < 200 uV & R_amp(V4)+25 < R_amp(V3))).",
    },
    {
        "id": "ADULT_AMI",
        "section": "Adult Contour: Infarction",
        "statement": "[Cannot rule out / Possible] Anterior infarct [, possibly acute / , age undetermined]",
        "skip_if": "LBBB stated.",
        "criteria": "Cannot rule out AMI: any AMI Test 1-8 passed. Possible AMI: any AMI Test 1-8 AND NOT LOWV AND NOT IVCB AND (((R_dur(V3)<30 & Q_dur(V3)==0 & S_dur(V3)>40) OR Q_dur(V3)>30) AND ((R_dur(V4)<45 & Q_dur(V4)==0 & S_dur(V4)>40) OR Q_dur(V4)>35) OR (R_dur(V3)<20 & S_dur(V3)>40 & Q_dur(V3)==0) OR Q_dur(V3)>35 OR (R_dur(V4)<25 & S_dur(V4)>40 & Q_dur(V4)==0) OR Q_dur(V4)>40). Definite AMI: any AMI Test 1-8 AND NOT LOWV AND NOT IVCB AND (((R_dur(V3)<25 & Q_dur(V3)==0 & S_dur(V3)>40) OR Q_dur(V3)>30) AND ((R_dur(V4)<30 & Q_dur(V4)==0 & S_dur(V4)>40) OR Q_dur(V4)>40) OR (R_dur(V3)<15 & S_dur(V3)>40 & Q_dur(V3)==0) OR Q_dur(V3)>40 OR (R_dur(V4)<20 & S_dur(V4)>40 & Q_dur(V4)==0) OR Q_dur(V4)>50 OR anterior injury passed OR special_T(V3) < -150 uV). Wide-QRS silent-LBBB gate (if LBBB not stated, QRS_dur > 145 ms, QRS_balance(V1) < 0, NOT RBBB): emit Possible/Definite AMI only if some lead in V1..V6 has QRS_balance > 0 & Q_dur > 30 ms & Q_amp > 100 uV AND any AMI Test 1-5 passed. Dating: ', possibly acute' if anterior injury present, else ', age undetermined'.",
        "effects": "Suppresses PULD.",
    },
    {
        "id": "ADULT_SMI",
        "section": "Adult Contour: Infarction",
        "statement": "[Cannot rule out] Septal infarct [, possibly acute / , age undetermined]",
        "skip_if": "complete LBBB passed.",
        "criteria": "Sub-tests: Test 1: QR in V1 AND Q_dur(V2) > 30 ms. Test 2: Q_dur(V2) > 30 ms. Test 3: Q_amp(V2) > 100 uV AND (QRS_balance(V2) < 0 OR RBBB passed). Test 4: no Q in V1 AND R_amp(V2) < R_amp(V1) - 50 uV AND R_amp(V2) < 200 uV AND AMI failed AND QRS_deflection(V2) > 50 uV. Cannot rule out SMI: any Test 1-4 passed. Definite SMI: any Test 1-4 AND ((STM(V2) > 50 uV & T(V2) < 0 & T'(V2) < 0) OR (IVCB failed & NOT LVH)). Dating: ', possibly acute' if anterior injury present, else ', age undetermined'.",
    },
    {
        "id": "ADULT_LMI",
        "section": "Adult Contour: Infarction",
        "statement": "[Possible] Lateral infarct [, possibly acute / , age undetermined]",
        "criteria": "Possible LMI (> 2 pts): Test 1 (+2 pts): AMI Tests 1-5 failed AND ((Q+R+S dur(V5) < 50 ms & QRS_deflection(V5) > 50 uV & max_R(V5) < 100 uV) OR (Q+R+S dur(V5) > 50 ms & R_amp(V5) < 100 uV)). Test 2 (+2 pts): same in V6. Test 3 (+1 pt per lead in {I, aVL, V5, V6}): Q_dur > 25 ms AND Q_amp > 75 uV AND (5*Q_amp > R_amp [V5,V6] OR 4*Q_amp > R_amp [I,aVL]). Definite LMI: (>= 2 leads in {I, aVL, V5, V6} with Q_dur > 30 ms & Q_amp > 75 uV & (5*Q_amp > R_amp [V5,V6] OR 4*Q_amp > R_amp [I,aVL])) OR (Possible LMI passed AND lateral injury passed). Dating: ', possibly acute' if lateral injury present, else ', age undetermined'.",
        "effects": "Suppresses all RAD statements and PULD; if no Q in V3 & R_amp(V3) > 200 uV suppresses all AMI; if AFB failed suppresses PFB and BIFB.",
    },
    {
        "id": "ADULT_ASMI_ALMI",
        "section": "Adult Contour: Infarction (Combined Horizontal MIs)",
        "statement": "[Cannot rule out / Possible] Anteroseptal infarct / Anterolateral infarct [, possibly acute / , age undetermined]",
        "criteria": "ALMI: any AMI AND any LMI (Possible ALMI if (CRO/PO AMI) & PO LMI; definite ALMI if either is definite). ASMI: any AMI AND any SMI (replaces standalone AMI + SMI). Dating: ', possibly acute' if any constituent MI is acute, else ', age undetermined'.",
        "effects": "ALMI suppresses SMI, AMI, LMI, PULD, ILBBB, IVCD. ASMI suppresses standalone AMI and SMI.",
    },
    {
        "id": "ADULT_IMI_PRETESTS",
        "section": "Adult Contour: Infarction (Inferior Sub-Tests 1-4)",
        "statement": "(Helper tests IMI 1-4)",
        "skip_if": "LBBB printed.",
        "criteria": "Test 1 (normal repol): no STELE, STDEP, or T-wave abnormalities. Test 2 (normal QRS & T): T_thresh = 50 uV if |QRS_axis - T_axis| < 30 deg else 100 uV; in {aVF, V3..V6}: T_amp > T_thresh & max_ST > -20 uV & min_ST(aVF) < 50 uV & min_ST(V3..V6) < 200 uV & ((R_amp(II) > 500 uV & Q:R(II) < 0.20) OR R_amp(aVF) > 500 uV) & QRS_balance(V5) > 0 & QRS_axis > 0 deg & |QRS_axis - T_axis| < 45 deg. Test 3: Test 1 passed AND QRS_axis > 10 deg AND QRS_dur < 120 ms. Test 4 (skip if Test 3 failed; [bracketed] thresholds apply when Test 2 failed): (QRS_dur < 100 ms & Q_amp(aVF) > 100 uV & ((Q_dur(aVF) > 40 [30] ms & Q:R_dur(aVF) > 1/5) OR Q_dur(aVF) > 40 ms)) OR (Q_amp(aVF) > 75 uV & Q_dur(aVF) > 40 ms & Q:R(aVF) > 1/5) OR (100 < QRS_dur < 120 ms & Q_amp(aVF) > 75 uV & (Q_dur(aVF) > 40 [35] ms OR (Q_dur(aVF) > 40 [25] ms & Q:R(aVF) > 1/5))) OR (QRS_dur < 120 ms & Q_amp(aVF) > 200 uV & Q_dur(aVF) > 30 ms & Q:R_dur(aVF) > 1/3). GATE: if Test 3 passed AND Test 4 failed, skip all further IMI tests.",
    },
    {
        "id": "ADULT_IMI_MAFB",
        "section": "Adult Contour: Infarction",
        "statement": "Cannot rule out Inferior infarct (masked by fascicular block?)",
        "skip_if": "LBBB printed OR (IMI Test 3 passed AND IMI Test 4 failed).",
        "criteria": "Q_dur(aVF) + R_dur(aVF) < 20 ms AND R_amp(aVF) < 50 uV AND AFB passed.",
    },
    {
        "id": "ADULT_IMI",
        "section": "Adult Contour: Infarction",
        "statement": "[Cannot rule out / Possible] Inferior infarct [, possibly acute / , age undetermined]",
        "skip_if": "LBBB printed OR (IMI Test 3 passed AND IMI Test 4 failed).",
        "criteria": "Cannot rule out IMI: (in II or aVF: Q_amp > 50 uV & Q_dur > 25 ms & (Q_amp - min(T_amp, T'_amp)) > 0.20 * R_amp) OR (Q_amp > 50 uV & Q_dur > 20 ms & (QRS_axis < -45 deg OR QRS_axis > 240 deg) & max_R(aVF) < 100 uV). Possible IMI (in II or aVF, Q_amp > 75 uV): (Q_dur > 35 ms & Q_amp - min(T,T') > R/5) OR (Q_dur > 30 ms & Q_amp - min(T,T') > R/4) OR (Q_dur > 25 ms & Q_amp - min(T,T') > R/3) OR (Q_dur > 20 ms & STJ > 50 uV & STM > 50 uV & special_T < -50 uV) OR (Q_dur > 20 ms & STJ > 100 uV & STM > 100 uV & STE + 100 uV > T_amp). Definite IMI: GE manual omits explicit thresholds; upgrade to definite IMI for deep/wide pathological Q waves in >= 2 inferior leads (II, III, aVF; e.g. Q_dur >= 40 ms & Q:R >= 0.25) or Q waves with concomitant inferior ST-T injury/ischemia. Dating: ', possibly acute' if inferior injury passed, else ', age undetermined'.",
    },
    {
        "id": "ADULT_IPMI",
        "section": "Adult Contour: Infarction",
        "statement": "Inferior-posterior infarct [, possibly acute / , age undetermined]",
        "criteria": "Any IMI passed AND no Q wave in V1 and V2 AND QRS_dur < 120 ms AND complete RBBB failed AND ((R_dur > 35 ms in V1 & V2 & QRS_balance > 0 in V1 & V2) OR (QRS_balance(V2) > 0 & max_ST(V2) < -50 uV) OR (in V1 or V2: R_dur > 40 ms & R_amp > 200 uV & max_ST < -100 uV) OR (QRS_balance(V3) > 0 & max_ST(V3) < -100 uV & max_ST(V2) < -50 uV) OR (max_ST(V1) < -50 uV & max_ST(V2) < -50 uV & max_ST(V3) < -50 uV)). Dating: ', possibly acute' if inferior injury present OR max_ST(V2) < -100 uV; else ', age undetermined'.",
        "effects": "Suppresses all RVH, IRBBB, BIVH, and standalone IMI statements.",
    },
    {
        "id": "ADULT_POSTMI",
        "section": "Adult Contour: Infarction",
        "statement": "Posterior infarct / Inferior-posterior infarct / Increased R/S ratio in V1, consider early transition or posterior infarct",
        "skip_if": "IPMI already passed.",
        "criteria": "Preconditions: QRS_dur < 120 ms AND RBBB, IRBBB, and RVH failed (default adult > 30y). Test 1: R_amp(V2,V3) > 700 uV & R_amp > 3*S_amp in V2 and V3. Test 2: QRS_balance > 0 in (V1 & V2) OR (V2 & V3). Test 3: max_ST(V1 or V2) < -100 uV. Test 4: T_amp(V1 or V2) > 0 uV. PMI 1: (Test 2 OR (Test 1 & Test 4)) AND Test 3 failed AND (((R:S(V1) > 1/2 & R_amp(V1) > 100 uV & R_dur(V1) > 20 ms) OR (R:S(V1) > 1/3 & R_amp(V1) > 100 uV & R_dur(V1) > 40 ms)) & T_amp(V1) > 0 uV & T_amp(V2) > 200 uV & T_amp(V3) > 200 uV & LVH failed). PMI 2: Tests 2, 3, and 4 all passed. Outputs: IPMI (suppresses IMI) if (PMI 1 or PMI 2) & IMI; POSTMI if PMI 2 & NOT IMI; QESPMI if PMI 1 & NOT PMI 2 & NOT IMI. Dating (IPMI/POSTMI): ', possibly acute' if PMI 2 & (IMI acute OR max_ST(V2) < -50 uV), else ', age undetermined'.",
        "effects": "If PMI 1 or PMI 2 passed, suppresses RSR.",
    },
    {
        "id": "ADULT_NST_ELEV",
        "section": "Adult Contour: ST Elevation",
        "statement": "Nonspecific ST abnormality",
        "skip_if": "LBBB, BRUG1, RBBB, or any infarct passed.",
        "criteria": "QRS_dur < 120 ms AND in >= 2 of {I, II, III, aVF, V3, V4, V5, V6}: (STJ > 50 uV & STM > 50 uV & STE > 50 uV) AND slope(QRS_onset -> J) > slope(ST_segment).",
        "effects": "Suppressed if MI, STDEP2, subendocardial injury, ischemia, or NSTT passed.",
    },
    {
        "id": "ADULT_EREP_TESTS",
        "section": "Adult Contour: ST Elevation (Early Repolarization Helpers)",
        "statement": "(Helper tests Early Repolarization 1, 1A, 3, 4, 5, 6)",
        "skip_if": "(RBBB & vent_rate > 120) OR LBBB passed.",
        "criteria": "Test 1: count = count(V1..V6 with QRS_balance > 0 & STJ >= 75 uV & STM >= 75 uV) + count({I,II,III,aVL,aVF} with QRS_balance > 0 & ST >= 50 uV); sum_min_ST = sum of min(STJ, STM) across passing leads. Test 1A: count >= 3 AND sum_min_ST >= 450 uV. Test 3: Test 1A AND 370 <= QTc <= 460 ms AND BRUG1/IRBBB/ILBBB/RBBB/RVH/LVH/all-MI all failed AND QRS_dur < 120 ms. Test 4: Test 1A AND BRUG1/RBBB/all-MI failed AND >= 1 lead (excl. aVR, V1) with QRS_balance > 0 & min_ST > (100 uV limb / 200 uV precordial). Test 5 (excl. aVR, V1): (max_ST < -50 uV in >= 1 lead AND max_ST < 20 uV in >= 2 leads) OR (max_ST < 0 uV in >= 2 leads). Test 6: (in >= 1 of {I,II,aVF,V3..V6}: T_amp < 0 OR T'_amp < -50 uV) OR (T/T'(aVL) < -100 uV & (QRS_axis < 50 deg OR (min_ST > 100 uV in {II,III,aVF} & min_ST < 50 uV in {V5,V6}))).",
    },
    {
        "id": "ADULT_SERYR1",
        "section": "Adult Contour: ST Elevation",
        "statement": "ST elevation, consider early repolarization, pericarditis, or injury",
        "skip_if": "LBBB or (RBBB & vent_rate > 120).",
        "criteria": "EREP Test 1A AND (Test 3 OR Test 4) AND (Test 5 OR Test 6). Also emitted by Injury Test 6 (Injury Test 5 failed & injury_flag set & no MIs & QRSV passed & NOT LVHR).",
    },
    {
        "id": "ADULT_PCARD",
        "section": "Adult Contour: ST Elevation",
        "statement": "[Possible] Acute pericarditis",
        "skip_if": "LBBB, (RBBB & vent_rate > 120), any infarct passed, or QRS_dur > 120 ms.",
        "criteria": "Possible Acute pericarditis: count({I,II,aVF} with STJ & STM > 75 uV) + count({V2..V6} with STJ & STM > 90 uV) >= 5 AND in >= 4 of {I, II, V4, V5, V6}: (T_amp > 0 uV & STJ > 0.25 * T_amp) AND in ALL leads except aVR & V1: (STJ & STM > -100 uV & T_amp > 0 uV). Acute pericarditis: Possible passed AND count({I,II,aVF} with STJ & STM >= 90 uV) + count({V2..V6} with STJ & STM >= 110 uV) >= 5.",
        "effects": "Skips all injury pattern tests.",
    },
    {
        "id": "ADULT_INJURY_TESTS",
        "section": "Adult Contour: ST Elevation (Injury Pattern Tests 1-6)",
        "statement": "(Helper tests Injury 1-6 setting injury_flag)",
        "skip_if": "LBBB, (RBBB & vent_rate > 120), or any pericarditis passed.",
        "criteria": "ST_LIMIT = 100 uV if frontal lead OR (lead in {V5,V6} & (R-S) >= 0 uV), else 200 uV. Tests 2-3 skip lead groups with MI (AMI->V2-V4, SMI->V2, IMI->II/III/aVF, LMI->I/aVL/V5/V6). Test 3 skips anterior if BRUG1, inferior if FLUT. Test 1: ALL 12 leads have QRS_balance < 1000 uV (frontal) and < 2000 uV (precordial). Test 2 (excl. aVR, V1): lead elevated (> ST_LIMIT) AND (QRS_balance > 0 OR precordial deflection < 1500 uV OR frontal deflection < 1000 uV OR (QRS_balance < 0 & max_S/deflection < 0.75)). Test 3 (excl. aVR, V1): lead elevated AND ((120<QRS<130 & balance>0 & balance/deflection>0.15) OR (130<QRS<150 & balance/deflection>0.25) OR (QRS>150 & balance/deflection>0.50) OR (QRS<120 & balance != 0 & min(STJ,STM) > 100 uV frontal / 200 uV precordial)). Set injury_flag if Test 1 passed and any of: precordial min_ST > 300 uV OR (precordial deflection < 1000 & min_ST > 200) OR frontal min_ST > 200 OR (frontal deflection < 750 & min_ST > 100) OR min_ST > 0.5*T_amp. Test 4 (if Test 3 passed): (precordial STJ&STM > 100 OR frontal STJ&STM > 50) AND ((T' < -150 & |T'| > T/8) OR T < 0) -> set injury_flag. Test 5 (reciprocal, if Test 1 or 2 passed, excl. aVR & V1): c5a = count(max_ST < -100), c5b = count(<-50), c5c = count(<0); if c5a > 0 OR c5b > 2 OR (c5b > 1 & c5c > 3) -> set injury_flag. Test 6: if Test 5 failed & injury_flag set & no MIs & QRSV passed & NOT LVHR -> emit SERYR1. If LVHR present -> clear injury_flag.",
    },
    {
        "id": "ADULT_ANTERIOR_INJURY",
        "section": "Adult Contour: ST Elevation (Regional Injury)",
        "statement": "ST elevation, consider anterior injury or acute infarct",
        "skip_if": "LBBB, (RBBB & vent_rate > 120), or pericarditis passed (sensitive criteria also skip BRUG1).",
        "criteria": "Standard: in any of {V2, V3, V4}, ST elevation criteria met AND injury_flag set. Sensitive Concomitant-Repolarization (NOT BRUG1, NOT {LVH,RBBB,IRBBB,LBBB,IVCB}, QRS < 140 ms, HR < 100 bpm): Inferior T_inv = T or T' < -100 uV in II or aVF; Inferior STD = STJ/STM/STE < -20 uV in II/III/aVF (downsloping if STE < STM < STJ). V2-V4 ST_thresh by deflection (R+S): <=500->100, <=1000->150, <=1500->200, <=2000->250, >2000->300 uV (-25 uV if inf STD & T_inv & downsloping). Points/lead (max 4): +1 if min_ST > ST_thresh; +1 if >=2 inf leads depressed+downsloping+T_inv; +1 if deflection < 500 & min_ST > 200; +1 if ST_thresh < 250 & min_ST > 300. Call if V2-V4 pts >= 2 AND >= 1 inf lead has STD or T_inv. Additional Part 1 (same exclusions): in V2 or V3 (STJ > 150 or STM > 250) & T > 1200 uV AND in {aVF,V6,I} (STJ < 0 & STM < -50 & T/T' > 100) AND max(Q,S)(V2,V3) <= 2000 uV. Additional Part 2 (acute dating of SMI/AMI/IMI; NOT {LVH,IVCB,ILBBB,LBBB,IRBBB,RBBB}, QRS < 116 ms, HR < 100, max(Q,S)(V2,V3) <= 2000 uV; in V1-V4): T1(STM>=100 & T>150 & T'<-150), T2(STM>=150 & T>250 & T'<-50), T3(STM>250 & T>1200), T4(STM>200 & T>500 & T>deflection); call if (T1 & T2) OR (T3 & T4) OR T4. MI acute dating: Q-wave AMI dated AC if min_ST > 200 & T > 0 & STE < T in V2-V4 (V2 for SMI), or V3 Q > 100 uV & Q_dur > 25 ms & pts >= 2 & Anterior Elevation Flag.",
        "effects": "If MI already stated in same lead group, dates MI as ', possibly acute' instead of separate injury statement. Combines with Lateral -> anterolateral injury.",
    },
    {
        "id": "ADULT_LATERAL_INJURY",
        "section": "Adult Contour: ST Elevation (Regional Injury)",
        "statement": "ST elevation, consider lateral injury or acute infarct",
        "skip_if": "LBBB, (RBBB & vent_rate > 120), or pericarditis passed.",
        "criteria": "In any of {I, aVL, V5, V6}: ST elevation criteria met AND injury test passed.",
        "effects": "Combines with Anterior -> anterolateral injury; with Inferior -> inferolateral injury; if all 3 -> anterolateral injury + inferior injury.",
    },
    {
        "id": "ADULT_INFERIOR_INJURY",
        "section": "Adult Contour: ST Elevation (Regional Injury)",
        "statement": "ST elevation, consider inferior injury or acute infarct",
        "skip_if": "LBBB, (RBBB & vent_rate > 120), or pericarditis passed. FLUT excludes inferior leads from Injury Test 3.",
        "criteria": "In II or aVF: ST elevation criteria met AND any injury test passed.",
        "effects": "Combines with Lateral -> inferolateral injury. If Ant+Lat+Inf -> anterolateral injury + inferior injury.",
    },
    {
        "id": "ADULT_COMBINED_INJURY",
        "section": "Adult Contour: ST Elevation (Combined Regional Injury)",
        "statement": "ST elevation, consider anterolateral / inferolateral injury or acute infarct",
        "criteria": "Anterior + Lateral + Inferior -> anterolateral injury + inferior injury. Anterior + Lateral -> anterolateral injury. Inferior + Lateral -> inferolateral injury.",
    },
    {
        "id": "ADULT_JST",
        "section": "Adult Contour: ST Depression",
        "statement": "Junctional ST depression, probably normal / probably abnormal",
        "skip_if": "ST-dep global skip (LBBB, QRS_dur > 125 ms, HR > 120 & RBBB, or (acute MI/injury & max_STE > max_STD)) OR LVHR OR RVH+2ST OR NST(elev) OR RBBB OR BRUG1 OR any MI/injury.",
        "criteria": "JSTN ('probably normal'): in >= 2 of 12 leads (excl. aVR): STJ < -100 uV AND STE >= 0 uV. JST ('probably abnormal'): in >= 2 of 12 leads (excl. aVR): STJ < -100 uV AND STE >= 0.5 * STJ.",
        "effects": "Suppressed if subendocardial injury, ischemia, or NSTT passed.",
    },
    {
        "id": "ADULT_NST_DEP",
        "section": "Adult Contour: ST Depression",
        "statement": "Nonspecific ST abnormality",
        "skip_if": "ST-dep global skip OR LVHR OR RVH+2ST OR NST(elev) OR RBBB OR BRUG1.",
        "criteria": "Test 1: in >= 2 of {I, II, aVL, V2..V6}: min(STM, STE) < min(STJ, -50 uV) OR (HR < 100 bpm & PR < 200 ms & in >= 2 of {I, II, aVL, V2..V6}: min(STM, STE) < min(STJ, P_onset_amp - 50 uV, -25 uV) & T_amp > STM + 100 uV). Test 2: in >= 2 of {I, II, aVL, aVF, V4, V5, V6}: (STJ < -50 uV & STE < 0 uV) OR (STE < min(STJ, STM) - 25 uV).",
        "effects": "Suppressed if MI, STDEP2, subendocardial injury, ischemia, or NSTT passed.",
    },
    {
        "id": "ADULT_STDEP2",
        "section": "Adult Contour: ST Depression",
        "statement": "ST depression, consider subendocardial injury",
        "skip_if": "ST-dep global skip OR LVHR OR RVH+2ST.",
        "criteria": "In >= 2 of {I, II, aVL, aVF, V2..V6} (skip V2..V4 if RBBB passed): STJ <= -100 uV AND STM <= -100 uV.",
        "effects": "Suppresses NST.",
    },
    {
        "id": "ADULT_SUBENDOCARDIAL_INJURY",
        "section": "Adult Contour: ST Depression (Regional Subendocardial Injury)",
        "statement": "Marked ST abnormality, possible [septal/anterior/lateral/inferior/anterolateral/inferolateral/anteroseptal] subendocardial injury",
        "skip_if": "ST-dep global skip.",
        "criteria": "Septal: SMI & POSTMI failed AND in V1 or V2: STJ & STM < -200 uV. Anterior: AMI & POSTMI & LVHR failed AND in V3 or V4: STJ & STM < -200 uV. Lateral: LMI & LVHR failed AND ((in V5 or V6: STJ & STM < -200 uV) OR (in I or aVL: STJ & STM < -100 uV)). Inferior: IMI & LVHR failed AND in II or aVF: STJ & STM < -100 uV. Special LVHR + Anterior: if LVHR present & NOT {LBBB,RBBB,any subendocardial,any STE,any STD,POSTMI,acute MI} & QRS_dur < 150 ms: in >= 2 of {V2, V3, V4}: ((balance>0 & max_R/deflection < 0.75) OR balance<0) AND ((max_ST < -100 & balance<0) OR (max_ST < -100 & balance>0 & T>0) OR (balance>0 & max_ST < 0 & T>0 & T'==0 & min_ST < -150)). Combinations: Ant+Lat (no Sep) -> anterolateral; Inf+Lat (no Sep/Ant) -> inferolateral; Sep+Ant -> anteroseptal.",
        "effects": "Suppresses NST, JSTN, JST, and T-wave tests. If IMI & STJ(III) > 100 uV, suppresses lateral subendocardial injury.",
    },
    {
        "id": "ADULT_AQRST",
        "section": "Adult Contour: T Wave",
        "statement": "Abnormal QRS-T angle, consider primary T wave abnormality",
        "skip_if": "T-wave global skip (LVHR, any injury, complete LBBB, subendocardial injury) OR any infarct OR RBBB OR BRUG1 OR any other T-wave abnormality.",
        "criteria": "((QRS_axis - T_axis) > 60 deg AND T_axis < 0 deg) OR ((QRS_axis - T_axis) < -60 deg AND T_axis > 90 deg).",
        "effects": "Suppressed if ischemia or NSTT passed.",
    },
    {
        "id": "ADULT_NT",
        "section": "Adult Contour: T Wave",
        "statement": "Nonspecific T wave abnormality",
        "skip_if": "T-wave global skip OR any infarct OR RBBB OR BRUG1.",
        "criteria": "Per-lead limit = (QRS_balance / 20 + 25 uV) if QRS_balance > 0 else 25 uV. Lead passes if special_T <= limit AND (special_T < 0 OR T_amp < 200 uV). Leads tested: V6..V3 (+ V2 if V3 passed) and {I, II, aVL} (skip any in {I,II,aVL} if special_T > 150 uV; skip aVL if QRS_balance < 0). Passes if >= 3 leads pass.",
        "effects": "Combined with NST into NSTT. Suppressed if ischemia or NSTT passed.",
    },
    {
        "id": "ADULT_T_ISCHEMIA_ANT",
        "section": "Adult Contour: T Wave (Ischemia)",
        "statement": "[ST &] [Marked] T wave abnormality, consider anterior ischemia",
        "skip_if": "T-wave global skip OR AMI OR POSTMI OR RBBB OR BRUG1 OR RVH+2ST.",
        "criteria": "Anterior ischemia: in >= 2 of {V2, V3, V4}: special_T <= -100 uV. Marked anterior ischemia: in >= 2 of {V2, V3, V4}: special_T <= -500 uV. Prefix 'ST &' if NST passed simultaneously.",
        "effects": "Suppresses NST, JSTN, JST, NT, QRST, STDEP2. Combines with lateral -> anterolateral.",
    },
    {
        "id": "ADULT_T_ISCHEMIA_LAT",
        "section": "Adult Contour: T Wave (Ischemia)",
        "statement": "[ST &] [Marked] T wave abnormality, consider lateral ischemia",
        "skip_if": "T-wave global skip OR LMI passed.",
        "criteria": "Skip aVL if QRS_balance(aVL) < 0. Lateral ischemia: in >= 2 of {I, aVL, V4, V5, V6}: special_T < -100 uV. Marked lateral ischemia: in >= 1 of {I, aVL, V5, V6}: special_T < -500 uV. Prefix 'ST &' if NST passed simultaneously.",
        "effects": "Suppresses NST, JSTN, JST, NT, QRST, STDEP2. Combines into anterolateral or inferolateral.",
    },
    {
        "id": "ADULT_T_ISCHEMIA_INF",
        "section": "Adult Contour: T Wave (Ischemia)",
        "statement": "[ST &] [Marked] T wave abnormality, consider inferior ischemia",
        "skip_if": "T-wave global skip OR any IMI passed.",
        "criteria": "Test aVF only if QRS_balance(aVF) > 0. Inferior ischemia: in II or aVF: special_T < -100 uV. Marked inferior ischemia: in II or aVF: special_T <= -500 uV. Prefix 'ST &' if NST passed simultaneously.",
        "effects": "Suppresses NST, JSTN, JST, NT, QRST, STDEP2. Combines with lateral -> inferolateral (if anterior ischemia failed).",
    },
    {
        "id": "ADULT_T_ISCHEMIA_COMBINED",
        "section": "Adult Contour: T Wave (Combined Ischemia)",
        "statement": "[ST &] [Marked] T wave abnormality, consider anterolateral / inferolateral ischemia",
        "skip_if": "T-wave global skip.",
        "criteria": "Anterolateral: AT AND LT. Marked anterolateral: (AT & MLT) OR (MAT & LT). Inferolateral: IT AND LT AND NOT AT. Marked inferolateral: ILT AND (MIT OR MLT). Prefix 'ST &' if NST passed simultaneously.",
        "effects": "Suppresses constituent regional ischemia statements, NST, JSTN, JST, NT, QRST, STDEP2.",
    },
    {
        "id": "ADULT_NSTT",
        "section": "Adult Contour: T Wave",
        "statement": "Nonspecific ST and T wave abnormality",
        "criteria": "All specific ischemia, pericarditis, and STDEP2/subendocardial tests failed AND NST passed AND NT passed.",
        "effects": "Suppresses NST, JSTN, JST, NT, QRST, STDEP2.",
    },
    {
        "id": "ADULT_LNGQT",
        "section": "Adult Contour: QT Interval",
        "statement": "Prolonged QT",
        "skip_if": "IVCB, RBBB, or LBBB passed OR QRS_dur > 120 ms OR vent_rate > 120 bpm OR T_offset_confidence == 0.",
        "criteria": "QTc_Bazett >= threshold (default adult thresholds: 460 ms if NT present; 480 ms if no NT/MI/ischemia; 500 ms if MI or ischemia present; +10 ms in females > 60y). Override: if vent_rate > 100 bpm -> threshold = 520 ms.",
    },
    {
        "id": "ADULT_STEMI",
        "section": "Adult Contour: Acute MI",
        "statement": "** ** ACUTE MI / STEMI ** **",
        "criteria": "(Any injury pattern cited AND any MI labeled ', age undetermined') OR (any infarct labeled ', possibly acute').",
    },
    {
        "id": "ADULT_CRVI",
        "section": "Adult Contour: Acute MI (RV Involvement)",
        "statement": "Consider right ventricular involvement in acute inferior infarct",
        "criteria": "STEMI passed AND (inferior/inferolateral injury OR acute inferior/inferior-posterior infarct) AND (STM(III) > STM(II) OR 2nd/3rd-degree AV block).",
    },
)

_PUNCT_SPLIT_RE = re.compile(r"([,()])")
_HYPHEN_SPACE_RE = re.compile(r"(?<=\w)-\s+(?=\w)")
_TRIE_END = ""


def normalize(text: str) -> tuple[str, ...]:
    """Casefold, fix stray spaces after hyphens, and isolate commas/parens."""
    cleaned = _HYPHEN_SPACE_RE.sub("-", text.casefold())
    return tuple(_PUNCT_SPLIT_RE.sub(r" \1 ", cleaned).split())


@lru_cache(maxsize=1)
def _token_index() -> tuple[dict[tuple[str, ...], str], dict[str, Any]]:
    exact: dict[tuple[str, ...], str] = {}
    root: dict[str, Any] = {}
    for token in (*STATEMENTS, *sorted(CONNECTOR_TOKENS)):
        lexemes = normalize(token)
        if not lexemes:
            continue
        exact.setdefault(lexemes, token)
        node = root
        for lex in lexemes:
            node = node.setdefault(lex, {})
        node.setdefault(_TRIE_END, token)
    return exact, root


@lru_cache(maxsize=65_536)
def _parse_lexemes(lexemes: tuple[str, ...]) -> tuple[str, ...] | None:
    exact, trie = _token_index()
    hit = exact.get(lexemes)
    if hit is not None:
        return (hit,)

    n = len(lexemes)
    dp: list[tuple[int, int, str] | None] = [None] * (n + 1)
    dp[0] = (0, -1, "")

    for start in range(n):
        state = dp[start]
        if state is None:
            continue
        next_count = state[0] + 1
        node = trie
        for end in range(start, n):
            nxt = node.get(lexemes[end])
            if nxt is None:
                break
            node = nxt
            token = node.get(_TRIE_END)
            if token is not None and (dp[end + 1] is None or next_count < dp[end + 1][0]):  # type: ignore[index]
                dp[end + 1] = (next_count, start, token)

    if dp[n] is None:
        return None

    tokens: list[str] = []
    pos = n
    while pos > 0:
        _, pos, token = dp[pos]  # type: ignore[misc]
        tokens.append(token)
    tokens.reverse()
    return tuple(tokens)


def parse_12sl(text: str) -> tuple[str, ...] | None:
    """Decompose a statement line into canonical 12SL tokens, or return None."""
    lexemes = normalize(text)
    if not lexemes:
        return None
    return _parse_lexemes(lexemes)
