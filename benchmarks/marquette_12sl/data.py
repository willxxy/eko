"""Marquette 12SL report parser, index loader, and raw XML/WFDB record loader."""

from __future__ import annotations

from base64 import b64decode
from collections.abc import Sequence
from fractions import Fraction
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import re
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from toolbox.marquette_12sl.rules import (
    CLASSIFICATION_STATEMENTS,
    CONNECTOR_TOKENS,
    STATEMENTS,
)

SOFTWARE_KEYS: dict[str, str] = {
    "agh": "reports_software",
    "heedb": "reports_software_old",
}
PHYSICIAN_KEY = "reports_physician"
VALID_SPLITS = ("software", "physician", "both", "unedited", "edited")
DEFAULT_INDEX_DIR = Path("benchmarks/marquette_12sl/index")

# Standard 10-second 500 Hz representation required by Eko tools and ECG plotting.
TARGET_SAMPLE_RATE = 500
SEGMENT_SECONDS = 10
TARGET_SAMPLES = TARGET_SAMPLE_RATE * SEGMENT_SECONDS

_PUNCT_SPLIT_RE = re.compile(r"([,()])")
_HYPHEN_SPACE_RE = re.compile(r"(?<=\w)-\s+(?=\w)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,)])")
_SPACE_AFTER_LPAREN_RE = re.compile(r"\(\s+")
_SEGMENT_SUFFIX_RE = re.compile(r"_(\d+)$")
_LIST_PREFIX_RE = re.compile(r"^(?:[-•]\s+|\d+[.)]\s+)")
_TRIE_END = ""

_UNIT_SCALE_TO_MV: dict[str, float] = {
    "mv": 1.0,
    "millivolt": 1.0,
    "millivolts": 1.0,
    "uv": 1e-3,
    "microvolt": 1e-3,
    "microvolts": 1e-3,
    "v": 1e3,
    "volt": 1e3,
    "volts": 1e3,
}

# Serial comparison section headers: everything from here to end of report is serial diff.
_SERIAL_SECTION_PREFIXES: tuple[str, ...] = (
    "when compared with ecg of",
    "the system removed serial comparison",
)

# Non-diagnostic mode/alert banners stripped without rejecting the adult ECG.
_BANNER_PREFIXES: tuple[str, ...] = ("*** critical test result:",)
_BANNER_EXACT: frozenset[str] = frozenset(
    {
        "*** age and gender specific ecg analysis ***",
        "*** critical test result:",
        "high hr",
        "low hr",
        "long qtc",
        "stemi",
        "acs / ischemia",
        "av block",
        "arrhythmia",
    }
)

# Standalone serial/workflow notices that can appear without a COMPAR header.
_SERIAL_PREFIXES: tuple[str, ...] = (
    "previous ecg",
    "vent. rate has increased",
    "vent. rate has decreased",
)
_SERIAL_EXACT: frozenset[str] = frozenset(
    {
        "no previous ecgs available",
        "poor data quality in current ecg precludes serial comparison",
        "serial comparison not performed, all previous tracings are of poor data quality",
        "warning: demographic data different",
        "no significant change was found",
        "significant changes have occurred",
        "current undetermined rhythm precludes rhythm comparison, needs review",
        "previous ecg has undetermined rhythm, needs review",
        "(unconfirmed)",
        "report dictated, transcription pending",
    }
)

# Hookup Advisor acquisition-noise annotations (Appendix B, non-12SL).
_HOOKUP_PREFIXES: tuple[str, ...] = (
    "poor data quality",
    "powerline interference",
    "baseline wander",
    "muscle tremor",
    "electrode noise",
)
_HOOKUP_EXACT: frozenset[str] = frozenset(
    {
        "disconnected",
        "in lead",
        "in leads",
        "limb lead",
        *"nap nst nax ra la rl ll h e i m ii iii avr avl avf mvr my mz cc5 cm5 d a j x y z r l n f a1 a2 a3 a4".split(),
        *(f"v{i}" for i in range(1, 10)),
        *(f"v{i}r" for i in range(2, 10)),
        *(f"c{i}" for i in range(1, 10)),
        *(f"c{i}r" for i in range(2, 10)),
    }
)

_ALL_TOKENS: tuple[str, ...] = (*STATEMENTS, *sorted(CONNECTOR_TOKENS))

_PREFIX_TOKENS: frozenset[str] = frozenset(
    {
        "Accelerated",
        "Possible",
        "Cannot rule out",
        "ST &",
        "with occasional",
        "with frequent",
        "and consecutive",
    }
)
_SUFFIX_TOKENS: frozenset[str] = frozenset(
    {
        ", possibly acute",
        ", age undetermined",
        "(masked by fascicular block?)",
        ", plus right ventricular hypertrophy",
        "with QRS widening",
        "with repolarization abnormality",
        "with QRS widening and repolarization abnormality",
        "in a pattern of bigeminy",
    }
)
_LVH_CRITERIA_TOKENS: frozenset[str] = frozenset(
    {
        "R in aVL",
        "Sokolow-Lyon",
        "Cornell Product",
        "Romhilt-Estes",
    }
)


def normalize(text: str) -> tuple[str, ...]:
    """Casefold, fix stray spaces after hyphens (e.g. 'pre- excitation'), and isolate commas/parens."""
    cleaned = _HYPHEN_SPACE_RE.sub("-", text.casefold())
    return tuple(_PUNCT_SPLIT_RE.sub(r" \1 ", cleaned).split())


def _build_trie() -> dict[str, Any]:
    root: dict[str, Any] = {}
    for token in _ALL_TOKENS:
        lexemes = normalize(token)
        if not lexemes:
            continue
        node = root
        for lex in lexemes:
            node = node.setdefault(lex, {})
        node.setdefault(_TRIE_END, token)
    return root


_EXACT_TOKENS: dict[tuple[str, ...], str] = {normalize(token): token for token in _ALL_TOKENS}
_TOKEN_TRIE = _build_trie()
_CLASSIFICATION_LEXEMES: frozenset[tuple[str, ...]] = frozenset(
    normalize(text) for text in CLASSIFICATION_STATEMENTS
)


@lru_cache(maxsize=65_536)
def _parse_lexemes(lexemes: tuple[str, ...]) -> tuple[str, ...] | None:
    exact = _EXACT_TOKENS.get(lexemes)
    if exact is not None:
        return (exact,)

    n = len(lexemes)
    dp: list[tuple[int, int, str] | None] = [None] * (n + 1)
    dp[0] = (0, -1, "")

    for start in range(n):
        state = dp[start]
        if state is None:
            continue
        next_count = state[0] + 1
        node = _TOKEN_TRIE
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


def format_line(tokens: Sequence[str]) -> str:
    """Render a sequence of canonical 12SL tokens into clean statement text."""
    text = " ".join(tokens)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return _SPACE_AFTER_LPAREN_RE.sub("(", text)


def flatten_statements(parsed: Sequence[Sequence[str]]) -> tuple[str, ...]:
    """Flatten per-line token tuples so composed (AGH) and atomic (HEEDB) reports compare identically."""
    return tuple(token for line in parsed for token in line)


def group_statements(tokens: Sequence[str]) -> tuple[str, ...]:
    """Regroup flattened 12SL tokens into complete statement strings in order."""
    units: list[list[str]] = []
    lvh_criteria: list[list[str]] = []
    prefixes: list[str] = []

    for token in tokens:
        if token in CONNECTOR_TOKENS:
            continue
        if token in _PREFIX_TOKENS:
            prefixes.append(token)
        elif token in _LVH_CRITERIA_TOKENS and units:
            lvh_criteria[-1].append(token)
        elif token in _SUFFIX_TOKENS and units:
            units[-1].append(token)
        else:
            units.append([*prefixes, token])
            lvh_criteria.append([])
            prefixes.clear()

    if prefixes:
        units.append(prefixes)
        lvh_criteria.append([])

    grouped: list[str] = []
    for parts, crits in zip(units, lvh_criteria):
        text = format_line(parts)
        if crits:
            text = f"{text} ({', '.join(sorted(set(crits)))})"
        grouped.append(text)
    return tuple(grouped)


def statement_set(tokens: Sequence[str]) -> frozenset[str]:
    """Canonical unordered set of regrouped 12SL statements."""
    return frozenset(group_statements(tokens))


def extract_statements(value: object) -> list[str]:
    """Extract non-empty stripped strings from an .npy report field, dropping standalone '.'."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if value is None:
        return []
    if isinstance(value, str):
        s = value.strip()
        return [s] if s and s != "." else []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [s for item in value if isinstance(item, str) and (s := item.strip()) and s != "."]
    return []


def _is_ignored(text_cf: str) -> bool:
    if text_cf in _BANNER_EXACT or text_cf in _SERIAL_EXACT or text_cf in _HOOKUP_EXACT:
        return True
    if (
        text_cf.startswith(_BANNER_PREFIXES)
        or text_cf.startswith(_SERIAL_PREFIXES)
        or text_cf.startswith(_HOOKUP_PREFIXES)
    ):
        return True
    return "manual comparison required" in text_cf or "disconnected" in text_cf


def parse_report(value: object) -> tuple[tuple[tuple[str, ...], ...] | None, bool]:
    """Parse a raw .npy report field into canonical 12SL token tuples.

    Returns (parsed_lines_or_None, out_of_order). Truncates at the serial-comparison
    header only when no overall ECG classification appears after it.
    """
    stmts = extract_statements(value)
    if not stmts:
        return None, False

    for idx, stmt in enumerate(stmts):
        if stmt.casefold().startswith(_SERIAL_SECTION_PREFIXES):
            if any(normalize(tail) in _CLASSIFICATION_LEXEMES for tail in stmts[idx + 1 :]):
                return None, True
            stmts = stmts[:idx]
            break

    parsed: list[tuple[str, ...]] = []
    for stmt in stmts:
        if _is_ignored(stmt.casefold()):
            continue
        tokens = parse_12sl(stmt)
        if tokens is None:
            return None, False
        parsed.append(tokens)

    return (tuple(parsed) if parsed else None), False


def parse_statement_list(lines: Sequence[str]) -> dict[str, Any]:
    """Parse stored canonical statement lines into ordered and unordered representations."""
    parsed = tuple(tokens for line in lines if (tokens := parse_12sl(line)) is not None)
    ordered = group_statements(flatten_statements(parsed))
    return {
        "lines": [format_line(line) for line in parsed],
        "ordered": ordered,
        "items": frozenset(ordered),
    }


def _strip_outer_fence(lines: list[str]) -> list[str]:
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1] == "```":
        return lines[1:-1]
    return lines


def parse_response(text: str) -> dict[str, Any]:
    """Parse an agent's final statement list into canonical 12SL statements."""
    from eko import DONE_MARKER

    cleaned = text.rstrip().removesuffix(DONE_MARKER).strip()
    raw_lines = _strip_outer_fence([line.strip() for line in cleaned.splitlines() if line.strip()])

    parsed: list[tuple[str, ...]] = []
    unparsed: list[str] = []
    for line in raw_lines:
        tokens = parse_12sl(line)
        if tokens is None:
            trimmed = _LIST_PREFIX_RE.sub("", line).strip()
            if trimmed != line:
                tokens = parse_12sl(trimmed)
            if tokens is None and trimmed.endswith("."):
                tokens = parse_12sl(trimmed[:-1].strip())
        if tokens is None:
            unparsed.append(line)
        else:
            parsed.append(tokens)

    ordered = group_statements(flatten_statements(parsed))
    items = frozenset(ordered)
    return {
        "lines": [format_line(line) for line in parsed],
        "ordered": ordered,
        "items": items,
        "unparsed_lines": unparsed,
        "valid": bool(items) and not unparsed,
    }


def load_npy(path: str | Path) -> dict[str, Any]:
    raw = np.load(path, allow_pickle=True)
    record = raw.item() if isinstance(raw, np.ndarray) and raw.ndim == 0 else raw
    if not isinstance(record, dict):
        raise ValueError(f"{path}: expected dict, got {type(record).__name__}")
    return record


def load_record(path: str | Path, dataset: str) -> dict[str, Any]:
    """Load one .npy ECG record and attach parsed 12SL software/physician statement lines."""
    if dataset not in SOFTWARE_KEYS:
        raise ValueError(f"dataset must be one of {tuple(SOFTWARE_KEYS)}, got {dataset!r}")

    record = load_npy(path)
    sw_parsed, _ = parse_report(record.get(SOFTWARE_KEYS[dataset]))
    ph_parsed, _ = parse_report(record.get(PHYSICIAN_KEY))
    return {
        **record,
        "path": str(path),
        "dataset": dataset,
        "software_statements": [format_line(line) for line in sw_parsed] if sw_parsed else None,
        "physician_statements": [format_line(line) for line in ph_parsed] if ph_parsed else None,
    }


def default_index(dataset: str) -> Path:
    if dataset not in SOFTWARE_KEYS:
        raise ValueError(f"dataset must be one of {tuple(SOFTWARE_KEYS)}, got {dataset!r}")
    return DEFAULT_INDEX_DIR / f"{dataset}.tsv"


def append(stream, row: dict[str, Any]) -> None:
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def iter_rows(path: str | Path, *, missing_ok: bool = False):
    path = Path(path)
    if missing_ok and not path.exists():
        return
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_cases(
    index_path: str | Path,
    dataset: str,
    *,
    split: str = "both",
    max_samples: int | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Load indexed .npy cases without reading waveforms upfront."""
    if dataset not in SOFTWARE_KEYS:
        raise ValueError(f"dataset must be one of {tuple(SOFTWARE_KEYS)}, got {dataset!r}")
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")

    index_path = Path(index_path).expanduser()
    if not index_path.is_file():
        raise ValueError(
            f"No Marquette 12SL index at {index_path}; run benchmarks.marquette_12sl.prepare first"
        )

    rows: list[dict[str, Any]] = []
    with index_path.open() as stream:
        header = stream.readline().rstrip("\n").split("\t")
        if header != ["path", "sw_clean", "ph_clean", "unedited"]:
            raise ValueError(f"Unexpected index header in {index_path}: {header!r}")

        for line in stream:
            path, sw, ph, uned = line.rstrip("\n").split("\t")
            sw_ok, ph_ok, is_uned = sw == "1", ph == "1", uned == "1"
            keep = (
                (split == "software" and sw_ok)
                or (split == "physician" and ph_ok)
                or (split == "both" and sw_ok and ph_ok)
                or (split == "unedited" and sw_ok and ph_ok and is_uned)
                or (split == "edited" and sw_ok and ph_ok and not is_uned)
            )
            if keep:
                rows.append({
                    "case_id": Path(path).stem,
                    "npy_path": path,
                    "dataset": dataset,
                    "unedited": is_uned,
                })

    if seed is not None:
        random.Random(seed).shuffle(rows)
    if max_samples is not None:
        rows = rows[:max_samples]

    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate case_id stems in {index_path}")
    return rows


def iter_responses(path: str | Path, cases: list[dict[str, Any]], *, missing_ok: bool = False):
    """Match saved response rows to expected cases and verify the .npy path matches."""
    by_id = {case["case_id"]: case for case in cases}
    for row in iter_rows(path, missing_ok=missing_ok):
        case = by_id.get(row.get("case_id"))
        if case is None:
            continue
        if row.get("npy_path") != case["npy_path"]:
            raise ValueError(f"Record path differs for case {row['case_id']} in {path}")
        yield case, row


def _unit_scale_to_mv(unit: str | None, *, default: str) -> float:
    # casefold maps both U+00B5 (µ) and U+03BC (μ) to 'μ'; normalize to 'u'.
    key = (unit or default).strip().casefold().replace("μ", "u")
    scale = _UNIT_SCALE_TO_MV.get(key)
    if scale is None:
        raise ValueError(f"Unsupported ECG amplitude unit: {unit!r}")
    return scale


def _unify_lead_order(ecg: np.ndarray, order: Sequence[str]) -> np.ndarray:
    """Reorder channels to toolbox.leads.LEADS (case-insensitive)."""
    from toolbox.leads import LEADS

    lookup = {name.strip().casefold(): idx for idx, name in enumerate(order)}
    indices = [lookup[lead.casefold()] for lead in LEADS]
    return np.ascontiguousarray(ecg[indices, :], dtype=np.float32)


def _segment_index(npy_path: str | Path) -> int:
    match = _SEGMENT_SUFFIX_RE.search(Path(npy_path).stem)
    return int(match.group(1)) if match else 0


def load_agh_waveform(xml_path: str | Path) -> tuple[np.ndarray, int]:
    """Read raw AGH MUSE XML Rhythm waveform in mV and standard LEADS order."""
    from toolbox.leads import LEADS

    root = ET.parse(xml_path).getroot()
    waveform = root.find("Waveform[WaveformType='Rhythm']")
    if waveform is None:
        raise ValueError(f"{xml_path}: missing Rhythm Waveform node")

    exponent_text = waveform.findtext("SampleExponent")
    if exponent_text is not None and int(exponent_text) != 0:
        raise ValueError(f"{xml_path}: nonzero SampleExponent ({exponent_text!r})")
    orig_sf = int(waveform.findtext("SampleBase") or 0)
    if orig_sf <= 0:
        raise ValueError(f"{xml_path}: invalid SampleBase")

    waveform_units = waveform.findtext("LeadAmplitudeUnits")
    leads: dict[str, np.ndarray] = {}
    for node in waveform.findall("LeadData"):
        lead_id = (node.findtext("LeadID") or "").strip().upper()
        raw_b64 = node.findtext("WaveFormData")
        scale_text = node.findtext("LeadAmplitudeUnitsPerBit")
        if not lead_id or raw_b64 is None or scale_text is None:
            raise ValueError(f"{xml_path}: incomplete LeadData entry for {lead_id!r}")
        unit_scale = _unit_scale_to_mv(
            node.findtext("LeadAmplitudeUnits") or waveform_units, default="MICROVOLTS"
        )
        samples = np.frombuffer(b64decode(raw_b64), dtype="<i2").astype(np.float32)
        leads[lead_id] = samples * (float(scale_text) * unit_scale)

    i, ii = leads["I"], leads["II"]
    leads.setdefault("III", ii - i)
    leads.setdefault("AVR", -(i + ii) / 2.0)
    leads.setdefault("AVL", i - ii / 2.0)
    leads.setdefault("AVF", ii - i / 2.0)

    ecg = np.stack([leads[lead.upper()] for lead in LEADS], axis=0).astype(np.float32, copy=False)
    return ecg, orig_sf


def load_heedb_waveform(record_path: str | Path) -> tuple[np.ndarray, int | float]:
    """Read raw HEEDB WFDB waveform in mV and standard LEADS order."""
    import wfdb

    path = Path(record_path)
    if path.suffix.lower() in {".hea", ".dat", ".mat"}:
        path = path.with_suffix("")
    raw, fields = wfdb.rdsamp(str(path))
    ecg = np.asarray(raw.T, dtype=np.float32)
    units = fields.get("units") or []
    if units:
        scales = np.array([_unit_scale_to_mv(u, default="mV") for u in units], dtype=np.float32)
        ecg = ecg * scales[:, None]

    ecg = _unify_lead_order(ecg, fields["sig_name"])
    return ecg, fields["fs"]


def resample_to_500hz(ecg: np.ndarray, orig_sf: int | float) -> np.ndarray:
    """Polyphase-resample waveform to 500 Hz; leave 500 Hz unchanged."""
    from scipy.signal import resample_poly

    if float(orig_sf) == float(TARGET_SAMPLE_RATE):
        return np.ascontiguousarray(ecg, dtype=np.float32)
    ratio = Fraction(TARGET_SAMPLE_RATE) / Fraction(str(orig_sf))
    return resample_poly(ecg, ratio.numerator, ratio.denominator, axis=1).astype(np.float32, copy=False)


def prepare_ecg(
    file_path: str | Path,
    dataset: str,
    destination: str | Path,
    *,
    npy_path: str | Path,
) -> np.ndarray:
    """Load the original raw waveform, standardize to 500 Hz mV, and stage record.mat."""
    from scipy.io import savemat
    from toolbox.leads import DEFAULT_MEASUREMENT_LEAD

    if dataset == "agh":
        ecg, orig_sf = load_agh_waveform(file_path)
    elif dataset == "heedb":
        ecg, orig_sf = load_heedb_waveform(file_path)
    else:
        raise ValueError(f"Unsupported dataset: {dataset!r}")

    ecg = resample_to_500hz(ecg, orig_sf)
    start = _segment_index(npy_path) * TARGET_SAMPLES
    signal = np.ascontiguousarray(ecg[:, start : start + TARGET_SAMPLES], dtype=np.float32)
    if signal.shape[1] != TARGET_SAMPLES:
        raise ValueError(f"{file_path}: expected {TARGET_SAMPLES} samples at 500 Hz, got {signal.shape[1]}")

    savemat(
        destination,
        {
            "feats": signal,
            "curr_sample_rate": int(TARGET_SAMPLE_RATE),
            "measurement_lead": DEFAULT_MEASUREMENT_LEAD,
        },
    )
    return signal
