"""Marquette 12SL report parser, index loader, and on-the-fly .npy record loader."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .marquette_12sl_rules import STATEMENTS
else:
    from marquette_12sl_rules import STATEMENTS

SOFTWARE_KEYS: dict[str, str] = {
    "agh": "reports_software",
    "heedb": "reports_software_old",
}
PHYSICIAN_KEY = "reports_physician"
VALID_SPLITS = ("software", "physician", "both", "unedited", "edited")

_PUNCT_SPLIT_RE = re.compile(r"([,()])")
_HYPHEN_SPACE_RE = re.compile(r"(?<=\w)-\s+(?=\w)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,)])")
_SPACE_AFTER_LPAREN_RE = re.compile(r"\(\s+")
_TRIE_END = ""

# MUSE overall ECG classification statements (Appendix B); always precede serial comparison.
_CLASSIFICATION_CODES: frozenset[int] = frozenset({1684, 1687, 1693, 1699})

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

# Hookup Advisor acquisition-noise annotations (Appendix B, is_12sl=False).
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


def normalize(text: str) -> tuple[str, ...]:
    """Casefold, fix stray spaces after hyphens (e.g. 'pre- excitation'), and isolate commas/parens."""
    cleaned = _HYPHEN_SPACE_RE.sub("-", text.casefold())
    return tuple(_PUNCT_SPLIT_RE.sub(r" \1 ", cleaned).split())


def _build_active_trie() -> dict[str, Any]:
    root: dict[str, Any] = {}
    for code in sorted(STATEMENTS):
        lexemes = normalize(STATEMENTS[code]["text"])
        if not lexemes:
            continue
        node = root
        for tok in lexemes:
            node = node.setdefault(tok, {})
        node.setdefault(_TRIE_END, code)
    return root


_EXACT_ACTIVE: dict[tuple[str, ...], int] = {
    normalize(STATEMENTS[c]["text"]): c for c in sorted(STATEMENTS, reverse=True)
}
_ACTIVE_TRIE = _build_active_trie()
_CLASSIFICATION_LEXEMES: frozenset[tuple[str, ...]] = frozenset(
    normalize(STATEMENTS[c]["text"]) for c in _CLASSIFICATION_CODES
)


@lru_cache(maxsize=65_536)
def _parse_lexemes(lexemes: tuple[str, ...]) -> tuple[int, ...] | None:
    exact = _EXACT_ACTIVE.get(lexemes)
    if exact is not None:
        return (exact,)

    n = len(lexemes)
    dp: list[tuple[int, int, int] | None] = [None] * (n + 1)
    dp[0] = (0, -1, -1)

    for start in range(n):
        state = dp[start]
        if state is None:
            continue
        next_count = state[0] + 1
        node = _ACTIVE_TRIE
        for end in range(start, n):
            nxt = node.get(lexemes[end])
            if nxt is None:
                break
            node = nxt
            code = node.get(_TRIE_END)
            if code is not None and (dp[end + 1] is None or next_count < dp[end + 1][0]):  # type: ignore[index]
                dp[end + 1] = (next_count, start, code)

    if dp[n] is None:
        return None

    codes: list[int] = []
    pos = n
    while pos > 0:
        _, pos, code = dp[pos]  # type: ignore[misc]
        codes.append(code)
    codes.reverse()
    return tuple(codes)


def parse_12sl(text: str) -> tuple[int, ...] | None:
    """Decompose a statement into active 12SL MUSE codes, or return None."""
    lexemes = normalize(text)
    if not lexemes:
        return None
    return _parse_lexemes(lexemes)


def format_codes(codes: tuple[int, ...]) -> str:
    """Render a sequence of active 12SL MUSE codes into clean statement text."""
    text = " ".join(STATEMENTS[c]["text"] for c in codes)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return _SPACE_AFTER_LPAREN_RE.sub("(", text)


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


def parse_report(value: object) -> tuple[tuple[tuple[int, ...], ...] | None, bool]:
    """Parse a raw report field into active 12SL code tuples.

    Returns (parsed_statements_or_None, out_of_order). Truncates at the serial-comparison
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

    parsed: list[tuple[int, ...]] = []
    for stmt in stmts:
        if _is_ignored(stmt.casefold()):
            continue
        codes = parse_12sl(stmt)
        if codes is None:
            return None, False
        parsed.append(codes)

    return (tuple(parsed) if parsed else None), False


def flatten_codes(parsed: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
    """Flatten per-line code tuples so composed (AGH) and atomic (HEEDB) reports compare identically."""
    return tuple(code for line in parsed for code in line)


def load_paths(index_path: str | Path, *, split: str = "both", max_samples: int | None = None) -> list[str]:
    """Load valid .npy paths from a TSV index built by prepare.py."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")

    paths: list[str] = []
    with Path(index_path).open() as stream:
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
                paths.append(path)
                if max_samples is not None and len(paths) >= max_samples:
                    break

    return paths


def load_record(path: str | Path, dataset: str) -> dict[str, Any]:
    """Load one .npy ECG record and attach parsed 12SL software/physician labels on the fly."""
    if dataset not in SOFTWARE_KEYS:
        raise ValueError(f"dataset must be one of {tuple(SOFTWARE_KEYS)}, got {dataset!r}")

    raw = np.load(path, allow_pickle=True)
    record = raw.item() if isinstance(raw, np.ndarray) and raw.ndim == 0 else raw
    if not isinstance(record, dict):
        raise ValueError(f"{path}: expected dict, got {type(record).__name__}")

    sw_codes, _ = parse_report(record.get(SOFTWARE_KEYS[dataset]))
    ph_codes, _ = parse_report(record.get(PHYSICIAN_KEY))
    return {
        **record,
        "path": str(path),
        "dataset": dataset,
        "software_codes": sw_codes,
        "physician_codes": ph_codes,
        "software_statements": tuple(format_codes(c) for c in sw_codes) if sw_codes else None,
        "physician_statements": tuple(format_codes(c) for c in ph_codes) if ph_codes else None,
    }
