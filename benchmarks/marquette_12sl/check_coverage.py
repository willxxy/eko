"""Check ECG statement coverage against GE 12SL rules with MUSE token decomposition."""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache, partial
from heapq import nsmallest
from multiprocessing import Pool
from typing import Any

import numpy as np
from tqdm import tqdm

if __package__:
    from .marquette_12sl_rules import ACTIVE_12SL_CODES, RULES, STATEMENTS
else:
    from marquette_12sl_rules import ACTIVE_12SL_CODES, RULES, STATEMENTS


DEFAULT_AGH_GLOB = "/batch_data/agh/preprocessed_250_10/*/*.npy"
DEFAULT_HEEDB_GLOB = "/batch_data/heedb/preprocessed_250_10/*/*.npy"
DEFAULT_HEEDB_SOFTWARE_KEY = "reports_software_old"
REPORT_FIELDS = ("reports_software", "reports_physician")
CHUNK_SIZE = 256
DEFAULT_WORKERS = min(32, os.cpu_count() or 4)

PUNCT_SPLIT_RE = re.compile(r"([,()])")
HYPHEN_SPACE_RE = re.compile(r"(?<=\w)-\s+(?=\w)")
TRIE_END = ""

SERIAL_CODES: frozenset[int] = frozenset(
    code
    for code, stmt in STATEMENTS.items()
    if stmt["category"] == "Serial Comparison" or stmt.get("hookup_advisor")
)

# Runtime-parameterized MUSE serial lines (dates, rate deltas, unconfirmed/previous-ECG notices).
DYNAMIC_SERIAL_PREFIXES: tuple[str, ...] = (
    "when compared with ecg of",
    "previous ecg",
    "vent. rate has increased",
    "vent. rate has decreased",
)


def _is_dynamic_serial(text_cf: str) -> bool:
    return text_cf.startswith(DYNAMIC_SERIAL_PREFIXES) or "manual comparison required" in text_cf


def normalize(text: str) -> tuple[str, ...]:
    """Casefold, fix stray spaces after hyphens (e.g. 'pre- excitation'), and isolate comma/parens."""
    cleaned = HYPHEN_SPACE_RE.sub("-", text.casefold())
    return tuple(PUNCT_SPLIT_RE.sub(r" \1 ", cleaned).split())


def _build_trie(codes: list[int]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for code in codes:
        lexemes = normalize(STATEMENTS[code]["text"])
        if not lexemes:
            continue
        node = root
        for tok in lexemes:
            node = node.setdefault(tok, {})
        node.setdefault(TRIE_END, code)
    return root


def _is_dp_eligible(code: int) -> bool:
    stmt = STATEMENTS[code]
    text = stmt["text"]
    if text == ".":
        return False
    return not (stmt.get("hookup_advisor") and len(text) == 1 and text.isalpha())


EXACT_ACTIVE: dict[tuple[str, ...], int] = {
    normalize(STATEMENTS[c]["text"]): c for c in sorted(ACTIVE_12SL_CODES, reverse=True)
}
EXACT_MANUAL: dict[tuple[str, ...], int] = {
    normalize(STATEMENTS[c]["text"]): c
    for c in sorted(STATEMENTS, key=lambda c: (c in SERIAL_CODES, -c))
    if STATEMENTS[c]["text"] != "."
}
ACTIVE_TRIE = _build_trie(sorted(ACTIVE_12SL_CODES))
MANUAL_TRIE = _build_trie(
    sorted([c for c in STATEMENTS if _is_dp_eligible(c)], key=lambda c: (c not in SERIAL_CODES, c))
)

ALL_MANUAL_KEYS: frozenset[str] = frozenset(s["text"].casefold() for s in STATEMENTS.values())
ACTIVE_12SL_KEYS: frozenset[str] = frozenset(STATEMENTS[c]["text"].casefold() for c in ACTIVE_12SL_CODES)
CODE_TO_KEY: dict[int, str] = {c: s["text"].casefold() for c, s in STATEMENTS.items()}
RULE_CODE_SETS: tuple[frozenset[int], ...] = tuple(frozenset(r["codes"]) for r in RULES if r["codes"])


def dp_parse(lexemes: tuple[str, ...], trie: dict[str, Any]) -> tuple[int, ...] | None:
    """Minimum-token decomposition of lexemes using a MUSE statement trie."""
    n = len(lexemes)
    dp: list[tuple[int, int, int] | None] = [None] * (n + 1)
    dp[0] = (0, -1, -1)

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
            code = node.get(TRIE_END)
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


@lru_cache(maxsize=65_536)
def _parse_lexemes(lexemes: tuple[str, ...]) -> tuple[str, tuple[int, ...], bool]:
    code = EXACT_ACTIVE.get(lexemes)
    if code is not None:
        return "12sl", (code,), True

    active = dp_parse(lexemes, ACTIVE_TRIE)
    if active is not None:
        return "12sl", active, False

    code = EXACT_MANUAL.get(lexemes)
    if code is not None:
        return ("serial" if code in SERIAL_CODES else "manual"), (code,), True

    manual = dp_parse(lexemes, MANUAL_TRIE)
    if manual is not None:
        bucket = "serial" if any(c in SERIAL_CODES for c in manual) else "manual"
        return bucket, manual, False

    return "unparsed", (), False


def classify(raw: str) -> tuple[str, tuple[int, ...], bool]:
    """Return (bucket, codes, is_exact) where bucket is 12sl/manual/serial/unparsed."""
    text_cf = raw.strip().casefold()
    if not text_cf:
        return "unparsed", (), False
    if _is_dynamic_serial(text_cf):
        return "serial", (), False

    lexemes = normalize(text_cf)
    if not lexemes:
        return "unparsed", (), False
    return _parse_lexemes(lexemes)


@dataclass
class ScanResult:
    name: str
    files: int
    errors: int
    first_error: str | None
    counts: dict[str, Counter[str]]
    clean_12sl: dict[str, int]
    pair_stats: Counter[str]


def extract_statements(value: object) -> list[str]:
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


def inspect_record(statements: list[str]) -> tuple[bool, tuple[str, ...]]:
    """Return (is_clean_12sl, flattened_non_serial_lexemes)."""
    has_12sl = False
    is_clean = True
    diag: list[str] = []

    for stmt in statements:
        bucket, _, _ = classify(stmt)
        if bucket == "serial":
            continue
        diag.extend(normalize(stmt))
        if bucket == "12sl":
            has_12sl = True
        else:
            is_clean = False

    return (has_12sl and is_clean), tuple(diag)


def scan_chunk(
    paths: list[str],
    fields: tuple[str, ...],
    field_keys: dict[str, str],
) -> tuple[int, int, str | None, dict[str, Counter[str]], dict[str, int], Counter[str]]:
    counts = {f: Counter() for f in fields}
    clean_12sl = {f: 0 for f in fields}
    pair_stats: Counter[str] = Counter()
    compare_pair = "reports_software" in fields and "reports_physician" in fields

    loaded = 0
    errors = 0
    first_error: str | None = None

    for path in paths:
        try:
            raw = np.load(path, allow_pickle=True)
            record = raw.item() if isinstance(raw, np.ndarray) and raw.ndim == 0 else raw
        except Exception as exc:
            errors += 1
            first_error = first_error or f"{path}: {exc}"
            continue

        if not isinstance(record, dict):
            errors += 1
            first_error = first_error or f"{path}: expected dict, got {type(record).__name__}"
            continue

        loaded += 1
        rec_clean: dict[str, bool] = {}
        rec_diag: dict[str, tuple[str, ...]] = {}
        rec_non_empty: dict[str, bool] = {}

        for field in fields:
            stmts = extract_statements(record.get(field_keys[field]))
            counts[field].update(stmts)
            is_clean, diag = inspect_record(stmts)
            clean_12sl[field] += int(is_clean)
            rec_clean[field] = is_clean
            rec_diag[field] = diag
            rec_non_empty[field] = bool(stmts)

        if not (compare_pair and rec_non_empty["reports_software"] and rec_non_empty["reports_physician"]):
            continue

        pair_stats["both"] += 1
        if rec_diag["reports_software"] == rec_diag["reports_physician"]:
            pair_stats["unedited"] += 1
            pair_stats["unedited_clean_12sl"] += int(rec_clean["reports_physician"])
        else:
            pair_stats["edited"] += 1
            pair_stats["edited_clean_12sl"] += int(rec_clean["reports_physician"])

    return loaded, errors, first_error, counts, clean_12sl, pair_stats


def scan_dataset(name: str, pattern: str, fields: tuple[str, ...], field_keys: dict[str, str], workers: int) -> ScanResult:
    paths = list(tqdm(glob.iglob(pattern), desc=f"Listing {name}", unit="file", delay=0.5))
    total_counts = {f: Counter() for f in fields}
    total_clean = {f: 0 for f in fields}
    total_pair: Counter[str] = Counter()

    if not paths:
        print(f"Scanning {name}: 0 files matched {pattern}", file=sys.stderr, flush=True)
        return ScanResult(name, 0, 0, None, total_counts, total_clean, total_pair)

    start = time.monotonic()
    workers = min(workers, (len(paths) + CHUNK_SIZE - 1) // CHUNK_SIZE)
    chunks = (paths[i : i + CHUNK_SIZE] for i in range(0, len(paths), CHUNK_SIZE))
    scan = partial(scan_chunk, fields=fields, field_keys=field_keys)

    loaded = 0
    errors = 0
    first_error: str | None = None
    with Pool(workers) as pool, tqdm(total=len(paths), desc=f"Scanning {name} (workers={workers})", unit="file") as bar:
        for n_ok, n_err, err, c_counts, c_clean, c_pair in pool.imap_unordered(scan, chunks):
            loaded += n_ok
            errors += n_err
            bar.update(n_ok + n_err)
            first_error = first_error or err
            for field in fields:
                total_counts[field].update(c_counts[field])
                total_clean[field] += c_clean[field]
            total_pair.update(c_pair)

    elapsed = time.monotonic() - start
    print(f"Done {name}: {loaded:,} ok, {errors:,} errors ({elapsed:.1f}s)", file=sys.stderr, flush=True)
    return ScanResult(name, loaded, errors, first_error, total_counts, total_clean, total_pair)


def combine_results(results: list[ScanResult], fields: tuple[str, ...]) -> ScanResult:
    counts = {f: Counter() for f in fields}
    clean = {f: 0 for f in fields}
    pair: Counter[str] = Counter()
    for r in results:
        for f in fields:
            counts[f].update(r.counts[f])
            clean[f] += r.clean_12sl[f]
        pair.update(r.pair_stats)
    first_error = next((r.first_error for r in results if r.first_error), None)
    return ScanResult("combined", sum(r.files for r in results), sum(r.errors for r in results), first_error, counts, clean, pair)


def pct(part: int, whole: int) -> str:
    return "  0.0%" if whole == 0 else f"{100.0 * part / whole:5.1f}%"


def summarize_counts(raw: Counter[str]) -> dict[str, Any]:
    folded: Counter[str] = Counter()
    for stmt, count in raw.items():
        folded[stmt.casefold()] += count

    occ = Counter()
    uniq = Counter()
    manual = Counter()
    unparsed = Counter()
    exact_12sl = 0
    exact_codes: set[int] = set()
    parsed_codes: set[int] = set()

    for stmt, count in folded.items():
        bucket, codes, is_exact = classify(stmt)
        occ[bucket] += count
        uniq[bucket] += 1
        if bucket == "manual":
            manual[stmt] += count
        elif bucket == "unparsed":
            unparsed[stmt] += count
        if codes:
            parsed_codes.update(codes)
            if is_exact:
                exact_codes.add(codes[0])
                if bucket == "12sl":
                    exact_12sl += count

    return {
        "total_occ": sum(folded.values()),
        "total_uniq": len(folded),
        "occ": occ,
        "uniq": uniq,
        "exact_12sl": exact_12sl,
        "exact_codes": exact_codes,
        "parsed_codes": parsed_codes,
        "manual": manual,
        "unparsed": unparsed,
    }


def print_field_report(field: str, key_desc: str, rows: list[ScanResult], top_n: int) -> None:
    stats = [summarize_counts(r.counts[field]) for r in rows]

    print(f"\n{'=' * 106}")
    print(f"FIELD: {field} ({key_desc})")
    print(f"{'=' * 106}")

    print("\n1) Occurrence & Clean-ECG Coverage")
    print(
        f"{'Dataset':<9} {'Files':>10} {'Total Occ':>12}  "
        f"{'12SL (exact->parsed)':>21}  {'Manual':>7} {'Serial':>7} {'Unparsed':>9}  {'Clean 12SL ECGs':>18}"
    )
    for r, s in zip(rows, stats):
        tot = s["total_occ"]
        o = s["occ"]
        arrow = f"{pct(s['exact_12sl'], tot)} -> {pct(o['12sl'], tot)}"
        clean = f"{r.clean_12sl[field]:,} ({pct(r.clean_12sl[field], r.files)})"
        print(
            f"{r.name:<9} {r.files:>10,} {tot:>12,}  "
            f"{arrow:>21}  {pct(o['manual'], tot):>7} {pct(o['serial'], tot):>7} "
            f"{pct(o['unparsed'], tot):>9}  {clean:>18}"
        )

    print("\n2) Unique Strings & Manual Recall (exact -> parsed)")
    print(
        f"{'Dataset':<9} {'Unique':>9} {'(Serial / Unparsed)':>21}  "
        f"{f'All ({len(ALL_MANUAL_KEYS)})':>16}  {f'12SL ({len(ACTIVE_12SL_KEYS)})':>16}  {f'Rules ({len(RULE_CODE_SETS)})':>16}"
    )
    for r, s in zip(rows, stats):
        u = s["uniq"]
        ex, pa = s["exact_codes"], s["parsed_codes"]
        all_ex = len({CODE_TO_KEY[c] for c in ex})
        all_pa = len({CODE_TO_KEY[c] for c in pa})
        act_ex = len({CODE_TO_KEY[c] for c in ex if c in ACTIVE_12SL_CODES})
        act_pa = len({CODE_TO_KEY[c] for c in pa if c in ACTIVE_12SL_CODES})
        rul_ex = sum(bool(cs & ex) for cs in RULE_CODE_SETS)
        rul_pa = sum(bool(cs & pa) for cs in RULE_CODE_SETS)
        uniq_pair = f"({u['serial']:,} / {u['unparsed']:,})"
        print(
            f"{r.name:<9} {s['total_uniq']:>9,} {uniq_pair:>21}  "
            f"{f'{all_ex} -> {all_pa}':>16}  {f'{act_ex} -> {act_pa}':>16}  {f'{rul_ex} -> {rul_pa}':>16}"
        )

    if top_n <= 0:
        return

    for r, s in zip(rows[:-1], stats[:-1]):
        unp = s["unparsed"]
        if unp:
            top = nsmallest(top_n, unp, key=lambda stmt: (-unp[stmt], stmt))
            print(f"\nTop {len(top)} Unparsed [{r.name} / {field}]")
            for stmt in top:
                print(f"  {unp[stmt]:>10,}  {stmt}")

        man = s["manual"]
        if man:
            top_m = nsmallest(min(top_n, 10), man, key=lambda stmt: (-man[stmt], stmt))
            print(f"\nTop {len(top_m)} Non-12SL Manual [{r.name} / {field}]")
            for stmt in top_m:
                print(f"  {man[stmt]:>10,}  {stmt}")


def print_pair_report(rows: list[ScanResult]) -> None:
    print(f"\n{'=' * 106}")
    print("SOFTWARE vs PHYSICIAN (diagnostic statements excluding serial/hookup)")
    print(f"{'=' * 106}")
    print(f"{'Dataset':<9} {'Both':>10}  {'Unedited':>18}  {'Unedited Clean 12SL':>21}  {'Edited Clean 12SL':>21}")
    for r in rows:
        p = r.pair_stats
        both, uned, edit = p["both"], p["unedited"], p["edited"]
        uned_clean = p["unedited_clean_12sl"]
        edit_clean = p["edited_clean_12sl"]
        print(
            f"{r.name:<9} {both:>10,}  "
            f"{f'{uned:,} ({pct(uned, both)})':>18}  "
            f"{f'{uned_clean:,} ({pct(uned_clean, uned)})':>21}  "
            f"{f'{edit_clean:,} ({pct(edit_clean, edit)})':>21}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check ECG statement coverage against GE Marquette 12SL.")
    parser.add_argument("--agh", default=DEFAULT_AGH_GLOB, help="Glob pattern for AGH .npy files")
    parser.add_argument("--heedb", default=DEFAULT_HEEDB_GLOB, help="Glob pattern for HEEDB .npy files")
    parser.add_argument(
        "--heedb-software-key",
        default=DEFAULT_HEEDB_SOFTWARE_KEY,
        help=f"Dict key for HEEDB software reports (default: {DEFAULT_HEEDB_SOFTWARE_KEY})",
    )
    parser.add_argument("--field", choices=(*REPORT_FIELDS, "both"), default="both")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--top", type=int, default=15, help="Top N unparsed per dataset (0 to hide)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    fields = REPORT_FIELDS if args.field == "both" else (args.field,)
    specs = [
        ("agh", args.agh, {"reports_software": "reports_software", "reports_physician": "reports_physician"}),
        ("heedb", args.heedb, {"reports_software": args.heedb_software_key, "reports_physician": "reports_physician"}),
    ]
    results = [scan_dataset(name, pattern, fields, keys, args.workers) for name, pattern, keys in specs]
    rows = [*results, combine_results(results, fields)]

    for r in results:
        if r.errors:
            print(f"Warning: {r.name} skipped {r.errors:,} unreadable files (first: {r.first_error})", file=sys.stderr)

    for field in fields:
        key_desc = " | ".join(f"{name}: {keys[field]}" for name, _, keys in specs)
        print_field_report(field, key_desc, rows, args.top)

    if len(fields) == 2:
        print_pair_report(rows)


if __name__ == "__main__":
    main()
