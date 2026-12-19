"""Measure ECG statement coverage against GE 12SL rules, ignoring case only."""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from functools import partial
from heapq import nsmallest
from multiprocessing import Pool

import numpy as np
from tqdm import tqdm

if __package__:
    from .marquette_12sl_rules import ACTIVE_12SL_CODES, RULES, STATEMENTS
else:
    from marquette_12sl_rules import ACTIVE_12SL_CODES, RULES, STATEMENTS


DEFAULT_AGH_GLOB = "/batch_data/agh/preprocessed_250_10/*/*.npy"
DEFAULT_HEEDB_GLOB = "/batch_data/heedb/preprocessed_250_10/*/*.npy"
REPORT_FIELDS = ("reports_software", "reports_physician")
CHUNK_SIZE = 256
DEFAULT_WORKERS = min(32, os.cpu_count() or 4)

ALL_MANUAL_TEXTS: frozenset[str] = frozenset(stmt["text"] for stmt in STATEMENTS.values())
ACTIVE_12SL_TEXTS: frozenset[str] = frozenset(
    STATEMENTS[code]["text"] for code in ACTIVE_12SL_CODES
)
MANUAL_KEYS = frozenset(map(str.casefold, ALL_MANUAL_TEXTS))
ACTIVE_KEYS = frozenset(map(str.casefold, ACTIVE_12SL_TEXTS))
RULE_KEYS = tuple(
    frozenset(STATEMENTS[code]["text"].casefold() for code in rule["codes"])
    for rule in RULES
    if rule["codes"]
)


@dataclass
class ScanResult:
    name: str
    files: int
    errors: int
    first_error: str | None
    counts: dict[str, Counter[str]]


def extract_statements(value: object) -> list[str]:
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if value is None:
        return []
    if isinstance(value, str):
        return [str(value)]
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [str(item) for item in value if isinstance(item, str)]
    return []


def scan_chunk(paths: list[str], fields: tuple[str, ...]) -> tuple[int, int, str | None, dict[str, Counter[str]]]:
    counts = {field: Counter() for field in fields}
    loaded = 0
    errors = 0
    first_error: str | None = None

    for path in paths:
        try:
            raw = np.load(path, allow_pickle=True)
            record = raw.item() if isinstance(raw, np.ndarray) and raw.ndim == 0 else raw
        except Exception as exc:
            errors += 1
            if first_error is None:
                first_error = f"{path}: {exc}"
            continue

        if not isinstance(record, dict):
            errors += 1
            if first_error is None:
                first_error = f"{path}: expected dict, got {type(record).__name__}"
            continue

        loaded += 1
        for field in fields:
            counts[field].update(extract_statements(record.get(field)))

    return loaded, errors, first_error, counts


def scan_dataset(name: str, pattern: str, fields: tuple[str, ...], workers: int) -> ScanResult:
    paths = list(tqdm(glob.iglob(pattern), desc=f"Listing {name}", unit="file", delay=0.5))
    total_counts = {field: Counter() for field in fields}
    if not paths:
        print(f"Scanning {name}: 0 files matched {pattern}", file=sys.stderr, flush=True)
        return ScanResult(name=name, files=0, errors=0, first_error=None, counts=total_counts)

    start = time.monotonic()
    workers = min(workers, (len(paths) + CHUNK_SIZE - 1) // CHUNK_SIZE)
    chunks = (paths[i : i + CHUNK_SIZE] for i in range(0, len(paths), CHUNK_SIZE))
    scan = partial(scan_chunk, fields=fields)

    loaded = 0
    errors = 0
    first_error: str | None = None
    with Pool(workers) as pool, tqdm(
        total=len(paths), desc=f"Scanning {name} (workers={workers})", unit="file"
    ) as progress:
        for chunk_loaded, chunk_errors, chunk_err, chunk_counts in pool.imap_unordered(scan, chunks):
            loaded += chunk_loaded
            errors += chunk_errors
            progress.update(chunk_loaded + chunk_errors)
            if first_error is None and chunk_err is not None:
                first_error = chunk_err
            for field in fields:
                total_counts[field].update(chunk_counts[field])

    elapsed = time.monotonic() - start
    print(f"Done {name}: {loaded:,} ok, {errors:,} errors ({elapsed:.1f}s)", file=sys.stderr, flush=True)
    return ScanResult(name=name, files=loaded, errors=errors, first_error=first_error, counts=total_counts)


def combine_results(results: list[ScanResult], fields: tuple[str, ...]) -> ScanResult:
    combined_counts = {field: Counter() for field in fields}
    for result in results:
        for field in fields:
            combined_counts[field].update(result.counts[field])

    first_error = next((r.first_error for r in results if r.first_error), None)
    return ScanResult(
        name="combined",
        files=sum(r.files for r in results),
        errors=sum(r.errors for r in results),
        first_error=first_error,
        counts=combined_counts,
    )


def casefold_counts(counts: Counter[str]) -> Counter[str]:
    # Fold each distinct spelling once, preserving every occurrence.
    folded = Counter()
    for statement, count in counts.items():
        folded[statement.casefold()] += count
    return folded


def pct(part: int, whole: int) -> str:
    if whole == 0:
        return "  0.0%"
    return f"{100.0 * part / whole:5.1f}%"


def fmt_count_pct(part: int, whole: int) -> str:
    return f"{part:,} ({pct(part, whole)})"


def fmt_found_miss(found: int, total: int) -> str:
    return f"{found:,} / {total - found:,} ({pct(found, total)})"


def fmt_occurrences(exact: int, found: int, total: int) -> str:
    return f"{pct(exact, total)} -> {pct(found, total)} {found:>12,} {total - found:>12,}"


def print_field_report(field: str, rows: list[ScanResult], top_missing: int) -> None:
    all_total = len(MANUAL_KEYS)
    active_total = len(ACTIVE_KEYS)
    rules_total = len(RULE_KEYS)
    folded = [casefold_counts(r.counts[field]) for r in rows]

    print(f"\n{'=' * 94}")
    print(f"FIELD: {field} (case-insensitive exact match)")
    print(f"{'=' * 94}")

    print("\n1) Dataset -> Manual: Unique Statements")
    print(
        f"{'Dataset':<10} {'Files':>10} {'Unique':>8}  "
        f"{f'In Manual ({all_total})':>18} {'Miss Manual':>11}  "
        f"{f'In 12SL ({active_total})':>18} {'Miss 12SL':>10}"
    )
    for r, counts in zip(rows, folded):
        unique = len(counts)
        in_all = len(MANUAL_KEYS & counts.keys())
        in_12sl = len(ACTIVE_KEYS & counts.keys())
        print(
            f"{r.name:<10} {r.files:>10,} {unique:>8,}  "
            f"{fmt_count_pct(in_all, unique):>18} {unique - in_all:>11,}  "
            f"{fmt_count_pct(in_12sl, unique):>18} {unique - in_12sl:>10,}"
        )

    print("\n2) Total Statement Occurrences (exact -> case-insensitive, counts after normalization)")
    print(
        f"{'Dataset':<10} {'Total':>12}  "
        f"{f'Manual ({all_total})':>16} {'Matched':>12} {'Missed':>12}  "
        f"{f'12SL ({active_total})':>16} {'Matched':>12} {'Missed':>12}"
    )
    for r, counts in zip(rows, folded):
        raw = r.counts[field]
        total = sum(counts.values())
        exact_all = sum(raw[s] for s in ALL_MANUAL_TEXTS)
        exact_12sl = sum(raw[s] for s in ACTIVE_12SL_TEXTS)
        in_all = sum(counts[s] for s in MANUAL_KEYS)
        in_12sl = sum(counts[s] for s in ACTIVE_KEYS)
        print(
            f"{r.name:<10} {total:>12,}  "
            f"{fmt_occurrences(exact_all, in_all, total)}  "
            f"{fmt_occurrences(exact_12sl, in_12sl, total)}"
        )

    print("\n3) Manual -> Dataset: Found / Missing")
    print(
        f"{'Dataset':<10}  "
        f"{f'All Statements ({all_total})':>22}  "
        f"{f'Active 12SL ({active_total})':>22}  "
        f"{f'Coded Rules ({rules_total})':>22}"
    )
    for r, counts in zip(rows, folded):
        all_found = len(MANUAL_KEYS & counts.keys())
        active_found = len(ACTIVE_KEYS & counts.keys())
        rules_found = sum(any(key in counts for key in keys) for keys in RULE_KEYS)
        print(
            f"{r.name:<10}  "
            f"{fmt_found_miss(all_found, all_total):>22}  "
            f"{fmt_found_miss(active_found, active_total):>22}  "
            f"{fmt_found_miss(rules_found, rules_total):>22}"
        )

    if top_missing <= 0:
        return

    combined = folded[-1]
    missing = nsmallest(
        top_missing,
        (stmt for stmt in combined if stmt not in MANUAL_KEYS),
        key=lambda stmt: (-combined[stmt], stmt),
    )
    if not missing:
        return

    print(f"\nTop {len(missing)} Missing Dataset Statements (combined, not in All Statements)")
    for stmt in missing:
        print(f"  {combined[stmt]:>10,}  {stmt}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check case-insensitive exact matches against GE Marquette 12SL rules."
    )
    parser.add_argument("--agh", default=DEFAULT_AGH_GLOB, help="Glob pattern for AGH .npy files")
    parser.add_argument("--heedb", default=DEFAULT_HEEDB_GLOB, help="Glob pattern for HEEDB .npy files")
    parser.add_argument(
        "--field",
        choices=(*REPORT_FIELDS, "both"),
        default="both",
        help="Report key to analyze from each .npy dict (default: both)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Worker process count (default: {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Show top N unmatched dataset statements (0 to hide; default: 10)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    fields = REPORT_FIELDS if args.field == "both" else (args.field,)
    datasets = [("agh", args.agh), ("heedb", args.heedb)]
    results = [scan_dataset(name, pattern, fields, args.workers) for name, pattern in datasets]
    combined = combine_results(results, fields)
    rows = [*results, combined]

    for result in results:
        if result.errors:
            print(
                f"Warning: {result.name} skipped {result.errors:,} unreadable files "
                f"(first: {result.first_error})",
                file=sys.stderr,
            )

    for field in fields:
        print_field_report(field, rows, args.top)


if __name__ == "__main__":
    main()
