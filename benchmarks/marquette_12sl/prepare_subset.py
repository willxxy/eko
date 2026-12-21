"""Prepare a Marquette 12SL TSV index for one exact diagnostic statement (natural distribution)."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from multiprocessing import Pool
import os
from pathlib import Path
import random
import re

from tqdm import tqdm

from .data import (
    DEFAULT_INDEX_DIR,
    SOFTWARE_KEYS,
    default_index,
    load_cases,
    load_record,
    parse_statement_list,
)

CHUNK_SIZE = 256
DEFAULT_WORKERS = min(32, os.cpu_count() or 4)
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str) -> str:
    return _SLUG_RE.sub("_", text.casefold()).strip("_") or "subset"


def _scan_chunk(
    rows: list[tuple[str, str, str, str]],
    *,
    dataset: str,
    needle: str,
) -> tuple[int, list[tuple[str, str, str, str]], Counter[str], Counter[str]]:
    matched: list[tuple[str, str, str, str]] = []
    outcomes: Counter[str] = Counter()
    near_matches: Counter[str] = Counter()

    for row in rows:
        record = load_record(row[0], dataset)
        sw = parse_statement_list(record["software_statements"])["items"] if record["software_statements"] else frozenset()
        ph = parse_statement_list(record["physician_statements"])["items"] if record["physician_statements"] else frozenset()

        in_sw = any(stmt.casefold() == needle for stmt in sw)
        in_ph = any(stmt.casefold() == needle for stmt in ph)
        if in_sw or in_ph:
            matched.append(row)
            if in_sw and in_ph:
                outcomes["retained"] += 1
            elif in_sw:
                outcomes["deleted_by_physician"] += 1
            else:
                outcomes["added_by_physician"] += 1
            continue

        for stmt in sw | ph:
            if needle in stmt.casefold():
                near_matches[stmt] += 1

    return len(rows), matched, outcomes, near_matches


def _read_both_rows(index_path: Path, dataset: str) -> list[tuple[str, str, str, str]]:
    allowed = {case["npy_path"] for case in load_cases(index_path, dataset, split="both")}
    kept: list[tuple[str, str, str, str]] = []
    with index_path.open() as stream:
        stream.readline()  # Header already validated by load_cases.
        for line in stream:
            parts = tuple(line.rstrip("\n").split("\t"))
            if parts[0] in allowed:
                kept.append(parts)  # type: ignore[arg-type]
    return kept


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(SOFTWARE_KEYS), default="agh")
    parser.add_argument("--statement", required=True, help="Exact canonical 12SL statement (e.g. 'Atrial fibrillation')")
    parser.add_argument("--index", type=Path, help="Input TSV index from benchmarks.marquette_12sl.prepare")
    parser.add_argument("--max-samples", type=int, help="Optional random cap preserving natural edit distribution")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output", type=Path, help="Output TSV path (default: index/<dataset>_<statement>.tsv)")
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.index is None:
        args.index = default_index(args.dataset)
    if args.output is None:
        args.output = DEFAULT_INDEX_DIR / f"{args.dataset}_{_slugify(args.statement)}.tsv"
    return args


def main() -> None:
    args = parse_args()
    rows = _read_both_rows(args.index, args.dataset)
    if not rows:
        raise SystemExit(f"No rows matched split='both' in {args.index}")

    needle = args.statement.casefold()
    worker_fn = partial(_scan_chunk, dataset=args.dataset, needle=needle)
    chunks = [rows[i : i + CHUNK_SIZE] for i in range(0, len(rows), CHUNK_SIZE)]
    n_workers = min(args.workers, len(chunks))

    matched: list[tuple[str, str, str, str]] = []
    outcomes: Counter[str] = Counter()
    near_matches: Counter[str] = Counter()

    if n_workers == 1:
        with tqdm(total=len(rows), desc=f"Scanning {args.dataset}", unit="ecg") as bar:
            for chunk in chunks:
                n_scanned, chunk_rows, chunk_outcomes, chunk_near = worker_fn(chunk)
                matched.extend(chunk_rows)
                outcomes.update(chunk_outcomes)
                near_matches.update(chunk_near)
                bar.update(n_scanned)
    else:
        with Pool(n_workers) as pool, tqdm(total=len(rows), desc=f"Scanning {args.dataset}", unit="ecg") as bar:
            for n_scanned, chunk_rows, chunk_outcomes, chunk_near in pool.imap_unordered(worker_fn, chunks):
                matched.extend(chunk_rows)
                outcomes.update(chunk_outcomes)
                near_matches.update(chunk_near)
                bar.update(n_scanned)

    if not matched:
        print(f"No exact matches for {args.statement!r} in {args.index}.")
        if near_matches:
            print("Closest exact statements:")
            for stmt, count in near_matches.most_common(15):
                print(f"  {count:>6,}  {stmt}")
        raise SystemExit(1)

    matched.sort(key=lambda r: r[0])
    if args.max_samples is not None and len(matched) > args.max_samples:
        random.Random(args.seed).shuffle(matched)
        selected = sorted(matched[: args.max_samples], key=lambda r: r[0])
    else:
        selected = matched

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = args.output.with_suffix(args.output.suffix + ".tmp")
    with tmp_output.open("w") as stream:
        stream.write("path\tsw_clean\tph_clean\tunedited\n")
        for row in selected:
            stream.write("\t".join(row) + "\n")
    tmp_output.replace(args.output)

    print(
        f"Wrote {args.output}: {len(selected):,} / {len(matched):,} natural occurrences "
        f"(retained={outcomes['retained']:,}, deleted_by_ph={outcomes['deleted_by_physician']:,}, "
        f"added_by_ph={outcomes['added_by_physician']:,})"
    )
    print("\nNext steps:")
    print(
        f"  Rules: bash scripts/eval_marquette_rules.sh "
        f"--dataset {args.dataset} --index {args.output} --statement {args.statement!r}"
    )
    print(
        f"  Agent: bash scripts/run_marquette_12sl.sh "
        f"--dataset {args.dataset} --index {args.output} "
        f"--output benchmark-results/marquette-12sl/{args.dataset}_{_slugify(args.statement)}/responses.jsonl"
    )


if __name__ == "__main__":
    main()
