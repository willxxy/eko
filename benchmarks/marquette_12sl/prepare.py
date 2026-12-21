"""Build once: scan AGH and HEEDB .npy files and write valid 12SL path indexes."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import glob
from multiprocessing import Pool
import os
from pathlib import Path
import sys
import time

import numpy as np
from tqdm import tqdm

if __package__:
    from .data import PHYSICIAN_KEY, SOFTWARE_KEYS, flatten_statements, parse_report, statement_sequence
else:
    from data import PHYSICIAN_KEY, SOFTWARE_KEYS, flatten_statements, parse_report, statement_sequence


DEFAULT_AGH_GLOB = "/batch_data/agh/preprocessed_250_10/*/*.npy"
DEFAULT_HEEDB_GLOB = "/batch_data/heedb/preprocessed_250_10/*/*.npy"
DEFAULT_OUTPUT_DIR = Path("benchmarks/marquette_12sl/index")
CHUNK_SIZE = 256
DEFAULT_WORKERS = min(32, os.cpu_count() or 4)


def scan_chunk(
    paths: list[str],
    software_key: str,
) -> tuple[list[tuple[str, int, int, int]], Counter[str], str | None]:
    rows: list[tuple[str, int, int, int]] = []
    stats: Counter[str] = Counter()
    first_error: str | None = None

    for path in paths:
        try:
            raw = np.load(path, allow_pickle=True)
            record = raw.item() if isinstance(raw, np.ndarray) and raw.ndim == 0 else raw
        except Exception as exc:
            stats["errors"] += 1
            first_error = first_error or f"{path}: {exc}"
            continue

        if not isinstance(record, dict):
            stats["errors"] += 1
            first_error = first_error or f"{path}: expected dict, got {type(record).__name__}"
            continue

        stats["files"] += 1
        file_path = record.get("file_path")
        if not file_path or not isinstance(file_path, str):
            stats["missing_file_path"] += 1
            continue

        sw_parsed, sw_ooo = parse_report(record.get(software_key))
        ph_parsed, ph_ooo = parse_report(record.get(PHYSICIAN_KEY))
        stats["out_of_order"] += int(sw_ooo or ph_ooo)

        sw_ok = int(sw_parsed is not None)
        ph_ok = int(ph_parsed is not None)
        if not (sw_ok or ph_ok):
            continue

        unedited = int(
            sw_parsed is not None
            and ph_parsed is not None
            and statement_sequence(flatten_statements(sw_parsed))
            == statement_sequence(flatten_statements(ph_parsed))
        )
        rows.append((path, sw_ok, ph_ok, unedited))

        stats["sw_clean"] += sw_ok
        stats["ph_clean"] += ph_ok
        if sw_ok and ph_ok:
            stats["both"] += 1
            stats["unedited" if unedited else "edited"] += 1

    return rows, stats, first_error


def build_index(name: str, pattern: str, software_key: str, output: Path, workers: int) -> Counter[str]:
    paths = list(tqdm(glob.iglob(pattern), desc=f"Listing {name}", unit="file", delay=0.5))
    if not paths:
        print(f"Skipping {name}: 0 files matched {pattern}", file=sys.stderr)
        return Counter()

    start = time.monotonic()
    n_workers = min(workers, (len(paths) + CHUNK_SIZE - 1) // CHUNK_SIZE)
    chunks = (paths[i : i + CHUNK_SIZE] for i in range(0, len(paths), CHUNK_SIZE))
    worker_fn = partial(scan_chunk, software_key=software_key)

    valid_rows: list[tuple[str, int, int, int]] = []
    stats: Counter[str] = Counter()
    first_error: str | None = None

    with Pool(n_workers) as pool, tqdm(
        total=len(paths), desc=f"Indexing {name} (workers={n_workers})", unit="file"
    ) as bar:
        for chunk_rows, chunk_stats, err in pool.imap_unordered(worker_fn, chunks):
            valid_rows.extend(chunk_rows)
            stats.update(chunk_stats)
            first_error = first_error or err
            bar.update(chunk_stats["files"] + chunk_stats["errors"])

    valid_rows.sort(key=lambda r: r[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_suffix(output.suffix + ".tmp")
    with tmp_output.open("w") as stream:
        stream.write("path\tsw_clean\tph_clean\tunedited\n")
        for path, sw_ok, ph_ok, uned in valid_rows:
            stream.write(f"{path}\t{sw_ok}\t{ph_ok}\t{uned}\n")
    tmp_output.replace(output)

    elapsed = time.monotonic() - start
    size_mb = output.stat().st_size / (1024 * 1024)
    if first_error:
        print(f"Warning: {name} had {stats['errors']:,} unreadable files (first: {first_error})", file=sys.stderr)
    print(
        f"Wrote {output} ({len(valid_rows):,} valid / {stats['files']:,} files, "
        f"{size_mb:.1f} MB, {elapsed:.1f}s)"
    )
    return stats


def pct(part: int, whole: int) -> str:
    return "  0.0%" if whole == 0 else f"{100.0 * part / whole:5.1f}%"


def fmt_pct(part: int, whole: int) -> str:
    return f"{part:,} ({pct(part, whole)})"


def print_summary(results: list[tuple[str, Counter[str]]]) -> None:
    print(
        f"\n{'Dataset':<9} {'Files':>10} {'SW Clean':>18} {'PH Clean':>18} "
        f"{'Both':>18} {'Unedited':>18} {'Edited':>18} {'OutOfOrder':>10}"
    )
    for name, s in results:
        f, b = s["files"], s["both"]
        print(
            f"{name:<9} {f:>10,} "
            f"{fmt_pct(s['sw_clean'], f):>18} "
            f"{fmt_pct(s['ph_clean'], f):>18} "
            f"{fmt_pct(b, f):>18} "
            f"{fmt_pct(s['unedited'], b):>18} "
            f"{fmt_pct(s['edited'], b):>18} "
            f"{s['out_of_order']:>10,}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agh", default=DEFAULT_AGH_GLOB, help="Glob pattern for AGH .npy files")
    parser.add_argument("--heedb", default=DEFAULT_HEEDB_GLOB, help="Glob pattern for HEEDB .npy files")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for agh.tsv and heedb.tsv (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    datasets = [
        ("agh", args.agh, SOFTWARE_KEYS["agh"]),
        ("heedb", args.heedb, SOFTWARE_KEYS["heedb"]),
    ]
    results = [
        (name, build_index(name, pattern, sw_key, args.output_dir / f"{name}.tsv", args.workers))
        for name, pattern, sw_key in datasets
    ]
    print_summary(results)


if __name__ == "__main__":
    main()
