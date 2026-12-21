"""Fast, print-only evaluation of deterministic GE Marquette 12SL DSP + rules."""

from __future__ import annotations

import argparse
import atexit
from collections import Counter
from multiprocessing import Pool
import os
from pathlib import Path
import tempfile
import time
from typing import Any

from rich.console import Console
from tqdm import tqdm

from toolbox.marquette_12sl import (
    check_conduction_axis_12sl,
    check_hypertrophy_12sl,
    check_infarction_repol_12sl,
    check_rhythm_12sl,
    measure_12sl,
    validate_12sl_statements,
)
from toolbox.marquette_12sl.dsp import MARQUETTE_DELINEATOR_ENV, MARQUETTE_DELINEATORS

from .data import (
    SOFTWARE_KEYS,
    STATEMENTS_CLOSE,
    STATEMENTS_OPEN,
    VALID_SPLITS,
    default_index,
    extract_statements,
    load_cases,
    load_record,
    prepare_ecg,
)
from .score import score_row, summarize_group

console = Console(highlight=False, soft_wrap=True)

_AGE_GENDER_BANNER = "*** age and gender specific ecg analysis ***"
_DISPLAY_PAIRS = (
    ("agent_vs_software", "rules_vs_software"),
    ("agent_vs_physician", "rules_vs_physician"),
    ("software_vs_physician", "software_vs_physician"),
)
_GLOBAL_KEYS = (
    "vent_rate_bpm",
    "pr_ms",
    "qrs_dur_ms",
    "qtc_bazett_ms",
    "p_detected",
    "p_axis_deg",
    "qrs_axis_deg",
    "t_axis_deg",
)

_worker_dir: Path | None = None
_worker_counter = 0


def _temp_root() -> str | None:
    shm = Path("/dev/shm")
    return str(shm) if shm.is_dir() and os.access(shm, os.W_OK) else None


def _init_worker(delineator: str) -> None:
    global _worker_dir, _worker_counter
    os.environ[MARQUETTE_DELINEATOR_ENV] = delineator
    tmp = tempfile.TemporaryDirectory(prefix="marquette-rules-", dir=_temp_root())
    atexit.register(tmp.cleanup)
    _worker_dir = Path(tmp.name)
    _worker_counter = 0


def _run_rules(mat_path: Path) -> tuple[list[str], dict[str, Any], dict[str, Any]]:
    path = str(mat_path)
    rhythm = check_rhythm_12sl(path)
    cond = check_conduction_axis_12sl(path)
    hyp = check_hypertrophy_12sl(path)
    inf_repol = check_infarction_repol_12sl(path)
    globals_ = measure_12sl(path, leads=[])["global"]

    candidates = [
        *rhythm["candidate_statements"],
        *cond["candidate_statements"],
        *hyp["candidate_statements"],
        *inf_repol["candidate_statements"],
    ]
    checked = validate_12sl_statements(candidates)
    summary_globals = {key: globals_.get(key) for key in _GLOBAL_KEYS}
    return candidates, checked, summary_globals


def _eval_case(case: dict[str, Any]) -> dict[str, Any]:
    global _worker_counter
    assert _worker_dir is not None
    _worker_counter += 1
    mat_path = _worker_dir / f"{_worker_counter}.mat"

    response: dict[str, Any] = {
        "case_id": case["case_id"],
        "dataset": case["dataset"],
        "software_statements": None,
        "physician_statements": None,
        "status": "ok",
    }
    age_gender_mode = False
    error: str | None = None
    globals_: dict[str, Any] = {}

    try:
        source = load_record(case["npy_path"], case["dataset"])
        response["software_statements"] = source["software_statements"]
        response["physician_statements"] = source["physician_statements"]
        raw_sw = extract_statements(source.get(SOFTWARE_KEYS[case["dataset"]]))
        age_gender_mode = any(line.casefold() == _AGE_GENDER_BANNER for line in raw_sw)

        prepare_ecg(
            source["file_path"],
            case["dataset"],
            mat_path,
            npy_path=case["npy_path"],
        )
        candidates, checked, globals_ = _run_rules(mat_path)
        lines = checked["final_statements"] or [*candidates, checked["overall_classification"]]
        response["response"] = f"{STATEMENTS_OPEN}\n" + "\n".join(lines) + f"\n{STATEMENTS_CLOSE}"
    except Exception as exc:
        response["status"] = "error"
        error = f"{type(exc).__name__}: {exc}"
    finally:
        mat_path.unlink(missing_ok=True)

    scored = score_row(response)
    scored["age_gender_mode"] = age_gender_mode
    scored["error"] = error
    scored["globals"] = globals_
    return scored


def _fmt_rate(ci: dict[str, Any] | None) -> str:
    if not ci or ci["rate"] is None:
        return "n/a"
    return f"{100.0 * ci['rate']:.1f}% [{100.0 * ci['ci_low']:.1f}-{100.0 * ci['ci_high']:.1f}%]"


def _fmt_pct(ci: dict[str, Any] | None) -> str:
    if not ci or ci["rate"] is None:
        return "  n/a"
    return f"{100.0 * ci['rate']:5.1f}%"


def _print_group(label: str, group: dict[str, Any]) -> None:
    console.print(f"\n{label}", style="bold", markup=False)
    for pair_key, display in _DISPLAY_PAIRS:
        entry = group[pair_key]
        if not entry["evaluated"]:
            continue
        cls_text = (
            f", cls {_fmt_rate(entry['classification_accuracy'])}"
            if entry["classification_accuracy"] is not None
            else ""
        )
        fail_parts = []
        if entry["failed"]:
            fail_parts.append(f"{entry['failed']} failed")
        if entry["unparseable"]:
            fail_parts.append(f"{entry['unparseable']} unparseable")
        fail_text = f", {', '.join(fail_parts)}" if fail_parts else ""
        ch = entry["change_types"]
        console.print(
            f"  {display:<22} {entry['evaluated']}/{entry['cases']} | "
            f"edit(set) {_fmt_rate(entry['edit_rate'])}, "
            f"edit(ord) {_fmt_rate(entry['ordered_edit_rate'])} | "
            f"unch={ch['unchanged']['k']} add={ch['added_only']['k']} "
            f"del={ch['deleted_only']['k']} both={ch['both']['k']}"
            f"{cls_text}{fail_text}",
            markup=False,
        )


def _print_counter(title: str, counts: Counter[str], limit: int = 15) -> None:
    if not counts:
        return
    total = sum(counts.values())
    console.print(f"\n{title} ({total} total, {len(counts)} unique)", style="bold", markup=False)
    for text, count in counts.most_common(limit):
        console.print(f"  {count:>5}  {text}", markup=False)


def _print_per_statement(entry: dict[str, Any], label: str) -> None:
    per_stmt = entry.get("per_statement") or {}
    if not per_stmt:
        return
    console.print(f"\nStatement errors ({label}, {len(per_stmt)} statements)", style="bold", markup=False)
    console.print(
        f"  {'Statement':<58} {'TP':>5} {'Miss':>5} {'Extra':>5} {'Edit%':>7} {'PPV%':>7} {'Sens%':>7} {'Spec%':>7}",
        markup=False,
    )
    for stmt, stats in per_stmt.items():
        name = stmt if len(stmt) <= 58 else stmt[:55] + "..."
        console.print(
            f"  {name:<58} {stats['retained']:>5} {stats['added']:>5} {stats['deleted']:>5} "
            f"{_fmt_pct(stats['edit_rate']):>7} {_fmt_pct(stats['ppv']):>7} "
            f"{_fmt_pct(stats['sensitivity']):>7} {_fmt_pct(stats['specificity']):>7}",
            markup=False,
        )


def _print_statement_focus(group: dict[str, Any], statement: str) -> None:
    needle = statement.casefold()
    all_stmts = sorted(
        {
            stmt
            for pair_key, _ in _DISPLAY_PAIRS
            for stmt in (group[pair_key].get("per_statement") or {})
        }
    )
    exact = [stmt for stmt in all_stmts if stmt.casefold() == needle]
    if not exact:
        console.print(f"\nStatement ({statement!r}): 0 exact occurrences", style="bold", markup=False)
        hints = [stmt for stmt in all_stmts if needle in stmt.casefold()][:10]
        if hints:
            console.print("  Closest exact statements:", markup=False)
            for stmt in hints:
                console.print(f"    {stmt}", markup=False)
        return

    stmt = exact[0]
    console.print(f"\nStatement: {stmt}", style="bold", markup=False)
    for pair_key, display in _DISPLAY_PAIRS:
        stats = (group[pair_key].get("per_statement") or {}).get(stmt)
        if not stats:
            continue
        console.print(
            f"  {display:<22} TP={stats['retained']:<5} Miss={stats['added']:<5} Extra={stats['deleted']:<5} "
            f"Edit={_fmt_pct(stats['edit_rate'])} PPV={_fmt_pct(stats['ppv'])} "
            f"Sens={_fmt_pct(stats['sensitivity'])} Spec={_fmt_pct(stats['specificity'])}",
            markup=False,
        )


def _fmt_globals(g: dict[str, Any]) -> str:
    if not g:
        return ""
    return (
        f"HR={g.get('vent_rate_bpm')} PR={g.get('pr_ms')} QRS={g.get('qrs_dur_ms')} "
        f"QTc={g.get('qtc_bazett_ms')} Pdet={g.get('p_detected')} "
        f"Pax={g.get('p_axis_deg')} QRSax={g.get('qrs_axis_deg')} Tax={g.get('t_axis_deg')}"
    )


def _row_has_statement(row: dict[str, Any], needle: str) -> bool:
    for pair_key in ("agent_vs_software", "agent_vs_physician"):
        comp = row.get(pair_key)
        if comp is None:
            continue
        for key in ("retained", "added", "deleted"):
            if any(stmt.casefold() == needle for stmt in comp[key]):
                return True
    for key in ("software_statements", "physician_statements", "predicted_statements"):
        if any(stmt.casefold() == needle for stmt in (row.get(key) or ())):
            return True
    return False


def _row_has_error(row: dict[str, Any], needle: str | None) -> bool:
    comps = [row[k] for k in ("agent_vs_software", "agent_vs_physician") if k in row]
    if not any(c["change"] != "unchanged" for c in comps):
        return False
    if needle is None:
        return True
    if any(c["change"] in ("failed", "unparseable") for c in comps):
        return _row_has_statement(row, needle)
    return any(
        stmt.casefold() == needle
        for c in comps
        for key in ("added", "deleted")
        for stmt in c[key]
    )


def _print_examples(rows: list[dict[str, Any]], limit: int, statement_filter: str | None) -> None:
    if limit <= 0:
        return
    needle = statement_filter.casefold() if statement_filter else None
    mismatches = [row for row in rows if _row_has_error(row, needle)]
    if not mismatches:
        return

    header = f"Sample errors (showing {min(limit, len(mismatches))}/{len(mismatches)})"
    if statement_filter:
        header += f" (statement={statement_filter!r})"
    console.print(f"\n{header}", style="bold", markup=False)

    for row in mismatches[:limit]:
        sw_c = row.get("agent_vs_software")
        ph_c = row.get("agent_vs_physician")
        status_parts = []
        if sw_c:
            status_parts.append(f"vs_sw={sw_c['change']}")
        if ph_c:
            status_parts.append(f"vs_ph={ph_c['change']}")
        tag = " [age/gender-banner]" if row["age_gender_mode"] else ""
        console.print(f"  {row['case_id']} ({', '.join(status_parts)}){tag}", markup=False)
        if row["globals"]:
            console.print(f"    dsp:   {_fmt_globals(row['globals'])}", markup=False)
        if row["error"]:
            console.print(f"    error: {row['error']}", markup=False)
        if row.get("unparsed_lines"):
            console.print(f"    inv:   {row['unparsed_lines']}", markup=False)
        if row.get("suppression_warnings"):
            console.print(f"    warn:  {row['suppression_warnings']}", markup=False)
        if row.get("software_statements") is not None:
            console.print(f"    sw:    {row['software_statements']}", markup=False)
        if row.get("physician_statements") is not None:
            console.print(f"    ph:    {row['physician_statements']}", markup=False)
        if row.get("predicted_statements") is not None:
            console.print(f"    pred:  {row['predicted_statements']}", markup=False)
        if sw_c and (sw_c["added"] or sw_c["deleted"]):
            console.print(f"    vs_sw: miss={sw_c['added']} extra={sw_c['deleted']}", markup=False)
        if ph_c and (ph_c["added"] or ph_c["deleted"]):
            console.print(f"    vs_ph: miss={ph_c['added']} extra={ph_c['deleted']}", markup=False)


def _evaluate_dataset(dataset: str, index_path: Path, args: argparse.Namespace) -> bool:
    if not index_path.is_file():
        console.print(f"Skipping {dataset}: index not found at {index_path}", style="yellow", markup=False)
        return False

    cases = load_cases(
        index_path,
        dataset,
        split=args.split,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    if not cases:
        console.print(f"Skipping {dataset}: 0 cases matched split={args.split!r} in {index_path}", style="yellow", markup=False)
        return False

    console.rule(f"{dataset.upper()} · {index_path}")
    started = time.monotonic()
    n_workers = min(args.workers, len(cases))
    if n_workers == 1:
        _init_worker(args.delineator)
        rows = [_eval_case(case) for case in tqdm(cases, desc=f"Evaluating {dataset}", unit="ecg")]
    else:
        with Pool(n_workers, initializer=_init_worker, initargs=(args.delineator,)) as pool:
            rows = list(
                tqdm(
                    pool.imap(_eval_case, cases, chunksize=16),
                    total=len(cases),
                    desc=f"Evaluating {dataset} (workers={n_workers})",
                    unit="ecg",
                )
            )
    elapsed = time.monotonic() - started

    overall = summarize_group(rows)
    age_gender_count = sum(row["age_gender_mode"] for row in rows)
    rate = len(rows) / max(elapsed, 1e-6)
    console.print(
        f"Evaluated {len(rows):,} {dataset} ({args.split}) ECGs with delineator={args.delineator} "
        f"in {elapsed:.1f}s ({rate:.1f} ECG/s) | "
        f"GE age/gender-banner: {age_gender_count:,}/{len(rows):,} ({100.0 * age_gender_count / len(rows):.1f}%)",
        markup=False,
    )

    _print_group("overall", overall)
    for group_name in ("unchanged", "edited"):
        subset = [row for row in rows if row.get("software_group") == group_name]
        if subset:
            _print_group(f"software_{group_name}", summarize_group(subset))

    errors = Counter(row["error"] for row in rows if row["error"])
    warnings = Counter(w for row in rows for w in (row.get("suppression_warnings") or ()))
    invalid = Counter(line for row in rows for line in (row.get("unparsed_lines") or ()))
    _print_counter("Runtime errors", errors)
    _print_counter("Validation suppression warnings", warnings)
    _print_counter("Validation invalid lines", invalid)

    if args.statement:
        _print_statement_focus(overall, args.statement)
    else:
        _print_per_statement(overall["agent_vs_software"], "rules_vs_software")
        _print_per_statement(overall["agent_vs_physician"], "rules_vs_physician")
    _print_examples(rows, args.show_errors, args.statement)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*SOFTWARE_KEYS, "all"), default="all")
    parser.add_argument("--index", type=Path, help="Custom TSV index (requires --dataset agh or heedb)")
    parser.add_argument("--split", choices=VALID_SPLITS, default="both")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--delineator", choices=MARQUETTE_DELINEATORS, default="marquette")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 4))
    parser.add_argument("--statement", help="Focus metrics and sample errors on one exact canonical statement")
    parser.add_argument("--show-errors", type=int, default=10)
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.index is not None and args.dataset == "all":
        parser.error("--index requires --dataset agh or --dataset heedb")
    return args


def main() -> None:
    args = parse_args()
    targets = (
        [(args.dataset, args.index or default_index(args.dataset))]
        if args.dataset != "all"
        else [(name, default_index(name)) for name in SOFTWARE_KEYS]
    )
    ran = sum(_evaluate_dataset(name, path, args) for name, path in targets)
    if not ran:
        raise SystemExit("No Marquette 12SL datasets evaluated.")


if __name__ == "__main__":
    main()
