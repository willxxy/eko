"""Score GE Marquette 12SL responses directly from responses.jsonl.

Reports side-by-side edit rates for agent_vs_physician, software_vs_physician, and
agent_vs_software using two views:
  - Order-independent (EHJ-DH style): retained/added/deleted statement sets,
    unchanged/added_only/deleted_only/both change types, report edit rate, and
    per-statement edit rate, retention rate (PPV), sensitivity, specificity, and NPV
    with 95% Wilson confidence intervals.
  - Order-dependent: exact ordered statement sequence edit rate.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from rich.console import Console

from .config import parse_args, save_settings
from .data import append, iter_rows, parse_response, parse_statement_list
from .marquette_12sl_rules import CLASSIFICATION_STATEMENTS

console = Console(highlight=False)
CHANGES = ("unchanged", "added_only", "deleted_only", "both")
Z_95 = 1.959963984540054


def wilson_ci(k: int, n: int, *, z: float = Z_95) -> dict:
    """Two-sided 95% Wilson score interval for proportion k / n."""
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci_low": None, "ci_high": None}
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return {
        "k": k,
        "n": n,
        "rate": p,
        "ci_low": max(0.0, center - half),
        "ci_high": min(1.0, center + half),
    }


def _compare(pred: dict, ref: dict, *, valid: bool) -> dict:
    pred_set = pred["items"] if valid else frozenset()
    ref_set = ref["items"]
    retained = sorted(pred_set & ref_set)
    added = sorted(ref_set - pred_set)
    deleted = sorted(pred_set - ref_set)

    if valid and not added and not deleted:
        change = "unchanged"
    elif added and deleted:
        change = "both"
    elif added:
        change = "added_only"
    elif deleted:
        change = "deleted_only"
    else:
        change = "both"

    pred_seq = pred["ordered"] if valid else ()
    ref_seq = ref["ordered"]
    ordered_exact = int(valid and pred_seq == ref_seq)

    ref_cls = ref_set & CLASSIFICATION_STATEMENTS
    pred_cls = pred_set & CLASSIFICATION_STATEMENTS
    cls_match = int(valid and pred_cls == ref_cls) if ref_cls else None

    return {
        "change": change,
        "edited": int(change != "unchanged"),
        "ordered_exact_match": ordered_exact,
        "ordered_edited": 1 - ordered_exact,
        "classification_match": cls_match,
        "retained": retained,
        "added": added,
        "deleted": deleted,
    }


def score_row(response: dict) -> dict:
    """Score one self-contained responses.jsonl row."""
    sw_lines = response.get("software_statements")
    ph_lines = response.get("physician_statements")
    sw = parse_statement_list(sw_lines) if sw_lines else None
    ph = parse_statement_list(ph_lines) if ph_lines else None

    base = {
        "case_id": response["case_id"],
        "dataset": response.get("dataset"),
        "software_statements": sw["lines"] if sw else None,
        "physician_statements": ph["lines"] if ph else None,
    }

    turns = response.get("turns") if response.get("status") == "ok" else []
    if not turns or turns[0].get("status") != "ok":
        return {**base, "status": "missing_response"}

    pred = parse_response(turns[0]["response"])
    valid = pred["valid"]
    result = {
        **base,
        "status": "ok" if valid else "unparseable",
        "predicted_statements": pred["lines"],
        "unparsed_lines": pred["unparsed_lines"],
    }
    if ph is not None:
        result["agent_vs_physician"] = _compare(pred, ph, valid=valid)
    if sw is not None:
        result["agent_vs_software"] = _compare(pred, sw, valid=valid)
    if sw is not None and ph is not None:
        result["software_vs_physician"] = _compare(sw, ph, valid=True)
        result["software_group"] = (
            "unchanged" if result["software_vs_physician"]["change"] == "unchanged" else "edited"
        )
    return result


def summarize_pair(rows: list[dict], pair_key: str) -> dict:
    """Aggregate report-level (order-independent + order-dependent) and per-statement EHJ-DH metrics."""
    eligible = [row for row in rows if row["status"] != "missing_response" and pair_key in row]
    entry = {
        "cases": len(rows),
        "answered": len(eligible),
        "unparseable": sum(row["status"] == "unparseable" for row in eligible),
    }
    if not eligible:
        return entry

    comparisons = [row[pair_key] for row in eligible]
    n = len(comparisons)
    change_counts = Counter(c["change"] for c in comparisons)
    edited = sum(c["edited"] for c in comparisons)
    ordered_edited = sum(c["ordered_edited"] for c in comparisons)
    cls_scores = [c["classification_match"] for c in comparisons if c["classification_match"] is not None]

    stmt_counts: dict[str, Counter[str]] = {}
    for c in comparisons:
        for key in ("retained", "added", "deleted"):
            for stmt in c[key]:
                stmt_counts.setdefault(stmt, Counter())[key] += 1

    per_statement = {}
    for stmt, counts in sorted(
        stmt_counts.items(),
        key=lambda item: (-(item[1]["added"] + item[1]["deleted"]), item[0]),
    ):
        ret, add, dele = counts["retained"], counts["added"], counts["deleted"]
        mentioned = ret + add + dele
        stmt_edited = add + dele
        absent = n - mentioned
        per_statement[stmt] = {
            "retained": ret,
            "added": add,
            "deleted": dele,
            "absent_from_both": absent,
            "mentioned": mentioned,
            "edited": stmt_edited,
            "edit_rate": wilson_ci(stmt_edited, mentioned),
            "ppv": wilson_ci(ret, ret + dele),
            "sensitivity": wilson_ci(ret, ret + add),
            "specificity": wilson_ci(absent, dele + absent),
            "npv": wilson_ci(absent, add + absent),
        }

    return {
        **entry,
        "edit_rate": wilson_ci(edited, n),
        "exact_match": wilson_ci(n - edited, n),
        "ordered_edit_rate": wilson_ci(ordered_edited, n),
        "ordered_exact_match": wilson_ci(n - ordered_edited, n),
        "change_types": {ch: wilson_ci(change_counts[ch], n) for ch in CHANGES},
        "classification_accuracy": wilson_ci(sum(cls_scores), len(cls_scores)) if cls_scores else None,
        "per_statement": per_statement,
    }


def summarize_group(rows: list[dict]) -> dict:
    return {
        "agent_vs_physician": summarize_pair(rows, "agent_vs_physician"),
        "software_vs_physician": summarize_pair(rows, "software_vs_physician"),
        "agent_vs_software": summarize_pair(rows, "agent_vs_software"),
    }


def _fmt_rate(ci: dict | None) -> str:
    if not ci or ci["rate"] is None:
        return "n/a"
    return f"{100.0 * ci['rate']:.1f}% [{100.0 * ci['ci_low']:.1f}-{100.0 * ci['ci_high']:.1f}%]"


def _print_group(label: str, group: dict) -> None:
    console.print(f"[bold]{label}[/bold]")
    for pair_key in ("agent_vs_physician", "software_vs_physician", "agent_vs_software"):
        entry = group[pair_key]
        if not entry["answered"]:
            continue
        cls_text = (
            f", cls {_fmt_rate(entry['classification_accuracy'])}"
            if entry["classification_accuracy"] is not None
            else ""
        )
        unp_text = (
            f", {entry['unparseable']} unparseable"
            if pair_key != "software_vs_physician" and entry["unparseable"]
            else ""
        )
        ch = entry["change_types"]
        console.print(
            f"  {pair_key:<22} {entry['answered']}/{entry['cases']} | "
            f"edit(set) {_fmt_rate(entry['edit_rate'])}, "
            f"edit(ord) {_fmt_rate(entry['ordered_edit_rate'])} | "
            f"unch={ch['unchanged']['k']} add={ch['added_only']['k']} "
            f"del={ch['deleted_only']['k']} both={ch['both']['k']}"
            f"{cls_text}{unp_text}",
            markup=False,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parse_args(parser, "score")

    # Keep latest attempt per case_id if failed ECGs were retried.
    latest: dict[str, dict] = {}
    for response in iter_rows(args.responses):
        latest[response["case_id"]] = response

    rows = [score_row(response) for response in latest.values()]

    settings = {"responses": str(args.responses)}
    save_settings(args.output, settings)
    with args.output.open("w") as stream:
        for row in rows:
            append(stream, row)

    by_software_change = {
        group: summarize_group([row for row in rows if row.get("software_group") == group])
        for group in ("unchanged", "edited")
        if any(row.get("software_group") == group for row in rows)
    }
    report = {
        **settings,
        "overall": summarize_group(rows),
        "by_software_change": by_software_change,
    }
    path = args.output.with_suffix(".summary.json")
    path.write_text(json.dumps(report, indent=2) + "\n")

    _print_group("overall", report["overall"])
    for group_name, group in by_software_change.items():
        _print_group(f"software_{group_name}", group)
    console.print(f"Summary: {path}", markup=False)


if __name__ == "__main__":
    main()
