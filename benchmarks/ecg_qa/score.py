"""Score ECG-QA responses by exact match against the answer options.

Exact match follows ECG-QA (arXiv:2306.15681): the answer set must equal the reference set.
Macro-F1 averages F1 over options predicted or present in the references for each
template, then across templates. OpenTSLM supplies the split only.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from rich.console import Console
from toolbox.leads import select_leads

from . import data as ecg_qa
from .config import parse_args, save_settings
from .data import append

console = Console(highlight=False)


def score(case, response):
    """Compare one response's answer line with the reference answer set."""
    row = {
        "id": case["case_id"],
        "question_type": case["question_type"],
        "attribute_type": case["attribute_type"],
        "template_id": case["template_id"],
        "answer": case["answer"],
    }
    turns = response["turns"] if response and response.get("status") == "ok" else []
    if not turns or turns[0].get("status") != "ok":
        return {**row, "status": "missing_response"}

    chosen = ecg_qa.parse_answer(turns[0]["response"], case["options"])
    if chosen is None:
        return {**row, "status": "unparseable", "exact_match": 0, "overlap": 0.0}

    reference = set(case["answer"])
    return {
        **row,
        "status": "ok",
        "chosen": sorted(chosen),
        "exact_match": int(chosen == reference),
        "overlap": 2 * len(chosen & reference) / (len(chosen) + len(reference)),
    }


def measure(rows):
    """Average the answered questions. Unparseable answers count as wrong."""
    answered = [row for row in rows if row["status"] != "missing_response"]
    entry = {
        "questions": len(rows),
        "answered": len(answered),
        "unparseable": sum(row["status"] == "unparseable" for row in answered),
    }
    if not answered:
        return entry
    return {
        **entry,
        "exact_match": sum(row["exact_match"] for row in answered) / len(answered),
        "overlap": sum(row["overlap"] for row in answered) / len(answered),
        "majority_exact_match": majority_exact_match(answered),
        **macro_f1(answered),
    }


def measure_by(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return {group: measure(members) for group, members in sorted(groups.items())}


def majority_exact_match(rows):
    """Exact match from always giving the group's most common reference answer."""
    counts = Counter(tuple(row["answer"]) for row in rows)
    return counts.most_common(1)[0][1] / len(rows)


def template_f1(rows):
    """Return each template's mean F1 over the options that were chosen or correct."""
    counts = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        chosen, reference = set(row.get("chosen", ())), set(row["answer"])
        options = counts[row["template_id"]]
        for option in chosen & reference:
            options[option]["hit"] += 1
        for option in chosen - reference:
            options[option]["extra"] += 1
        for option in reference - chosen:
            options[option]["missed"] += 1

    scores = {}
    for template, options in counts.items():
        f1 = [
            2 * count["hit"] / (2 * count["hit"] + count["extra"] + count["missed"])
            for count in options.values()
        ]
        scores[template] = sum(f1) / len(f1)
    return scores


def macro_f1(rows):
    """Average template F1, unweighted and weighted by each template's questions."""
    scores = template_f1(rows)
    sizes = Counter(row["template_id"] for row in rows)
    return {
        "macro_f1": sum(scores.values()) / len(scores),
        "macro_f1_weighted": sum(
            scores[template] * sizes[template] for template in scores
        ) / len(rows),
    }


def _same_dataset(recorded, current):
    if recorded == current:
        return True
    if not recorded or not current:
        return False
    return Path(recorded).expanduser().resolve() == Path(current).expanduser().resolve()


def check_settings(parser, args):
    """Reject responses generated from different questions."""
    path = args.responses.with_suffix(args.responses.suffix + ".config.json")
    if not path.exists():
        return
    settings = json.loads(path.read_text())
    if settings.get("benchmark") != "ecg-qa":
        parser.error(f"{args.responses} is not an ECG-QA run")
    if not _same_dataset(settings.get("dataset"), args.dataset):
        parser.error(f"{args.responses} was generated from {settings.get('dataset')}")
    if select_leads(settings.get("leads")) != args.leads:
        parser.error(f"{args.responses} was generated with different leads")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parse_args(parser, "score")
    check_settings(parser, args)

    try:
        cases = ecg_qa.load_cases(args.dataset, max_samples=args.max_samples)
        scores = {case["case_id"]: score(case, None) for case in cases}
        for case, response in ecg_qa.iter_responses(args.responses, cases):
            scores[case["case_id"]] = score(case, response)
    except ValueError as error:
        parser.error(str(error))

    rows = list(scores.values())

    settings = {key: value for key, value in vars(args).items() if key not in ("config", "output")}
    save_settings(args.output, settings)
    with args.output.open("w") as stream:
        for row in rows:
            append(stream, row)

    report = {
        **settings,
        "overall": measure(rows),
        "question_type": measure_by(rows, "question_type"),
        "attribute_type": measure_by(rows, "attribute_type"),
    }
    path = args.output.with_suffix(".summary.json")
    path.write_text(json.dumps(report, indent=2, default=str) + "\n")

    for name, entry in (
        ("overall", report["overall"]),
        *report["question_type"].items(),
        *report["attribute_type"].items(),
    ):
        line = f"{name}: {entry['answered']}/{entry['questions']} answered"
        if entry["answered"]:
            line += (
                f"; exact match {entry['exact_match']:.3f} "
                f"(majority {entry['majority_exact_match']:.3f}), "
                f"overlap {entry['overlap']:.3f}, macro-F1 {entry['macro_f1']:.3f}, "
                f"{entry['unparseable']} unparseable"
            )
        console.print(line, markup=False)
    console.print(f"Summary: {path}", markup=False)


if __name__ == "__main__":
    main()
