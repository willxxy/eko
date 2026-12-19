"""Select unique ECG-QA test questions using OpenTSLM's ECG-QA-CoT split.

Sources:
- ECG-QA (arXiv:2306.15681, commit 73386bb): template test split and per-template classes.
- OpenTSLM (arXiv:2510.02410): ecg_qa_cot_test.csv question selection.

Count each ECG, template and question once. Keep all ECG-QA answers and ignore
OpenTSLM's clinical context, prompts and rationales.

Repairs ECG-QA's upstream double-substitution typo on single-choose questions where one
choice is a substring of the other (e.g. "incomplete left bundle branch block or
inincomplete left bundle branch block"), and records each single-choose question's exact
[choice_1, choice_2, "none"] options.
"""

import argparse
import ast
import csv
import json
from pathlib import Path

from .data import ANSWER_SEPARATOR, CHOOSE_TYPE, NO_ANSWER

SOURCE = Path("ecgqa/ptbxl")
QUESTIONS = SOURCE / "template" / "test"
OPTIONS_FILE = SOURCE / "answers_for_each_template.csv"

# Trailing clauses that follow "<option_1> or <option_2>" in ECG-QA single-choose templates.
CHOOSE_SUFFIXES = (
    ", including uncertain symptoms?",
    ", excluding uncertain symptoms?",
    "?",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ecg-qa", required=True, type=Path, help="ecg-qa checkout")
    parser.add_argument("--opentslm", required=True, type=Path, help="ecg_qa_cot_test.csv")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.ecg_qa.expanduser()

    # Match against OpenTSLM using raw upstream question text before typo repair.
    selected = opentslm_questions(args.opentslm.expanduser())
    questions = [row for row in ecg_qa_questions(root) if question_key(row) in selected]
    matched = {question_key(row) for row in questions}
    if len(matched) != len(questions):
        parser.error("Multiple ECG-QA rows match the same ECG, template and question")
    missing = len(selected - matched)
    if missing:
        parser.error(f"{missing} OpenTSLM questions are not in ECG-QA's template test split")

    questions.sort(key=lambda row: row["sample_id"])
    options = template_options(root)
    test, repaired = build_dataset(questions, options)
    args.output.write_text(json.dumps(test) + "\n")
    print(
        f"{len(test['questions'])} questions, {len(test['options'])} templates "
        f"({repaired} single-choose typos repaired): {args.output}"
    )


def build_dataset(questions, options):
    """Normalize raw or previously prepared questions into the benchmark JSON format."""
    templates = {row["template_id"] for row in questions}
    selected_options = {
        template: names for template, names in options.items() if template in templates
    }
    prepared = []
    repaired_count = 0
    for row in questions:
        item, repaired = record(row, selected_options[row["template_id"]])
        prepared.append(item)
        repaired_count += repaired
    return {"options": selected_options, "questions": prepared}, repaired_count


def question_key(row):
    """Identify a question by the fields ECG-QA and OpenTSLM share."""
    return tuple(row["ecg_id"]), int(row["template_id"]), row["question"].strip()


def opentslm_questions(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {
            question_key({**row, "ecg_id": ast.literal_eval(row["ecg_id"])})
            for row in csv.DictReader(stream)
        }


def ecg_qa_questions(root):
    files = sorted((root / QUESTIONS).glob("*.json"))
    if not files:
        raise SystemExit(f"No ECG-QA template test questions under {root}")
    for file in files:
        yield from json.loads(file.read_text())


def template_options(root):
    """Read each template's answer options; none may contain the answer separator."""
    with (root / OPTIONS_FILE).open(newline="") as stream:
        options = {
            int(row["template_id"]): ast.literal_eval(row["classes"])
            for row in csv.DictReader(stream)
        }
    for template, names in options.items():
        if any(ANSWER_SEPARATOR in name for name in names):
            raise SystemExit(f"Template {template} has an option containing {ANSWER_SEPARATOR!r}")
    return options


def normalize_choose(question, template_classes, answer):
    """Repair upstream choice-swap typos and return (question, [first, second, 'none'], repaired)."""
    if ", " not in question:
        raise ValueError(f"Expected ', ' in single-choose question: {question!r}")
    if NO_ANSWER not in template_classes:
        raise ValueError(f"Expected {NO_ANSWER!r} in single-choose template options")

    head, rest = question.split(", ", 1)
    tail = next((suffix for suffix in CHOOSE_SUFFIXES if rest.endswith(suffix)), None)
    if tail is None:
        raise ValueError(f"Unexpected ending in single-choose question: {question!r}")

    clause = rest[:-len(tail)]
    candidates = [option for option in template_classes if option != NO_ANSWER]
    matches = [
        (first, second)
        for first in candidates
        if clause.startswith(first + " or ")
        for second in (clause[len(first) + 4:],)
        if second in candidates and second != first
    ]

    repaired = False
    if len(matches) == 1:
        first, second = matches[0]
        fixed_question = question
    elif not matches:
        # Upstream ECG-QA swapped (short, long) via naive str.replace(short, long),
        # turning "<short> or <long>" into "<long> or <long.replace(short, long)>".
        repairs = [
            (long_option, short_option)
            for short_option in candidates
            for long_option in candidates
            if short_option != long_option
            and short_option in long_option
            and clause == f"{long_option} or {long_option.replace(short_option, long_option)}"
        ]
        if len(repairs) != 1:
            raise ValueError(
                f"Cannot resolve single-choose options for {question!r}: {repairs}"
            )
        first, second = repairs[0]
        fixed_question = f"{head}, {first} or {second}{tail}"
        repaired = True
    else:
        raise ValueError(f"Ambiguous single-choose options for {question!r}: {matches}")

    options = [first, second, NO_ANSWER]
    if not answer or not set(answer).issubset(options):
        raise ValueError(
            f"Answer {answer} outside options {options} for {fixed_question!r}"
        )
    return fixed_question, options, repaired


def record(row, template_classes):
    raw_ecg_id = row["ecg_id"]
    ecg_id = raw_ecg_id[0] if isinstance(raw_ecg_id, list) else raw_ecg_id
    if isinstance(raw_ecg_id, list) and len(raw_ecg_id) != 1:
        raise ValueError(f"Expected single ECG ID, got {raw_ecg_id!r}")

    answer = sorted(row["answer"])
    question = row["question"]
    repaired = False
    entry = {
        "sample_id": row["sample_id"],
        "ecg_id": ecg_id,
        "template_id": row["template_id"],
        "question_type": row["question_type"],
        "attribute_type": row["attribute_type"],
        "question": question,
        "answer": answer,
    }

    if row["question_type"] == CHOOSE_TYPE:
        fixed_question, options, repaired = normalize_choose(
            question, template_classes, answer
        )
        entry["question"] = fixed_question
        entry["options"] = options
    elif not answer or not set(answer).issubset(template_classes):
        raise ValueError(
            f"Answer {answer} outside template {row['template_id']} options"
        )

    return entry, repaired


if __name__ == "__main__":
    main()
