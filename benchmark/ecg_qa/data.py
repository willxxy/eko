"""ECG-QA questions about PTB-XL waveforms.

ECG-QA: Oh et al., "ECG-QA: A Comprehensive Question Answering Dataset Combined With
Electrocardiogram" (arXiv:2306.15681). Reads a checkout of github.com/Jwoo5/ecg-qa.
"""

import ast
import csv
import json
from pathlib import Path

SOURCE = Path("ecgqa/ptbxl")
OPTIONS_FILE = SOURCE / "answers_for_each_template.csv"

# Test questions the ECG-QA authors sampled for their LLM experiments: 10% per question type.
SAMPLE_FILE = Path("llm_modeling/examples/sampled_ecgqa_ids.txt")

WORDINGS = ("paraphrased", "template")
QUESTION_SETS = ("sampled", "all")

# Questions about one ECG. ECG-QA's comparison types need two.
QUESTION_TYPES = ("single-verify", "single-choose", "single-query")

# Verify questions have one answer. Choose and query answers are sets.
ONE_ANSWER_TYPE = "single-verify"

ANSWER_PREFIX = "Answer:"
ANSWER_SEPARATOR = ";"

# ECG-QA's answer when no option applies.
NO_ANSWER = "none"

# ECG-QA Table 7: (lowest, highest) normal value in seconds. P duration has no lower limit.
NORMAL_RANGES = {
    "rr interval": (0.6, 1.0),
    "p duration": (None, 0.12),
    "pr interval": (0.12, 0.2),
    "qrs duration": (0.06, 0.11),
    "qt interval": (0.33, 0.43),
    "qt corrected": (0.33, 0.45),
}
NUMERIC = "numeric_feature"


def add_arguments(parser):
    parser.add_argument("--wording", choices=WORDINGS, default=WORDINGS[0],
                        help="ECG-QA question wording: paraphrased (default) or template")
    parser.add_argument("--question-types", nargs="+", choices=QUESTION_TYPES,
                        default=list(QUESTION_TYPES), metavar="TYPE",
                        help=f"ECG-QA question types. Default: {' '.join(QUESTION_TYPES)}")
    parser.add_argument("--questions", choices=QUESTION_SETS, default=QUESTION_SETS[0],
                        help="ECG-QA questions: the authors' 10%% sample (default) or all")


def load_cases(root, split, *, wording, question_types, questions,
               normal_ranges=False, end_marker="", max_samples=None):
    """Return one single-turn case per selected question, in sample ID order.

    end_marker is the text the agent must write after its answer line, if any.
    """
    if wording not in WORDINGS:
        raise ValueError(f"--wording must be one of: {', '.join(WORDINGS)}")
    if questions not in QUESTION_SETS:
        raise ValueError(f"--questions must be one of: {', '.join(QUESTION_SETS)}")
    unknown = set(question_types) - set(QUESTION_TYPES)
    if unknown or not question_types:
        raise ValueError(f"--question-types must be drawn from: {', '.join(QUESTION_TYPES)}")
    if questions == "sampled" and split != "test":
        raise ValueError("The authors' sample covers the test split; use --questions all")

    root = Path(root).expanduser()
    files = sorted((root / SOURCE / wording / split).glob("*.json"))
    if not files:
        raise ValueError(f"No ECG-QA {wording} {split} questions under {root}; "
                         "--dataset must be an ecg-qa checkout")
    options = _template_options(root)
    sampled = _sample_ids(root) if questions == "sampled" else None

    cases = []
    for file in files:
        for row in json.loads(file.read_text()):
            if row["question_type"] not in question_types:
                continue
            if sampled is not None and row["sample_id"] not in sampled:
                continue
            cases.append(_case(row, options[row["template_id"]], normal_ranges, end_marker))
    cases.sort(key=lambda case: int(case["case_id"]))
    return cases[:max_samples]


def parse_answer(text, options):
    """Return the options named on the last answer line, or None if it names anything else."""
    lines = [line.strip() for line in text.splitlines()]
    answers = [line for line in lines if line.casefold().startswith(ANSWER_PREFIX.casefold())]
    if not answers:
        return None
    known = {option.casefold(): option for option in options}
    chosen = set()
    for piece in answers[-1][len(ANSWER_PREFIX):].split(ANSWER_SEPARATOR):
        option = known.get(piece.strip().rstrip(".").casefold())
        if option is None:
            return None
        chosen.add(option)
    return frozenset(chosen)


def _template_options(root):
    """Read each template's answer options."""
    with (root / OPTIONS_FILE).open(newline="") as stream:
        options = {int(row["template_id"]): tuple(ast.literal_eval(row["classes"]))
                   for row in csv.DictReader(stream)}
    for template, names in options.items():
        if any(ANSWER_SEPARATOR in name for name in names):
            raise ValueError(f"Template {template} has an option containing {ANSWER_SEPARATOR!r}")
    return options


def _sample_ids(root):
    return {int(line) for line in (root / SAMPLE_FILE).read_text().split()}


def _case(row, options, normal_ranges, end_marker):
    (ecg_id,) = row["ecg_id"]
    question = row["question"]
    if normal_ranges and row["attribute_type"] == NUMERIC:
        question = f"{question}\n{_describe_normal_ranges()}"
    return {
        "case_id": str(row["sample_id"]),
        # ECG-Agent's preprocessing names PTB-XL record 25 HR25.mat.
        "ecg_file": f"HR{ecg_id}.mat",
        "user_turns": [_prompt(question, options, row["question_type"], end_marker)],
        "question_type": row["question_type"],
        "attribute_type": row["attribute_type"],
        "template_id": row["template_id"],
        "options": options,
        "answer": sorted(row["answer"]),
    }


def _prompt(question, options, question_type, end_marker):
    listed = "\n".join(f"- {option}" for option in options)
    closing = f", then {end_marker}" if end_marker else ""
    answer_format = (f'End your answer with the line "{ANSWER_PREFIX} <option>"{closing}, '
                     "using the exact option text.")
    if question_type != ONE_ANSWER_TYPE:
        answer_format += f' If several apply, separate them with "{ANSWER_SEPARATOR} ".'
    if NO_ANSWER in options:
        answer_format += f' If no other option applies, answer "{NO_ANSWER}".'
    return f"{question}\nOptions:\n{listed}\n{answer_format}"


def _describe_normal_ranges():
    ranges = []
    for name, (lowest, highest) in NORMAL_RANGES.items():
        span = f"up to {highest}" if lowest is None else f"{lowest} to {highest}"
        ranges.append(f"{name} {span}")
    return f"Normal ranges in seconds: {'; '.join(ranges)}."
