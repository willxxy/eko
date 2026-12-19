"""ECG-QA questions and PTB-XL waveform staging.

ECG-QA: Oh et al., "ECG-QA: A Comprehensive Question Answering Dataset Combined With
Electrocardiogram" (arXiv:2306.15681). Reads the test file prepare.py writes.
"""

import json
import os
from pathlib import Path

from eko import DONE_MARKER, response_body
from toolbox.leads import LEADS, keep_leads, measurement_lead, select_leads

DEFAULT_DATASET = "benchmarks/ecg_qa/test.json"

CHOOSE_TYPE = "single-choose"
ANSWER_PREFIX = "Answer:"
ANSWER_SEPARATOR = ";"

# ECG-QA's answer when no option applies.
NO_ANSWER = "none"

QUESTION_PROMPT = (
    "{question}\n"
    "Options:\n"
    "{options}\n"
    f'Put your final answer on its own line as "{ANSWER_PREFIX} <option>", '
    "using the exact option text. "
    f'If multiple options apply, separate them with "{ANSWER_SEPARATOR} ".'
)


def iter_responses(path, cases, *, missing_ok=False):
    """Match saved attempts to the ECG and exact question before reuse."""
    path = Path(path)
    if missing_ok and not path.exists():
        return
    by_id = {case["case_id"]: case for case in cases}
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            case = by_id.get(row["case_id"])
            if case is None:
                continue
            if row.get("ecg_file") != case["ecg_file"]:
                raise ValueError(f"ECG differs for question {row['case_id']} in {path}")
            if row["status"] == "ok":
                turns = row["turns"]
                if len(turns) != 1 or turns[0].get("query") != case["user_turns"][0]:
                    raise ValueError(f"Question {row['case_id']} differs in {path}")
                if turns[0].get("status") != "ok" or not turns[0].get("response"):
                    raise ValueError(f"Incomplete response for question {row['case_id']} in {path}")
            yield case, row


def append(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def response_text(text):
    return response_body(text).strip()


def load_cases(path=DEFAULT_DATASET, *, max_samples=None):
    """Return one single-turn case per question, in file order."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(
            f"No ECG-QA test file at {path}; --dataset must be the file "
            "benchmarks.ecg_qa.prepare writes"
        )
    test = json.loads(path.read_text())
    template_options = {
        int(template): tuple(names) for template, names in test["options"].items()
    }
    cases = [
        _case(row, tuple(row["options"]) if "options" in row else template_options[row["template_id"]])
        for row in test["questions"][:max_samples]
    ]
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError(f"Duplicate ECG-QA sample IDs in {path}")
    return cases


def format_question(question, options):
    listed = "\n".join(f"- {option}" for option in options)
    return QUESTION_PROMPT.format(question=question, options=listed)


def parse_answer(text, options):
    """Return the options named on the last answer line, or None if it names anything else."""
    text = text.rstrip().removesuffix(DONE_MARKER)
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


def prepare_ecg(ecg_dir, ecg_file, destination, *, leads=None):
    """Stage only the selected waveforms for the agent."""
    leads = select_leads(leads)
    import numpy as np
    from scipy.io import savemat
    from toolbox.record import load_record

    ecg_dir = Path(ecg_dir).resolve()
    # ECG-Agent preprocessing writes HR25.mat; PTB-XL filenames may zero-pad the ID.
    ecg_id = int(Path(ecg_file).stem.removeprefix("HR"))
    source = (ecg_dir / f"HR{ecg_id}.mat").resolve()
    source.relative_to(ecg_dir)

    data, rate = load_record(source)
    signal = np.asarray(data["feats"])
    if rate != 500:
        raise ValueError("ECG-Agent's benchmark tools require 500 Hz ECGs")
    if signal.ndim != 2 or signal.shape[0] != len(LEADS) or not signal.shape[1]:
        raise ValueError("Expected feats with shape (12, samples) in ECG-Agent lead order")

    signal = keep_leads(signal, leads)
    if not np.isfinite(signal).all():
        raise ValueError("Selected ECG leads contain nonfinite values")

    record = {
        "feats": signal,
        "curr_sample_rate": int(rate),
        "measurement_lead": measurement_lead(leads),
    }
    savemat(destination, record)
    return signal


def _case(row, options):
    return {
        "case_id": str(row["sample_id"]),
        # ECG-Agent's preprocessing names PTB-XL record 25 HR25.mat.
        "ecg_file": f"HR{row['ecg_id']}.mat",
        "user_turns": [format_question(row["question"], options)],
        "question_type": row["question_type"],
        "attribute_type": row["attribute_type"],
        "template_id": row["template_id"],
        "options": options,
        "answer": row["answer"],
    }
