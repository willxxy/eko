"""Prompt builders exposing the GE Marquette 12SL execution flow and statement vocabulary."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

from toolbox.marquette_12sl.rules import (
    CLASSIFICATION_RULES,
    CONNECTOR_TOKENS,
    EXECUTION_ORDER,
    RHYTHM_MODIFIER_MAP,
    STATEMENTS,
)

from .data import STATEMENTS_CLOSE, STATEMENTS_OPEN

TASK_PROMPT = (
    "Interpret this adult ECG and determine the complete GE Marquette 12SL statement list.\n"
    "Follow the execution order below: predominant rhythm -> allowed rhythm modifiers -> "
    "adult contour findings (steps 1-13) -> suppressions -> overall ECG classification.\n"
    "Use the available Marquette 12SL measurement, domain-check, and rule-lookup tools alongside "
    "the 12-lead ECG waveform/image. Verify borderline rule triggers against the actual trace "
    "before accepting or overriding them."
)

OUTPUT_FORMAT_PROMPT = (
    "## Output Format\n"
    f"Wrap ONLY the final GE Marquette 12SL statements in {STATEMENTS_OPEN} and {STATEMENTS_CLOSE} "
    "immediately before <done/>, one statement per line in execution order, with the overall ECG "
    "classification last.\n"
    "Use exact wording from the allowed statements above (combining modifiers/connectors where "
    "appropriate, e.g. 'Sinus rhythm with 1st degree AV block', 'Possible Inferior infarct, age "
    "undetermined', or 'Left ventricular hypertrophy (R in aVL)').\n"
    f"Do not include explanations, bullet markers, numbering, or extra text inside "
    f"{STATEMENTS_OPEN}...{STATEMENTS_CLOSE}.\n"
    "Example:\n"
    f"{STATEMENTS_OPEN}\n"
    "Normal sinus rhythm\n"
    "Normal ECG\n"
    f"{STATEMENTS_CLOSE}\n"
    "<done/>"
)


@lru_cache(maxsize=1)
def format_execution_flow() -> str:
    """Format GE Marquette 12SL execution priority, allowed modifiers, and severity mapping."""
    lines = ["## GE Marquette 12SL Execution Flow"]
    for section, steps in EXECUTION_ORDER.items():
        lines.append(f"{section}:")
        for step in steps:
            lines.append(f"  - {step}")

    lines.append("allowed_rhythm_modifiers:")
    for rhythm, modifiers in RHYTHM_MODIFIER_MAP.items():
        lines.append(f"  - {rhythm}: {', '.join(modifiers)}")

    lines.append(f"overall_classification: {CLASSIFICATION_RULES['rule']}")
    for sev in CLASSIFICATION_RULES["severity_order"]:
        lines.append(f"  - {sev}: {CLASSIFICATION_RULES['mapping'][sev]}")
    return "\n".join(lines)


@lru_cache(maxsize=1)
def format_statement_vocabulary() -> str:
    """Format all allowed adult 12SL statements grouped by category as '[severity, acronym] exact text'."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for text, (category, severity, acronym) in STATEMENTS.items():
        grouped[category].append(f"[{severity}, {acronym}] {text}")

    lines = [
        "## Allowed 12SL Statements ([severity_class, acronym] exact text)",
        f"Connectors/punctuation allowed for composition: {' '.join(sorted(CONNECTOR_TOKENS))}",
    ]
    for category, entries in grouped.items():
        lines.append(f"### {category}")
        lines.extend(entries)
    return "\n".join(lines)


@lru_cache(maxsize=1)
def build_task_query() -> str:
    """Assemble the single-turn interpretation prompt with MUSE flow, vocabulary, and output format."""
    return (
        f"{TASK_PROMPT}\n\n"
        f"{format_execution_flow()}\n\n"
        f"{format_statement_vocabulary()}\n\n"
        f"{OUTPUT_FORMAT_PROMPT}"
    )
