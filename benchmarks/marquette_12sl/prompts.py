"""Minimal prompt for GE Marquette 12SL adult ECG interpretation."""

from .data import STATEMENTS_CLOSE, STATEMENTS_OPEN

TASK_PROMPT = (
    "Interpret this adult ECG and output its GE Marquette 12SL statement list in execution order "
    "(predominant rhythm, rhythm modifiers, adult contour findings, suppressions applied, overall classification last).\n\n"
    f"Wrap ONLY the final canonical 12SL statements in {STATEMENTS_OPEN} and {STATEMENTS_CLOSE} "
    "immediately before <done/>, one statement per line, with no extra text, bullets, or numbering inside the tags.\n"
    "Example:\n"
    f"{STATEMENTS_OPEN}\n"
    "Normal sinus rhythm\n"
    "Normal ECG\n"
    f"{STATEMENTS_CLOSE}\n"
    "<done/>"
)


def build_task_query() -> str:
    """Return the single-turn GE Marquette 12SL interpretation prompt."""
    return TASK_PROMPT
