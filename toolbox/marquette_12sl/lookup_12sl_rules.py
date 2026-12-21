"""Read-only lookup over GE HealthCare Marquette 12SL adult rules and measurement definitions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from functools import lru_cache
import importlib.util
from pathlib import Path
from typing import Any

MAX_RULES_RETURNED = 25


@lru_cache(maxsize=1)
def _load_rules_module():
    """Load staged rules inside the sandbox or fall back to the benchmark module."""
    staged = Path(__file__).with_name("_rules_data.py")
    if staged.is_file():
        spec = importlib.util.spec_from_file_location("toolbox.marquette_12sl._rules_data", staged)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load staged 12SL rules from {staged}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    from benchmarks.marquette_12sl import marquette_12sl_rules

    return marquette_12sl_rules


def _base_section(section: str) -> str:
    return section.split(" (", 1)[0]


def _is_helper_rule(rule: dict[str, Any]) -> bool:
    return rule["statement"].startswith("(")


def _rule_matches_query(rule: dict[str, Any], needle: str) -> bool:
    """Match only primary identifiers/statements, not skip_if or suppression lists."""
    return (
        needle in rule["id"].casefold()
        or needle in rule["section"].casefold()
        or needle in rule["statement"].casefold()
    )


def _format_rule(rule: dict[str, Any]) -> str:
    lines = [f"[{rule['id']}] ({rule['section']}) {rule['statement']}"]
    if rule.get("skip_if"):
        lines.append(f"  skip_if: {rule['skip_if']}")
    lines.append(f"  criteria: {rule['criteria']}")
    if rule.get("effects"):
        lines.append(f"  effects: {rule['effects']}")
    return "\n".join(lines)


def _format_measurements(data) -> str:
    lines = ["## Units"]
    lines.extend(f"- {k}: {v}" for k, v in data.UNITS.items())
    lines.append("\n## Measurements")
    lines.extend(f"- {k}: {v}" for k, v in data.MEASUREMENTS.items())
    return "\n".join(lines)


def lookup_12sl_rules(
    *,
    section: str | None = None,
    rule_ids: Iterable[str] | None = None,
    query: str | None = None,
    include_measurements: bool = False,
) -> str:
    """Return compact GE Marquette 12SL adult rules, helpers, and measurement conventions.

    With no filter arguments, returns units, measurement definitions, and an index of
    sections and rule IDs. Multiple filter arguments narrow results (AND). Helper/gate
    sub-tests from the same base section are attached automatically.
    """
    data = _load_rules_module()
    rules = data.RULES

    id_set = {rid.strip().casefold() for rid in rule_ids if rid.strip()} if rule_ids is not None else None
    section_needle = section.strip().casefold() if section else None
    query_needle = query.strip().casefold() if query else None
    has_filter = any(value is not None for value in (id_set, section_needle, query_needle))

    if not has_filter:
        by_section: dict[str, list[str]] = defaultdict(list)
        for rule in rules:
            by_section[rule["section"]].append(rule["id"])
        lines = [_format_measurements(data), f"\n## Sections ({len(rules)} rules)"]
        for sec, rids in by_section.items():
            lines.append(f"- {sec}: {', '.join(rids)}")
        return "\n".join(lines)

    matched = []
    for rule in rules:
        if id_set is not None and rule["id"].casefold() not in id_set:
            continue
        if section_needle is not None and section_needle not in rule["section"].casefold():
            continue
        if query_needle is not None and not _rule_matches_query(rule, query_needle):
            continue
        matched.append(rule)

    matched_ids = {rule["id"] for rule in matched}
    matched_bases = {_base_section(rule["section"]) for rule in matched}
    expanded = [
        rule for rule in rules
        if rule["id"] in matched_ids or (_is_helper_rule(rule) and _base_section(rule["section"]) in matched_bases)
    ]

    if not expanded:
        return "No matching 12SL rules. Call lookup_12sl_rules() with no arguments to list sections and rule IDs."

    lines = [f"Matched {len(expanded)} rule(s):"]
    lines.extend(_format_rule(rule) for rule in expanded[:MAX_RULES_RETURNED])
    if len(expanded) > MAX_RULES_RETURNED:
        remaining = [rule["id"] for rule in expanded[MAX_RULES_RETURNED:]]
        lines.append(f"({len(remaining)} more omitted; fetch with rule_ids={remaining!r})")
    if include_measurements:
        lines.append("\n" + _format_measurements(data))
    return "\n\n".join(lines)
