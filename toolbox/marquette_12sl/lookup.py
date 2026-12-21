"""Read-only lookup over GE HealthCare Marquette 12SL adult rules and measurement definitions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from . import rules as _rules

MAX_RULES_RETURNED = 25

# Helper/gate rules attached automatically when any of their dependent rules match.
_HELPER_RULES: dict[str, frozenset[str]] = {
    "RHY_EAR_GATE": frozenset({"RHY_EABRAD", "RHY_EAR", "RHY_EATACH"}),
    "RHY_SINUS_GATE": frozenset({"RHY_MSBRAD", "RHY_SBRAD", "RHY_NSR", "RHY_SRTH", "RHY_STACH"}),
    "ADULT_S1S2S3_HELPER": frozenset({"ADULT_PULD", "ADULT_PFB", "ADULT_RVH"}),
    "ADULT_LVH_HELPERS": frozenset({"ADULT_LVH_VOLTAGE", "ADULT_LVH_DEFINITE", "ADULT_BIVH"}),
    "ADULT_AMI_TESTS": frozenset({"ADULT_AMI", "ADULT_LMI", "ADULT_ASMI_ALMI"}),
    "ADULT_IMI_PRETESTS": frozenset({"ADULT_IMI_MAFB", "ADULT_IMI", "ADULT_IPMI"}),
    "ADULT_EREP_TESTS": frozenset({"ADULT_SERYR1"}),
    "ADULT_INJURY_TESTS": frozenset(
        {
            "ADULT_SERYR1",
            "ADULT_ANTERIOR_INJURY",
            "ADULT_LATERAL_INJURY",
            "ADULT_INFERIOR_INJURY",
            "ADULT_COMBINED_INJURY",
        }
    ),
}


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


def _format_measurements() -> str:
    lines = ["## Units"]
    lines.extend(f"- {k}: {v}" for k, v in _rules.UNITS.items())
    lines.append("\n## Measurements")
    lines.extend(f"- {k}: {v}" for k, v in _rules.MEASUREMENTS.items())
    return "\n".join(lines)


def lookup_12sl_rules(
    *,
    section: str | None = None,
    rule_ids: str | Iterable[str] | None = None,
    query: str | None = None,
    include_measurements: bool = False,
) -> str:
    """Return compact GE Marquette 12SL adult rules, helpers, and measurement conventions.

    With no filter arguments, returns units, measurement definitions, and an index of
    sections and rule IDs. Multiple filter arguments narrow results (AND). Helper/gate
    sub-tests from the same base section are attached automatically.
    """
    rules = _rules.RULES

    if isinstance(rule_ids, str):
        rule_ids = (rule_ids,)
    id_set = {rid.strip().casefold() for rid in rule_ids if rid.strip()} if rule_ids is not None else None
    section_needle = section.strip().casefold() if section else None
    query_needle = query.strip().casefold() if query else None
    has_filter = any(value is not None for value in (id_set, section_needle, query_needle))

    if not has_filter:
        by_section: dict[str, list[str]] = defaultdict(list)
        for rule in rules:
            by_section[rule["section"]].append(rule["id"])
        lines = [_format_measurements(), f"\n## Sections ({len(rules)} rules)"]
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
    attached_helpers = {
        helper_id for helper_id, dependents in _HELPER_RULES.items() if matched_ids & dependents
    }
    keep_ids = matched_ids | attached_helpers
    expanded = [rule for rule in rules if rule["id"] in keep_ids]

    if not expanded:
        return "No matching 12SL rules. Call lookup_12sl_rules() with no arguments to list sections and rule IDs."

    lines = [f"Matched {len(expanded)} rule(s):"]
    lines.extend(_format_rule(rule) for rule in expanded[:MAX_RULES_RETURNED])
    if len(expanded) > MAX_RULES_RETURNED:
        remaining = [rule["id"] for rule in expanded[MAX_RULES_RETURNED:]]
        lines.append(f"({len(remaining)} more omitted; fetch with rule_ids={remaining!r})")
    if include_measurements:
        lines.append("\n" + _format_measurements())
    return "\n\n".join(lines)
