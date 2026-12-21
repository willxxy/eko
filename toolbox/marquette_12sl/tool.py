"""GE Marquette 12SL tool registrations (DSP, modular domain checkers, validator, rule lookup)."""

from dataclasses import dataclass, field

from ..base import Tool
from ..leads import LEADS

MARQUETTE_DELINEATORS = ("marquette", "neurokit", "runet")
MARQUETTE_DELINEATOR_ENV = "EKO_MARQUETTE_DELINEATOR"

_CORE_FILES = (
    "record.py",
    "leads.py",
    "marquette_12sl/__init__.py",
    "marquette_12sl/rules.py",
    "marquette_12sl/dsp.py",
    "marquette_12sl/checks.py",
)


@dataclass(frozen=True)
class MarquetteFunctionTool(Tool):
    """Tool whose exported function name differs from its module filename."""

    func_name: str = field(default="", kw_only=True)
    uses_delineator: bool = field(default=False, kw_only=True)

    @property
    def function(self):
        return self.func_name or super().function


@dataclass(frozen=True)
class MarquetteDSPTool(MarquetteFunctionTool):
    def parameters_for(self, *, leads):
        schema = super().parameters_for(leads=leads)
        schema["properties"]["leads"] = {
            "type": "array",
            "items": {"type": "string", "enum": list(LEADS)},
            "description": "Optional subset of leads (default: all 12 leads).",
        }
        return schema

    def prepare_arguments(self, arguments, *, workspace, leads):
        prepared = super().prepare_arguments(arguments, workspace=workspace, leads=leads)
        if (selected := prepared.get("leads")) is not None:
            if not isinstance(selected, list) or any(lead not in LEADS for lead in selected):
                raise ValueError(f"leads must be drawn from {', '.join(LEADS)}")
        return prepared


@dataclass(frozen=True)
class MarquetteRulesTool(MarquetteFunctionTool):
    def parameters_for(self, *, leads):
        return {
            "type": "object",
            "properties": {
                "section": {
                    "type": "string",
                    "description": "Case-insensitive substring of a 12SL rule section.",
                },
                "rule_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Exact 12SL rule IDs (e.g. ['ADULT_LBBB']).",
                },
                "query": {
                    "type": "string",
                    "description": "Case-insensitive keyword search across rule IDs, sections, and statements.",
                },
                "include_measurements": {
                    "type": "boolean",
                    "description": "Include GE 12SL measurement conventions in the response.",
                },
            },
            "required": [],
        }

    def prepare_arguments(self, arguments, *, workspace, leads):
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        schema = self.parameters_for(leads=leads)
        unknown = set(arguments) - set(schema["properties"])
        if unknown:
            raise ValueError(f"Unexpected arguments: {', '.join(sorted(unknown))}")
        prepared = {}
        if (rule_ids := arguments.get("rule_ids")) is not None:
            if not isinstance(rule_ids, list) or any(not isinstance(r, str) for r in rule_ids):
                raise ValueError("rule_ids must be a list of strings")
            prepared["rule_ids"] = rule_ids
        for key in ("section", "query"):
            if (value := arguments.get(key)) is not None:
                if not isinstance(value, str):
                    raise ValueError(f"{key} must be a string")
                prepared[key] = value
        if (flag := arguments.get("include_measurements")) is not None:
            if not isinstance(flag, bool):
                raise ValueError("include_measurements must be a boolean")
            prepared["include_measurements"] = flag
        return prepared


@dataclass(frozen=True)
class MarquetteValidateTool(MarquetteFunctionTool):
    def parameters_for(self, *, leads):
        return {
            "type": "object",
            "properties": {
                "statements": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Candidate 12SL statement strings in execution order.",
                },
            },
            "required": ["statements"],
        }

    def prepare_arguments(self, arguments, *, workspace, leads):
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        unknown = set(arguments) - {"statements"}
        if unknown:
            raise ValueError(f"Unexpected arguments: {', '.join(sorted(unknown))}")
        stmts = arguments.get("statements")
        if not isinstance(stmts, list) or any(not isinstance(s, str) for s in stmts):
            raise ValueError("statements must be a list of strings")
        return {"statements": stmts}


TOOL = MarquetteRulesTool(
    files=(
        "marquette_12sl/__init__.py",
        "marquette_12sl/lookup.py",
        "marquette_12sl/rules.py",
    ),
    prompt="""Look up 12SL criteria/wording (`section=`, `rule_ids=`, `query=`, or no args for index):
```python-run
from toolbox.marquette_12sl import lookup_12sl_rules
print(lookup_12sl_rules(section='Conduction Defects'))
```""",
    module="marquette_12sl.lookup",
    func_name="lookup_12sl_rules",
    description="Read-only lookup of GE Marquette 12SL adult criteria, suppressions, and measurement conventions.",
)

MARQUETTE_DSP = MarquetteDSPTool(
    files=("record.py", "leads.py", "marquette_12sl/__init__.py", "marquette_12sl/dsp.py"),
    prompt="""12SL intervals, axes, and per-lead measurements (uV, ms, uV*ms):
```python-run
from toolbox.marquette_12sl import measure_12sl
print(measure_12sl('record.mat', leads=['II', 'V1']))  # omit leads for all 12
```""",
    module="marquette_12sl.dsp",
    func_name="measure_12sl",
    uses_delineator=True,
    description="Compute 12-lead Marquette global intervals, axes, and per-lead Q/R/S/P/ST/T Measurement Matrix.",
)

MARQUETTE_RHYTHM = MarquetteFunctionTool(
    files=_CORE_FILES,
    prompt="""12SL rhythm & modifiers:
```python-run
from toolbox.marquette_12sl import check_rhythm_12sl
print(check_rhythm_12sl('record.mat'))
```""",
    module="marquette_12sl.checks",
    func_name="check_rhythm_12sl",
    uses_delineator=True,
    description="Evaluate GE 12SL predominant rhythm, rhythm modifiers, and underlying rhythm metrics.",
)

MARQUETTE_CONDUCTION = MarquetteFunctionTool(
    files=_CORE_FILES,
    prompt="""12SL steps 1-6 (ARM, atrial enlargement, axis, low voltage/PULD, Brugada, conduction):
```python-run
from toolbox.marquette_12sl import check_conduction_axis_12sl
print(check_conduction_axis_12sl('record.mat'))
```""",
    module="marquette_12sl.checks",
    func_name="check_conduction_axis_12sl",
    uses_delineator=True,
    description="Evaluate GE 12SL arm reversal, atrial enlargement, frontal axis, low voltage, PULD, Brugada, and conduction defects.",
)

MARQUETTE_HYPERTROPHY = MarquetteFunctionTool(
    files=_CORE_FILES,
    prompt="""12SL step 7 (RVH, LVH, BIVH):
```python-run
from toolbox.marquette_12sl import check_hypertrophy_12sl
print(check_hypertrophy_12sl('record.mat'))
```""",
    module="marquette_12sl.checks",
    func_name="check_hypertrophy_12sl",
    uses_delineator=True,
    description="Evaluate GE 12SL RVH, LVH (R in aVL, Sokolow-Lyon, Cornell Product, Romhilt-Estes), and BIVH.",
)

MARQUETTE_INFARCTION_REPOL = MarquetteFunctionTool(
    files=_CORE_FILES,
    prompt="""12SL steps 8-13 (infarction, ST elevation/depression, T wave, QT, STEMI):
```python-run
from toolbox.marquette_12sl import check_infarction_repol_12sl
print(check_infarction_repol_12sl('record.mat'))
```""",
    module="marquette_12sl.checks",
    func_name="check_infarction_repol_12sl",
    uses_delineator=True,
    description="Evaluate GE 12SL infarction, ST elevation/depression, T-wave ischemia, prolonged QT, and STEMI/CRVI.",
)

MARQUETTE_VALIDATE = MarquetteValidateTool(
    files=_CORE_FILES,
    prompt="""Validate findings (wording, order, suppressions); returns overall_classification and final_statements:
```python-run
from toolbox.marquette_12sl import validate_12sl_statements
print(validate_12sl_statements(['Normal sinus rhythm']))
```""",
    module="marquette_12sl.checks",
    func_name="validate_12sl_statements",
    description="Validate 12SL statement phrasing, detect suppression conflicts, and compute overall ECG classification.",
)
