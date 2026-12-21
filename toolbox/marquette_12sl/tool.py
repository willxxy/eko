"""Read-only GE Marquette 12SL rules reference tool."""

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import shutil

from ..base import Tool

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RULES_SOURCE = _REPO_ROOT / "benchmarks" / "marquette_12sl" / "marquette_12sl_rules.py"


def _resolve_rules_source() -> Path:
    if _RULES_SOURCE.is_file():
        return _RULES_SOURCE
    spec = importlib.util.find_spec("benchmarks.marquette_12sl.marquette_12sl_rules")
    if spec is not None and spec.origin:
        path = Path(spec.origin)
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing 12SL rules source: {_RULES_SOURCE}")


@dataclass(frozen=True)
class MarquetteRulesTool(Tool):
    def parameters_for(self, *, leads):
        return {
            "type": "object",
            "properties": {
                "section": {
                    "type": "string",
                    "description": "Case-insensitive substring of a 12SL rule section (e.g. 'Conduction Defects', 'Infarction', 'Ventricular Hypertrophy', 'ST Elevation', 'T Wave', 'AV Block').",
                },
                "rule_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Exact 12SL rule IDs (e.g. ['ADULT_LBBB', 'ADULT_LVH_DEFINITE']).",
                },
                "query": {
                    "type": "string",
                    "description": "Case-insensitive keyword search across rule IDs, sections, and statement names.",
                },
                "include_measurements": {
                    "type": "boolean",
                    "description": "If true, also return GE 12SL measurement conventions (STJ/STM/STE, wave area, special_T, QTc, axes).",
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
        if "rule_ids" in arguments and arguments["rule_ids"] is not None:
            rule_ids = arguments["rule_ids"]
            if not isinstance(rule_ids, list) or any(not isinstance(r, str) for r in rule_ids):
                raise ValueError("rule_ids must be a list of strings")
            prepared["rule_ids"] = rule_ids
        for key in ("section", "query"):
            if key in arguments and arguments[key] is not None:
                if not isinstance(arguments[key], str):
                    raise ValueError(f"{key} must be a string")
                prepared[key] = arguments[key]
        if "include_measurements" in arguments and arguments["include_measurements"] is not None:
            if not isinstance(arguments["include_measurements"], bool):
                raise ValueError("include_measurements must be a boolean")
            prepared["include_measurements"] = arguments["include_measurements"]
        return prepared

    def start(self, state, resources, workspace, runtime, *, sandbox):
        source = _resolve_rules_source()
        destination = runtime / "toolbox" / "marquette_12sl" / "_rules_data.py"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return {}


TOOL = MarquetteRulesTool(
    files=(
        "marquette_12sl/__init__.py",
        "marquette_12sl/lookup_12sl_rules.py",
    ),
    prompt="""To look up GE Marquette 12SL criteria, skip conditions, suppressions, and measurement conventions (call with no arguments to list sections, rule IDs, and measurement definitions):
```python-run
from toolbox.marquette_12sl import lookup_12sl_rules
print(lookup_12sl_rules(section='Conduction Defects'))
# Other filters: rule_ids=['ADULT_LBBB'], query='LVH', include_measurements=True
```""",
    module="marquette_12sl.lookup_12sl_rules",
    description=(
        "Read-only lookup of GE Marquette 12SL adult criteria, skip conditions, suppressions, "
        "and measurement conventions by rule section, rule_ids, or keyword query. "
        "Call with no arguments to list all sections, rule IDs, and measurement definitions."
    ),
)
