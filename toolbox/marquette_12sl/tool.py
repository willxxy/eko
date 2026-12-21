"""Read-only GE Marquette 12SL rules reference tool."""

from ..base import Tool

TOOL = Tool(
    files=(
        "marquette_12sl/__init__.py",
        "marquette_12sl/lookup_12sl_rules.py",
        "marquette_12sl/rules.py",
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
