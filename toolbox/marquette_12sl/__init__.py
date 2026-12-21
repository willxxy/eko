"""GE Marquette 12SL DSP measurements, modular domain checkers, validator, and rule lookup."""

from __future__ import annotations

import importlib

_EXPORTS = {
    "lookup_12sl_rules": ".lookup",
    "measure_12sl": ".dsp",
    "check_rhythm_12sl": ".checks",
    "check_conduction_axis_12sl": ".checks",
    "check_hypertrophy_12sl": ".checks",
    "check_infarction_repol_12sl": ".checks",
    "validate_12sl_statements": ".checks",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    return getattr(module, name)
