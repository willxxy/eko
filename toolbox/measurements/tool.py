"""Register individual measurements separately from the fixed ECG-Agent panel."""

from ..base import Tool
from ..leads import measurement_lead
from .ecg_analysis import PANEL

DELINEATORS = ("runet", "neurokit")
DELINEATOR_ENV = "EKO_MEASUREMENT_DELINEATOR"


class Measurement(Tool):
    def prompt_for(self, *, leads):
        return self.prompt.format(lead=measurement_lead(leads))

    def description_for(self, *, leads):
        return self.description.format(lead=measurement_lead(leads))


def measurement_tool(name, quantity, *, files=()):
    return Measurement.from_module(
        f"measurements.{name}", f"To measure {quantity}, using lead {{lead}}",
        files=("record.py", "leads.py", "measurements/preprocessing.py", *files),
    )


BENCHMARK_MEASUREMENT = measurement_tool(
    "ecg_analysis", "heart rate (bpm), PR interval, QRS duration, and QTc interval (ms)",
    files=("measurements/__init__.py", *(f"measurements/{name}.py" for name in PANEL)),
)
