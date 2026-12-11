"""Host-resident R-U-Net delineator."""

from pathlib import Path

from ...leads import LEADS, measurement_lead
from ..service import ModelTool


class Delineation(ModelTool):
    def prompt_for(self, *, leads):
        return self.prompt.format(lead=measurement_lead(leads))

    def description_for(self, *, leads):
        return self.description.format(lead=measurement_lead(leads))

    def parameters_for(self, *, leads):
        default_lead = measurement_lead(leads)
        schema = super().parameters_for(leads=leads)
        schema["properties"]["lead"] = {
            "type": "string",
            "enum": list(LEADS),
            "description": f"ECG lead to delineate (default: {default_lead}).",
        }
        return schema

    def prepare_arguments(self, arguments, *, workspace, leads):
        prepared = super().prepare_arguments(arguments, workspace=workspace, leads=leads)
        lead = prepared.get("lead", measurement_lead(leads))
        if not isinstance(lead, str) or lead not in LEADS:
            raise ValueError(f"lead must be one of: {', '.join(LEADS)}")
        return {**prepared, "lead": lead}

    def add_arguments(self, parser):
        parser.add_argument("--delineator-checkpoint", type=Path,
                            help="R-U-Net checkpoint; required for delineation")
        parser.add_argument("--delineator-device")

    def load(self, args):
        if args.delineator_checkpoint is None:
            raise ValueError("--delineator-checkpoint is required for the delineation tool and "
                             "R-U-Net measurements; use --delineator neurokit to measure "
                             "without it")
        from .model import Delineator

        return Delineator(args.delineator_checkpoint, args.delineator_device)


TOOL = Delineation(
    files=("leads.py", "neural_networks/client.py",
           "neural_networks/delineation/__init__.py",
           "neural_networks/delineation/ecg_delineator.py"),
    prompt="""To locate P, QRS, and T wave onsets and offsets in lead {lead}.
Each wave is an inclusive [onset, offset] pair of sample indices at sampling_rate, so its
duration is offset - onset + 1 samples. Waves cut off by the recording's start or end
are omitted, so P, QRS, and T lists may not align by position:
```python-run
from toolbox.neural_networks.delineation import ecg_delineator
print(ecg_delineator('record.mat', lead='{lead}'))
```""",
    socket_name="delineator.sock",
    env_var="EKO_DELINEATOR",
    module="neural_networks.delineation.ecg_delineator",
    description=(
        "To locate P, QRS, and T wave onsets and offsets in lead {lead}. "
        "Each wave is an inclusive [onset, offset] pair of sample indices at sampling_rate, "
        "so its duration is offset - onset + 1 samples. Waves cut off by the recording's "
        "start or end are omitted, so P, QRS, and T lists may not align by position."
    ),
)
