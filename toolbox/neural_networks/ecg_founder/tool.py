"""Host-resident ECGFounder 12-lead classifier."""

from pathlib import Path

from ...base import Tool
from ...leads import LEADS, select_leads


class ECGFounderTool(Tool):
    def add_arguments(self, parser):
        parser.add_argument("--ecg-founder-checkpoint", type=Path,
                            help="12_lead_ECGFounder.pth; required for ecg_founder")
        parser.add_argument("--ecg-founder-device")

    def load(self, args):
        if args.ecg_founder_checkpoint is None:
            raise ValueError("--ecg-founder-checkpoint is required when ecg_founder is enabled")
        # Unselected leads are zeroed, which the 12-lead model was not trained on.
        if select_leads(getattr(args, "leads", None)) != LEADS:
            raise ValueError("ecg_founder requires all 12 leads")
        from .model import ECGFounder

        return ECGFounder(args.ecg_founder_checkpoint, args.ecg_founder_device)

    def start(self, state, resources, workspace, runtime, *, sandbox):
        from .service import ECGFounderServer

        service = ECGFounderServer(runtime / "ecg_founder.sock", state, workspace, sandbox=sandbox)
        service.start()
        resources.callback(service.close)
        endpoint = Path("/run/eko") if sandbox else runtime
        return {"EKO_ECG_FOUNDER": str(endpoint / "ecg_founder.sock")}


TOOL = ECGFounderTool(
    files=("neural_networks/ecg_founder/__init__.py",
           "neural_networks/ecg_founder/ecg_founder.py"),
    prompt="""To get findings above 50% from ECGFounder, a second 12-lead classifier with a wider
label set (rhythm, axis, conduction, ST-T). Its labels are ECG report phrases:
```python-run
from toolbox.neural_networks.ecg_founder import ecg_founder
print(ecg_founder('record.mat'))
```""",
)
