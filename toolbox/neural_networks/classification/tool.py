"""Host-resident ECG classifier."""

from pathlib import Path

from ...leads import describe_leads
from ..service import ModelTool

CLASSIFIERS = ("w2v", "ecg_founder")


class Classification(ModelTool):
    def prompt_for(self, *, leads):
        return self.prompt.format(leads=describe_leads(leads))

    def description_for(self, *, leads):
        return self.description.format(leads=describe_leads(leads))

    def add_arguments(self, parser):
        parser.add_argument("--classifier", choices=CLASSIFIERS, default=CLASSIFIERS[0],
                            help="Classification model: w2v (default) or ecg_founder")
        parser.add_argument("--classifier-checkpoint", type=Path,
                            help="Classifier checkpoint; required for classification")
        parser.add_argument("--classifier-device")

    def load(self, args):
        if args.classifier not in CLASSIFIERS:
            raise ValueError(f"--classifier must be one of: {', '.join(CLASSIFIERS)}")
        if args.classifier_checkpoint is None:
            raise ValueError("--classifier-checkpoint is required when classification is enabled")
        from .model import load_classifier

        return load_classifier(
            args.classifier, args.classifier_checkpoint, args.classifier_device,
            leads=getattr(args, "leads", None),
        )


TOOL = Classification(
    files=("neural_networks/client.py",
           "neural_networks/classification/__init__.py",
           "neural_networks/classification/ecg_classifier.py"),
    prompt="""To identify arrhythmias, abnormalities, and other ECG findings using {leads}:
```python-run
from toolbox.neural_networks.classification import ecg_classifier
print(ecg_classifier('record.mat'))
```""",
    socket_name="classifier.sock",
    env_var="EKO_CLASSIFIER",
    module="neural_networks.classification.ecg_classifier",
    description="To identify arrhythmias, abnormalities, and other ECG findings using {leads}",
)
