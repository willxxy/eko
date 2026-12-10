"""Shared host-resident ECG classifier interface and loader."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ...leads import LEADS, add_lead_argument, select_leads
from ...record import load_record

SAMPLING_RATE = 500
PROBABILITY_THRESHOLD = 0.5


class Classifier:
    """Base class for host-resident multi-label ECG classifiers."""

    labels: tuple[str, ...] | list[str]
    report_labels: set[str] | None = None

    def __init__(self, checkpoint: str | Path, device: str | None = None,
                 *, leads: list[str] | tuple[str, ...] | None = None) -> None:
        self.leads = select_leads(leads)
        self._validate_leads()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        state = torch.load(Path(checkpoint).expanduser(), map_location="cpu", weights_only=False)
        self.model = self._build_model(state).to(self.device).eval().requires_grad_(False)

    def _validate_leads(self) -> None:
        """Validate lead selection before loading weights."""

    def _build_model(self, state: dict) -> nn.Module:
        raise NotImplementedError

    def _prepare(self, signal: np.ndarray) -> torch.Tensor:
        """Preprocess a (12, samples) array into a float32 model input tensor."""
        raise NotImplementedError

    @torch.inference_mode()
    def __call__(self, ecg_path: str | Path) -> dict[str, float]:
        data, rate = load_record(ecg_path)
        if rate != SAMPLING_RATE:
            raise ValueError(f"Classifier requires {SAMPLING_RATE} Hz ECGs")
        signal = np.asarray(data["feats"], dtype=float)
        if signal.ndim != 2 or signal.shape[0] != len(LEADS) or not signal.shape[1]:
            raise ValueError(f"Expected (12, samples) in lead order {LEADS}")
        source = self._prepare(signal)
        if not torch.isfinite(source).all():
            raise ValueError("ECG contains nonfinite values")
        probabilities = self.model(source.unsqueeze(0).to(self.device)).sigmoid()[0]
        if not torch.isfinite(probabilities).all():
            raise ValueError("Classifier produced nonfinite probabilities")
        return {
            label: round(probability, 4)
            for label, probability in zip(self.labels, probabilities.cpu().tolist())
            if self.report_labels is None or label in self.report_labels
        }

    def evaluate(self, ecg_path: str | Path) -> list[str]:
        """Return findings above 50%, strongest first, as 'LABEL (percentage)'."""
        outputs = self(ecg_path)
        findings = sorted(
            ((label, probability) for label, probability in outputs.items()
             if probability > PROBABILITY_THRESHOLD),
            key=lambda item: item[1], reverse=True)
        return [f"{label} ({probability:.2%})" for label, probability in findings] or [
            f"None > {PROBABILITY_THRESHOLD:.0%}"]


def load_classifier(architecture: str, checkpoint: str | Path, device: str | None = None,
                    *, leads: list[str] | tuple[str, ...] | None = None) -> Classifier:
    """Load a classifier by architecture name."""
    if architecture == "w2v":
        from .w2v.model import W2VClassifier

        return W2VClassifier(checkpoint, device, leads=leads)
    if architecture == "ecg_founder":
        from .ecg_founder.model import ECGFounderClassifier

        return ECGFounderClassifier(checkpoint, device, leads=leads)
    raise ValueError(f"Unknown classifier: {architecture!r}")


def main() -> None:
    from .tool import CLASSIFIERS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier", choices=CLASSIFIERS, default=CLASSIFIERS[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", help="PyTorch device (default: CUDA when available, else CPU)")
    parser.add_argument("ecg_path", type=Path)
    add_lead_argument(parser)
    args = parser.parse_args()
    try:
        leads = select_leads(args.leads)
    except ValueError as error:
        parser.error(str(error))
    classifier = load_classifier(args.classifier, args.checkpoint, args.device, leads=leads)
    print(json.dumps(classifier.evaluate(args.ecg_path), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
