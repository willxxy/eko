"""Host-resident ECGFounder 12-lead classifier.

net1d.py, tasks.txt, and LICENSE are unmodified from PKUDigitalHealth/ECGFounder
at commit 04edac7. Settings below follow its ptbxl_eval.py.
"""

from pathlib import Path

import numpy as np
import torch

from ...record import load_record
from .net1d import Net1D

# The 150 findings, in the checkpoint's output order.
LABELS = (Path(__file__).parent / "tasks.txt").read_text().splitlines()

# ECGFounder publishes no decision thresholds; this matches the classification tool's.
PROBABILITY_THRESHOLD = 0.5


class ECGFounder:
    def __init__(self, checkpoint: Path, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = Net1D(
            in_channels=12, base_filters=64, ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16, stride=2, groups_width=16,
            use_bn=False, use_do=False, n_classes=len(LABELS))

        state = torch.load(checkpoint.expanduser(), map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["state_dict"], strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def evaluate(self, ecg_path: str | Path) -> list[str]:
        """Return findings above the threshold as 'LABEL (percentage)', strongest first."""
        data, rate = load_record(ecg_path)
        if rate != 500:
            raise ValueError("ECGFounder requires 500 Hz ECGs")

        # One z-score across all leads, as in ptbxl_eval.py.
        signal = np.asarray(data["feats"], dtype=float)
        signal = (signal - signal.mean()) / (signal.std() + 1e-8)

        source = torch.as_tensor(signal, dtype=torch.float32).unsqueeze(0).to(self.device)
        probabilities = self.model(source).sigmoid()[0].tolist()

        findings = sorted(
            ((label, probability) for label, probability in zip(LABELS, probabilities)
             if probability > PROBABILITY_THRESHOLD),
            key=lambda item: item[1], reverse=True)
        return [f"{label} ({probability:.2%})" for label, probability in findings] or [
            f"None > {PROBABILITY_THRESHOLD:.0%}"]
