"""1-lead and 12-lead ECGFounder classifier (150 ECG report phrases).

Ports Net1D and preprocessing from PKUDigitalHealth/ECGFounder (commit 04edac7,
net1d.py and ptbxl_eval.py). tasks.txt and LICENSE are from the same commit.
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ....leads import LEADS
from ..model import Classifier

# The 150 findings, in the checkpoint's output order.
LABELS = tuple((Path(__file__).parent / "tasks.txt").read_text().splitlines())

# ECGFounder Net1D settings from ptbxl_eval.py and finetune_model.py.
BASE_FILTERS = 64
STAGE_FILTERS = (64, 160, 160, 400, 400, 1024, 1024)
STAGE_BLOCKS = (2, 2, 2, 3, 3, 4, 4)
KERNEL_SIZE = 16
STRIDE = 2
GROUPS_WIDTH = 16
SE_REDUCTION = 2
ZSCORE_EPS = 1e-8


def _pad_same(x: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    length = x.shape[-1]
    out_length = (length + stride - 1) // stride
    pad = max(0, (out_length - 1) * stride + kernel_size - length)
    left = pad // 2
    return F.pad(x, (left, pad - left))


class ResidualBlock(nn.Module):
    """1D bottleneck residual block with grouped convolution and Squeeze-and-Excitation."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int, groups: int, *, downsample: bool,
                 first_block: bool) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride if downsample else 1
        self.downsample = downsample
        self.first_block = first_block

        self.conv1 = nn.Conv1d(in_channels, out_channels, 1)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               stride=self.stride, groups=groups)
        self.conv3 = nn.Conv1d(out_channels, out_channels, 1)
        self.se_fc1 = nn.Linear(out_channels, out_channels // SE_REDUCTION)
        self.se_fc2 = nn.Linear(out_channels // SE_REDUCTION, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = x if self.first_block else F.silu(x)
        out = self.conv1(out)
        out = self.conv2(_pad_same(F.silu(out), self.kernel_size, self.stride))
        out = self.conv3(F.silu(out))

        se = torch.sigmoid(self.se_fc2(F.silu(self.se_fc1(out.mean(-1)))))
        out = out * se.unsqueeze(-1)

        if self.downsample:
            pad = self.stride - 1
            left = pad // 2
            identity = F.max_pool1d(F.pad(identity, (left, pad - left)), self.stride)

        if self.out_channels != self.in_channels:
            left = (self.out_channels - self.in_channels) // 2
            right = self.out_channels - self.in_channels - left
            identity = F.pad(identity, (0, 0, left, right))

        return out + identity


class Net1D(nn.Module):
    """ECGFounder's 1D RegNet-style backbone (inference, without BatchNorm/Dropout)."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.first_conv = nn.Conv1d(in_channels, BASE_FILTERS, KERNEL_SIZE, stride=STRIDE)

        stages = []
        channels = BASE_FILTERS
        for stage_index, (out_channels, num_blocks) in enumerate(zip(STAGE_FILTERS, STAGE_BLOCKS)):
            blocks = [
                ResidualBlock(
                    channels if block_index == 0 else out_channels,
                    out_channels,
                    KERNEL_SIZE,
                    STRIDE,
                    out_channels // GROUPS_WIDTH,
                    downsample=block_index == 0,
                    first_block=stage_index == 0 and block_index == 0,
                )
                for block_index in range(num_blocks)
            ]
            stages.append(nn.Sequential(*blocks))
            channels = out_channels

        self.stages = nn.ModuleList(stages)
        self.dense = nn.Linear(channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.first_conv(_pad_same(x, KERNEL_SIZE, STRIDE)))
        for stage in self.stages:
            x = stage(x)
        return self.dense(x.mean(-1))


def convert_weights(state: dict) -> dict:
    """Drop unused BatchNorm keys (use_bn=False) and map upstream Net1D names."""
    weights = {}
    for key, value in state.items():
        if key.startswith("first_bn.") or any(bn in key for bn in (".bn1.", ".bn2.", ".bn3.")):
            if key.endswith(".num_batches_tracked") and int(value) != 0:
                raise ValueError("BatchNorm Net1D checkpoints (use_bn=True) are not supported")
            continue
        key = (key.replace("stage_list.", "stages.")
                  .replace(".block_list.", ".")
                  .replace(".conv.", "."))
        weights[key] = value
    return weights


class ECGFounderClassifier(Classifier):
    """ECGFounder classifier supporting 1-lead and 12-lead checkpoints."""

    labels = LABELS

    def _build_model(self, state: dict) -> nn.Module:
        if "state_dict" not in state:
            raise ValueError("ECGFounder checkpoint is missing 'state_dict'")
        weights = convert_weights(state["state_dict"])
        num_labels = weights["dense.weight"].shape[0]
        if num_labels != len(LABELS):
            raise ValueError(
                f"ECGFounder requires {len(LABELS)} classifier outputs; "
                f"checkpoint has {num_labels}")
        in_channels = weights["first_conv.weight"].shape[1]
        if in_channels not in (1, len(LEADS)):
            raise ValueError(
                f"ECGFounder requires 1 or {len(LEADS)} input channels; "
                f"checkpoint has {in_channels}")
        if in_channels == 1 and len(self.leads) != 1:
            raise ValueError(
                f"1-lead ECGFounder checkpoint requires exactly 1 lead; "
                f"got {len(self.leads)}")
        self.in_channels = in_channels
        model = Net1D(in_channels=in_channels, num_classes=len(LABELS))
        model.load_state_dict(weights, strict=True)
        return model

    def _prepare(self, signal: np.ndarray) -> torch.Tensor:
        # Z-score over selected leads only so zero-padded channels stay 0 and do not shrink std.
        indices = [LEADS.index(lead) for lead in self.leads]
        active = signal[indices]
        if not np.isfinite(active).all():
            raise ValueError("ECG contains nonfinite values")
        standardized = (active - active.mean()) / (active.std() + ZSCORE_EPS)
        if self.in_channels == 1:
            return torch.as_tensor(standardized, dtype=torch.float32)
        normalized = np.zeros_like(signal)
        normalized[indices] = standardized
        return torch.as_tensor(normalized, dtype=torch.float32)
