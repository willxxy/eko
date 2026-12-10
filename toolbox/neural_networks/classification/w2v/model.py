"""ECG-Agent w2v-cmsc 71-label classifier."""

from __future__ import annotations
import ast

import numpy as np
import torch
from torch import nn

from ....leads import keep_leads
from ..model import Classifier

# Defaults from fairseq_signals.models.ecg_transformer and models.transformer.
DEFAULTS = {
    "conv_feature_layers": "[(256, 2, 2)] * 4",
    "conv_bias": False,
    "extractor_mode": "default",
    "in_d": 12,
    "encoder_embed_dim": 768,
    "encoder_ffn_embed_dim": 3072,
    "encoder_attention_heads": 12,
    "encoder_layers": 12,
    "layer_norm_first": False,
    "conv_pos": 128,
    "conv_pos_groups": 16,
}

# Order from ECG-Agent/src/medrax/tools/classification.py.
CLASS_LABELS = (
    '1AVB', '2AVB', '3AVB', 'ABQRS', 'AFIB', 'AFLT', 'ALMI', 'AMI', 'ANEUR', 'ASMI',
    'BIGU', 'CLBBB', 'CRBBB', 'DIG', 'EL', 'HVOLT', 'ILBBB', 'ILMI', 'IMI', 'INJAL',
    'INJAS', 'INJIL', 'INJIN', 'INJLA', 'INVT', 'IPLMI', 'IPMI', 'IRBBB', 'ISCAL',
    'ISCAN', 'ISCAS', 'ISCIL', 'ISCIN', 'ISCLA', 'ISC_', 'IVCD', 'LAFB', 'LAO/LAE',
    'LMI', 'LNGQT', 'LOWT', 'LPFB', 'LPR', 'LVH', 'LVOLT', 'NDT', 'NORM', 'NST_',
    'NT_', 'PAC', 'PACE', 'PMI', 'PRC(S)', 'PSVT', 'PVC', 'QWAVE', 'RAO/RAE', 'RVH',
    'SARRH', 'SBRAD', 'SEHYP', 'SR', 'STACH', 'STD_', 'STE_', 'SVARR', 'SVTAC',
    'TAB_', 'TRIGU', 'VCLVH', 'WPW',
)

# ECG-Agent's lead-specific DETECTABLE_ABNORMALITIES at commit 6eef2f9.
SINGLE_LEAD_LABELS = {
    "I": {
        "SR", "PAC", "ABQRS", "1AVB", "2AVB", "3AVB", "AFIB", "AFLT", "BIGU", "CLBBB",
        "CRBBB", "LAFB", "LPR", "PACE", "PSVT", "RVH", "SBRAD", "STACH", "SVTAC", "TRIGU",
        "WPW", "STD_", "STE_", "PVC",
    },
    "II": {
        "SR", "LAFB", "LNGQT", "1AVB", "2AVB", "3AVB", "AFIB", "AFLT", "BIGU", "CLBBB",
        "CRBBB", "DIG", "ILBBB", "LPR", "PACE", "PRC(S)", "PSVT", "RVH", "SBRAD", "STACH",
        "SVARR", "SVTAC", "TRIGU", "WPW", "PAC", "STD_", "STE_", "PVC",
    },
}


def conv_layers(expression: str) -> list[tuple[int, int, int]]:
    """Read the training config's list or repeated list without executing Python."""
    node = ast.parse(expression, mode="eval").body
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        layers = ast.literal_eval(node.left) * ast.literal_eval(node.right)
    else:
        layers = ast.literal_eval(node)
    if not layers or any(
        len(layer) != 3 or any(type(value) is not int or value <= 0 for value in layer)
        for layer in layers
    ):
        raise ValueError("Expected positive (channels, kernel, stride) convolution triples")
    return layers


class W2VModel(nn.Module):
    """Classification model from ECG-Agent (w2v)."""

    def __init__(self, cfg: dict, num_labels: int) -> None:
        super().__init__()
        if cfg["extractor_mode"] != "default" or cfg["in_d"] != 12:
            raise ValueError("This classifier requires the default extractor and 12 input channels")
        layers = conv_layers(cfg["conv_feature_layers"])
        self.min_samples = 1
        for _, kernel, stride in reversed(layers):
            self.min_samples = (self.min_samples - 1) * stride + kernel

        self.features = nn.ModuleList()
        channels = cfg["in_d"]
        for index, (width, kernel, stride) in enumerate(layers):
            block = [nn.Conv1d(channels, width, kernel, stride=stride, bias=cfg["conv_bias"]),
                     nn.Dropout(0.0)]
            if index == 0:
                block.append(nn.GroupNorm(width, width))
            block.append(nn.GELU())
            self.features.append(nn.Sequential(*block))
            channels = width

        dim = cfg["encoder_embed_dim"]
        self.feature_norm = nn.LayerNorm(channels)
        self.feature_proj = nn.Linear(channels, dim) if channels != dim else nn.Identity()
        self.position = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(dim, dim, cfg["conv_pos"], padding=cfg["conv_pos"] // 2,
                      groups=cfg["conv_pos_groups"]), dim=2)
        self.encoder_norm = nn.LayerNorm(dim)
        self.norm_first = cfg["layer_norm_first"]
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                dim, cfg["encoder_attention_heads"], cfg["encoder_ffn_embed_dim"],
                dropout=0.0, activation="gelu", norm_first=self.norm_first)
            for _ in range(cfg["encoder_layers"])
        ])
        self.proj = nn.Linear(dim, num_labels)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        x = source
        for block in self.features:
            x = block(x)
        x = self.feature_proj(self.feature_norm(x.transpose(1, 2)))
        position = self.position(x.transpose(1, 2))[..., :x.shape[1]]
        x = x + nn.functional.gelu(position.transpose(1, 2))
        if not self.norm_first:
            x = self.encoder_norm(x)
        x = x.transpose(0, 1)
        for layer in self.layers:
            x = layer(x)
        x = x.transpose(0, 1)
        if self.norm_first:
            x = self.encoder_norm(x)
        # Match the original classifier's per-channel nonzero-count pooling.
        return self.proj(x.sum(dim=1) / (x != 0).sum(dim=1))


def convert_weights(state: dict, layers: int) -> dict:
    """Map fairseq parameter names and combine Q/K/V for PyTorch attention."""
    prefixes = {
        "encoder.feature_extractor.conv_layers.": "features.",
        "encoder.layer_norm.": "feature_norm.",
        "encoder.post_extract_proj.": "feature_proj.",
        "encoder.conv_pos.pos_conv.0.": "position.",
        "encoder.encoder.layer_norm.": "encoder_norm.",
        "encoder.encoder.layers.": "layers.",
    }
    weights = {}
    for key, value in state.items():
        for old, new in prefixes.items():
            if key.startswith(old):
                key = new + key[len(old):]
                break
        for old, new in (("self_attn_layer_norm", "norm1"), ("final_layer_norm", "norm2"),
                         ("fc1", "linear1"), ("fc2", "linear2")):
            key = key.replace(f".{old}.", f".{new}.")
        weights[key] = value
    for index in range(layers):
        prefix = f"layers.{index}.self_attn."
        for kind in ("weight", "bias"):
            weights[f"{prefix}in_proj_{kind}"] = torch.cat([
                weights.pop(f"{prefix}{part}_proj.{kind}") for part in ("q", "k", "v")
            ])
    return weights


class W2VClassifier(Classifier):
    """Fine-tuned 71-label ECG-Agent classifier."""

    labels = CLASS_LABELS

    def _validate_leads(self) -> None:
        if len(self.leads) == 1:
            self.report_labels = SINGLE_LEAD_LABELS.get(self.leads[0])

    def _build_model(self, state: dict) -> nn.Module:
        cfg = state.get("cfg")
        if not isinstance(cfg, dict) or "model" not in cfg:
            raise ValueError("w2v checkpoint is missing cfg['model']")
        model_cfg = DEFAULTS | cfg["model"]
        num_labels = state["model"]["proj.weight"].shape[0]
        if num_labels != len(CLASS_LABELS):
            raise ValueError(
                f"ECG-Agent requires {len(CLASS_LABELS)} classifier outputs; "
                f"checkpoint has {num_labels}")
        model = W2VModel(model_cfg, num_labels)
        model.load_state_dict(
            convert_weights(state["model"], model_cfg["encoder_layers"]), strict=True)
        return model

    def _prepare(self, signal: np.ndarray) -> torch.Tensor:
        source = torch.as_tensor(keep_leads(signal, self.leads), dtype=torch.float32)
        if source.shape[1] < self.model.min_samples:
            raise ValueError("ECG is too short for the w2v classifier")
        return source
