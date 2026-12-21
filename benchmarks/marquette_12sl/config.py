"""Experiment configuration for the GE Marquette 12SL benchmark."""

import argparse
import json
from pathlib import Path

from toolbox.leads import add_lead_argument, select_leads

from .data import SOFTWARE_KEYS, VALID_SPLITS, default_index

DEFAULT_DATASET = "agh"
DEFAULT_SPLIT = "both"


def _apply_config(parser, section, *, include_top_level=True):
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config", type=Path)
    config, _ = probe.parse_known_args()
    if not config.config:
        return

    settings = json.loads(config.config.read_text())
    defaults = (
        {key: value for key, value in settings.items() if key not in ("run", "score")}
        if include_top_level
        else {}
    )
    defaults.update(settings.get(section, {}))
    unknown = defaults.keys() - {action.dest for action in parser._actions}
    if unknown:
        parser.error(f"Unknown config options: {', '.join(sorted(unknown))}")
    parser.set_defaults(**defaults)
    for action in parser._actions:
        if defaults.get(action.dest) is not None:
            action.required = False


def parse_args(parser, section):
    parser.add_argument("--config", type=Path, help="Experiment JSON; CLI options override it")
    if section == "score":
        _apply_config(parser, "score", include_top_level=False)
        return parser.parse_args()

    parser.add_argument("--dataset", choices=tuple(SOFTWARE_KEYS), default=DEFAULT_DATASET)
    parser.add_argument(
        "--index",
        type=Path,
        help="Path to TSV index built by benchmarks.marquette_12sl.prepare "
             "(default: benchmarks/marquette_12sl/index/<dataset>.tsv)",
    )
    parser.add_argument("--split", choices=VALID_SPLITS, default=DEFAULT_SPLIT)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--seed", type=int, help="Optional shuffle seed applied before --max-samples")
    add_lead_argument(parser)

    _apply_config(parser, section, include_top_level=True)
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive")
    if args.index is None:
        args.index = default_index(args.dataset)
    args.leads = select_leads(args.leads)
    return args


def save_settings(output, settings):
    output.parent.mkdir(parents=True, exist_ok=True)
    path = output.with_suffix(output.suffix + ".config.json")
    serialized = json.dumps(settings, indent=2, default=str)
    if output.exists() and output.stat().st_size and path.exists():
        previous = json.loads(path.read_text())
        current = json.loads(serialized)
        changed = sorted(
            key for key in previous.keys() | current.keys()
            if key != "max_samples" and previous.get(key) != current.get(key)
        )
        if changed:
            raise ValueError(
                f"Existing output uses different settings: {', '.join(changed)}. "
                "Choose a separate output file."
            )
    path.write_text(serialized + "\n")
