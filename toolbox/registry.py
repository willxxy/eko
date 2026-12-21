"""Shared tool registration and setup. Keep tool dependencies lazy."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

from .leads import select_leads
from .marquette_12sl.tool import (
    MARQUETTE_CONDUCTION,
    MARQUETTE_DELINEATORS,
    MARQUETTE_DELINEATOR_ENV,
    MARQUETTE_DSP,
    MARQUETTE_HYPERTROPHY,
    MARQUETTE_INFARCTION_REPOL,
    MARQUETTE_RHYTHM,
    MARQUETTE_VALIDATE,
    TOOL as rules_12sl,
)
from .measurements.tool import (
    BENCHMARK_MEASUREMENT, DELINEATORS, DELINEATOR_ENV, Measurement, measurement_tool,
)
from .neural_networks.classification.tool import TOOL as classification
from .neural_networks.delineation.tool import TOOL as delineation

TOOLS = {
    "measurement": BENCHMARK_MEASUREMENT,
    "classification": classification,
    "delineation": delineation,
    "rules_12sl": rules_12sl,
    "marquette_dsp": MARQUETTE_DSP,
    "marquette_rhythm": MARQUETTE_RHYTHM,
    "marquette_conduction": MARQUETTE_CONDUCTION,
    "marquette_hypertrophy": MARQUETTE_HYPERTROPHY,
    "marquette_infarction_repol": MARQUETTE_INFARCTION_REPOL,
    "marquette_validate": MARQUETTE_VALIDATE,
    "heart_rate": measurement_tool("heart_rate", "heart rate (bpm)"),
    "pr_interval": measurement_tool("pr_interval", "PR interval (ms)"),
    "qrs_duration": measurement_tool("qrs_duration", "QRS duration (ms)"),
    "qtc_interval": measurement_tool("qtc_interval", "QTc interval (ms)"),
}
DEFAULT_TOOLS = ("measurement", "classification")
ROOT = Path(__file__).resolve().parent
_CALL_TOOL = (
    "import importlib, json, sys; "
    "mod, fn, kwargs = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]); "
    "out, sys.stdout = sys.stdout, sys.stderr; "
    "result = getattr(importlib.import_module(f'toolbox.{mod}'), fn)(**kwargs); "
    "print(json.dumps(result, allow_nan=False), file=out)"
)


def add_arguments(parser):
    parser.add_argument("--tools", nargs="*", choices=TOOLS, default=None,
                        help=f"Default: {' '.join(DEFAULT_TOOLS)}. Use --tools alone to disable all.")
    parser.add_argument("--delineator", choices=DELINEATORS, default=DELINEATORS[0],
                        help="Measurement delineation: ECG-Agent's neurokit (default) or runet")
    parser.add_argument("--marquette-delineator", choices=MARQUETTE_DELINEATORS,
                        default=MARQUETTE_DELINEATORS[0],
                        help="Marquette 12SL delineation: marquette (default), neurokit, or runet")
    for tool in TOOLS.values():
        tool.add_arguments(parser)


class Toolbox:
    def __init__(self, args):
        names = list(DEFAULT_TOOLS) if args.tools is None else args.tools
        if not isinstance(names, list) or any(
                not isinstance(name, str) or name not in TOOLS for name in names):
            raise ValueError(f"--tools must be a list drawn from: {', '.join(TOOLS)}")
        if len(names) != len(set(names)):
            raise ValueError("--tools must not contain duplicates")
        self.delineator = args.delineator
        if self.delineator not in DELINEATORS:
            raise ValueError(f"--delineator must be one of: {', '.join(DELINEATORS)}")
        self.marquette_delineator = getattr(args, "marquette_delineator", MARQUETTE_DELINEATORS[0])
        if self.marquette_delineator not in MARQUETTE_DELINEATORS:
            raise ValueError(
                f"--marquette-delineator must be one of: {', '.join(MARQUETTE_DELINEATORS)}"
            )
        leads = select_leads(getattr(args, "leads", None))
        selected = [TOOLS[name] for name in names]

        # R-U-Net measurements need the delineation service, even with its prompt hidden.
        services = list(selected)
        self.measuring = any(isinstance(tool, Measurement) for tool in selected)
        self.marquette_measuring = any(getattr(tool, "uses_delineator", False) for tool in selected)
        needs_runet = (
            (self.delineator == "runet" and self.measuring)
            or (self.marquette_delineator == "runet" and self.marquette_measuring)
        )
        if needs_runet and delineation not in services:
            services.append(delineation)

        self.leads = leads
        self._tools = [(tool, tool.load(args)) for tool in services]
        self.prompt = "\n\n".join(tool.prompt_for(leads=leads) for tool in selected)
        self.schemas = [tool.schema_for(leads=leads) for tool in selected]
        self._dispatch = {tool.function: tool for tool in selected}
        if len(self._dispatch) != len(selected):
            raise ValueError("Selected tools share a function name")

    def start(self, resources, workspace, runtime, *, sandbox):
        _stage((tool for tool, _ in self._tools), runtime)
        environment = {DELINEATOR_ENV: self.delineator} if self.measuring else {}
        if self.marquette_measuring:
            environment[MARQUETTE_DELINEATOR_ENV] = self.marquette_delineator
        for tool, state in self._tools:
            values = tool.start(state, resources, workspace, runtime, sandbox=sandbox)
            overlap = environment.keys() & values.keys()
            if overlap:
                raise ValueError(f"Tools share environment variables: {', '.join(sorted(overlap))}")
            environment.update(values)
        return environment

    def call(self, name, arguments, *, workspace, env, timeout):
        """Invoke one selected tool with validated JSON arguments and return JSON text."""
        tool = self._dispatch.get(name)
        if tool is None:
            raise ValueError(f"Unknown tool: {name!r}")
        prepared = tool.prepare_arguments(arguments, workspace=workspace, leads=self.leads)
        run_env = {**env, "EKO_PYTHON_TIMEOUT": str(timeout)}
        proc = subprocess.run(
            [sys.executable, "-c", _CALL_TOOL, tool.module, tool.function, json.dumps(prepared)],
            cwd=workspace,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=run_env,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip() or f"exit status {proc.returncode}"
            raise RuntimeError(detail)
        return proc.stdout.strip()


def _stage(tools, directory):
    """Copy only selected agent code; keep host services outside."""
    files = dict.fromkeys(name for tool in tools for name in tool.files)
    if not files:
        return
    target = directory / "toolbox"
    target.mkdir()
    (target / "__init__.py").touch()
    for name in files:
        source = (ROOT / name).resolve()
        destination = target / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(source, destination)
        for parent in destination.relative_to(target).parents:
            (target / parent / "__init__.py").touch()
