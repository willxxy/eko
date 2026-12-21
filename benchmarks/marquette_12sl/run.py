"""Run GE Marquette 12SL statement-list interpretation through Eko."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import queue
import shutil
import tempfile
import time

import eko as core
import host
import providers
from rich.console import Console
from rich.progress import track
from toolbox.marquette_12sl import rules as rules_module
from toolbox.registry import Toolbox, add_arguments as add_tool_arguments

from ..plot import ecg_png
from .config import parse_args, save_settings
from .data import append, iter_responses, load_cases, load_record, prepare_ecg
from .prompts import TASK_PROMPT, build_task_query

console = Console(highlight=False)
PARADIGMS = ("codeact", "freeform")
DEFAULT_MARQUETTE_TOOLS = (
    "marquette_dsp",
    "marquette_rhythm",
    "marquette_conduction",
    "marquette_hypertrophy",
    "marquette_infarction_repol",
    "marquette_validate",
    "rules_12sl",
)
RULES_SOURCE = Path(rules_module.__file__).resolve()

RECORD_FORMAT = (
    "record.mat (load with scipy.io.loadmat): 'feats' has shape (12, 5000) in mV "
    "(1 mV = 1000 uV) in standard lead order (I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6), "
    "'curr_sample_rate' is 500 Hz, and 'measurement_lead' is 'II'."
)
FREEFORM_RULES_FORMAT = (
    "marquette_12sl_rules.py: Python module in the workspace containing UNITS, MEASUREMENTS, "
    "EXECUTION_ORDER, RHYTHM_MODIFIER_MAP, CLASSIFICATION_RULES, STATEMENTS, and RULES."
)
INSTRUCTION = """You are a cardiac electrophysiologist. Interpret the ECG according to GE Marquette 12SL criteria.

ECG: record.mat with all 12 leads. The file contains waveforms, not findings.
{tool_instruction}

{tool_prompts}

User: {query}"""
CODEACT_GUIDANCE = (
    "Follow this bounded workflow:\n"
    "1. Initial pass (1 Python block): Run all available domain checks together AND call "
    "validate_12sl_statements on their combined candidate_statements in the same block.\n"
    "2. Fast path vs. targeted verification: Treat the checker outputs as your baseline. "
    "If they are internally consistent, valid=True, and match the plotted 12-lead ECG, do NOT run "
    "further tools — output the final statements immediately. Only inspect further if a candidate "
    "statement clearly contradicts the waveform/image (e.g., missed P waves, artifact, obvious "
    "ectopy/ST mismatch) or validation flags a conflict.\n"
    "3. Batched verification (only if needed): Check ALL suspected discrepancies together in at most "
    "1 inspection block (measure_12sl on only the affected leads, lookup_12sl_rules only if "
    "wording/suppression is uncertain), then call validate_12sl_statements once on your revised list "
    "and finish (if you already know the revised list without further inspection, validate it directly "
    "and finish).\n"
    "4. Decision discipline: Keep reasoning telegraphic (domain -> verdict + key metric). "
    "Do not second-guess minor threshold margins when the waveform agrees, and never re-evaluate a "
    "domain once decided. Before any follow-up `python-run` block, write 1-3 short lines summarizing "
    "settled findings and the exact open question(s). Do not inspect toolbox source files."
)
FREEFORM_GUIDANCE = (
    "Write and run Python code to analyze record.mat and consult marquette_12sl_rules.py "
    "before deciding, and print your results before answering."
)
IMAGE_PROMPT = "Here is the ECG plotted with all 12 leads."


def instruction(tools, query, *, paradigm="codeact"):
    if paradigm == "freeform":
        return INSTRUCTION.format(
            query=query,
            tool_instruction=FREEFORM_GUIDANCE,
            tool_prompts=f"{RECORD_FORMAT}\n{FREEFORM_RULES_FORMAT}",
        )
    guidance = (
        CODEACT_GUIDANCE
        if tools.prompt
        else "Analyze record.mat in Python (and/or inspect the plotted ECG) before deciding."
    )
    tool_prompts = f"{RECORD_FORMAT}\n\n{tools.prompt}" if tools.prompt else RECORD_FORMAT
    return INSTRUCTION.format(
        query=query,
        tool_instruction=guidance,
        tool_prompts=tool_prompts,
    )


def answer(agent, events, prompt, timeout, max_steps, *, images=()):
    """Collect one answer and its execution trace."""
    agent.send(prompt, images=images)
    deadline = time.monotonic() + timeout
    trace = []
    final = ""
    steps = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {"status": "error", "error": f"User turn exceeded {timeout:g} seconds", "trace": trace}
        try:
            event = events.get(timeout=min(remaining, 0.2))
        except queue.Empty:
            if agent.proc.poll() is not None:
                return {"status": "error", "error": "Agent exited before completing the user turn", "trace": trace}
            continue
        if event.type in ("delta", "context", "input"):
            continue
        trace.append(core.encode_event(event))
        if event.type == "error":
            return {"status": "error", "error": str(event.value), "trace": trace}
        if event.type == "response":
            steps += 1
            text, code = event.value
            try:
                text = core.response_body(text)
            except ValueError as error:
                return {"status": "error", "error": str(error), "trace": trace}
            if (code is None and text.endswith(core.DONE_MARKER)
                    and not any(core.opening_fence(line) for line in text.splitlines())):
                final = text.removesuffix(core.DONE_MARKER).strip()
            elif steps >= max_steps:
                return {"status": "error", "error": f"Reached {max_steps} model steps", "trace": trace}
        elif event.type == "state" and event.value == "idle" and steps:
            if not final:
                return {"status": "error", "error": "No completed answer", "trace": trace}
            return {"status": "ok", "response": final, "steps": steps, "trace": trace}


def show_case(case, record):
    console.rule(f"ECG {case['case_id']} · {case['dataset']}")
    for event in record.get("trace", ()):
        if event["type"] == "response":
            console.print("Assistant:", style="bold")
            try:
                text = core.response_body(event["text"]).strip()
            except ValueError:
                text = event["text"]
            text = text.removesuffix(core.DONE_MARKER).rstrip()
            if text:
                console.print(text, markup=False)
        elif event["type"] == "result":
            console.print(f"Python output (exit {event['returncode']}):", style="bold")
            console.print(event["output"].strip() or "(no output)", markup=False)
    if record["status"] != "ok":
        console.print(f"Error: {record.get('error', 'Unknown error')}", style="red", markup=False)
    console.print()


def run_case(case, factory, tools, args, query):
    row = {
        "case_id": case["case_id"],
        "npy_path": case["npy_path"],
        "dataset": case["dataset"],
        "software_statements": None,
        "physician_statements": None,
        "status": "ok",
    }
    try:
        # Load labels host-side for self-contained responses.jsonl; never place them in workspace.
        source = load_record(case["npy_path"], case["dataset"])
        row["software_statements"] = source["software_statements"]
        row["physician_statements"] = source["physician_statements"]

        with tempfile.TemporaryDirectory(prefix="eko-12sl-", dir="/tmp") as directory, ExitStack() as resources:
            directory = Path(directory)
            workspace, runtime = directory / "workspace", directory / "runtime"
            workspace.mkdir()
            runtime.mkdir()
            signal = prepare_ecg(
                source["file_path"],
                case["dataset"],
                workspace / "record.mat",
                npy_path=case["npy_path"],
            )
            if args.paradigm == "freeform":
                shutil.copy2(RULES_SOURCE, workspace / "marquette_12sl_rules.py")
            opening_image = core.Image("image/png", ecg_png(signal)) if args.ecg_image else None

            sandbox = args.execution == "sandbox"
            tool_env = tools.start(resources, workspace, runtime, sandbox=sandbox)
            server = host.ModelServer(runtime / "model.sock", factory)
            server.start()
            resources.callback(server.close)
            environment = host.agent_environment(runtime, tool_env, python_env=args.python_env)
            agent = host.AgentProcess(
                host.agent_command(
                    workspace, runtime, sandbox=sandbox, feral=False, name="Eko",
                    max_steps=args.max_steps, python_timeout=args.python_timeout,
                    tool_env=tool_env, python_env=args.python_env,
                ),
                env={} if sandbox else environment,
            )
            resources.callback(agent.stop)
            events = queue.Queue()
            agent.observer = events.put
            agent.wait_ready()

            prompt = instruction(tools, query, paradigm=args.paradigm)
            images = ()
            if opening_image is not None:
                prompt = f"{prompt}\n\n{IMAGE_PROMPT}"
                images = (opening_image,)

            started = time.monotonic()
            result = answer(agent, events, prompt, args.turn_timeout, args.max_steps, images=images)
            row.update(result, elapsed=round(time.monotonic() - started, 3))
            if args.max_samples is not None:
                show_case(case, row)
    except Exception as error:
        row.update(status="error", error=str(error))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--provider", choices=("sglang", "openrouter", "huggingface"), default="sglang")
    parser.add_argument("--model", required=True)
    parser.add_argument("--sglang-url")
    parser.add_argument("--max-tokens", type=int, default=8192, help="Output tokens per model step")
    parser.add_argument("--paradigm", choices=PARADIGMS, default="codeact")
    add_tool_arguments(parser)
    parser.set_defaults(delineator="runet", marquette_delineator="marquette", classifier="w2v")
    parser.add_argument("--ecg-image", action=argparse.BooleanOptionalAction, default=True,
                        help="Pass a plotted PNG of the 12-lead ECG (default: True)")
    parser.add_argument("--execution", choices=("sandbox", "local"), default="sandbox")
    parser.add_argument("--python-env", type=Path)
    parser.add_argument("--turn-timeout", type=float, default=300)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--python-timeout", type=float, default=core.PYTHON_TIMEOUT)

    args = parse_args(parser, "run")
    if args.paradigm == "freeform":
        if args.tools:
            parser.error("--paradigm freeform cannot be used with --tools")
        args.tools = []
    elif args.tools is None:
        args.tools = list(DEFAULT_MARQUETTE_TOOLS)
    if args.python_env is not None:
        args.python_env, _ = host.resolve_python_env(args.python_env)

    args.index = args.index.expanduser().resolve()
    tools = Toolbox(args)

    query = build_task_query()
    sample_prompt = instruction(tools, query, paradigm=args.paradigm)
    if args.ecg_image:
        sample_prompt = f"{sample_prompt}\n\n{IMAGE_PROMPT}"
    if len(sample_prompt) > core.MAX_INPUT_TEXT:
        parser.error(
            f"Initial prompt ({len(sample_prompt):,} chars) exceeds eko.MAX_INPUT_TEXT ({core.MAX_INPUT_TEXT:,})"
        )

    settings = {key: value for key, value in vars(args).items() if key not in ("config", "output")}
    settings.update(
        benchmark="marquette-12sl",
        temperature=0.0,
        instruction=instruction(tools, "{query}", paradigm=args.paradigm),
        task_prompt=TASK_PROMPT,
    )
    if args.ecg_image:
        settings["image_prompt"] = IMAGE_PROMPT

    cases = load_cases(
        args.index,
        args.dataset,
        split=args.split,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    previous = {
        case["case_id"]: row.get("status")
        for case, row in iter_responses(args.output, cases, missing_ok=True)
    }
    save_settings(args.output, settings)

    factory = providers.factory(args.provider, args.model, args.max_tokens, sglang_url=args.sglang_url)
    completed = failed = skipped = 0
    detailed = args.max_samples is not None
    with args.output.open("a") as stream:
        for case in track(cases, description="Interpreting 12SL ECGs", console=console, disable=detailed):
            key = case["case_id"]
            if previous.get(key) == "ok":
                skipped += 1
                if detailed:
                    console.print(f"ECG {key}: skipped (already complete)", markup=False)
                continue
            record = run_case(case, factory, tools, args, query)
            append(stream, record)
            status = record["status"]
            previous[key] = status
            completed += status == "ok"
            failed += status != "ok"
            if status == "error":
                status += f": {record.get('error', 'Unknown error')}"
            if detailed or record["status"] == "error":
                console.print(f"ECG {key}: {status}", markup=False)

    report = {
        "cases_expected": len(cases),
        "completed": completed,
        "failed": failed,
        "skipped_complete": skipped,
    }
    path = args.output.with_suffix(".summary.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    console.print(f"ECGs: {completed} completed, {failed} failed, {skipped} skipped (already complete).")
    console.print(f"Summary: {path}", markup=False)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
