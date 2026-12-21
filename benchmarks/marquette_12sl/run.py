"""Run GE Marquette 12SL statement-list interpretation through Eko."""

import argparse
from collections import Counter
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
from providers.chat import chat_message
from rich.console import Console
from rich.progress import track
from toolbox.leads import describe_leads
from toolbox.registry import Toolbox, add_arguments as add_tool_arguments

from .config import parse_args, save_settings
from .data import append, iter_responses, load_cases, load_record, prepare_ecg, response_text
from .plot import ecg_png
from .prompts import TASK_PROMPT, build_task_query

console = Console(highlight=False)
PARADIGMS = ("codeact", "native", "freeform")
DEFAULT_MARQUETTE_TOOLS = ("measurement", "classification", "rules_12sl")
RULES_SOURCE = Path(__file__).resolve().with_name("marquette_12sl_rules.py")

RECORD_FORMAT = (
    "record.mat (load with scipy.io.loadmat): 'feats' has shape (12, 5000) in mV "
    "(1 mV = 1000 uV) in standard lead order (I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6; "
    "unselected leads are zeroed), 'curr_sample_rate' is 500 Hz, and 'measurement_lead' is the default lead."
)
FREEFORM_RULES_FORMAT = (
    "marquette_12sl_rules.py: Python module in the workspace containing UNITS, MEASUREMENTS, "
    "EXECUTION_ORDER, RHYTHM_MODIFIER_MAP, CLASSIFICATION_RULES, STATEMENTS, and RULES."
)
SHARED_GUIDANCE = """You are a cardiac electrophysiologist. Interpret the ECG according to GE Marquette 12SL criteria and output only the final list of 12SL statements.

ECG: record.mat with {leads}. The file contains waveforms, not findings."""
INSTRUCTION = SHARED_GUIDANCE + """
{tool_instruction}

{tool_prompts}

End your final answer with <done/>.

User: {query}"""
FREEFORM_GUIDANCE = (
    "Write and run Python code to analyze record.mat and consult marquette_12sl_rules.py "
    "before deciding, and print your results before answering."
)
NATIVE_SYSTEM = SHARED_GUIDANCE + """
Call the appropriate tools before making claims about this ECG, and look up relevant 12SL rules before finalizing statements."""
IMAGE_PROMPT = "Here is the ECG plotted with {leads}."


def instruction(tools, leads, query, *, paradigm="codeact"):
    if paradigm == "freeform":
        return INSTRUCTION.format(
            leads=leads,
            query=query,
            tool_instruction=FREEFORM_GUIDANCE,
            tool_prompts=f"{RECORD_FORMAT}\n{FREEFORM_RULES_FORMAT}",
        )
    guidance = (
        "Before deciding, analyze record.mat and run the appropriate tools in Python, printing your results."
        if tools.prompt
        else "Analyze record.mat in Python (and/or inspect the plotted ECG) before deciding."
    )
    tool_prompts = f"{RECORD_FORMAT}\n\n{tools.prompt}" if tools.prompt else RECORD_FORMAT
    return INSTRUCTION.format(
        leads=leads,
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
        if event.type in ("delta", "context"):
            continue
        trace.append(core.encode_event(event))
        if event.type == "error":
            return {"status": "error", "error": str(event.value), "trace": trace}
        elif event.type == "response":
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


def answer_native(backend, messages, tools, prompt, *, workspace, env,
                  timeout, max_steps, python_timeout, images=()):
    """Collect one answer using native JSON function calling."""
    deadline = time.monotonic() + timeout
    messages.append(chat_message(core.Message("user", (core.Text(prompt), *images))))
    trace = []
    steps = 0
    fail = lambda error: {"status": "error", "error": error, "trace": trace}
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return fail(f"User turn exceeded {timeout:g} seconds")
        try:
            text, tool_calls = backend.complete_with_tools(messages, tools.schemas, timeout=remaining)
        except TimeoutError:
            return fail(f"User turn exceeded {timeout:g} seconds")
        except Exception as error:
            return fail(str(error))
        steps += 1
        trace.append({"type": "response", "text": text, "tool_calls": tool_calls})
        if not tool_calls:
            messages.append({"role": "assistant", "content": text})
            try:
                final = response_text(text)
            except ValueError as error:
                return fail(str(error))
            if not final:
                return fail("No completed answer")
            return {"status": "ok", "response": final, "steps": steps, "trace": trace}
        if steps >= max_steps:
            return fail(f"Reached {max_steps} model steps")
        messages.append({"role": "assistant", "content": text or None, "tool_calls": tool_calls})
        for call in tool_calls:
            call_remaining = deadline - time.monotonic()
            if call_remaining <= 0:
                return fail(f"User turn exceeded {timeout:g} seconds")
            name = call["function"]["name"]
            raw_args = call["function"]["arguments"].strip() or "{}"
            call_started = time.monotonic()
            try:
                output = tools.call(
                    name, json.loads(raw_args),
                    workspace=workspace, env=env,
                    timeout=min(python_timeout, call_remaining),
                )
                ok = True
            except Exception as error:
                output = json.dumps({"error": str(error)})
                ok = False
            trace.append({"type": "tool_result", "id": call["id"], "name": name,
                          "output": output, "ok": ok,
                          "elapsed": time.monotonic() - call_started})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})


def show_turn(case, turn):
    console.rule(f"ECG {case['case_id']} · {case['dataset']}")
    for event in turn["trace"]:
        if event["type"] == "response":
            console.print("Assistant:", style="bold")
            try:
                text = response_text(event["text"])
            except ValueError:
                text = event["text"]
            text = text.removesuffix(core.DONE_MARKER).rstrip()
            if text:
                console.print(text, markup=False)
            for call in event.get("tool_calls", ()):
                function = call["function"]
                console.print(f"Tool call: {function['name']}({function['arguments']})", markup=False)
        elif event["type"] == "result":
            console.print(f"Python output (exit {event['returncode']}):", style="bold")
            console.print(event["output"].strip() or "(no output)", markup=False)
        elif event["type"] == "tool_result":
            status = "ok" if event["ok"] else "error"
            console.print(f"Tool output ({event['name']}, {status}):", style="bold")
            console.print(event["output"].strip() or "(no output)", markup=False)
    if turn["status"] != "ok":
        console.print(f"Error: {turn['error']}", style="red", markup=False)
    console.print()


def run_case(case, factory, tools, args, query):
    row = {
        "case_id": case["case_id"],
        "npy_path": case["npy_path"],
        "dataset": case["dataset"],
        "software_statements": None,
        "physician_statements": None,
        "status": "ok",
        "turns": [],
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
                leads=args.leads,
            )
            if args.paradigm == "freeform":
                shutil.copy2(RULES_SOURCE, workspace / "marquette_12sl_rules.py")
            opening_image = core.Image("image/png", ecg_png(signal, args.leads)) if args.ecg_image else None
            leads = describe_leads(args.leads)

            if args.paradigm == "native":
                tool_env = tools.start(resources, workspace, runtime, sandbox=False)
                env = host.agent_environment(runtime, tool_env)
                backend = factory()
                resources.callback(backend.close)
                messages = [{"role": "system", "content": NATIVE_SYSTEM.format(leads=leads)}]

                def ask(prompt, images):
                    return answer_native(
                        backend, messages, tools, prompt, workspace=workspace, env=env,
                        timeout=args.turn_timeout, max_steps=args.max_steps,
                        python_timeout=args.python_timeout, images=images,
                    )
            else:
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

                def ask(prompt, images):
                    return answer(agent, events, prompt, args.turn_timeout, args.max_steps, images=images)

            prompt = (
                query
                if args.paradigm == "native"
                else instruction(tools, leads, query, paradigm=args.paradigm)
            )
            images = ()
            if opening_image is not None:
                prompt = f"{prompt}\n\n{IMAGE_PROMPT.format(leads=leads)}"
                images = (opening_image,)

            started = time.monotonic()
            result = ask(prompt, images)
            turn = {"turn": 0, **result, "elapsed": round(time.monotonic() - started, 3)}
            row["turns"].append(turn)
            if args.max_samples is not None:
                show_turn(case, turn)
            if result["status"] != "ok":
                row["status"] = "error"
    except Exception as error:
        row.update(status="error", error=str(error))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--provider", choices=("sglang", "openrouter", "huggingface"), default="sglang")
    parser.add_argument("--model", required=True)
    parser.add_argument("--sglang-url")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Output tokens per model step")
    parser.add_argument("--paradigm", choices=PARADIGMS, default="codeact")
    add_tool_arguments(parser)
    parser.set_defaults(delineator="runet", classifier="w2v")
    parser.add_argument("--ecg-image", action=argparse.BooleanOptionalAction, default=True,
                        help="Pass a plotted PNG of the selected ECG leads at turn 0 (default: True)")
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
    if args.paradigm == "native" and not args.tools:
        parser.error("--paradigm native requires at least one tool")
    if args.python_env is not None:
        args.python_env, _ = host.resolve_python_env(args.python_env)

    args.index = args.index.expanduser().resolve()
    tools = Toolbox(args)

    query = build_task_query()
    if args.paradigm != "native":
        sample_prompt = instruction(tools, describe_leads(args.leads), query, paradigm=args.paradigm)
        if args.ecg_image:
            sample_prompt = f"{sample_prompt}\n\n{IMAGE_PROMPT.format(leads=describe_leads(args.leads))}"
        if len(sample_prompt) > core.MAX_INPUT_TEXT:
            parser.error(
                f"Initial prompt ({len(sample_prompt):,} chars) exceeds eko.MAX_INPUT_TEXT ({core.MAX_INPUT_TEXT:,})"
            )

    settings = {key: value for key, value in vars(args).items() if key not in ("config", "output")}
    prompt_template = (
        NATIVE_SYSTEM
        if args.paradigm == "native"
        else instruction(tools, "{leads}", "{query}", paradigm=args.paradigm)
    )
    settings.update(
        benchmark="marquette-12sl",
        temperature=0.0,
        instruction=prompt_template,
        task_prompt=TASK_PROMPT,
    )
    if args.paradigm == "native":
        settings["tool_schemas"] = tools.schemas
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
    turn_counts = Counter()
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
            turns = record["turns"]
            turn_counts.update(turn["status"] for turn in turns)
            if status == "error":
                error = next((turn["error"] for turn in turns if turn.get("error")),
                             record.get("error", "Unknown error"))
                status += f": {error}"
            if detailed or record["status"] == "error":
                console.print(f"ECG {key}: {status}", markup=False)

    report = {
        "cases_expected": len(cases),
        "completed": completed,
        "failed": failed,
        "skipped_complete": skipped,
        "turns_completed": turn_counts["ok"],
        "turns_failed": turn_counts["error"],
    }
    path = args.output.with_suffix(".summary.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    console.print(f"ECGs: {completed} completed, {failed} failed, {skipped} skipped (already complete).")
    console.print(f"Summary: {path}", markup=False)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
