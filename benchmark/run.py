"""Run ECG-MTD dialogues through Eko."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import queue
import tempfile
import time

import eko as core
import host
import providers
from providers.chat import chat_message
from toolbox.leads import describe_leads
from toolbox.registry import DEFAULT_TOOLS, Toolbox, add_arguments as add_tool_arguments
from rich.console import Console
from rich.progress import track

from .ecg_qa import data as ecg_qa
from .config import parse_args, save_settings
from .data import append, iter_rows, load_cases, prepare_ecg, response_text
from .plot import ecg_png

console = Console(highlight=False)
PARADIGMS = ("codeact", "native", "freeform")
BENCHMARKS = ("ecg-mtd", "ecg-qa")

# Recorded only for ECG-QA runs, so existing ECG-MTD outputs keep their settings.
ECG_QA_SETTINGS = ("benchmark", "wording", "question_types", "questions", "normal_ranges")
INSTRUCTION = """You are a world-renowned cardiac electrophysiologist. Respond directly to the user's latest question. Keep the answers concise. Interpret findings when relevant.
ECG: record.mat with {leads}.
The file contains waveforms, not findings. {tool_instruction}

{tool_prompts}

End each completed user answer with <done/>.

User: {query}"""
FREEFORM_GUIDANCE = (
    "No prebuilt ECG tools are available. Write and run Python code to load and analyze "
    "record.mat before making new claims about this ECG, and print your results before answering. "
    "Reuse prior results for follow-ups. General questions and farewells do not require code. "
    "If a question cannot be answered from the waveform alone, state the limitation."
)
RECORD_FORMAT = (
    "record.mat (load with scipy.io.loadmat): 'feats' has shape (12, samples) in mV "
    "in standard lead order (I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6; "
    "unselected leads are zeroed), 'curr_sample_rate' is the sampling rate in Hz, "
    "and 'measurement_lead' is the default measurement lead."
)
NATIVE_SYSTEM = """You are a world-renowned cardiac electrophysiologist. Respond directly to the user's latest question. Keep the answers concise. Interpret findings when relevant.
ECG: record.mat with {leads}.
The file contains waveforms, not findings. Call the appropriate available tool before making new claims about this ECG. Reuse prior tool results for follow-ups. General questions and farewells do not require tools. If the available tools cannot answer a question, state the limitation."""
IMAGE_PROMPT = "Here is the ECG plotted with {leads}."


def instruction(tools, leads, query, *, paradigm="codeact"):
    if paradigm == "freeform":
        return INSTRUCTION.format(leads=leads, query=query,
                                  tool_instruction=FREEFORM_GUIDANCE,
                                  tool_prompts=RECORD_FORMAT)
    guidance = ("Run the appropriate available tool before making new claims about this ECG. "
                "Execute tools with Python and print their results before answering. "
                "Reuse prior tool results for follow-ups. General questions and farewells do not require tools. "
                "If the available tools cannot answer a question, state the limitation."
                if tools.prompt else "No ECG tools are available. State when ECG findings cannot be determined.")
    return INSTRUCTION.format(leads=leads, query=query, tool_instruction=guidance,
                              tool_prompts=tools.prompt)


def answer(agent, events, prompt, timeout, max_steps, *, images=()):
    """Collect one answer and its execution trace."""
    agent.send(prompt, images=images)
    deadline = time.monotonic() + timeout
    trace = []
    evidence = []
    final = ""
    steps = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {"status": "error", "error": f"User turn exceeded {timeout:g} seconds",
                    "trace": trace}
        try:
            event = events.get(timeout=min(remaining, .2))
        except queue.Empty:
            if agent.proc.poll() is not None:
                return {"status": "error", "error": "Agent exited before completing the user turn",
                        "trace": trace}
            continue
        if event.type in ("delta", "context"):
            continue
        trace.append(core.encode_event(event))
        if event.type == "error":
            return {"status": "error", "error": str(event.value), "trace": trace}
        elif event.type == "input":
            text = core.message_text(event.value)
            if text.startswith("[python exit=0]"):
                evidence.append(text)
        elif event.type == "response":
            steps += 1
            text, code = event.value
            text = response_text(text)
            if code is None and text.endswith(core.DONE_MARKER):
                final = text.removesuffix(core.DONE_MARKER).rstrip()
            elif steps >= max_steps:
                return {"status": "error", "error": f"Reached {max_steps} model steps",
                        "trace": trace}
        elif event.type == "state" and event.value == "idle" and steps:
            if not final:
                return {"status": "error", "error": "No completed answer", "trace": trace}
            return {"status": "ok", "response": final, "evidence": evidence,
                    "steps": steps, "trace": trace}


def answer_native(backend, messages, tools, prompt, *, workspace, env,
                  timeout, max_steps, python_timeout, images=()):
    """Collect one answer using native JSON function calling."""
    deadline = time.monotonic() + timeout
    messages.append(chat_message(core.Message("user", (core.Text(prompt), *images))))
    trace = []
    evidence = []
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
            return {"status": "ok", "response": final, "evidence": evidence,
                    "steps": steps, "trace": trace}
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
            if ok:
                evidence.append(f"[{name}]\n{output}")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})


def show_turn(case, turn):
    console.rule(f"ECG {case['case_id']} · Turn {turn['turn'] + 1}/{len(case['user_turns'])}")
    console.print("User:", style="bold")
    console.print(turn["query"], markup=False)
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
                console.print(f"Tool call: {function['name']}({function['arguments']})",
                              markup=False)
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


def load_benchmark(args):
    if args.benchmark == "ecg-mtd":
        return load_cases(args.dataset, args.split, args.max_samples)
    # Native tool calling has no done marker.
    end_marker = "" if args.paradigm == "native" else core.DONE_MARKER
    return ecg_qa.load_cases(
        args.dataset, args.split, wording=args.wording, question_types=args.question_types,
        questions=args.questions, normal_ranges=args.normal_ranges, end_marker=end_marker,
        max_samples=args.max_samples)


def run_case(case, ecg_dir, factory, tools, args):
    record = {"case_id": case["case_id"], "ecg_file": case["ecg_file"],
              "status": "ok", "turns": []}
    try:
        # References and result files are outside the agent workspace.
        with tempfile.TemporaryDirectory(prefix="eko-bench-", dir="/tmp") as directory, ExitStack() as resources:
            directory = Path(directory)
            workspace, runtime = directory / "workspace", directory / "runtime"
            workspace.mkdir()
            runtime.mkdir()
            signal = prepare_ecg(ecg_dir, case["ecg_file"], workspace / "record.mat", leads=args.leads)
            opening_image = (core.Image("image/png", ecg_png(signal, args.leads))
                             if args.ecg_image else None)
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
                        python_timeout=args.python_timeout, images=images)
            else:
                sandbox = args.execution == "sandbox"
                tool_env = tools.start(resources, workspace, runtime, sandbox=sandbox)
                server = host.ModelServer(runtime / "model.sock", factory)
                server.start()
                resources.callback(server.close)
                environment = host.agent_environment(runtime, tool_env, python_env=args.python_env)
                agent = host.AgentProcess(host.agent_command(
                    workspace, runtime, sandbox=sandbox, feral=False, name="Eko",
                    python_timeout=args.python_timeout, tool_env=tool_env,
                    python_env=args.python_env),
                    env={} if sandbox else environment)
                resources.callback(agent.stop)
                events = queue.Queue()
                agent.observer = events.put
                agent.wait_ready()
                def ask(prompt, images):
                    return answer(agent, events, prompt, args.turn_timeout,
                                  args.max_steps, images=images)

            for index, query in enumerate(case["user_turns"]):
                prompt = (query if args.paradigm == "native"
                          else instruction(tools, leads, query, paradigm=args.paradigm))
                images = ()
                if index == 0 and opening_image is not None:
                    prompt = f"{prompt}\n\n{IMAGE_PROMPT.format(leads=leads)}"
                    images = (opening_image,)
                started = time.monotonic()
                result = ask(prompt, images)
                turn = {"turn": index, "query": query, **result,
                        "elapsed": round(time.monotonic() - started, 3)}
                record["turns"].append(turn)
                if args.max_samples is not None:
                    show_turn(case, turn)
                if result["status"] != "ok":
                    record["status"] = "error"
                    break
    except Exception as error:
        record.update(status="error", error=str(error))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ecg-dir", required=True, type=Path,
                        help="ECG-Agent's preprocessed MAT directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--provider", choices=("sglang", "openrouter", "huggingface"), default="sglang")
    parser.add_argument("--model", required=True)
    parser.add_argument("--sglang-url")
    parser.add_argument("--max-tokens", type=int, default=4096,
                        help="Output tokens per model step (ECG-Agent default: 512)")
    parser.add_argument("--benchmark", choices=BENCHMARKS, default=BENCHMARKS[0],
                        help="ecg-mtd dialogues (default), or ecg-qa questions with --dataset "
                             "set to an ecg-qa checkout")
    ecg_qa.add_arguments(parser)
    parser.add_argument("--normal-ranges", action=argparse.BooleanOptionalAction, default=False,
                        help="Add ECG-QA's normal ranges to its numeric questions")
    parser.add_argument("--paradigm", choices=PARADIGMS, default="codeact",
                        help="Agent paradigm: codeact (Python + toolbox), native (JSON tool calling), "
                             "or freeform (Python without ECG toolbox)")
    add_tool_arguments(parser)
    parser.add_argument("--ecg-image", action=argparse.BooleanOptionalAction, default=False,
                        help="Pass a plotted PNG of the selected ECG leads to the agent at turn 0")
    parser.add_argument("--execution", choices=("sandbox", "local"), default="sandbox")
    parser.add_argument("--python-env", type=Path,
                        help="Python virtualenv for agent code execution (e.g. pure numpy/scipy env)")
    parser.add_argument("--turn-timeout", type=float, default=300,
                        help="Seconds per user turn, including all actions")
    parser.add_argument("--max-steps", type=int, default=20,
                        help="Model responses allowed per user turn")
    parser.add_argument("--python-timeout", type=float, default=core.PYTHON_TIMEOUT)
    args = parse_args(parser, "run")
    if not isinstance(args.ecg_image, bool):
        parser.error("--ecg-image must be a boolean")
    if args.turn_timeout <= 0 or args.python_timeout <= 0 or args.max_steps <= 0:
        parser.error("--turn-timeout, --python-timeout, and --max-steps must be positive")
    if args.paradigm == "freeform":
        if args.tools:
            parser.error("--paradigm freeform cannot be used with ECG --tools")
        args.tools = []
    elif args.tools is None:
        args.tools = list(DEFAULT_TOOLS)
    if args.paradigm == "native":
        if not args.tools:
            parser.error("--paradigm native requires at least one tool")
        if args.provider == "huggingface":
            parser.error("--paradigm native requires --provider sglang or openrouter")
        if args.python_env is not None:
            parser.error("--python-env is not used with --paradigm native")
    if args.python_env is not None:
        try:
            args.python_env, _ = host.resolve_python_env(args.python_env)
        except ValueError as error:
            parser.error(str(error))
    args.ecg_dir = args.ecg_dir.expanduser().resolve()
    try:
        tools = Toolbox(args)
    except ValueError as error:
        parser.error(str(error))
    settings = {key: value for key, value in vars(args).items() if key not in ("config", "output")}
    if args.benchmark != "ecg-qa":
        for key in ECG_QA_SETTINGS:
            del settings[key]
    prompt_template = (NATIVE_SYSTEM if args.paradigm == "native"
                       else instruction(tools, "{leads}", "{query}", paradigm=args.paradigm))
    settings.update(history="generated", temperature=0.0, instruction=prompt_template)
    if args.paradigm == "native":
        settings["tool_schemas"] = tools.schemas
    if args.ecg_image:
        settings["image_prompt"] = IMAGE_PROMPT
    save_settings(args.output, settings)
    try:
        cases = load_benchmark(args)
    except ValueError as error:
        parser.error(str(error))
    previous = {row["case_id"]: row.get("status") for row in iter_rows(args.output, missing_ok=True)}
    factory = providers.factory(args.provider, args.model, args.max_tokens, sglang_url=args.sglang_url)
    completed = failed = skipped = 0
    turn_counts = Counter()
    unattempted = 0
    detailed = args.max_samples is not None
    with args.output.open("a") as stream:
        for case in track(cases, description="Generating dialogues", console=console, disable=detailed):
            key = case["case_id"]
            if previous.get(key) == "ok":
                skipped += 1
                if detailed:
                    console.print(f"ECG {key}: skipped (already complete)", markup=False)
                continue
            record = run_case(case, args.ecg_dir, factory, tools, args)
            append(stream, record)
            status = record["status"]
            previous[key] = status
            completed += status == "ok"
            failed += status != "ok"
            turns = record["turns"]
            turn_counts.update(turn["status"] for turn in turns)
            unattempted += len(case["user_turns"]) - len(turns)
            if status == "error":
                error = next((turn["error"] for turn in turns if turn.get("error")),
                             record.get("error", "Unknown error"))
                status += f": {error}"
            if detailed or record["status"] == "error":
                console.print(f"ECG {key}: {status}", markup=False)
    report = {"dialogues_expected": len(cases), "completed": completed, "failed": failed,
              "skipped_complete": skipped, "turns_completed": turn_counts["ok"],
              "turns_failed": turn_counts["error"], "turns_unattempted": unattempted}
    path = args.output.with_suffix(".summary.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    console.print(f"Dialogues: {completed} completed, {failed} failed, {skipped} skipped (already complete).")
    console.print(f"Turns this run: {turn_counts['ok']} completed, {turn_counts['error']} failed, "
                  f"{unattempted} not attempted.")
    console.print(f"Summary: {path}", markup=False)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
