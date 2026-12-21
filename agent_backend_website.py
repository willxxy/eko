"""Run from the Eko repo in its existing Python environment."""

import argparse
import ast
import atexit
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
import http.client
import json
from io import BytesIO
import os
from pathlib import Path
import queue
import re
import shutil
from tempfile import TemporaryDirectory
import threading
import time
import urllib.request

import numpy as np
from PIL import Image, ImageOps
from scipy.io import savemat

import eko
import host
from providers.chat import ChatCompletions, chat_message
from website_server import DEFAULT_PORTS, LEADS, parse_file, read_ecg, read_ecg_reports, serve
from toolbox.registry import TOOLS as REGISTRY_TOOLS, Toolbox

Image.MAX_IMAGE_PIXELS = None

PROMPT = """Answer the user's request directly and accurately.
You may answer directly or write and run Python code when helpful.
Print and verify computed results before drawing conclusions, and state clearly
when something cannot be determined from the available data."""

MAX_STEPS = 20
AGENT_TOOLS = ("delineation", "classification")
CHAT_MAX_TOKENS = 8192
MARQUETTE_MAX_TOKENS = 8192
MARQUETTE_FN_META = {
    "check_rhythm_12sl": ("rhythm", "ge_rule", "Rhythm"),
    "check_conduction_axis_12sl": ("conduction", "ge_rule", "Conduction & Axis"),
    "check_hypertrophy_12sl": ("hypertrophy", "ge_rule", "Hypertrophy"),
    "check_infarction_repol_12sl": ("infarction_repol", "ge_rule", "Infarction & Repol"),
    "measure_12sl": ("measure", "inspect", "Measure 12SL"),
    "lookup_12sl_rules": ("rules", "inspect", "Lookup 12SL Rules"),
    "validate_12sl_statements": ("validate", "validate", "Validate Statements"),
}
_CUSTOM_PY_RE = re.compile(r"\b(?:loadmat|scipy|numpy|np\.|PIL|Image|plot\.png|welch|butter|find_peaks)\b")
_STATEMENTS_RE = re.compile(r"<statements>(.*?)</statements>", re.DOTALL | re.IGNORECASE)


def _to_rgb(image):
    if getattr(image, "n_frames", 1) > 1:
        image.seek(0)
    image = ImageOps.exif_transpose(image)
    if image.mode in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
        arr = np.asarray(image, dtype=np.float32)
        low, high = float(np.nanmin(arr)), float(np.nanmax(arr))
        scaled = np.zeros_like(arr, dtype=np.uint8) if not np.isfinite(low) or high <= low else (
            np.clip((arr - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)
        )
        return Image.fromarray(scaled).convert("RGB")
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    return image.convert("RGB")


def rgb_plot(raw):
    try:
        with Image.open(BytesIO(raw)) as image:
            rgb = _to_rgb(image)
    except OSError as error:
        raise ValueError("Could not read image file.") from error

    png_buffer = BytesIO()
    rgb.save(png_buffer, format="PNG")
    png = png_buffer.getvalue()
    if len(png) <= eko.MAX_IMAGE:
        return png, eko.Image("image/png", png)

    for quality in (92, 85):
        jpg_buffer = BytesIO()
        rgb.save(jpg_buffer, format="JPEG", quality=quality, optimize=True)
        jpg = jpg_buffer.getvalue()
        if len(jpg) <= eko.MAX_IMAGE:
            return png, eko.Image("image/jpeg", jpg)

    resized = rgb
    while True:
        width = max(1, int(resized.width * 0.75))
        height = max(1, int(resized.height * 0.75))
        resized = resized.resize((width, height), Image.Resampling.LANCZOS)
        jpg_buffer = BytesIO()
        resized.save(jpg_buffer, format="JPEG", quality=85, optimize=True)
        jpg = jpg_buffer.getvalue()
        if len(jpg) <= eko.MAX_IMAGE or (width == 1 and height == 1):
            return png, eko.Image("image/jpeg", jpg)


def attach_file(workspace, attachment, counts, toolbox):
    if attachment is None:
        return "", ()
    kind, raw = attachment
    n = counts[kind] + 1
    if kind == "xml":
        name = "record.mat" if n == 1 else f"record_{n}.mat"
        signal = read_ecg(raw, 500)
        savemat(workspace / name, {
            "feats": signal,
            "curr_sample_rate": 500,
            "channel_names": LEADS,
            "measurement_lead": "II",
        })
        counts[kind] = n
        note = (
            f"Attached ECG signal: {name} (load with scipy.io.loadmat). "
            "'feats' has shape (12, samples) in mV in PTB-XL / standard 12-lead order "
            f"({', '.join(LEADS)}), 'curr_sample_rate' is 500 Hz, 'channel_names' lists "
            "the lead names, and 'measurement_lead' is 'II'."
        )
        if n == 1 and toolbox.prompt:
            note += (
                "\n\nAvailable prebuilt ECG tools (examples use record.mat; "
                "substitute the attached filename, or write your own Python):\n\n"
                + toolbox.prompt
            )
        return note, ()
    if kind == "image":
        name = "plot.png" if n == 1 else f"plot_{n}.png"
        png, inline = rgb_plot(raw)
        (workspace / name).write_bytes(png)
        counts[kind] = n
        note = (
            f"Attached image: {name} (RGB). First examine the image to determine "
            "whether it is an ECG. If it is an ECG, analyze it according to the "
            "user's query; otherwise respond appropriately to the image and query. "
            "You can inspect the image directly and/or write Python code (for example "
            f"with PIL, NumPy, or SciPy) to crop, zoom, measure, or analyze {name}."
        )
        return note, (inline,)
    raise ValueError("Unsupported file type.")


def _answer(agent, events, prompt, *, images, timeout):
    """Wait for the agent to finish the current turn before accepting another."""
    agent.send(prompt, images=images)
    deadline = time.monotonic() + timeout
    steps = 0
    reply = ""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"User turn exceeded {timeout:g} seconds")
        try:
            event = events.get(timeout=min(remaining, .2))
        except queue.Empty:
            if agent.proc.poll() is not None:
                raise RuntimeError("Agent exited before completing the user turn")
            continue

        if event.type == "error":
            if str(event.value) == "Interrupted":
                raise InterruptedError("Interrupted")
            raise RuntimeError(str(event.value))
        if event.type == "state" and event.value == "idle" and steps:
            if not reply:
                raise RuntimeError("No completed answer")
            return reply
        if event.type == "result":
            reply = ""
        if event.type != "response":
            continue

        steps += 1
        text, code = event.value
        try:
            text = eko.response_body(text)
        except ValueError as error:
            raise RuntimeError(str(error)) from error
        if code is None and not any(eko.opening_fence(line) for line in text.splitlines()):
            # A standalone completion marker can follow the last prose answer.
            reply = text.removesuffix(eko.DONE_MARKER).strip() or reply
            if text.endswith(eko.DONE_MARKER):
                continue
        if steps >= MAX_STEPS:
            raise RuntimeError(f"Reached {MAX_STEPS} model steps")


def _query_max_context(sglang_url, model, api_key=None):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    for path in ("/v1/models", "/get_server_info"):
        try:
            req = urllib.request.Request(sglang_url.rstrip("/") + path, headers=headers)
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read())
            if isinstance(data.get("data"), list):
                items = data["data"]
                data = next((m for m in items if m.get("id") == model), items[0] if items else {})
            for key in ("max_model_len", "context_length", "max_context_len"):
                if isinstance(data.get(key), int) and data[key] > 0:
                    return data[key]
        except Exception:
            pass
    return None


class _TrackedChat(ChatCompletions):
    def __init__(self, endpoint, model, api_key, max_tokens, stats, emit_ref=None):
        super().__init__("SGLang", endpoint, model, api_key, max_tokens)
        self.stats = stats
        self.emit_ref = emit_ref

    def generate(self, system, messages, on_text):
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *map(chat_message, messages)],
            "max_tokens": self.max_tokens,
            "temperature": 0.6,
            "top_p": 0.95,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        connect = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        conn = connect(self.url.hostname, self.url.port, timeout=300)
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})}
        parts, prompt_toks, comp_toks, total_toks, finish = [], 0, 0, 0, None
        saw_reasoning = False
        t0 = time.monotonic()
        try:
            conn.connect()
            self.socket = conn.sock
            if self.interrupted.is_set():
                raise InterruptedError
            conn.request("POST", self.url.path, json.dumps(payload).encode(), headers)
            with conn.getresponse() as resp:
                if resp.status != 200:
                    raise RuntimeError(f"SGLang HTTP {resp.status}: {resp.read().decode(errors='replace')}")
                for line in resp:
                    if self.interrupted.is_set():
                        raise InterruptedError
                    if not line.startswith(b"data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == b"[DONE]":
                        break
                    event = json.loads(raw)
                    if event.get("error"):
                        raise RuntimeError(f"SGLang: {event['error']}")
                    if usage := event.get("usage"):
                        prompt_toks = int(usage.get("prompt_tokens") or prompt_toks)
                        comp_toks = int(usage.get("completion_tokens") or comp_toks)
                        total_toks = int(usage.get("total_tokens") or total_toks)
                    for choice in event.get("choices", []):
                        finish = choice.get("finish_reason") or finish
                        delta = choice.get("delta") or {}
                        emit = self.emit_ref[0] if self.emit_ref else None
                        if reasoning := (delta.get("reasoning_content") or delta.get("reasoning")):
                            saw_reasoning = True
                            if emit:
                                emit({"type": "delta", "text": reasoning})
                        if text := delta.get("content"):
                            if saw_reasoning and emit:
                                emit({"type": "delta", "text": "\n\n"})
                                saw_reasoning = False
                            parts.append(text)
                            on_text(text)
                else:
                    raise RuntimeError("SGLang stream ended before [DONE]")
        except Exception:
            if self.interrupted.is_set():
                raise InterruptedError from None
            raise
        finally:
            self.socket = None
            conn.close()
        if finish != "stop":
            raise RuntimeError(f"SGLang completion ended with {finish!r}")
        used = total_toks or (prompt_toks + comp_toks)
        if used:
            self.stats["tokens"] += used
            self.stats["context_tokens"] = used
        self.stats["gen_tokens"] += comp_toks
        self.stats["gen_time"] += time.monotonic() - t0
        if (emit := self.emit_ref[0] if self.emit_ref else None) and (used or comp_toks):
            gen_toks, gen_time = self.stats["gen_tokens"], self.stats["gen_time"]
            emit({
                "type": "usage",
                "tokens": self.stats["tokens"],
                "tokens_per_sec": round(gen_toks / gen_time, 1) if gen_toks > 0 and gen_time > 0 else None,
            })
        return "".join(parts), used


def _literal(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def _called_tools(code):
    """Return concise list of Marquette 12SL tools invoked in a CodeAct step."""
    calls, seen = [], set()
    try:
        nodes = sorted(
            (n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call)),
            key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)),
        )
    except SyntaxError:
        nodes = []
        for fn, (stage, kind, label) in MARQUETTE_FN_META.items():
            if re.search(rf"\b{fn}\s*\(", code):
                calls.append({"stage": stage, "kind": kind, "label": label, "detail": ""})

    for node in nodes:
        fn = node.func.id if isinstance(node.func, ast.Name) else (
            node.func.attr if isinstance(node.func, ast.Attribute) else None
        )
        if fn not in MARQUETTE_FN_META:
            continue
        stage, kind, label = MARQUETTE_FN_META[fn]
        kwargs = {kw.arg: _literal(kw.value) for kw in node.keywords if kw.arg}
        detail = ""
        if fn == "measure_12sl":
            leads = kwargs.get("leads") if "leads" in kwargs else (_literal(node.args[1]) if len(node.args) >= 2 else None)
            detail = ", ".join(str(x) for x in leads) if isinstance(leads, (list, tuple)) else "all 12 leads"
        elif fn == "lookup_12sl_rules":
            detail = ", ".join(str(kwargs[k]) for k in ("section", "query", "rule_ids") if kwargs.get(k))
        if (fn, detail) not in seen:
            seen.add((fn, detail))
            calls.append({"stage": stage, "kind": kind, "label": label, "detail": detail})

    if _CUSTOM_PY_RE.search(code) or not calls:
        calls.append({"stage": "custom", "kind": "inspect", "label": "Waveform analysis", "detail": ""})
    return calls


def _extract_raw_statements(text):
    cleaned = text.rstrip().removesuffix(eko.DONE_MARKER).strip()
    matches = _STATEMENTS_RE.findall(cleaned)
    block = matches[-1] if matches else cleaned
    return [line.strip() for line in block.splitlines() if line.strip()]


def _build_marquette_toolbox(chat_toolbox):
    """Build the codeact_rules_only_runet Toolbox reusing the loaded R-U-Net."""
    from benchmarks.marquette_12sl.run import DEFAULT_MARQUETTE_TOOLS
    from toolbox.neural_networks.delineation.tool import TOOL as delineation_tool

    delin_state = next(state for tool, state in chat_toolbox._tools if tool is delineation_tool)
    selected = [REGISTRY_TOOLS[name] for name in DEFAULT_MARQUETTE_TOOLS]
    tb = Toolbox.__new__(Toolbox)
    tb.delineator = tb.marquette_delineator = "runet"
    tb.leads = chat_toolbox.leads
    tb.measuring, tb.marquette_measuring = False, True
    tb._tools = [*((tool, None) for tool in selected), (delineation_tool, delin_state)]
    tb.prompt = "\n\n".join(tool.prompt_for(leads=tb.leads) for tool in selected)
    tb.schemas = [tool.schema_for(leads=tb.leads) for tool in selected]
    tb._dispatch = {tool.function: tool for tool in selected}
    return tb, delin_state


def _run_ge_baseline(record_path, delin_state, workspace, runtime):
    """Run the 4 deterministic GE 12SL rule checkers + validator with R-U-Net."""
    from toolbox.marquette_12sl import checks as mc, dsp as md
    from toolbox.neural_networks.service import ModelServer as ToolModelServer

    sock = runtime / "host_delineator.sock"
    service = ToolModelServer(sock, delin_state, workspace, sandbox=False)
    service.start()
    prev = (os.environ.get(md.DELINEATOR_SOCKET_ENV), os.environ.get(md.MARQUETTE_DELINEATOR_ENV))
    try:
        os.environ[md.DELINEATOR_SOCKET_ENV] = str(sock)
        os.environ[md.MARQUETTE_DELINEATOR_ENV] = "runet"
        analysis = md.analyze_ecg_12sl(str(record_path))
        rhythm = mc._eval_rhythm(analysis)
        cond = mc._eval_conduction_axis(analysis, rhythm)
        hyp = mc._eval_hypertrophy(analysis, cond)
        inf = mc._eval_infarction_repol(analysis, rhythm, cond, hyp)
        combined = [
            *rhythm["candidate_statements"],
            *cond["candidate_statements"],
            *hyp["candidate_statements"],
            *inf["candidate_statements"],
        ]
        val = mc.validate_12sl_statements(combined)
        return {
            "stages": [
                {"id": "rhythm", "label": "Rhythm", "statements": list(rhythm["candidate_statements"])},
                {"id": "conduction", "label": "Conduction & Axis", "statements": list(cond["candidate_statements"])},
                {"id": "hypertrophy", "label": "Hypertrophy", "statements": list(hyp["candidate_statements"])},
                {"id": "infarction_repol", "label": "Infarction & Repol", "statements": list(inf["candidate_statements"])},
            ],
            "statements": val["final_statements"] or [*combined, val["overall_classification"]],
            "classification": val["overall_classification"],
        }
    finally:
        for key, val in zip((md.DELINEATOR_SOCKET_ENV, md.MARQUETTE_DELINEATOR_ENV), prev):
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        if hasattr(md, "_analyze_cached"):
            md._analyze_cached.cache_clear()
        service.close()
        with suppress(OSError):
            sock.unlink()


def _clean_xml_statements(lines):
    """Strip serial-comparison sections and non-diagnostic MUSE banners."""
    from benchmarks.marquette_12sl.data import _SERIAL_SECTION_PREFIXES, _is_ignored

    out = []
    for line in lines:
        cf = line.strip().casefold()
        if not cf or cf == ".":
            continue
        if cf.startswith(_SERIAL_SECTION_PREFIXES):
            break
        if not _is_ignored(cf):
            out.append(line.strip())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("AGENT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("AGENT_PORT", DEFAULT_PORTS["agent"])))
    parser.add_argument("--sglang-url", default=os.getenv("SGLANG_URL", "http://127.0.0.1:30001"))
    parser.add_argument("--model", default=os.getenv("EKO_AGENT_MODEL", "Qwen/Qwen3.8-27B"))
    parser.add_argument("--max-context-length", type=int, default=int(os.getenv("AGENT_MAX_CONTEXT", "0")) or None)
    parser.add_argument("--classifier-checkpoint", type=Path, help="W2V classifier checkpoint")
    parser.add_argument("--classifier-device")
    parser.add_argument("--delineator-checkpoint", type=Path, help="R-U-Net delineator checkpoint")
    parser.add_argument("--delineator-device")
    parser.set_defaults(tools=list(AGENT_TOOLS), classifier="w2v", delineator="runet")
    args = parser.parse_args()
    if not args.delineator_checkpoint:
        parser.error("Provide --delineator-checkpoint (R-U-Net).")
    if not args.classifier_checkpoint:
        args.tools = ["delineation"]
    if not shutil.which("bwrap"):
        parser.error("Eko's Python sandbox requires Bubblewrap (bwrap).")

    toolbox = Toolbox(args)
    marquette_toolbox, delin_state = _build_marquette_toolbox(toolbox)
    endpoint = f"{args.sglang_url.rstrip('/')}/v1/chat/completions"
    api_key = os.environ.get("SGLANG_API_KEY")
    lock = threading.Lock()
    state = {"session": None, "marquette_agent": None, "max_tokens": args.max_context_length}
    # Keep bwrap's parent thread alive across HTTP requests (Linux PR_SET_PDEATHSIG).
    spawner = ThreadPoolExecutor(max_workers=1)

    def max_tokens():
        if state["max_tokens"] is None:
            state["max_tokens"] = _query_max_context(args.sglang_url, args.model, api_key)
        return state["max_tokens"]

    def close_session():
        if session := state["session"]:
            state["session"] = None
            session["resources"].close()

    def info():
        session = state["session"]
        return {"tokens": session["stats"]["tokens"] if session else 0, "max_tokens": max_tokens()}

    def reset():
        if session := state["session"]:
            if session["agent"].proc.poll() is None:
                with suppress(OSError):
                    session["agent"].interrupt()
        with lock:
            close_session()

    def marquette_reset():
        if agent := state["marquette_agent"]:
            if agent.proc.poll() is None:
                with suppress(OSError):
                    agent.interrupt()

    def marquette_info():
        return {"ready": True, "config": "codeact_rules_only_runet", "max_tokens": max_tokens()}

    def start_session(seed, seed_files, *, prior_tokens=0):
        resources = ExitStack()
        try:
            directory = resources.enter_context(TemporaryDirectory(dir="/tmp"))
            workspace, runtime = Path(directory) / "workspace", Path(directory) / "runtime"
            workspace.mkdir()
            runtime.mkdir()
            counts = {"xml": 0, "image": 0}
            seeded = []
            for message, attachment in zip(seed, seed_files, strict=True):
                if message["role"] == "user":
                    note, images = attach_file(workspace, attachment, counts, toolbox)
                    text = f"{note}\n\n{message['content']}" if note else message["content"]
                    seeded.append(("user", (eko.Text(text), *images)))
                else:
                    seeded.append(("assistant", (eko.Text(message["content"] + "\n" + eko.DONE_MARKER),)))
            tool_env = toolbox.start(resources, workspace, runtime, sandbox=True)
            stats = {"tokens": prior_tokens, "context_tokens": 0, "gen_tokens": 0, "gen_time": 0.0}
            emit_ref = [None]

            def new_conversation():
                backend = _TrackedChat(endpoint, args.model, api_key, CHAT_MAX_TOKENS, stats, emit_ref=emit_ref)
                for role, parts in seeded:
                    if role == "user":
                        backend.messages.append(eko.user_message((eko.Input(eko.TERMINAL, parts),)))
                    else:
                        backend.messages.append(eko.Message("assistant", parts))
                return backend

            instructions = f"{PROMPT}\n\nEnd each completed user answer with {eko.DONE_MARKER}."
            server = host.ModelServer(runtime / "model.sock", new_conversation, instructions)
            server.start()
            resources.callback(server.close)
            command = host.agent_command(
                workspace, runtime, sandbox=True, feral=False, name=eko.NAME,
                max_steps=MAX_STEPS, tool_env=tool_env,
            )
            agent = spawner.submit(host.AgentProcess, command, env={}).result()

            def stop_agent():
                try:
                    agent.stop()
                except OSError:
                    for stream in (agent.proc.stdin, agent.proc.stdout, agent.proc.stderr):
                        if stream is not None and not stream.closed:
                            with suppress(OSError):
                                stream.close()

            resources.callback(stop_agent)
            events = queue.Queue()

            def observe(event):
                if emit := emit_ref[0]:
                    if event.type == "delta":
                        emit({"type": "delta", "text": str(event.value)})
                    elif event.type == "result":
                        emit({"type": "result", "output": event.value.output, "returncode": event.value.returncode})
                    elif event.type == "state" and event.value in ("thinking", "running Python"):
                        emit({"type": "status", "text": "Running Python…" if event.value == "running Python" else "Thinking…"})
                events.put(event)

            agent.observer = observe
            agent.wait_ready()
            return {
                "resources": resources,
                "agent": agent,
                "events": events,
                "workspace": workspace,
                "counts": counts,
                "stats": stats,
                "emit": emit_ref,
                "visible": list(seed),
                "files": list(seed_files),
            }
        except Exception:
            resources.close()
            raise

    def chat(messages, files, emit=None):
        with lock:
            session = state["session"]
            same_history = (
                session is not None
                and len(messages) > 1
                and session["visible"] == messages[:-1]
                and session["files"] == files[:-1]
            )
            if not (same_history and session["agent"].proc.poll() is None):
                prior_tokens = session["stats"]["tokens"] if same_history else 0
                close_session()
                session = state["session"] = start_session(
                    messages[:-1], files[:-1], prior_tokens=prior_tokens,
                )
            limit = max_tokens()
            if limit and session["stats"]["context_tokens"] >= limit:
                raise ValueError("Token limit reached. Restart the conversation to continue.")
            note, images = attach_file(session["workspace"], files[-1], session["counts"], toolbox)
            prompt = f"{note}\n\n{messages[-1]['content']}" if note else messages[-1]["content"]
            session["stats"]["gen_tokens"] = 0
            session["stats"]["gen_time"] = 0.0
            session["emit"][0] = emit
            try:
                reply = _answer(session["agent"], session["events"], prompt,
                                images=images, timeout=300)
            except Exception:
                close_session()
                raise
            finally:
                session["emit"][0] = None
            session["visible"] = [*messages, {"role": "assistant", "content": reply}]
            session["files"] = [*files, None]
            gen_toks, gen_time = session["stats"]["gen_tokens"], session["stats"]["gen_time"]
            return {
                "answer": reply,
                "tokens": session["stats"]["tokens"],
                "max_tokens": max_tokens(),
                "tokens_per_sec": round(gen_toks / gen_time, 1) if gen_toks > 0 and gen_time > 0 else None,
            }

    def marquette(body, emit=None):
        if not isinstance(body, dict) or set(body) - {"file"}:
            raise ValueError("Send a JSON object with a single ECG XML file.")
        attachment = parse_file(body.get("file"))
        if attachment is None or attachment[0] != "xml":
            raise ValueError("Online Marquette mode only accepts 12-lead GE MUSE XML files.")
        signal = read_ecg(attachment[1], 500, target_length=5000)
        raw_sw, raw_gt = read_ecg_reports(attachment[1])
        software_stmts = _clean_xml_statements(raw_sw)
        ground_truth_stmts = _clean_xml_statements(raw_gt)

        from benchmarks.marquette_12sl.data import parse_response as parse_marquette_response
        from benchmarks.marquette_12sl.prompts import build_task_query
        from benchmarks.marquette_12sl.run import IMAGE_PROMPT, instruction as marquette_instruction
        from benchmarks.plot import ecg_png

        with lock, ExitStack() as resources:
            directory = Path(resources.enter_context(TemporaryDirectory(prefix="eko-12sl-", dir="/tmp")))
            workspace, runtime = directory / "workspace", directory / "runtime"
            workspace.mkdir()
            runtime.mkdir()
            record_path = workspace / "record.mat"
            savemat(record_path, {
                "feats": signal,
                "curr_sample_rate": 500,
                "channel_names": LEADS,
                "measurement_lead": "II",
            })
            opening_image = eko.Image("image/png", ecg_png(signal))

            if emit:
                emit({"type": "status", "text": "Running R-U-Net + GE 12SL rules…"})
            ge_baseline = _run_ge_baseline(record_path, delin_state, workspace, runtime)
            if emit:
                emit({"type": "ge_baseline", **ge_baseline})

            tool_env = marquette_toolbox.start(resources, workspace, runtime, sandbox=True)
            stats = {"tokens": 0, "context_tokens": 0, "gen_tokens": 0, "gen_time": 0.0}
            emit_ref = [emit]

            def new_conversation():
                return _TrackedChat(endpoint, args.model, api_key, MARQUETTE_MAX_TOKENS, stats, emit_ref=emit_ref)

            server = host.ModelServer(runtime / "model.sock", new_conversation)
            server.start()
            resources.callback(server.close)
            command = host.agent_command(
                workspace, runtime, sandbox=True, feral=False, name=eko.NAME,
                max_steps=MAX_STEPS, tool_env=tool_env,
            )
            agent = spawner.submit(host.AgentProcess, command, env={}).result()
            state["marquette_agent"] = agent

            def stop_agent():
                state["marquette_agent"] = None
                try:
                    agent.stop()
                except OSError:
                    for stream in (agent.proc.stdin, agent.proc.stdout, agent.proc.stderr):
                        if stream is not None and not stream.closed:
                            with suppress(OSError):
                                stream.close()

            resources.callback(stop_agent)
            events = queue.Queue()
            step_num = 0

            def observe(event):
                nonlocal step_num
                if emit:
                    if event.type == "delta":
                        emit({"type": "delta", "text": str(event.value)})
                    elif event.type == "state" and event.value in ("thinking", "running Python"):
                        emit({"type": "status", "text": "Running Python…" if event.value == "running Python" else "Thinking…"})
                    elif event.type == "response" and event.value[1] is not None:
                        step_num += 1
                        emit({"type": "step", "step": step_num, "status": "running", "tools": _called_tools(event.value[1])})
                    elif event.type == "result":
                        emit({"type": "step", "step": step_num, "status": "error" if event.value.returncode else "done"})
                        emit({"type": "result", "output": event.value.output, "returncode": event.value.returncode})
                events.put(event)

            agent.observer = observe
            agent.wait_ready()
            prompt = f"{marquette_instruction(marquette_toolbox, build_task_query(), paradigm='codeact')}\n\n{IMAGE_PROMPT}"
            reply = _answer(agent, events, prompt, images=(opening_image,), timeout=300)

            parsed = parse_marquette_response(reply)
            gen_toks, gen_time = stats["gen_tokens"], stats["gen_time"]
            return {
                "statements": parsed["lines"] or _extract_raw_statements(reply),
                "ge_baseline": ge_baseline,
                "software_statements": software_stmts,
                "ground_truth_statements": ground_truth_stmts,
                "tokens": stats["tokens"],
                "max_tokens": max_tokens(),
                "tokens_per_sec": round(gen_toks / gen_time, 1) if gen_toks > 0 and gen_time > 0 else None,
            }

    def shutdown():
        marquette_reset()
        reset()

    atexit.register(shutdown)
    serve(
        "agent",
        chat,
        port=args.port,
        host=args.host,
        info=info,
        reset=reset,
        extra={
            "marquette": {
                "post": marquette,
                "info": marquette_info,
                "reset": marquette_reset,
            }
        },
    )


if __name__ == "__main__":
    main()
