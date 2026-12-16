"""Run from the Eko repo in its existing Python environment."""

import argparse
import atexit
<<<<<<< HEAD
=======
from concurrent.futures import ThreadPoolExecutor
>>>>>>> f4c576e2d803fc9f07093746251ed5e8c9c44529
from contextlib import ExitStack, suppress
import http.client
import json
from io import BytesIO
import os
from pathlib import Path
import queue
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
from benchmark.run import answer
from ecg_chat import DEFAULT_PORTS, LEADS, read_ecg, serve
from toolbox.measurements.tool import DELINEATORS
from toolbox.registry import TOOLS, Toolbox

Image.MAX_IMAGE_PIXELS = None

PROMPT = """Answer the user's request directly and accurately.
You may answer directly or write and run Python code when helpful.
Print and verify computed results before drawing conclusions, and state clearly
when something cannot be determined from the available data."""

MAX_STEPS = 20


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


def prepare_input(workspace, kind, raw, toolbox):
    if kind == "xml":
        savemat(workspace / "record.mat", {
            "feats": read_ecg(raw, 500),
            "curr_sample_rate": 500,
            "channel_names": LEADS,
            "measurement_lead": "II",
        })
        return (
            "Attached ECG signal: record.mat (load with scipy.io.loadmat). "
            "'feats' has shape (12, samples) in mV in PTB-XL / standard 12-lead order "
            f"({', '.join(LEADS)}), 'curr_sample_rate' is 500 Hz, 'channel_names' lists "
            "the lead names, and 'measurement_lead' is 'II'.\n\n"
            "Available prebuilt ECG tools (you can call any of these or write your own Python):\n\n"
            + toolbox.prompt
        ), ()
    if kind == "image":
        png, inline = rgb_plot(raw)
        (workspace / "plot.png").write_bytes(png)
        return (
            "Attached image: plot.png (RGB). First examine the image to determine "
            "whether it is an ECG. If it is an ECG, analyze it according to the "
            "user's query; otherwise respond appropriately to the image and query. "
            "You can inspect the image directly and/or write Python code (for example "
            "with PIL, NumPy, or SciPy) to crop, zoom, measure, or analyze plot.png. "
            "No record.mat waveform file is attached."
        ), (inline,)
    return "No file is attached. Answer directly or run Python code when helpful.", ()


def _fallback_answer(trace):
    for event in reversed(trace):
        if event.get("type") == "result":
            break
        if event.get("type") != "response" or event.get("python") is not None:
            continue
        try:
            text = eko.response_body(event["text"])
        except ValueError:
            continue
        if any(eko.opening_fence(line) for line in text.splitlines()):
            continue
        text = text.removesuffix(eko.DONE_MARKER).strip()
        if text:
            return text
    return ""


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
<<<<<<< HEAD
    def __init__(self, endpoint, model, api_key, max_tokens, stats):
        super().__init__("SGLang", endpoint, model, api_key, max_tokens)
        self.stats = stats
=======
    def __init__(self, endpoint, model, api_key, max_tokens, stats, emit_ref=None):
        super().__init__("SGLang", endpoint, model, api_key, max_tokens)
        self.stats = stats
        self.emit_ref = emit_ref
>>>>>>> f4c576e2d803fc9f07093746251ed5e8c9c44529

    def generate(self, system, messages, on_text):
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *map(chat_message, messages)],
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        connect = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        conn = connect(self.url.hostname, self.url.port, timeout=300)
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})}
        parts, prompt_toks, comp_toks, total_toks, finish = [], 0, 0, 0, None
<<<<<<< HEAD
=======
        saw_reasoning = False
>>>>>>> f4c576e2d803fc9f07093746251ed5e8c9c44529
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
<<<<<<< HEAD
                        if text := (choice.get("delta") or {}).get("content"):
=======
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
>>>>>>> f4c576e2d803fc9f07093746251ed5e8c9c44529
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
<<<<<<< HEAD
        self.stats["tokens"] = used or self.stats["tokens"]
        self.stats["gen_tokens"] += comp_toks
        self.stats["gen_time"] += time.monotonic() - t0
=======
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
>>>>>>> f4c576e2d803fc9f07093746251ed5e8c9c44529
        return "".join(parts), used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("AGENT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("AGENT_PORT", DEFAULT_PORTS["agent"])))
    parser.add_argument("--sglang-url", default=os.getenv("SGLANG_URL", "http://127.0.0.1:30001"))
    parser.add_argument("--model", default=os.getenv("EKO_AGENT_MODEL", "Qwen/Qwen3.8-27B"))
    parser.add_argument("--max-context-length", type=int, default=int(os.getenv("AGENT_MAX_CONTEXT", "0")) or None)
    parser.add_argument("--delineator", choices=DELINEATORS, default="neurokit")
    for tool in TOOLS.values():
        tool.add_arguments(parser)
    parser.set_defaults(tools=list(TOOLS))
    args = parser.parse_args()
    if not args.classifier_checkpoint or not args.delineator_checkpoint:
        parser.error("Provide --classifier-checkpoint and --delineator-checkpoint to load all tools.")
    if not shutil.which("bwrap"):
        parser.error("Eko's Python sandbox requires Bubblewrap (bwrap).")

    toolbox = Toolbox(args)
    endpoint = f"{args.sglang_url.rstrip('/')}/v1/chat/completions"
    api_key = os.environ.get("SGLANG_API_KEY")
    lock = threading.Lock()
    state = {"session": None, "max_tokens": args.max_context_length}
<<<<<<< HEAD
=======
    # Keep bwrap's parent thread alive across HTTP requests (Linux PR_SET_PDEATHSIG).
    spawner = ThreadPoolExecutor(max_workers=1)
>>>>>>> f4c576e2d803fc9f07093746251ed5e8c9c44529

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
<<<<<<< HEAD
            with suppress(OSError):
                session["agent"].interrupt()
        with lock:
            close_session()

    def start_session(kind, raw, seed):
=======
            if session["agent"].proc.poll() is None:
                with suppress(OSError):
                    session["agent"].interrupt()
        with lock:
            close_session()

    def start_session(kind, raw, seed, *, prior_tokens=0):
>>>>>>> f4c576e2d803fc9f07093746251ed5e8c9c44529
        resources = ExitStack()
        try:
            directory = resources.enter_context(TemporaryDirectory(dir="/tmp"))
            workspace, runtime = Path(directory) / "workspace", Path(directory) / "runtime"
            workspace.mkdir()
            runtime.mkdir()
            context, images = prepare_input(workspace, kind, raw, toolbox)
            tool_env = toolbox.start(resources, workspace, runtime, sandbox=True) if kind == "xml" else {}
<<<<<<< HEAD
            stats = {"tokens": 0, "gen_tokens": 0, "gen_time": 0.0}

            def new_conversation():
                backend = _TrackedChat(endpoint, args.model, api_key, 4096, stats)
=======
            stats = {"tokens": prior_tokens, "context_tokens": 0, "gen_tokens": 0, "gen_time": 0.0}
            emit_ref = [None]

            def new_conversation():
                backend = _TrackedChat(endpoint, args.model, api_key, 4096, stats, emit_ref=emit_ref)
>>>>>>> f4c576e2d803fc9f07093746251ed5e8c9c44529
                for i, message in enumerate(seed):
                    if message["role"] == "user":
                        parts = (eko.Text(message["content"]),) + (images if i == 0 else ())
                        backend.messages.append(eko.user_message((eko.Input(eko.TERMINAL, parts),)))
                    else:
                        backend.messages.append(eko.Message("assistant", (eko.Text(message["content"] + "\n" + eko.DONE_MARKER),)))
                return backend

            instructions = f"{PROMPT}\n\n{context}\n\nEnd each completed user answer with {eko.DONE_MARKER}."
            server = host.ModelServer(runtime / "model.sock", new_conversation, instructions)
            server.start()
            resources.callback(server.close)
            command = host.agent_command(
                workspace, runtime, sandbox=True, feral=False, name=eko.NAME,
                max_steps=MAX_STEPS, tool_env=tool_env,
            )
<<<<<<< HEAD
            agent = host.AgentProcess(command, env={})
            resources.callback(agent.stop)
            events = queue.Queue()
            agent.observer = events.put
            agent.wait_ready()
            return {"resources": resources, "agent": agent, "events": events, "images": images, "stats": stats, "visible": list(seed)}
=======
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
            return {"resources": resources, "agent": agent, "events": events, "images": images, "stats": stats, "emit": emit_ref, "visible": list(seed)}
>>>>>>> f4c576e2d803fc9f07093746251ed5e8c9c44529
        except Exception:
            resources.close()
            raise

<<<<<<< HEAD
    def chat(messages, kind, raw):
        with lock:
            session = state["session"]
            if not (session and len(messages) > 1 and session["visible"] == messages[:-1] and session["agent"].proc.poll() is None):
                close_session()
                session = state["session"] = start_session(kind, raw, messages[:-1])
            limit = max_tokens()
            if limit and session["stats"]["tokens"] >= limit:
                raise ValueError("Token limit reached. Restart the conversation to continue.")
            session["stats"]["gen_tokens"] = 0
            session["stats"]["gen_time"] = 0.0
            result = answer(
                session["agent"], session["events"], messages[-1]["content"],
                timeout=300, max_steps=MAX_STEPS,
                images=session["images"] if len(messages) == 1 else (),
            )
=======
    def chat(messages, kind, raw, emit=None):
        with lock:
            session = state["session"]
            if not (session and len(messages) > 1 and session["visible"] == messages[:-1] and session["agent"].proc.poll() is None):
                prior_tokens = session["stats"]["tokens"] if (session and len(messages) > 1 and session["visible"] == messages[:-1]) else 0
                close_session()
                session = state["session"] = start_session(kind, raw, messages[:-1], prior_tokens=prior_tokens)
            limit = max_tokens()
            if limit and session["stats"]["context_tokens"] >= limit:
                raise ValueError("Token limit reached. Restart the conversation to continue.")
            session["stats"]["gen_tokens"] = 0
            session["stats"]["gen_time"] = 0.0
            session["emit"][0] = emit
            try:
                result = answer(
                    session["agent"], session["events"], messages[-1]["content"],
                    timeout=300, max_steps=MAX_STEPS,
                    images=session["images"] if len(messages) == 1 else (),
                )
            finally:
                session["emit"][0] = None
>>>>>>> f4c576e2d803fc9f07093746251ed5e8c9c44529
            reply = result["response"] if result["status"] == "ok" else (
                _fallback_answer(result.get("trace", ())) if result.get("error") == "No completed answer" else ""
            )
            if not reply:
                close_session()
<<<<<<< HEAD
=======
                if result.get("error") == "Interrupted":
                    raise InterruptedError("Interrupted")
>>>>>>> f4c576e2d803fc9f07093746251ed5e8c9c44529
                raise RuntimeError(result["error"])
            session["visible"] = [*messages, {"role": "assistant", "content": reply}]
            gen_toks, gen_time = session["stats"]["gen_tokens"], session["stats"]["gen_time"]
            return {
                "answer": reply,
                "tokens": session["stats"]["tokens"],
                "max_tokens": max_tokens(),
                "tokens_per_sec": round(gen_toks / gen_time, 1) if gen_toks > 0 and gen_time > 0 else None,
            }

    atexit.register(reset)
    serve("agent", chat, port=args.port, host=args.host, info=info, reset=reset)


if __name__ == "__main__":
    main()
