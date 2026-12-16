"""Run from the Eko repo in its existing Python environment."""

import argparse
from contextlib import ExitStack
from functools import partial
from io import BytesIO
import os
from pathlib import Path
import queue
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
from scipy.io import savemat

import eko
import host
import providers
from benchmark.run import answer
from website_server import DEFAULT_PORTS, LEADS, read_ecg, serve
from toolbox.measurements.tool import DELINEATORS
from toolbox.registry import TOOLS, Toolbox

Image.MAX_IMAGE_PIXELS = None

PROMPT = """Answer the user's request directly and accurately.
You may answer directly, call any of the available ECG tools, write and run your
own Python code or custom analysis tools, or combine them whenever helpful.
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
            "Attached ECG image: plot.png (RGB). You can inspect the image directly "
            "and/or write Python code (for example with PIL, NumPy, or SciPy) to crop, "
            "zoom, measure, or analyze plot.png. No record.mat waveform file is attached."
        ), (inline,)
    return "No file is attached. Answer directly or run Python code when helpful.", ()


def chat(messages, kind, raw, *, toolbox, factory):
    with TemporaryDirectory(dir="/tmp") as directory, ExitStack() as resources:
        workspace, runtime = Path(directory) / "workspace", Path(directory) / "runtime"
        workspace.mkdir()
        runtime.mkdir()
        context, images = prepare_input(workspace, kind, raw, toolbox)
        tool_env = toolbox.start(resources, workspace, runtime, sandbox=True)

        def new_conversation():
            backend = factory()
            for i, message in enumerate(messages[:-1]):
                if message["role"] == "user":
                    parts = (eko.Text(message["content"]),) + (images if i == 0 else ())
                    turn = eko.user_message((eko.Input(eko.TERMINAL, parts),))
                else:
                    text = message["content"] + "\n" + eko.DONE_MARKER
                    turn = eko.Message("assistant", (eko.Text(text),))
                backend.messages.append(turn)
            return backend

        server = host.ModelServer(runtime / "model.sock", new_conversation, PROMPT + "\n\n" + context)
        server.start()
        resources.callback(server.close)
        command = host.agent_command(
            workspace, runtime, sandbox=True, feral=False, name=eko.NAME,
            max_steps=MAX_STEPS, tool_env=tool_env,
        )
        agent = host.AgentProcess(command, env={})
        resources.callback(agent.stop)
        events = queue.Queue()
        agent.observer = events.put
        agent.wait_ready()
        result = answer(
            agent, events, messages[-1]["content"], timeout=300, max_steps=MAX_STEPS,
            images=images if len(messages) == 1 else (),
        )
        if result["status"] != "ok":
            raise RuntimeError(result["error"])
        return result["response"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("AGENT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("AGENT_PORT", DEFAULT_PORTS["agent"])))
    parser.add_argument("--sglang-url", default=os.getenv("SGLANG_URL", "http://127.0.0.1:30001"))
    parser.add_argument("--model", default=os.getenv("EKO_AGENT_MODEL", "Qwen/Qwen3.8-27B"))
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
    factory = providers.factory("sglang", args.model, 4096, sglang_url=args.sglang_url)
    serve("agent", partial(chat, toolbox=toolbox, factory=factory), port=args.port, host=args.host)


if __name__ == "__main__":
    main()
