"""Shared streaming chat-completions conversations."""

from __future__ import annotations

import base64
from contextlib import suppress
import http.client
import json
import socket
from urllib.parse import urlsplit

import eko as core

from .base import Conversation


def chat_message(message: core.Message) -> dict:
    content = []
    for part in message.content:
        if isinstance(part, core.Text):
            content.append({"type": "text", "text": part.text})
        else:
            if part.name:
                content.append({"type": "text", "text": f"Image: {part.name}"})
            data = base64.b64encode(part.data).decode()
            content.append({"type": "image_url", "image_url": {
                "url": f"data:{part.media_type};base64,{data}"}})
    return {"role": message.role, "content": content}


class ChatCompletions(Conversation):
    def __init__(self, name: str, endpoint: str, model: str,
                 api_key: str | None, max_tokens: int) -> None:
        super().__init__()
        self.name = name
        self.url = urlsplit(endpoint)
        if (self.url.scheme not in ("http", "https") or not self.url.hostname or
                self.url.username or self.url.password or
                self.url.query or self.url.fragment):
            raise ValueError(f"{name} endpoint must be an HTTP(S) URL "
                             "without credentials, query, or fragment")
        self.model, self.api_key, self.max_tokens = model, api_key, max_tokens
        self.socket: socket.socket | None = None

    def _stream(self, messages: list[dict], on_text=lambda _: None, *,
                tools: list[dict] | None = None,
                timeout: float = 300) -> tuple[str, list[dict], int, str | None]:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools
        connect = (http.client.HTTPSConnection if self.url.scheme == "https"
                   else http.client.HTTPConnection)
        connection = connect(self.url.hostname, self.url.port, timeout=timeout)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        parts: list[str] = []
        pending_calls: dict[int, dict[str, str]] = {}
        used = 0
        finish = None
        try:
            connection.connect()
            self.socket = connection.sock
            if self.interrupted.is_set():
                raise InterruptedError
            connection.request("POST", self.url.path,
                               json.dumps(payload).encode(), headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(
                        f"{self.name} HTTP {response.status}: "
                        f"{response.read().decode(errors='replace')}")
                for line in response:
                    if self.interrupted.is_set():
                        raise InterruptedError
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise RuntimeError(f"{self.name}: {event['error']}")
                    if usage := event.get("usage"):
                        used = int(usage.get("prompt_tokens") or used)
                    for choice in event.get("choices", []):
                        finish = choice.get("finish_reason") or finish
                        delta = choice.get("delta") or {}
                        text = delta.get("content")
                        if text:
                            parts.append(text)
                            on_text(text)
                        for call in delta.get("tool_calls") or ():
                            index = call.get("index")
                            if index is None:
                                index = (len(pending_calls) if call.get("id") or not pending_calls
                                         else max(pending_calls))
                            entry = pending_calls.setdefault(
                                index, {"id": "", "name": "", "arguments": ""})
                            if call.get("id"):
                                entry["id"] = call["id"]
                            function = call.get("function") or {}
                            if function.get("name") and function["name"] != entry["name"]:
                                entry["name"] += function["name"]
                            if function.get("arguments"):
                                entry["arguments"] += function["arguments"]
                else:
                    raise RuntimeError(f"{self.name} stream ended before [DONE]")
            tool_calls = [
                {
                    "id": entry["id"] or f"call_{index}",
                    "type": "function",
                    "function": {"name": entry["name"], "arguments": entry["arguments"]},
                }
                for index, entry in sorted(pending_calls.items())
            ]
            return "".join(parts), tool_calls, used, finish
        except Exception:
            if self.interrupted.is_set():
                raise InterruptedError from None
            raise
        finally:
            self.socket = None
            connection.close()

    def generate(self, system, messages, on_text) -> tuple[str, int]:
        chat = [{"role": "system", "content": system}, *map(chat_message, messages)]
        text, _, used, finish = self._stream(chat, on_text)
        if finish != "stop":
            raise RuntimeError(f"{self.name} completion ended with {finish!r}")
        return text, used

    def complete_with_tools(self, messages: list[dict], tools: list[dict], *,
                            timeout: float = 300) -> tuple[str, list[dict]]:
        self.interrupted.clear()
        text, tool_calls, used, finish = self._stream(messages, tools=tools, timeout=timeout)
        if finish not in ("stop", "tool_calls"):
            raise RuntimeError(f"{self.name} completion ended with {finish!r}")
        if finish == "tool_calls" and not tool_calls:
            raise RuntimeError(f"{self.name} finished with 'tool_calls' but returned no tool calls")
        if not tool_calls and not text.strip():
            raise RuntimeError("Model produced no text or tool calls")
        body = text.split("</think>", 1)[1] if "</think>" in text else text
        if not tool_calls and "<tool_call>" in body:
            raise RuntimeError(
                f"{self.name} returned unparsed <tool_call> text; "
                "start the server with --tool-call-parser (e.g. qwen3_coder)"
            )
        self.context_used = used
        return text, tool_calls

    def interrupt(self) -> None:
        super().interrupt()
        connection = self.socket
        if connection is not None:
            with suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
