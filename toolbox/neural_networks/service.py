"""Serve host-resident neural network models over private Unix sockets."""

from contextlib import suppress
from dataclasses import dataclass
import json
from pathlib import Path
import socketserver
import threading

from ..base import Tool


class ModelRequest(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        self.connection.settimeout(30)
        try:
            payload = json.loads(self.rfile.readline(64 * 1024))
            if not isinstance(payload, dict) or "ecg_path" not in payload:
                raise ValueError("Request must be a JSON object containing ecg_path")
            path = Path(payload.pop("ecg_path"))
            if self.server.sandbox:
                path = self.server.cwd / path.relative_to("/workspace")
            elif not path.is_absolute():
                path = self.server.cwd / path
            path = path.resolve(strict=True)
            path.relative_to(self.server.cwd)
            response = {"result": self.server.model.evaluate(path, **payload)}
        except Exception as error:
            response = {"error": str(error)}
        with suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write((json.dumps(response, allow_nan=False) + "\n").encode())


class ModelServer(socketserver.UnixStreamServer):
    def __init__(self, path: Path, model, cwd: Path, *, sandbox: bool) -> None:
        self.model = model
        self.cwd = cwd.resolve()
        self.sandbox = sandbox
        super().__init__(str(path), ModelRequest)
        path.chmod(0o600)
        self.thread = threading.Thread(target=self.serve_forever,
                                       kwargs={"poll_interval": .2}, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join()


@dataclass(frozen=True)
class ModelTool(Tool):
    """Tool backed by a host-resident model served over a private Unix socket."""

    socket_name: str
    env_var: str

    def start(self, state, resources, workspace, runtime, *, sandbox):
        service = ModelServer(runtime / self.socket_name, state, workspace, sandbox=sandbox)
        service.start()
        resources.callback(service.close)
        endpoint = Path("/run/eko") if sandbox else runtime
        return {self.env_var: str(endpoint / self.socket_name)}
