"""Send requests from the sandbox to a host-resident neural network service."""

import json
import os
from pathlib import Path
import socket


def request(env_var: str, ecg_path: str, **params):
    """Resolve ecg_path and return the host service's JSON result."""
    endpoint = os.environ[env_var]
    payload = {"ecg_path": str(Path(ecg_path).expanduser().resolve()), **params}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(float(os.environ.get("EKO_PYTHON_TIMEOUT", "30")))
        connection.connect(endpoint)
        connection.sendall((json.dumps(payload) + "\n").encode())
        with connection.makefile("rb") as reader:
            response = json.loads(reader.readline())
    if "error" in response:
        raise RuntimeError(response["error"])
    return response["result"]
