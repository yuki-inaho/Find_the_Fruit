"""JSON request/response over a local Unix socket."""

import json
from pathlib import Path
import socket
import socketserver
from time import monotonic
from typing import Any, cast

from .protocol import Session

MAX_REQUEST_BYTES = 65536


class BenchServer(socketserver.UnixStreamServer):
    def __init__(self, path: Path, session: Session) -> None:
        self.session = session
        self.last_request = monotonic()
        self.failure: Exception | None = None
        super().__init__(str(path), BenchHandler)


class BenchHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server = cast(BenchServer, self.server)
        self.request.settimeout(5)
        server.last_request = monotonic()
        try:
            line = self.rfile.readline(MAX_REQUEST_BYTES + 1)
            if not line.endswith(b"\n") or len(line) > MAX_REQUEST_BYTES:
                raise ValueError("request must be one newline-terminated JSON object (at most 65536 bytes)")
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("request must be a JSON object")
            result = server.session.handle(request)
            response = {"ok": True, "result": result}
        except (ValueError, OverflowError, TimeoutError) as exc:
            response = {"ok": False, "error": str(exc)}
        except Exception as exc:
            # A step can fail after physics has advanced. Stop instead of accepting another motion.
            server.failure = exc
            server.session.closed = True
            response = {"ok": False, "error": "episode stopped after an execution error"}
        try:
            self.wfile.write(json.dumps(response, allow_nan=False).encode() + b"\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


def serve(path: Path, session: Session, idle_timeout: float) -> None:
    with BenchServer(path, session) as server:
        path.chmod(0o600)
        server.timeout = 1.0
        try:
            print(f"Robot bench ready: {path}", flush=True)
            while not session.closed and monotonic() - server.last_request < idle_timeout:
                server.handle_request()
            if server.failure is not None:
                raise RuntimeError("benchmark execution failed") from server.failure
        finally:
            path.unlink(missing_ok=True)


def request(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(60.0)
        client.connect(str(path))
        client.sendall(json.dumps(payload, allow_nan=False).encode() + b"\n")
        with client.makefile("rb") as stream:
            line = stream.readline()
    if not line:
        raise ValueError("server closed before returning a response")
    response = json.loads(line)
    if not isinstance(response, dict):
        raise ValueError("server returned an invalid response")
    return response
