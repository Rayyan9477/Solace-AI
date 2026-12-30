"""WS-04.F6 (AUD-WS-04-2): the filter on uvicorn's own exception records knows them by their wording, so a real uvicorn says it here."""
from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MARKER = "SYNTHETIC-MARKER-7731"
APP = f'''
import contextlib
from fastapi import FastAPI, WebSocket
from pydantic import BaseModel
from solace_infrastructure.runtime import ServiceRuntimeSpec
from solace_infrastructure.runtime.logging import configure_service_logging

class Note(BaseModel):
    age: int

@contextlib.asynccontextmanager
async def lifespan(app):
    configure_service_logging(ServiceRuntimeSpec(service_name="safety-service", environment="production"))
    if FAIL_AT_START:
        Note(age="{MARKER}")
    print("STARTED", flush=True)
    yield

app = FastAPI(lifespan=lifespan)

@app.get("/fails")
async def fails():
    Note(age="{MARKER}")

@app.websocket("/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    Note(age="{MARKER}")
'''


def _uvicorn(tmp_path, *options, fail_at_start=False):
    (tmp_path / "wording_app.py").write_text(f"FAIL_AT_START = {fail_at_start}\n{APP}", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("UVICORN_")} | {
        "PYTHONPATH": os.pathsep.join([str(tmp_path), str(REPO), str(REPO / "src")]), "PYTHONUNBUFFERED": "1"}
    return subprocess.Popen([sys.executable, "-m", "uvicorn", "wording_app:app", "--host", "127.0.0.1", *options],  # noqa: S603
                            cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _records(text):
    assert MARKER not in text, "the input of a validation error is in the log"
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


@pytest.mark.parametrize("http", ["h11", "httptools"])
@pytest.mark.parametrize("path", ["/fails", "/ws"])
def test_an_exception_that_escapes_the_app_is_one_fixed_event(tmp_path, http, path):
    port = _free_port()
    process = _uvicorn(tmp_path, "--http", http, "--port", str(port))
    try:
        for line in process.stdout:
            if "STARTED" in line:
                break
        _wait_until_it_listens(port)
        if path == "/ws":
            from websockets.exceptions import WebSocketException
            from websockets.sync.client import connect
            with pytest.raises(WebSocketException), connect(f"ws://127.0.0.1:{port}/ws", proxy=None) as client:
                client.recv(timeout=20)
        else:
            with pytest.raises(urllib.error.HTTPError, match="500"):
                urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://127.0.0.1:{port}{path}", timeout=20)
    finally:
        process.terminate()
        text, _ = process.communicate(timeout=30)
    failed = [r for r in _records(text) if r["level"] == "error"]
    assert [(r["event"], r["error_type"]) for r in failed] == [("asgi_unhandled_exception", "ValidationError")], text[-2000:]


def test_a_start_that_fails_on_a_validation_error_is_one_fixed_event(tmp_path):
    process = _uvicorn(tmp_path, "--port", str(_free_port()), fail_at_start=True)
    text, _ = process.communicate(timeout=60)
    assert process.returncode != 0
    failed = [r for r in _records(text) if r["event"] == "lifespan_startup_failed"]
    assert [(r["error_type"], [e["type"] for e in r["validation_errors"]]) for r in failed] == [("ValidationError", ["int_parsing"])], text[-2000:]


def _wait_until_it_listens(port):
    for _ in range(100):
        with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=5):
            return
        time.sleep(0.1)
    raise AssertionError("uvicorn does not listen")


def test_the_module_names_this_test_and_no_file_of_somebodys_machine():
    source = (REPO / "src/solace_infrastructure/runtime/logging.py").read_text(encoding="utf-8")
    assert "D:\\" not in source and Path(__file__).name in source
