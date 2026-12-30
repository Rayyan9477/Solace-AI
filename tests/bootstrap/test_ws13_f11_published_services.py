"""WS-13.F11: the three services that the Caddyfile publishes, as they really are: the app of each main module on uvicorn.

A browser may call every published group of paths, each service has the shared limiter, and a stranger cannot fill its memory
with bodies that never end (the probe of finding HUNT-overload-1: 450 anonymous requests that hold back the last byte).
No datastore runs: the lifespan is off, because everything here is decided before a route is reached.
"""
from __future__ import annotations

import asyncio
import os
import re
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from tests.bootstrap.test_service_conformance import SERVICES, _probe_env

REPO = Path(__file__).resolve().parents[2]
CADDYFILE = (REPO / "Caddyfile").read_text(encoding="utf-8")
PUBLISHED = sorted({f"{name}-service" for name in re.findall(r"reverse_proxy (\w+)-service:\d+", CADDYFILE)})
APP_ORIGIN = "https://app.example.test"
ALERTS = "/api/v1/notifications/crisis-alerts"
ALERT = f"{ALERTS}/6f1c1d2e-0000-4000-8000-000000000001"

# One path of every group that the edge forwards, with a method that its browser client uses.
GROUPS = {
    "notification-service": [("GET", ALERTS), ("POST", f"{ALERT}/acknowledge"), ("POST", f"{ALERT}/resolve"),
                             ("POST", f"{ALERTS}/ack/synthetic-token")],
    "orchestrator-service": [("POST", "/api/v1/orchestrator/chat"), ("POST", "/api/v1/orchestrator/batch")],
    "user-service": [("POST", "/api/v1/auth/logout"), ("PUT", "/api/v1/users/me/preferences"), ("POST", "/api/v1/admin/assignments")],
}
# A route of each that reads a JSON body and is asked for without a login.
BODY_ROUTE = {"notification-service": ("POST", f"{ALERT}/acknowledge"), "orchestrator-service": ("POST", "/api/v1/orchestrator/chat"),
              "user-service": ("PUT", "/api/v1/users/me/preferences")}
SERVE = """
import importlib, sys
import uvicorn
app = importlib.import_module(sys.argv[1]).app
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[2]), lifespan="off", log_level="critical", access_log=False)
"""
FLOOD = 450
# Before the fix: 430 MB more for 450 bodies of 990 KB. The strict limit of the containers is 512 MB, and 768 MB for the
# orchestrator, whose batch of messages needs bodies of 1 MB.
MOST_MORE_MB = {"notification-service": 150, "user-service": 150, "orchestrator-service": 300}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _rss_mb(pid: int) -> int:
    status = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
    return int(re.search(r"^VmRSS:\s+(\d+) kB", status, re.MULTILINE)[1]) // 1024


@pytest.fixture(scope="module", params=PUBLISHED)
def served(request, tmp_path_factory) -> Iterator[tuple[str, int, int, int]]:
    """A published service on uvicorn with its middleware as in development, the limiter included: name, port, pid and the
    memory that it had after its start."""
    service, port = SERVICES[request.param], _free_port()
    env = {name: os.environ[name] for name in ("PATH", "HOME", "TMPDIR") if name in os.environ}
    env |= {**_probe_env(), "PYTHONPATH": os.pathsep.join(map(str, service.paths)), "ENVIRONMENT": "development",
            "CORS_ALLOWED_ORIGINS": APP_ORIGIN, "TRUSTED_PROXY_HOPS": "1", "TELEMETRY_ENABLED": "false"}
    # an empty working directory: no settings class reads a developer's .env
    process = subprocess.Popen([sys.executable, "-c", SERVE, service.module, str(port)], env=env,  # noqa: S603
                               cwd=tmp_path_factory.mktemp("cwd"), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 120
        while True:
            try:
                httpx.get(f"http://127.0.0.1:{port}/live", timeout=5, trust_env=False)
                break
            except httpx.TransportError:
                assert process.poll() is None, process.stderr.read()[-2000:]
                assert time.monotonic() < deadline, "the service did not start"
                time.sleep(0.2)
        yield request.param, port, process.pid, _rss_mb(process.pid)
    finally:
        process.kill()
        process.communicate()


def test_the_caddyfile_publishes_the_services_that_are_checked_here():
    assert set(PUBLISHED) == set(GROUPS) == set(BODY_ROUTE)


@pytest.mark.parametrize("service", PUBLISHED)
def test_every_published_service_has_the_shared_limiter(service):
    """D-26: Caddy limits nobody, so the limiter in the app is the only control. The flags are those of the real SPEC."""
    assert SERVICES[service].flags["rate_limited"] is True


def test_a_browser_may_call_every_published_group(served):
    service, port, _, _ = served
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=30) as client:
        for method, path in GROUPS[service]:
            preflight = client.options(path, headers={"Origin": APP_ORIGIN, "Access-Control-Request-Method": method,
                                                      "Access-Control-Request-Headers": "authorization,content-type"})
            assert (preflight.status_code, preflight.headers.get("access-control-allow-origin")) == (200, APP_ORIGIN), path
            assert "authorization" in preflight.headers["access-control-allow-headers"].lower(), path
            answer = client.request(method, path, headers={"Origin": APP_ORIGIN, "x-forwarded-for": "192.0.2.1"})
            assert answer.headers.get("access-control-allow-origin") == APP_ORIGIN, (path, answer.status_code)


async def _flood(port: int, method: str, path: str, size: int, *, addresses: int) -> list:
    """``FLOOD`` requests without a login that stop one byte before the end of their body. Returns what is still open."""
    async def one(number: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | None:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write((f"{method} {path} HTTP/1.1\r\nHost: x\r\nX-Forwarded-For: 10.0.{number % addresses // 250}.{number % addresses % 250}\r\n"
                      f"Content-Type: application/json\r\nContent-Length: {size}\r\n\r\n").encode())
        try:
            for start in range(0, size - 1, 65_536):
                writer.write(b"x" * min(65_536, size - 1 - start))
                await asyncio.wait_for(writer.drain(), 20)
        except (ConnectionError, TimeoutError):
            pass  # refused before it was read
        return reader, writer

    return await asyncio.gather(*(one(number) for number in range(FLOOD)))


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="reads the memory of the process from /proc")
@pytest.mark.parametrize("addresses", [1, FLOOD], ids=["one-address", "many-addresses"])
@pytest.mark.parametrize("size", [990_000, 65_000])
async def test_unfinished_bodies_of_strangers_do_not_fill_the_memory(served, size, addresses):
    service, port, pid, before = served
    held = await _flood(port, *BODY_ROUTE[service], size, addresses=addresses)
    try:
        await asyncio.sleep(1)
        more = _rss_mb(pid) - before
        async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
            alive = await client.get(f"http://127.0.0.1:{port}/live")
    finally:
        for _, writer in held:
            writer.close()
    print(f"{service}: {FLOOD} bodies of {size} from {addresses} addresses: {before} MB, {more} MB more")
    assert alive.status_code in (200, 503)  # 503: the lifespan is off
    assert more < MOST_MORE_MB[service]
