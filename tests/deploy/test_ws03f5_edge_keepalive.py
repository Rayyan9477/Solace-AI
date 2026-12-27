"""WS-03.F5: the edge closes an idle upstream connection (60 s) before the application server would (75 s).

The real-infrastructure test runs the repo Caddyfile in the pinned Caddy image in front of the orchestrator image,
which serves a probe app with the image's own command, so with its own uvicorn flags.
"""
from __future__ import annotations

import http.client
import json
import re
import secrets
import shutil
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from websockets.sync.client import connect

from tests.deploy.conftest import CADDY_IMAGE

REPO = Path(__file__).resolve().parents[2]
CADDYFILE = (REPO / "Caddyfile").read_text(encoding="utf-8")
APP_UPSTREAMS = ("orchestrator-service:8000", "user-service:8001", "notification-service:8003")
EDGE_IDLE_SECONDS = 60
SITE_ENV = {"CADDY_API_SITE": "http://api.localhost:8088", "CADDY_AUTH_SITE": "http://auth.localhost:8088",
            "DOMAIN": "localhost", "CADDY_ADMIN_EMAIL": "dev-ops@example.invalid",
            "BASIC_AUTH_HASH": "$2a$14$Zkx19XLiW6VYouLHR5NmfOFU0z2GTNmpkT/5qqR7hx4IjWJPDhjvG"}


def test_ws03f5_every_application_upstream_is_closed_by_the_edge_first() -> None:
    proxied = re.findall(r"reverse_proxy\s+(\S+-service:\d+)", CADDYFILE)
    assert sorted(proxied) == sorted(APP_UPSTREAMS)
    for upstream in APP_UPSTREAMS:
        block = re.search(rf"reverse_proxy {re.escape(upstream)} \{{(.*?)\n(\s*)\}}\n\s*\}}", CADDYFILE, re.S).group(1)
        assert re.search(rf"transport http \{{[^}}]*\bkeepalive {EDGE_IDLE_SECONDS}s\b", block), upstream


def _walk(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


@pytest.mark.integration
@pytest.mark.realinfra
def test_ws03f5_the_adapted_edge_closes_idle_upstream_connections_after_60s(caddy_adapt) -> None:
    proxies = [n for n in _walk(caddy_adapt(SITE_ENV)) if n.get("handler") == "reverse_proxy"]
    pools = {u["dial"]: p.get("transport", {}).get("keep_alive", {})
             for p in proxies for u in p["upstreams"] if "-service" in u["dial"]}
    # a ``keepalive`` line alone leaves Go's 2 idle connections per host, not Caddy's 32 of an unset transport
    wanted = {"idle_timeout": EDGE_IDLE_SECONDS * 1_000_000_000, "max_idle_conns_per_host": 32}
    assert pools == dict.fromkeys(APP_UPSTREAMS, wanted), json.dumps(pools)


def _docker(*args: str, check: bool = True, timeout: int = 300) -> subprocess.CompletedProcess:
    # S603: a docker argv list (no shell) built from the test code's own arguments
    return subprocess.run([shutil.which("docker") or "docker", *args], capture_output=True, text=True,  # noqa: S603
                          encoding="utf-8", errors="replace", timeout=timeout, check=check, cwd=REPO)


@pytest.fixture
def edge_and_service(tmp_path: Path):
    """(server container, published edge port). Removes what it started and the image tag that it built."""
    name = f"ws03f5-{secrets.token_hex(4)}"
    server, caddy, tag = f"{name}-server", f"{name}-caddy", f"solace-{name}:test"
    try:
        build = _docker("build", "-q", "-f", "services/orchestrator_service/Dockerfile", "-t", tag, ".",
                        check=False, timeout=1800)
        assert build.returncode == 0, build.stderr[-2000:]
        command = json.loads(_docker("image", "inspect", tag, "-f", "{{json .Config.Cmd}}").stdout)
        app = command.index("services.orchestrator_service.src.main:app")
        command[app:app + 1] = ["f5_probe_app:app", "--app-dir", "/probe"]
        _docker("network", "create", name)
        probe = REPO / "tests/deploy/keepalive_probe"
        _docker("run", "-d", "--name", server, "--network", name, "--network-alias", "orchestrator-service",
                "-v", f"{probe.as_posix()}:/probe:ro", tag, *command)
        env = [o for k, v in SITE_ENV.items() for o in ("-e", f"{k}={v}")]
        _docker("run", "-d", "--name", caddy, "--network", name, "-p", "127.0.0.1::8088",
                "-v", f"{(REPO / 'Caddyfile').as_posix()}:/etc/caddy/Caddyfile:ro", *env,
                "--add-host", "user-service:127.0.0.1", "--add-host", "notification-service:127.0.0.1", CADDY_IMAGE)
        port = int(_docker("port", caddy, "8088/tcp").stdout.split(":")[-1])
        deadline = time.monotonic() + 90
        while True:
            try:
                if _get(port, "/live")[0] == 200:
                    break
            except OSError:
                pass
            assert time.monotonic() < deadline, _docker("logs", server, check=False).stderr[-2000:]
            time.sleep(1)
        yield server, port
    finally:
        _docker("rm", "-f", "-v", caddy, server, check=False)
        _docker("network", "rm", name, check=False)
        _docker("rmi", tag, check=False)


def _get(port: int, path: str) -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("GET", path, headers={"Host": "api.localhost"})
        response = conn.getresponse()
        return response.status, response.read().decode()
    finally:
        conn.close()


def _open_from_the_edge(server: str) -> int:
    """Established connections to the server's port that come from another host (not its own health check)."""
    rows = [line.split() for line in _docker("exec", server, "cat", "/proc/net/tcp").stdout.splitlines()[1:]]
    return sum(r[1].endswith(":1F40") and r[3] == "01" and not r[2].startswith("0100007F") for r in rows)


def _burst(port: int, count: int = 6) -> None:
    """``count`` requests at once, so that the edge opens as many connections and keeps them."""
    with ThreadPoolExecutor(count) as pool:
        assert [s for s, _ in pool.map(lambda _: _get(port, "/slow?seconds=1"), range(count))] == [200] * count


@pytest.mark.integration
@pytest.mark.realinfra
def test_ws03f5_the_edge_closes_first_and_the_service_stops_with_idle_connections(edge_and_service) -> None:
    server, port = edge_and_service
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    with connect("ws://api.localhost:8088/ws", sock=sock, proxy=None, open_timeout=30) as ws:
        _burst(port)
        idle_since = time.monotonic()
        assert _get(port, "/stream") == (200, "part-0;part-1;part-2;part-3;")   # a long, streamed answer
        time.sleep(max(0.0, idle_since + 12 - time.monotonic()))
        assert _open_from_the_edge(server) >= 5, "the server closed idle connections before the edge did"
        # past the edge's 60 s, before the server's 75 s; the connection of the health probes stays in use
        time.sleep(max(0.0, idle_since + EDGE_IDLE_SECONDS + 8 - time.monotonic()))
        assert _open_from_the_edge(server) <= 2, "the edge kept idle connections past 60 s"
        ws.send("still-open")
        assert ws.recv(timeout=10) == "still-open"

    _burst(port)
    assert _open_from_the_edge(server) >= 5
    started = time.monotonic()
    _docker("stop", "-t", "60", server)
    assert time.monotonic() - started < 15
    assert _docker("inspect", server, "-f", "{{.State.ExitCode}}").stdout.strip() != "137"   # not killed
