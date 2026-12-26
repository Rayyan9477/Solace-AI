"""WS-03.F5: no request is lost because an idle connection closes.

A POST that meets the close of its connection fails, and is not sent again. So each hop closes from the side that
would send the next request: clients after 3 s, the edge after 60 s (tests/deploy), the servers after 75 s.
"""
from __future__ import annotations

import ast
import asyncio
import contextlib
import http.client
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import yaml

from scripts.ci import dockerfiles

ROOT = Path(__file__).resolve().parents[2]
FLAG, SERVER_SECONDS = "--timeout-keep-alive", 75
UVICORN_DEFAULT_SECONDS = 5   # what a peer of a rolling deploy still runs with
FROZEN = {"config_service"}   # D-19: not built into any profile
SERVICE_DOCKERFILES = sorted(p for p in ROOT.glob("services/*/Dockerfile") if p.parent.name not in FROZEN)
COMPOSE_FILES = sorted([*ROOT.glob("docker-compose*.yml"), *ROOT.glob("infrastructure/test/compose/*.yml")])


# --- the flags of the images and of the commands that repeat them ----------------------------------------------------

def _keepalive_of(argv: list[str]) -> str | None:
    return argv[argv.index(FLAG) + 1] if FLAG in argv[:-1] else None


@pytest.mark.parametrize("dockerfile", SERVICE_DOCKERFILES, ids=lambda p: p.parent.name)
def test_ws03f5_every_service_image_keeps_idle_connections_for_75s(dockerfile: Path) -> None:
    cmd = dockerfiles.parse(dockerfile).cmd
    assert cmd[:3] == ["python", "-m", "uvicorn"]
    assert _keepalive_of(cmd) == str(SERVER_SECONDS)


class _ComposeLoader(yaml.SafeLoader):
    """Compose's own tags (``!reset``, ``!override``) read as plain values."""


_ComposeLoader.add_multi_constructor("!", lambda loader, suffix, node: None)


def _compose_services(path: Path) -> dict:
    return (yaml.load(path.read_text(encoding="utf-8"), _ComposeLoader) or {}).get("services") or {}  # noqa: S506


def _uvicorn_commands() -> list[tuple[str, str, list[str]]]:
    found = []
    for path in COMPOSE_FILES:
        for name, service in _compose_services(path).items():
            for key in ("command", "entrypoint"):
                value = (service or {}).get(key)
                argv = value.split() if isinstance(value, str) else [str(v) for v in value or []]
                if any("uvicorn" in a for a in argv):
                    found.append((path.name, name, argv))
    return found


def _image_cmd(service: str) -> list[str]:
    dockerfile = _compose_services(ROOT / "docker-compose.yml")[service]["build"]["dockerfile"]
    return dockerfiles.parse(ROOT / dockerfile).cmd


def test_ws03f5_a_compose_command_that_starts_uvicorn_is_its_image_command() -> None:
    commands = _uvicorn_commands()
    assert len(commands) >= len(SERVICE_DOCKERFILES), "the strict commands of the prod overlay were not found"
    for file, service, argv in commands:
        image = _image_cmd(service)
        assert argv[argv.index("python"):] == image, f"{file}: {service} differs from its image"
        assert _keepalive_of(argv) == str(SERVER_SECONDS), f"{file}: {service}"


def test_ws03f5_no_connection_limit_counts_the_idle_connections() -> None:
    """uvicorn's --limit-concurrency counts idle keep-alive connections: with 75 s they would answer 503."""
    argvs = [dockerfiles.parse(p).cmd for p in SERVICE_DOCKERFILES] + [argv for _, _, argv in _uvicorn_commands()]
    assert not [a for argv in argvs for a in argv if a.startswith("--limit-concurrency")]
    assert not [p.name for p in COMPOSE_FILES if "UVICORN_LIMIT_CONCURRENCY" in p.read_text(encoding="utf-8")]


# --- the clients -----------------------------------------------------------------------------------------------------

def test_ws03f5_each_hop_closes_before_the_next_one() -> None:
    from solace_common.peer_http import CLIENT_KEEPALIVE_SECONDS, peer_limits

    edge_seconds = 60
    assert CLIENT_KEEPALIVE_SECONDS < UVICORN_DEFAULT_SECONDS < edge_seconds < SERVER_SECONDS
    limits = peer_limits()
    assert limits.keepalive_expiry == CLIENT_KEEPALIVE_SECONDS
    # httpx.Limits() alone has no connection limit: the client's own defaults stay
    assert (limits.max_connections, limits.max_keepalive_connections) == (100, 20)


# Long-lived clients that do not take the peer limits, and why.
NOT_A_PEER_CLIENT = {
    "services/notification-service/src/domain/channels.py": "external SMS and push providers, not a uvicorn peer",
    "infrastructure/api_gateway/kong_config.py": "Kong admin API, not a uvicorn peer; no MVP service uses it",
    "services/user-service/src/oauth.py": "Google; the factory's client is closed after one use",
    "services/user-service/src/domain/service.py": "the factory's client is used in one `async with`",
}


def _long_lived_clients(path: Path) -> list[int]:
    """Lines that make an httpx client outside a ``with``, without ``limits=peer_limits()``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    scoped = {id(item.context_expr) for node in ast.walk(tree) if isinstance(node, ast.With | ast.AsyncWith)
              for item in node.items}
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or id(node) in scoped:
            continue
        if ast.unparse(node.func) not in ("httpx.AsyncClient", "httpx.Client", "AsyncClient"):
            continue
        limits = next((k.value for k in node.keywords if k.arg == "limits"), None)
        if limits is None or ast.unparse(limits) != "peer_limits()":
            lines.append(node.lineno)
    return lines


def test_ws03f5_every_long_lived_client_takes_the_peer_limits() -> None:
    sources = [p for base in ("src", "services", "infrastructure") for p in (ROOT / base).rglob("*.py")
               if "tests" not in p.parts and "solace_testing" not in p.parts]
    offenders = {rel: lines for p in sources if (rel := p.relative_to(ROOT).as_posix()) not in NOT_A_PEER_CLIENT
                 and (lines := _long_lived_clients(p))}
    assert offenders == {}


# --- a real uvicorn and the real client classes ----------------------------------------------------------------------

DELAY = 0.25   # each direction of the link, so that a request can cross the server's close on the way
PAUSE = UVICORN_DEFAULT_SECONDS - DELAY   # idle time at the client: the request arrives after a 5 s server closed


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def _uvicorn(*flags: str):
    port = _free_port()
    proc = subprocess.Popen(  # noqa: S603 - this interpreter, and the flags of our own Dockerfile
        [sys.executable, "-m", "uvicorn", "keepalive_probe_app:app", "--app-dir", str(Path(__file__).parent),
         "--host", "127.0.0.1", "--port", str(port), *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                httpx.get(f"http://127.0.0.1:{port}/live", timeout=1, trust_env=False).raise_for_status()
                break
            except httpx.HTTPError:
                assert proc.poll() is None and time.monotonic() < deadline, "uvicorn did not start"
                time.sleep(0.1)
        yield port, proc
    finally:
        proc.kill()
        proc.communicate(timeout=15)


def _image_flags() -> list[str]:
    return dockerfiles.uvicorn_flags(dockerfiles.parse(ROOT / "services/orchestrator_service/Dockerfile"))


@contextlib.asynccontextmanager
async def _slow_link(port: int):
    """A TCP relay to ``port`` that delivers every byte, and the close, ``DELAY`` seconds late."""
    tasks: set[asyncio.Task] = set()

    async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        queue: asyncio.Queue = asyncio.Queue()

        async def read() -> None:
            data = b"-"
            while data:
                try:
                    data = await reader.read(65536)
                except OSError:
                    data = b""
                queue.put_nowait((asyncio.get_running_loop().time() + DELAY, data))

        async def write() -> None:
            while True:
                due, data = await queue.get()
                await asyncio.sleep(max(0.0, due - asyncio.get_running_loop().time()))
                if not data:
                    writer.close()
                    return
                writer.write(data)

        await asyncio.gather(read(), write())

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        tasks.add(asyncio.current_task())
        up_reader, up_writer = await asyncio.open_connection("127.0.0.1", port)
        await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer))

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    try:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    finally:
        server.close()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _twice(send) -> str:
    """Two POSTs with ``PAUSE`` between them: "ok", or what the second one failed with."""
    await send()
    await asyncio.sleep(PAUSE)
    try:
        await send()
    except httpx.TransportError as e:
        return type(e).__name__
    return "ok"


async def test_ws03f5_the_link_reproduces_the_lost_post() -> None:
    """The control of the two tests below: httpx's own 5 s against uvicorn's own 5 s loses the request."""
    with _uvicorn("--no-access-log") as (port, _):
        async with _slow_link(port) as url, httpx.AsyncClient(base_url=url, trust_env=False) as client:
            async def send() -> None:
                (await client.post("/x", json={})).raise_for_status()

            assert await _twice(send) == "RemoteProtocolError"


async def test_ws03f5_the_image_flags_keep_a_client_with_5s_expiry_safe() -> None:
    with _uvicorn(*_image_flags()) as (port, _):
        async with _slow_link(port) as url, httpx.AsyncClient(base_url=url, trust_env=False) as client:
            async def send() -> None:
                (await client.post("/x", json={})).raise_for_status()

            assert await _twice(send) == "ok"


class _Tokens:
    def get_or_create_token(self, *args):
        return type("Credentials", (), {"token": "synthetic"})()


async def test_ws03f5_the_client_classes_lose_nothing_against_a_5s_server(monkeypatch) -> None:
    """A rolling deploy: the peer still closes idle connections after uvicorn's default."""
    from services.orchestrator_service.src.infrastructure import clients
    from services.orchestrator_service.src.langgraph import crisis_screen
    from solace_security.service_auth import ServiceAuthenticatedClient

    async def no_auth(*args, **kwargs) -> dict:
        return {}

    monkeypatch.setattr(clients, "service_auth_headers", no_auth)
    monkeypatch.setattr(crisis_screen, "service_auth_headers", no_auth)

    with _uvicorn("--no-access-log") as (port, _):
        async with _slow_link(port) as url:
            base = clients.BaseServiceClient(clients.ClientConfig(base_url=url, max_retries=0))
            agent = clients.AgentHttpClient(service="therapy-service", base_url=url, timeout_seconds=30)
            screen = crisis_screen.SafetyCheckClient(url, timeout_seconds=30)
            authed = ServiceAuthenticatedClient("orchestrator-service", _Tokens(), base_url=url)

            async def by_base() -> None:
                answer = await base.post("/x", {})
                if not answer.success:
                    raise httpx.RemoteProtocolError(answer.error or "failed")

            async def by_agent() -> None:
                (await agent.post_json("/x", {}, user_id=None)).raise_for_status()

            async def by_screen() -> None:
                check = await screen.check(user_id=str(uuid4()), session_id=str(uuid4()), turn_id=uuid4(),
                                           content="synthetic", channel="chat")
                # the probe answers without a level, which reads as "error" after a delivered request
                if reasons.pop() != "unreadable_level":
                    raise httpx.RemoteProtocolError(check.status)

            reasons: list[str] = []
            monkeypatch.setattr(screen, "_failed", lambda status, reason, turn_id: (
                reasons.append(reason), crisis_screen.failed_check(status))[1])

            async def by_authed() -> None:
                (await authed.post("/x", json={})).raise_for_status()

            names = ("BaseServiceClient", "AgentHttpClient", "SafetyCheckClient", "ServiceAuthenticatedClient")
            try:
                results = await asyncio.gather(*(_twice(f) for f in (by_base, by_agent, by_screen, by_authed)))
            finally:
                for close in (base.close, agent.aclose, screen.aclose, authed.close):
                    await close()
    assert dict(zip(names, results, strict=True)) == dict.fromkeys(names, "ok")


# --- shutdown --------------------------------------------------------------------------------------------------------

def test_ws03f5_sigterm_ends_the_server_at_once_with_idle_connections_open() -> None:
    with _uvicorn(*_image_flags()) as (port, proc):
        connections = [http.client.HTTPConnection("127.0.0.1", port, timeout=10) for _ in range(20)]
        try:
            for conn in connections:
                conn.request("GET", "/live")
                assert conn.getresponse().read()
            started = time.monotonic()
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=15)
            assert time.monotonic() - started < 10
            assert all(conn.sock.recv(1) == b"" for conn in connections)   # the server closed every idle one
        finally:
            for conn in connections:
                conn.close()
