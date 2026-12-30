"""WS-13.F11: the browser app reaches the crisis alerts through the repository's Caddyfile in the pinned image.

Behind it runs the app of notification-service as ``main`` builds it, on a port of this host, with its stores in memory.
"""
from __future__ import annotations

import asyncio
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import statistics
import subprocess
import sys
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import asyncpg
import httpx
import pytest
import pytest_asyncio
import structlog
import uvicorn

import notification_repo_contract as contract
from notification_fakes import FixedClock
from solace_infrastructure.database.connection_manager import init_connection
from solace_infrastructure.runtime import create_service_app
from solace_infrastructure.runtime.bootstrap import ServiceRuntime
from solace_infrastructure.runtime.logging import configure_service_logging
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_security.rate_limit import install_rate_limiting
from src import main
from src.api import crisis_router
from src.api import router as notification_router
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository, PostgresCrisisAlertRepository
from tests.deploy.conftest import CADDY_IMAGE, REPO, _free_port

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

ALERTS = "/api/v1/notifications/crisis-alerts"
APP_ORIGIN = "https://app.example.test"
EDGE_ENV = {"CADDY_API_SITE": "http://api.localhost:8088", "CADDY_AUTH_SITE": "http://auth.localhost:8088", "DOMAIN": "localhost",
            "CADDY_ADMIN_EMAIL": "dev-ops@example.invalid",
            "BASIC_AUTH_HASH": "$2a$14$Zkx19XLiW6VYouLHR5NmfOFU0z2GTNmpkT/5qqR7hx4IjWJPDhjvG"}


def _strict_limits() -> list[str]:
    """What the strict compose file gives the edge, as arguments of docker: a flood can fill or stall it before the service."""
    caddy = re.search(r"^  caddy:\n(.*?)^  \S", (REPO / "docker-compose.prod.yml").read_text(encoding="utf-8"), re.M | re.S)[1]
    cpus, memory = re.search(r'cpus: "([\d.]+)"\n +memory: (\d+[MG])\b', caddy).groups()
    soft = re.search(r"GOMEMLIMIT: (\S+)", caddy)
    return ["--cpus", cpus, "-m", memory, "--memory-swap", memory, *(["-e", f"GOMEMLIMIT={soft[1]}"] if soft else [])]


STRICT_LIMITS = _strict_limits()


def _docker(*args: str, check: bool = True) -> None:
    # S603: a docker argv list (no shell) built from the test's own literals
    subprocess.run([shutil.which("docker") or "docker", *args], check=check, capture_output=True, timeout=120)  # noqa: S603


async def _name_the_site(request: httpx.Request) -> None:
    request.extensions["sni_hostname"] = "api.localhost"


@pytest_asyncio.fixture(loop_scope="session")
async def edge(tmp_path, monkeypatch, request):
    """A client of the edge, with the stores of the service behind it. With the parameter "https" the edge speaks HTTP/2 too;
    with "http, any cpu" only its memory is limited, because a slow edge hides what gets through to the service."""
    scheme, _, any_cpu = getattr(request, "param", "http").partition(", ")
    addresses = {name: value.replace("http://", f"{scheme}://") for name, value in EDGE_ENV.items()}
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", APP_ORIGIN)
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")  # as in strict: Caddy appends the address of the client
    monkeypatch.delenv("REDIS_URL", raising=False)
    logged = structlog.get_config()
    configure_service_logging(main.SPEC)  # as the runtime does it: a log line takes more time than all else of a refusal
    app = create_service_app(main.SPEC, lifespan=main.lifespan, title="t", routers=[(notification_router, ""), (crisis_router, "")])
    install_rate_limiting(app, main.SPEC, force=True)
    app.state.reached = reached = []  # (method, path) of every request that the edge let through to the service

    async def recorded(scope, receive, send):
        reached.append((scope.get("method", scope["type"]), scope["path"]))
        if scope["path"] != "/live":
            app.state.headers = dict(scope["headers"])
        await app(scope, receive, send)

    app.state.runtime = ServiceRuntime(main.SPEC)  # for /live, which Caddy asks; the lifespan is off
    app.state.crisis_alerts, app.state.clock = InMemoryCrisisAlertRepository(), FixedClock()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uuid4()), token_type=TokenType.ACCESS, roles=["clinician"], permissions=[], mfa=True)
    sock = socket.create_server(("0.0.0.0", 0))  # noqa: S104 - the container reaches it on the address of the docker bridge
    server = uvicorn.Server(uvicorn.Config(recorded, lifespan="off", log_level="critical", access_log=False))
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    text = (REPO / "Caddyfile").read_text(encoding="utf-8")
    assert text.count("notification-service:8003") == 1
    caddyfile = tmp_path / "Caddyfile"
    caddyfile.write_text(text.replace("notification-service:8003", f"host.docker.internal:{sock.getsockname()[1]}"), encoding="utf-8")
    port, name = _free_port(), f"ws13f11-{secrets.token_hex(4)}"
    try:
        await asyncio.to_thread(
            _docker, "run", "-d", "--name", name, "--add-host", "host.docker.internal:host-gateway", "-p", f"127.0.0.1:{port}:8088",
            "-v", f"{caddyfile.as_posix()}:/etc/caddy/Caddyfile:ro", *(a for k, v in addresses.items() for a in ("-e", f"{k}={v}")),
            *STRICT_LIMITS[2 if any_cpu else 0:], CADDY_IMAGE)
        async with httpx.AsyncClient(base_url=f"{scheme}://127.0.0.1:{port}", trust_env=False, timeout=30, verify=False,  # noqa: S501 - its own CA
                                     headers={"Host": "api.localhost:8088"}, event_hooks={"request": [_name_the_site]}) as client:
            app.state.edge = name
            deadline = time.monotonic() + 60
            while True:
                try:
                    if (await client.get(f"{ALERTS}/ack/unknown")).status_code == 404:
                        break
                except httpx.TransportError:
                    pass
                assert time.monotonic() < deadline, "the edge did not come up"
                await asyncio.sleep(0.3)
            yield client, app
    finally:
        await asyncio.to_thread(_docker, "rm", "-f", "-v", name, check=False)
        server.should_exit = True
        await serving
        structlog.configure(**logged)


async def test_the_browser_app_handles_an_alert_through_the_edge(edge) -> None:
    client, app = edge
    episode = await contract.open_episode(app.state.crisis_alerts, app.state.clock)
    level = {"level": episode.max_level}
    for method, path, body in (("GET", f"{ALERTS}?status=open", None), ("POST", f"{ALERTS}/{episode.alert_id}/acknowledge", level),
                               ("POST", f"{ALERTS}/{episode.alert_id}/resolve", level)):
        preflight = await client.options(path, headers={"Origin": APP_ORIGIN, "Access-Control-Request-Method": method,
                                                        "Access-Control-Request-Headers": "authorization,content-type"})
        assert (preflight.status_code, preflight.headers["access-control-allow-origin"]) == (200, APP_ORIGIN), path
        answer = await client.request(method, path, json=body, headers={"Origin": APP_ORIGIN})
        assert (answer.status_code, answer.headers["access-control-allow-origin"]) == (200, APP_ORIGIN), path
        assert str(episode.alert_id) in answer.text


def _ask_with_a_broken_body(port: int, method: str, path: str) -> bytes:
    """The status line for one request whose chunk is malformed, and how the edge ends it."""
    with socket.create_connection(("127.0.0.1", port), timeout=30) as conn:
        conn.sendall(f"{method} {path} HTTP/1.1\r\nHost: api.localhost:8088\r\nTransfer-Encoding: chunked\r\n\r\nZZ\r\n".encode())
        return conn.recv(100).split(b"\r\n")[0]


@pytest.mark.parametrize("method", ["GET", "POST", "PUT"])
async def test_a_request_that_breaks_off_by_itself_is_not_repeated(edge, method) -> None:
    """The edge repeated a failed GET for 10 s: 41 requests for one, and none of them was held back."""
    client, app = edge
    app.state.reached.clear()
    path = f"{ALERTS}/ack/x"
    began = time.monotonic()
    line = await asyncio.to_thread(_ask_with_a_broken_body, client.base_url.port, method, path)
    print(method, line, app.state.reached.count((method, path)))
    assert app.state.reached.count((method, path)) <= 1 and time.monotonic() - began < 5


async def test_a_flood_of_links_is_refused_for_the_address_that_caddy_reports(edge) -> None:
    client, _ = edge
    spoofed = [(await client.get(f"{ALERTS}/ack/{n}", headers={"X-Forwarded-For": f"203.0.113.{n}"})).status_code for n in range(61)]
    assert spoofed[0] == 404 and spoofed[-1] == 429  # the fixture has used some of the 60
    assert (await client.get(f"{ALERTS}?status=open")).status_code == 200  # the other routes have their own


async def test_a_body_that_no_alert_needs_is_refused_with_an_answer_the_app_can_read(edge) -> None:
    client, _ = edge
    answer = await client.post(f"{ALERTS}/{uuid4()}/acknowledge", content=b"x" * 20_000, headers={"Origin": APP_ORIGIN})
    assert (answer.status_code, answer.headers["access-control-allow-origin"]) == (413, APP_ORIGIN)


async def test_a_much_larger_body_ends_at_the_edge(edge) -> None:
    client, app = edge
    app.state.reached.clear()
    path = f"{ALERTS}/{uuid4()}/acknowledge"
    codes = [(await client.post(path, content=b"x" * size)).status_code for size in (29_999, 30_000, 100_000, 1_000_000)]
    assert codes == [413] * 4 and app.state.reached.count(("POST", path)) == 1


def _chunks(size: int):
    for _ in range(size // 1000):
        yield b"x" * 1000


async def test_a_body_of_unknown_length_ends_at_the_edge_too(edge) -> None:
    """Of an address that is over its limit, so the service reads on while it holds the refusal back. The memory case below
    is only a rough bound: this one shows for certain that the rest of a large body stays outside."""
    client, _ = edge
    path = f"{ALERTS}/{uuid4()}/acknowledge"
    codes = await asyncio.to_thread(_ask_as_is, client.base_url.port, "POST", path, 62, **{"Content-Length": "0"})
    answers = [await asyncio.to_thread(
        httpx.post, f"{client.base_url}{path}", content=_chunks(size), trust_env=False, timeout=30,
        headers={"Host": "api.localhost:8088", "Origin": APP_ORIGIN}) for size in (20_000, 400_000)]
    print([(answer.status_code, answer.headers.get("connection")) for answer in answers])
    assert codes[-1] == 429 and [answer.status_code for answer in answers] == [429, 413]


def _ask_as_is(port: int, method: str, path: str, count: int, **headers: str) -> list[int]:
    """The statuses of ``count`` requests with this very path: no client-side normalisation."""
    codes = []
    for _ in range(count):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            for name, value in {"Host": "api.localhost:8088", **headers}.items():
                conn.putheader(name, value)
            conn.endheaders()
            codes.append(conn.getresponse().status)
        finally:
            conn.close()
    return codes


OTHER_WAYS = {  # requests that Caddy matches to the route, or that the service answers without its limiter
    "upper-case": ("GET", f"{ALERTS.replace('api', 'API')}/ack/x", {}),
    "upper-case-list": ("GET", ALERTS.replace("crisis", "Crisis"), {}),
    "double-slash": ("GET", f"/{ALERTS}/ack/x", {}),
    "inner-double-slash": ("GET", f"{ALERTS.replace('/v1/', '/v1//')}/ack/x", {}),
    "dot-segment": ("GET", f"/x/..{ALERTS}/ack/x", {}),
    "encoded-dot-segment": ("GET", f"/x/%2e%2e{ALERTS}/ack/x", {}),
    "single-dot": ("GET", f"/.{ALERTS}/ack/x", {}),
    "encoded-letter": ("GET", f"{ALERTS.replace('crisis', '%63risis')}/ack/x", {}),
    "double-slash-below": ("GET", f"{ALERTS}//ack/x", {}),
    "options": ("OPTIONS", f"{ALERTS}/ack/x", {}),
    "options-with-an-origin-only": ("OPTIONS", f"{ALERTS}/ack/x", {"Origin": APP_ORIGIN}),
    "websocket": ("GET", f"{ALERTS}/ack/x", {"Connection": "Upgrade", "Upgrade": "websocket", "Sec-WebSocket-Version": "13",
                                             "Sec-WebSocket-Key": "c3ludGhldGljLWtleS0xMg=="}),
}


@pytest.mark.parametrize("way", OTHER_WAYS)
async def test_no_other_way_to_ask_gets_round_the_limiter(edge, way) -> None:
    """Either the edge answers itself, or the service counts the request like any other."""
    client, app = edge
    method, path, headers = OTHER_WAYS[way]
    app.state.reached.clear()
    codes = await asyncio.to_thread(_ask_as_is, client.base_url.port, method, path, 62, **headers)
    reached = [entry for entry in app.state.reached if entry[1] != "/live"]
    print(way, sorted(set(codes)), len(reached))
    assert 429 in codes or not reached, (codes[-1], reached[-1])


HOLD_BACK_THE_LAST_BYTE = """
import asyncio, sys
port, count, size, path, length = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
length = f"Content-Length: {size}\\r\\n\\r\\n" if length == "stated" else f"Transfer-Encoding: chunked\\r\\n\\r\\n{size:x}\\r\\n"
async def one():
    try:
        _, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(f"POST {path} HTTP/1.1\\r\\nHost: api.localhost:8088\\r\\n{length}".encode() + b"x" * (size - 1))
        await asyncio.wait_for(writer.drain(), 10)
        return writer
    except (OSError, TimeoutError):
        pass
async def main():
    open_ones = await asyncio.gather(*(one() for _ in range(count)))
    await asyncio.sleep(3)
asyncio.run(main())
"""


def _rss_mb() -> int:
    return int(re.search(r"^VmRSS:\s+(\d+) kB", Path("/proc/self/status").read_text(encoding="ascii"), re.MULTILINE)[1]) // 1024


@pytest.mark.parametrize("edge", ["http, any cpu"], indirect=True)
@pytest.mark.parametrize("length", ["stated", "unknown"])
async def test_refusals_that_are_held_back_do_not_fill_the_memory(edge, length) -> None:
    """3000 bodies of an address that is already over its limit. The service runs in this process, its limit is 512 MB."""
    client, _ = edge
    path = f"{ALERTS}/{uuid4()}/acknowledge"
    codes = await asyncio.to_thread(_ask_as_is, client.base_url.port, "POST", path, 62, **{"Content-Length": "0"})
    assert codes[-1] == 429
    before = most = _rss_mb()
    flood = await asyncio.create_subprocess_exec(sys.executable, "-c", HOLD_BACK_THE_LAST_BYTE, str(client.base_url.port), "3000",
                                                 "990000", path, length)
    while flood.returncode is None:
        most = max(most, _rss_mb())
        await asyncio.sleep(0.05)
    print(f"{before} MB, {most - before} MB more")
    assert flood.returncode == 0 and most - before < 100
    assert (await client.post(path, content=b"{}")).status_code in (200, 404, 429)  # the service still answers


# Every connection sends the request on stdin again as soon as it has its answer. Prints how many answers there were of each status.
FLOOD = """
import asyncio, collections, json, sys, time
port, count, ends = int(sys.argv[1]), int(sys.argv[2]), time.monotonic() + float(sys.argv[3])
ask, codes = sys.stdin.buffer.read(), collections.Counter()
async def one():
    while time.monotonic() < ends:
        writer = None
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            while time.monotonic() < ends:
                writer.write(ask)
                head = (await asyncio.wait_for(reader.readuntil(b"\\r\\n\\r\\n"), 60)).lower()
                codes[int(head[9:12])] += 1
                if b"connection: close" in head or b"content-length: " not in head:
                    break
                await reader.readexactly(int(head.split(b"content-length: ")[1].split(b"\\r")[0]))
        except (OSError, EOFError, TimeoutError):
            await asyncio.sleep(0.05)
        if writer:
            writer.close()
async def main():
    await asyncio.gather(*(one() for _ in range(count)))
    print(json.dumps(codes))
asyncio.run(main())
"""


@asynccontextmanager
async def _flood(client: httpx.AsyncClient, count: int, request: str, headers: dict[str, str], body: str = "", *, seconds: int = 10):
    """``count`` connections of one address that ask all the time. Yields the statuses, which are there after the block."""
    lines = [f"{request} HTTP/1.1", "Host: api.localhost:8088", *(f"{name}: {value}" for name, value in headers.items()), "", body]
    flood = await asyncio.create_subprocess_exec(sys.executable, "-c", FLOOD, str(client.base_url.port), str(count), str(seconds),
                                                 stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    ended = asyncio.create_task(flood.communicate("\r\n".join(lines).encode()))
    codes: Counter = Counter()
    try:
        yield codes
        codes.update({int(code): number for code, number in json.loads((await ended)[0]).items()})
    finally:
        if flood.returncode is None:
            flood.kill()
        await asyncio.gather(ended, return_exceptions=True)


ACKNOWLEDGE = f"POST {ALERTS}/5f1c7f0e-0000-4000-8000-000000000001/acknowledge"
PREFLIGHT = {"Origin": APP_ORIGIN, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization"}
FLOODS = {  # connections, request, headers, body
    "links": (2000, f"GET {ALERTS}/ack/x", {}, ""),
    "one-byte-of-unknown-length": (2000, ACKNOWLEDGE, {"Transfer-Encoding": "chunked"}, "1\r\nx\r\n0\r\n\r\n"),
    "link-with-one-byte-of-unknown-length": (2000, f"GET {ALERTS}/ack/x", {"Transfer-Encoding": "chunked"}, "1\r\nx\r\n0\r\n\r\n"),
    "33-kb-of-unknown-length": (2000, ACKNOWLEDGE, {"Transfer-Encoding": "chunked"}, f"8235\r\n{'x' * 33333}\r\n0\r\n\r\n"),
    "body-of-29-kb": (2000, ACKNOWLEDGE, {"Content-Length": "29000"}, "x" * 29000),
    "preflight": (3000, f"OPTIONS {ALERTS}/x/acknowledge", PREFLIGHT, ""),
}


@pytest.mark.parametrize("flood", FLOODS)
async def test_a_flood_of_one_address_leaves_the_pager_its_time(edge, pg_migrated, flood) -> None:
    """The store part of a detection, which shares the event loop with the refusals. A page takes several such steps in 30 s."""
    client, _ = edge
    took: list[float] = []
    async with asyncpg.create_pool(pg_migrated.dsn_app, min_size=1, max_size=8, init=init_connection) as pool:
        repo = PostgresCrisisAlertRepository(pool)
        async with _flood(client, *FLOODS[flood]) as codes:
            await asyncio.sleep(2)
            ends = time.monotonic() + 7
            while time.monotonic() < ends:
                began, user = time.monotonic(), uuid4()
                async with repo.transaction() as tx:
                    await repo.lock_user(tx, user)
                    await repo.find_by_correlation(tx, user, uuid4())
                    assert await repo.latest_for_user(tx, user) is None
                took.append(time.monotonic() - began)
                await asyncio.sleep(0.05)
    print(f"{flood}: {dict(codes)}, a detection {statistics.median(took) * 1000:.0f} ms, at most {max(took) * 1000:.0f} ms, load {os.getloadavg()[0]:.0f}")
    assert codes.total() > 100
    assert statistics.median(took) < 0.5


@pytest.mark.parametrize("connections,headers,reaches_the_service", [
    (400, {f"X-A{number}": "y" * 112_500 for number in range(8)}, False), (1000, {f"h{number}": "" for number in range(1800)}, True)],
    ids=["900 KB", "1800 small ones"])
async def test_the_headers_of_refusals_that_are_held_back_do_not_fill_the_memory(edge, connections, headers, reaches_the_service) -> None:
    client, app = edge
    app.state.reached.clear()
    before = most = _rss_mb()
    async with _flood(client, connections, f"GET {ALERTS}/ack/x", headers, seconds=5) as codes:
        for _ in range(120):
            most = max(most, _rss_mb())
            await asyncio.sleep(0.05)
    print(f"{before} MB, {most - before} MB more, {dict(codes)}")
    assert most - before < 100
    assert any(path != "/live" for _, path in app.state.reached) is reaches_the_service


async def test_only_the_headers_that_the_service_reads_get_through(edge) -> None:
    client, app = edge
    await client.get(f"{ALERTS}?status=open", headers={"X-Synthetic": "1", "Cookie": "a=b", "X-Forwarded-For": "203.0.113.9"})
    plain = app.state.headers
    token = f"Bearer {'x' * 8000}"  # much longer than an access token
    assert (await client.get(f"{ALERTS}?status=open", headers={"Authorization": token, "Origin": APP_ORIGIN})).status_code == 200
    assert not {b"x-synthetic", b"cookie", b"authorization", b"origin", b"access-control-request-method"} & set(plain)
    assert plain[b"host"] == b"api.localhost:8088" and plain[b"x-forwarded-for"] != b"203.0.113.9"
    assert (app.state.headers[b"authorization"], app.state.headers[b"origin"]) == (token.encode(), APP_ORIGIN.encode())


# One address that asks for a link and leaves after 0.1 s, again and again. Prints how many times it asked.
LEAVE = """
import asyncio, ssl, sys, time
port, ends, path, sent = int(sys.argv[1]), time.monotonic() + float(sys.argv[2]), sys.argv[3].encode(), 0

async def one():  # 30 connections: about 300 requests a second
    global sent
    while time.monotonic() < ends:
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"GET " + path + b" HTTP/1.1\\r\\nHost: api.localhost:8088\\r\\n\\r\\n")
            sent += 1
            await asyncio.sleep(0.1)
            writer.close()
        except OSError:
            await asyncio.sleep(0.1)

def frame(kind, flags, stream, payload):
    return len(payload).to_bytes(3, "big") + bytes([kind, flags]) + stream.to_bytes(4, "big") + payload

async def streams():  # one HTTP/2 connection at a time, with 250 requests: the edge runs no more of them at once for one
    global sent
    tls = ssl.create_default_context()
    tls.check_hostname, tls.verify_mode = False, ssl.CERT_NONE
    tls.set_alpn_protocols(["h2"])
    site = b"api.localhost:8088"
    ask = b"\\x82\\x87\\x01" + bytes([len(site)]) + site + b"\\x04" + bytes([len(path)]) + path  # GET, https, :authority, :path
    while time.monotonic() < ends:
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port, ssl=tls, server_hostname="api.localhost")
            writer.write(b"PRI * HTTP/2.0\\r\\n\\r\\nSM\\r\\n\\r\\n" + frame(4, 0, 0, b"")
                         + b"".join(frame(1, 5, number, ask) for number in range(1, 501, 2)))
            sent += 250
            await asyncio.sleep(0.1)
            writer.close()
        except OSError:
            await asyncio.sleep(0.1)

async def main():
    await asyncio.gather(*([streams()] if sys.argv[4] == "https" else [one() for _ in range(30)]))
    print(sent)
asyncio.run(main())
"""


@pytest.mark.parametrize("edge", ["http", "https"], indirect=True)
async def test_an_address_that_never_waits_for_its_answer_does_not_get_the_edge_killed(edge) -> None:
    """Caddy keeps a request open until the service has answered, also when its client has left. The refusals that the limiter
    held back piled up there, above the memory limit of the strict compose file. Then nobody reaches chat or sign-in."""
    client, app = edge
    flood = await asyncio.create_subprocess_exec(sys.executable, "-c", LEAVE, str(client.base_url.port), "40", f"{ALERTS}/ack/x",
                                                 client.base_url.scheme, stdout=asyncio.subprocess.PIPE)
    asked = int((await flood.communicate())[0])
    # S603: a docker argv list (no shell) built from the test's own literals
    state = json.loads(subprocess.run([shutil.which("docker") or "docker", "inspect", "-f", "{{json .State}}", app.state.edge],  # noqa: S603
                                      check=True, capture_output=True, timeout=60).stdout)
    print(f"{client.base_url.scheme}: asked {asked} times, killed: {state['OOMKilled']}")
    assert (state["OOMKilled"], state["Running"]) == (False, True)
    assert asked > 5000
    # it still answers. 429, because without Redis the limiter of this test counts the refusals too, all in one bucket
    assert (await client.get(f"{ALERTS}?status=open")).status_code in (200, 429)
