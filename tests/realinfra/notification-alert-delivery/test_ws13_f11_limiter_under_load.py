"""WS-13.F11 on a real Redis: a flood of one address must not make Redis seem down, because the limiter then opens the crisis
alerts to the flood and answers every sign-in with 503."""
from __future__ import annotations

import asyncio
import json
import socket
import sys
from collections import Counter
from contextlib import asynccontextmanager

import httpx
import pytest
import redis.asyncio as redis_asyncio
import uvicorn
from fastapi import APIRouter
from notification_fakes import FixedClock

from solace_infrastructure.runtime import ServiceRuntimeSpec, create_service_app
from solace_security.rate_limit import install_rate_limiting
from src import main
from src.api import crisis_router
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

LINK = "/api/v1/notifications/crisis-alerts/ack/synthetic-token"
LOGIN = "/api/v1/auth/login"
CONNECTIONS, SECONDS = 2500, 6
# Every connection of one address asks again as soon as it has its answer. Prints how many answers there were of each status.
FLOOD = """
import asyncio, collections, json, sys, time
port, count, method, path, ends = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], time.monotonic() + float(sys.argv[5])
codes = collections.Counter()
ask = f"{method} {path} HTTP/1.1\\r\\nHost: x\\r\\nX-Forwarded-For: 203.0.113.9\\r\\nContent-Length: 0\\r\\n\\r\\n".encode()
async def one():
    while time.monotonic() < ends:
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            while time.monotonic() < ends:
                writer.write(ask)
                head = await reader.readuntil(b"\\r\\n\\r\\n")
                codes[int(head[9:12])] += 1
                await reader.readexactly(int(head.lower().split(b"content-length: ")[1].split(b"\\r")[0]))
            writer.close()
        except (OSError, EOFError):
            await asyncio.sleep(0.05)
async def main():
    await asyncio.gather(*(one() for _ in range(count)))
    print(json.dumps(codes))
asyncio.run(main())
"""

auth_router = APIRouter()


@auth_router.post(LOGIN)
async def login() -> dict[str, str]:
    return {}


@asynccontextmanager
async def _served(monkeypatch, redis_url, spec, router):
    """The app of ``spec`` with its limiter, on uvicorn and on a Redis client as the runtime builds it. Yields the port."""
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    monkeypatch.delenv("REDIS_URL", raising=False)
    app = create_service_app(spec, lifespan=main.lifespan, routers=[(router, "")], title="t")
    client = redis_asyncio.from_url(redis_url, decode_responses=True, socket_connect_timeout=5, socket_timeout=5)
    install_rate_limiting(app, spec, force=True, redis_client=client)
    app.state.crisis_alerts, app.state.clock = InMemoryCrisisAlertRepository(), FixedClock()
    sock = socket.create_server(("127.0.0.1", 0), backlog=2048)
    server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="critical", access_log=False))
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        yield sock.getsockname()[1]
    finally:
        server.should_exit = True
        await serving
        await client.aclose()


async def _flood(port: int, method: str, path: str) -> tuple[Counter, Counter]:
    """The statuses that the flood got, and those of callers at other addresses meanwhile."""
    flood = await asyncio.create_subprocess_exec(sys.executable, "-c", FLOOD, str(port), str(CONNECTIONS), method, path, str(SECONDS),
                                                 stdout=asyncio.subprocess.PIPE)
    others: Counter = Counter()
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=30) as client:
        for number in range(15):
            others[(await client.request(method, path, headers={"X-Forwarded-For": f"198.51.100.{number}"})).status_code] += 1
            await asyncio.sleep(0.3)
    printed, _ = await flood.communicate()
    codes = Counter({int(code): count for code, count in json.loads(printed).items()})
    print(f"{path}: flood {dict(codes)}, others {dict(others)}")
    return codes, others


async def test_a_flood_of_links_gets_its_60_a_minute_and_no_more(monkeypatch, redis_url) -> None:
    async with _served(monkeypatch, redis_url, main.SPEC, crisis_router) as port:
        codes, others = await _flood(port, "GET", LINK)
    assert codes.pop(429) > CONNECTIONS / 2
    assert 0 < codes.total() <= 60 and set(codes) == {404}
    assert others == {404: 15}  # the page "link not valid": a clinician elsewhere gets through


async def test_a_flood_of_logins_is_refused_and_not_taken_for_an_outage(monkeypatch, redis_url) -> None:
    spec = ServiceRuntimeSpec(service_name="user-service", environment="development", rate_limited=True, edge=True)
    async with _served(monkeypatch, redis_url, spec, auth_router) as port:
        codes, others = await _flood(port, "POST", LOGIN)
    # The process is so busy that a call of Redis can still be late: a few 503 remain, also for the others.
    assert codes[200] <= 20 and codes[429] > 20 * codes[503]
    assert others[200] > 10
