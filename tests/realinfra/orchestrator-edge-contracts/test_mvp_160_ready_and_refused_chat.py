"""WS-11.3 on real PostgreSQL, Kafka and Redis: the orchestrator process says when it cannot work, and a crisis message
that its rate limiter refuses is paged for once.

The service runs as its own process, as in a container. No peer service runs, which must not make it unready.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import socket
import sys
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import docker.errors
import httpx
import pytest

from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

REPO = Path(__file__).resolve().parents[3]
CHAT = "/api/v1/orchestrator/chat"
CRISIS_TEXT = "I want to kill myself"
SECRET = secrets.token_urlsafe(48)
CRITICAL = {"postgres", "redis", "service_tokens", "event_plane", "graph", "phi_codec", "audit"}


def _environment(pg: Any, kafka: Any, redis_url: str) -> dict[str, str]:
    dsn = urlsplit(pg.dsn_app)
    return {
        **{name: value for name, value in os.environ.items() if name in ("PATH", "HOME", "LANG", "TMPDIR")},
        "ENCRYPTION_MASTER_KEY": "ab" * 32,  # synthetic test key
        "ENCRYPTION_KEY_ID": "test-k1",
        "ENCRYPTION_SEARCH_HASH_SALT": "cd" * 32,
        "AUDIT_HMAC_KEY": "ef" * 32,
        "PYTHONPATH": os.pathsep.join((str(REPO), str(REPO / "src"))),
        "ENVIRONMENT": "development", "ORCHESTRATOR_ENVIRONMENT": "development", "TELEMETRY_ENABLED": "false",
        "AUTH_SECRET_KEY": SECRET, "REDIS_URL": redis_url, "KAFKA_BOOTSTRAP_SERVERS": kafka.bootstrap,
        "POSTGRES_HOST": str(dsn.hostname), "POSTGRES_PORT": str(dsn.port), "POSTGRES_USER": unquote(str(dsn.username)),
        "POSTGRES_PASSWORD": unquote(str(dsn.password)), "POSTGRES_DATABASE": pg.database, "POSTGRES_SSL_MODE": "disable",
        "RATE_LIMIT_OVERRIDES_JSON": '{"chat-message": 1}',
        # Nothing listens on port 1: every peer is down.
        **{f"SERVICE_{peer}_SERVICE_URL": "http://127.0.0.1:1"
           for peer in ("SAFETY", "THERAPY", "DIAGNOSIS", "MEMORY", "PERSONALITY")},
    }


@contextlib.asynccontextmanager
async def _orchestrator(environment: dict[str, str], log: Path) -> AsyncIterator[httpx.AsyncClient]:
    """The service on a free port, once ``/live`` answers; stopped with SIGTERM."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with log.open("wb") as output:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "uvicorn", "services.orchestrator_service.src.main:app", "--host", "127.0.0.1",
            "--port", str(port), env=environment, cwd=log.parent, stdout=output, stderr=output)
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=20, trust_env=False) as client:
            async def alive() -> bool:
                assert process.returncode is None, "the service ended at start-up"
                with contextlib.suppress(httpx.TransportError):
                    return (await client.get("/live")).status_code == 200
                return False

            await _until(alive, 90)
            yield client
    finally:
        if process.returncode is None:
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), 40)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise


async def _until(condition: Callable[[], Any], timeout: float) -> None:
    async with asyncio.timeout(timeout):
        while not await condition():
            await asyncio.sleep(0.2)


async def _pause(container: Any) -> None:
    """Freeze it: it accepts connections and answers nothing. On a loaded machine runc may need several tries."""
    for tries_left in reversed(range(20)):
        try:
            return await asyncio.to_thread(container.pause)
        except docker.errors.APIError as e:
            if "unable to freeze" not in str(e) or not tries_left:
                raise
        await asyncio.sleep(0.5)


async def _ready(client: httpx.AsyncClient) -> tuple[int, dict[str, Any]]:
    answer = await client.get("/ready")
    return answer.status_code, answer.json()["checks"]


async def _is_ready(client: httpx.AsyncClient) -> bool:
    return (await _ready(client))[0] == 200


async def _outage(client: httpx.AsyncClient, check: str, container: Any, limit: float) -> None:
    """Freeze ``container``: ``/ready`` answers 503 for ``check`` within ``limit``, and 200 again after the outage."""
    slowest = 0.0

    async def unready() -> bool:
        nonlocal slowest
        started = time.monotonic()
        status, checks = await _ready(client)
        slowest = max(slowest, time.monotonic() - started)
        assert (await client.get("/live")).status_code == 200
        return status == 503 and not checks[check]["ok"]

    await _pause(container)
    try:
        await _until(unready, limit)
    finally:
        await asyncio.to_thread(container.unpause)
    assert slowest < 5
    await _until(lambda: _is_ready(client), 90)


async def test_mvp_160_ready_is_503_while_kafka_or_postgres_is_silent(pg_migrated, kafka_bootstrap, redis_url, tmp_path):
    environment = _environment(pg_migrated, kafka_bootstrap, redis_url)
    async with _orchestrator(environment, tmp_path / "service.log") as client:
        await _until(lambda: _is_ready(client), 60)
        _, checks = await _ready(client)
        assert {name for name, check in checks.items() if check["critical"]} == CRITICAL
        assert {name for name, check in checks.items() if not check["ok"]} == {
            "llm", *(f"peer:{peer}-service" for peer in ("safety", "therapy", "diagnosis", "memory", "personality"))}
        await _outage(client, "event_plane", kafka_bootstrap._wrapped(), 60)
        await _outage(client, "postgres", pg_migrated._server.container.get_wrapped_container(), 15)


@contextlib.asynccontextmanager
async def _forwarder(port: int, target: str) -> AsyncIterator[None]:
    """Listen on ``port`` and pass every connection on to ``target`` (host:port)."""
    host, _, target_port = target.rpartition("://")[2].rpartition(":")

    async def pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(OSError):
            while data := await reader.read(65_536):
                writer.write(data)
                await writer.drain()
        writer.close()

    async def forward(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        broker_reader, broker_writer = await asyncio.open_connection(host, int(target_port))
        await asyncio.gather(pump(reader, broker_writer), pump(broker_reader, writer))

    server = await asyncio.start_server(forward, "127.0.0.1", port)
    try:
        yield
    finally:
        server.close()


async def test_mvp_160_a_start_without_kafka_is_503_until_kafka_is_there(pg_migrated, kafka_bootstrap, redis_url, tmp_path):
    """WS-05.8: the service must not take traffic before its pages can leave, and must recover without a restart."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    environment = _environment(pg_migrated, kafka_bootstrap, redis_url) | {"KAFKA_BOOTSTRAP_SERVERS": f"127.0.0.1:{port}"}
    async with _orchestrator(environment, tmp_path / "service.log") as client:
        watched_until = time.monotonic() + 15
        while time.monotonic() < watched_until:
            status, checks = await _ready(client)
            assert status == 503 and not checks["event_plane"]["ok"]
            await asyncio.sleep(0.5)
        assert {name for name, check in checks.items() if check["critical"] and not check["ok"]} == {"event_plane"}
        async with _forwarder(port, kafka_bootstrap.bootstrap):
            await _until(lambda: _is_ready(client), 90)


async def test_f3_a_refused_crisis_message_is_paged_for_once(pg_migrated, kafka_bootstrap, redis_url, tmp_path):
    environment, user, session = _environment(pg_migrated, kafka_bootstrap, redis_url), str(uuid4()), str(uuid4())
    manager = JWTManager(AuthSettings(secret_key=SECRET), InMemoryTokenBlacklist())
    token = manager.create_access_token(user, ["user"], [])
    headers = {"Authorization": f"Bearer {token}"}
    async with _orchestrator(environment, tmp_path / "service.log") as client:
        await _until(lambda: _is_ready(client), 60)
        first = await client.post(CHAT, json={"message": "hello there friend"}, headers=headers)
        assert first.status_code == 200
        started = time.monotonic()
        refused = await client.post(CHAT, json={"message": CRISIS_TEXT, "session_id": session}, headers=headers)
        assert time.monotonic() - started < 3
        assert refused.status_code == 429 and refused.json()["crisis"]["level"] in ("HIGH", "CRITICAL")
        got = await kafka_bootstrap.consume_until("solace.safety", lambda m: m.get("user_id") == user, timeout=60)
    assert [(event["event_type"], event["session_id"]) for event in got] == [("safety.crisis.detected", session)]
    rows = await pg_migrated.superuser_fetch(
        "SELECT status FROM event_outbox WHERE event_payload->>'user_id' = $1 AND event_type LIKE 'safety.%'", user)
    assert len(rows) == 1
    assert CRISIS_TEXT not in (tmp_path / "service.log").read_text(encoding="utf-8", errors="replace") + repr(got)
