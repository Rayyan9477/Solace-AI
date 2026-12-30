"""WS-11.F6 (AUD-WS-03-1, AUD-H3-1, AUD-H7-2): the orchestrator's stop has room for every closer that it registers.

Docker kills a service that is still stopping at the end of its grace. The orchestrator then loses what its last closers
write. So the grace is computed from the closers of a real start: a new one without room for it fails here.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci import dockerfiles
from solace_infrastructure.runtime.bootstrap import (
    SHUTDOWN_CANCEL_GRACE_SECONDS,
    SHUTDOWN_STEP_TIMEOUT_SECONDS,
)
from solace_testing.realinfra import load_compose_yaml

REPO = Path(__file__).resolve().parents[2]
SERVICE = "orchestrator-service"
# From the longest ordinary turn (ORCHESTRATOR_TURN_TIMEOUT_SECONDS) to the end of the drain: the answer is sent.
SENT_SECONDS = 5

# The real lifespan on the real runtime. Only what needs a server is replaced, by something that starts and stops.
START = """
import asyncio, json, os
from types import SimpleNamespace
from langgraph.checkpoint.memory import InMemorySaver
from solace_infrastructure.runtime import datastores
from services.orchestrator_service.src import main

class Redis:
    async def ping(self):
        return True
    async def aclose(self):
        pass
    def __getattr__(self, name):
        async def answer(*args, **kwargs):
            return None
        return answer

async def closed():
    pass

async def durable(runtime, settings):
    return SimpleNamespace(saver=InMemorySaver(), pool=None, durable=True, aclose=closed)

datastores.redis_asyncio = SimpleNamespace(from_url=lambda *args, **kwargs: Redis())
main.OrchestratorGraphBuilder._open_checkpointer = staticmethod(durable)

async def start():
    async with main.lifespan(main.app):
        print("CLOSERS " + json.dumps([name for name, _ in main.app.state.runtime._shutdown_closers]), flush=True)
        os._exit(0)
asyncio.run(start())
"""


@pytest.fixture(scope="module")
def closers():
    env = {**os.environ, "PYTHONPATH": f"{REPO}{os.pathsep}{REPO / 'src'}", "ENVIRONMENT": "development",
           "TELEMETRY_ENABLED": "false", "REDIS_URL": "redis://localhost:1/0", "KAFKA_BOOTSTRAP_SERVERS": "localhost:1"}
    started = subprocess.run([sys.executable, "-c", START], cwd=REPO, env=env, capture_output=True, text=True, timeout=170)  # noqa: S603 - our own program
    [line] = [line for line in started.stdout.splitlines() if line.startswith("CLOSERS ")] or [started.stderr[-2000:]]
    return json.loads(line.removeprefix("CLOSERS "))


def _seconds(value):
    return int(value.removesuffix("s"))


def _compose(name="docker-compose.yml"):
    return load_compose_yaml((REPO / name).read_text(encoding="utf-8"))["services"]


def _drain():
    """How long uvicorn lets the open requests go on before it cancels them and runs the closers, also in strict."""
    image = dockerfiles.parse(REPO / "services/orchestrator_service/Dockerfile").cmd
    strict = _compose("docker-compose.prod.yml")[SERVICE]["command"]
    [drain] = {int(command[command.index("--timeout-graceful-shutdown") + 1]) for command in (image, strict)}
    return drain


def test_ws_11_f6_the_start_registers_what_a_strict_start_does(closers):
    """What a development start leaves out would make the grace too short."""
    assert {"postgres", "redis", "event_plane", "ws_limiter", "checkpointer", "checkpoint_janitor", "crisis_publish_flush",
            "crisis_publish_retry", "crisis_watch_flush", "event_plane_drain"} <= set(closers)


def test_ws_11_f6_the_grace_has_room_for_the_drain_and_every_closer(closers):
    needed = _drain() + len(closers) * (SHUTDOWN_STEP_TIMEOUT_SECONDS + SHUTDOWN_CANCEL_GRACE_SECONDS)
    grace = _seconds(_compose()[SERVICE]["stop_grace_period"])
    one_more = SHUTDOWN_STEP_TIMEOUT_SECONDS + SHUTDOWN_CANCEL_GRACE_SECONDS
    assert needed <= grace < needed + one_more, f"{len(closers)} closers need {needed:.0f} s: {closers}"


def test_ws_11_f6_an_ordinary_turn_ends_within_the_drain():
    turn = int(_compose()[SERVICE]["environment"]["ORCHESTRATOR_TURN_TIMEOUT_SECONDS"])
    assert _drain() == turn + SENT_SECONDS


def test_ws_11_f6_the_runbooks_name_the_longest_stop():
    grace = _seconds(_compose()[SERVICE]["stop_grace_period"])
    alerting = " ".join((REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8").split())
    assert f"orchestrator-service gets {grace} seconds" in alerting
    deploy = " ".join((REPO / "docs/runbooks/deploy.md").read_text(encoding="utf-8").split())
    assert f"orchestrator-service can need up to {grace} seconds" in deploy
