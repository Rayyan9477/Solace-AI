"""WS-14.F7: a gauge says how many active primaries are on call, and never claims 0 when nobody could count."""
from __future__ import annotations

import asyncio
import dataclasses
import math

import pytest
from fastapi import FastAPI
from prometheus_client import REGISTRY
from runtime_fakes import fake_runtime
from structlog.testing import capture_logs

import src.main as main
from src.domain import on_call_cover


def _gauge() -> float:
    return REGISTRY.get_sample_value("solace_on_call_primaries")


async def _until(condition) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


async def test_ws14_f7_the_gauge_follows_the_roster():
    counts = iter([2, 0, 1])
    done = asyncio.Event()

    async def count() -> int:
        value = next(counts, None)
        if value is None:
            done.set()
            await asyncio.Event().wait()
        seen.append(_gauge())
        return value

    seen: list[float] = []
    on_call_cover.ON_CALL_PRIMARIES.set(math.nan)
    task = asyncio.create_task(on_call_cover.watch_on_call_cover(count, interval_seconds=0.01))
    await asyncio.wait_for(done.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert math.isnan(seen[0]) and [*seen[1:], _gauge()] == [2.0, 0.0, 1.0]


@pytest.mark.parametrize("error", [ConnectionError("synthetic secret"), asyncio.CancelledError()])
async def test_ws14_f7_a_failed_count_is_unknown_and_not_zero_and_the_next_one_goes_on(error):
    answers = [3, error, 1]
    results: list[float] = []

    async def count() -> int:
        results.append(_gauge())
        answer = answers.pop(0) if answers else 1
        if isinstance(answer, BaseException):
            raise answer
        return answer

    on_call_cover.ON_CALL_PRIMARIES.set(0)
    with capture_logs() as logs:
        task = asyncio.create_task(on_call_cover.watch_on_call_cover(count, interval_seconds=0.01))
        await _until(lambda: len(results) >= 4)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert results[1] == 3.0 and math.isnan(results[2]) and results[3] == 1.0
    assert [line["event"] for line in logs] == ["on_call_cover_unknown"] and "secret" not in repr(logs)


async def test_ws14_f7_the_service_watches_the_roster_from_its_start(monkeypatch):
    from contextlib import asynccontextmanager

    import src.infrastructure.event_bridge as event_bridge

    runtime = fake_runtime(redis=None, environment="development")

    @asynccontextmanager
    async def _fake_service_runtime(_app, _spec):
        yield runtime

    async def _no_bridge(**_kwargs):
        raise ConnectionError("no broker")

    monkeypatch.setattr(main, "service_runtime", _fake_service_runtime)
    monkeypatch.setattr(event_bridge, "initialize_event_bridge", _no_bridge)
    monkeypatch.setattr(main, "SPEC", dataclasses.replace(main.SPEC, environment="development"))
    app = FastAPI()
    async with main.lifespan(app):
        task = runtime.background_tasks["on_call_cover"]

        async def _roster():
            return []

        monkeypatch.setattr(app.state.service.user_repository, "list_on_call_roster", _roster)
        on_call_cover.ON_CALL_PRIMARIES.set(math.nan)
        await _until(lambda: _gauge() == 0.0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
