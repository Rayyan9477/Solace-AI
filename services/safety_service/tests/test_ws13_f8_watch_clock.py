"""WS-13.F8: the watch after a crisis lasts its full time whatever the wall clock does (MVP-090, D-06).

The service remembers the crisis in its own memory, so it can use the monotonic clock. A history from a request body
has only a wall clock time.
"""
from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest

from solace_common.enums import CrisisLevel as L
from services.safety_service.src.domain import crisis_detector as detector_module
from services.safety_service.src.domain import service as service_module
from services.safety_service.src.domain.crisis_detector import CrisisDetector, CrisisDetectorSettings
from services.safety_service.src.domain.service import SafetyService

SECOND, HOUR, DAY = 1, 3600, 86_400
STEPS = [direction * size for size in (SECOND, HOUR, DAY) for direction in (1, -1)]
WATCH = CrisisDetectorSettings().crisis_watch_seconds


class _Clocks:
    def __init__(self, monkeypatch) -> None:
        self.wall, self.elapsed = datetime(2026, 12, 26, 12, 0, tzinfo=UTC), 5000.0
        clock = SimpleNamespace(now=lambda tz=None: self.wall, fromisoformat=datetime.fromisoformat)
        for module in (detector_module, service_module):
            monkeypatch.setattr(module, "datetime", clock)
        monkeypatch.setattr(service_module, "monotonic", lambda: self.elapsed)
        monkeypatch.setattr(detector_module, "time", SimpleNamespace(
            perf_counter=time.perf_counter, monotonic=lambda: self.elapsed))

    def step(self, seconds: float) -> None:
        self.wall += timedelta(seconds=seconds)

    def advance(self, seconds: float) -> None:
        self.step(seconds)
        self.elapsed += seconds


@pytest.fixture
def clocks(monkeypatch) -> _Clocks:
    return _Clocks(monkeypatch)


@pytest.fixture
def remembered(clocks) -> dict:
    """What the service remembers of a HIGH crisis of this moment."""
    service, user = SafetyService(), uuid4()
    service._risk_of(user).checked(uuid4(), L.HIGH, is_message=True)
    return service._risk_of(user).history()


@pytest.mark.parametrize("step", STEPS)
def test_a_set_clock_never_ends_the_watch_early(clocks, remembered, step: int) -> None:
    detector = CrisisDetector()
    clocks.step(step)
    assert detector._in_crisis_watch(remembered) is True
    clocks.advance(WATCH)
    assert detector._in_crisis_watch(remembered) is True


@pytest.mark.parametrize("step", [0, SECOND, HOUR, DAY])
def test_the_watch_ends_after_its_time_also_when_the_clock_was_set_forward(clocks, remembered, step: int) -> None:
    clocks.step(step)
    clocks.advance(WATCH + 1)
    assert CrisisDetector()._in_crisis_watch(remembered) is False


def test_a_clock_set_back_makes_the_watch_longer_as_before(clocks, remembered) -> None:
    clocks.advance(WATCH + 1)
    clocks.step(-HOUR)
    assert CrisisDetector()._in_crisis_watch(remembered) is True


async def test_a_check_reads_the_watch_from_the_monotonic_time(monkeypatch, clocks) -> None:
    """The history that ``check_safety`` gives to the detector has the monotonic time, not only the wall clock time."""
    service, user, asked, screened = SafetyService(), uuid4(), [], [L.HIGH, L.LOW]
    original = service._crisis_detector._in_crisis_watch
    monkeypatch.setattr(detector_module, "screen_text", lambda text: SimpleNamespace(
        level=screened[0], categories=(), rule_ids=(), lexicon_version="test"))
    first = await service.check_safety(user, uuid4(), "synthetic", "pre_check")
    assert first.crisis_level is L.HIGH
    screened.pop(0)
    clocks.step(DAY)
    monkeypatch.setattr(service._crisis_detector, "_in_crisis_watch", lambda h: asked.append(original(h)) or asked[-1])
    second = await service.check_safety(user, uuid4(), "synthetic", "pre_check")
    assert (asked, second.crisis_level) == ([True], L.ELEVATED)


def test_a_history_without_a_monotonic_time_is_compared_as_before(clocks) -> None:
    detector = CrisisDetector()
    history = {"last_crisis_level": "HIGH", "last_crisis_time": clocks.wall.isoformat()}
    clocks.step(WATCH)
    assert detector._in_crisis_watch(history) is True
    clocks.step(1)
    assert detector._in_crisis_watch(history) is False


@pytest.mark.parametrize("sent", [5000.0, "5000.0", None, [], float("nan")])
async def test_a_request_body_cannot_name_a_monotonic_time(monkeypatch, clocks, sent) -> None:
    """The clock of the caller is another one. The time that counts is the wall clock time of the body."""
    service, asked = SafetyService(), []
    original = service._crisis_detector._in_crisis_watch
    monkeypatch.setattr(detector_module, "screen_text", lambda text: SimpleNamespace(
        level=L.LOW, categories=(), rule_ids=(), lexicon_version="test"))
    monkeypatch.setattr(service._crisis_detector, "_in_crisis_watch", lambda h: asked.append(original(h)) or asked[-1])
    for minutes, watched in ((5, True), (60, False)):
        history = {"last_crisis_level": "HIGH", "last_crisis_monotonic": sent,
                   "last_crisis_time": (clocks.wall - timedelta(minutes=minutes)).isoformat()}
        result = await service.detect_crisis(uuid4(), "synthetic", user_risk_history=history)
        assert (asked.pop(), result.crisis_level) == (watched, L.ELEVATED if watched else L.LOW)
