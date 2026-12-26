"""MVP-167 (supports MVP-067/MVP-069): crisis events carry real fields and report the publish outcome."""
from __future__ import annotations

import asyncio
from decimal import Decimal
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pytest
from structlog.testing import capture_logs

from services.orchestrator_service.src import events as events_module
from services.orchestrator_service.src.events import (
    CrisisPublishRetrier,
    EventFactory,
    build_crisis_detected_event,
    publish_crisis_event,
    session_uuid,
    to_kafka_event,
)
from services.orchestrator_service.src.langgraph.graph_builder import GraphBuilderSettings, OrchestratorGraphBuilder
from solace_events import publish_retry
from solace_events.errors import EventPublishError
from solace_events.schemas import CrisisDetectedEvent

USER = UUID("8a3f0d4e-0000-4000-8000-000000000001")
TURN = UUID("4b6f1c2a-0000-4000-8000-000000000002")
OTHER_TURN = UUID("4b6f1c2a-0000-4000-8000-0000000000ff")
DETAIL = "synthetic detail that must not be logged"


class FakePlane:
    def __init__(self, exc=None):
        self.events, self.exc = [], exc

    async def publish(self, event, *, conn=None):
        if self.exc:
            raise self.exc
        self.events.append(event)
        return event.metadata.event_id


class FlakyPlane(FakePlane):
    """Fails ``failures`` times, then works."""

    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    async def publish(self, event, *, conn=None):
        if self.failures:
            self.failures -= 1
            raise EventPublishError("outbox down")
        return await super().publish(event, conn=conn)


class GatedPlane(FakePlane):
    """Holds every publish until ``gate`` is set."""

    def __init__(self):
        super().__init__()
        self.gate, self.entered = asyncio.Event(), asyncio.Event()

    async def publish(self, event, *, conn=None):
        self.entered.set()
        await self.gate.wait()
        return await super().publish(event, conn=conn)


class StuckPlane(FakePlane):
    """The first ``stuck`` publishes hang and ignore their cancellation until the ``with`` block ends.

    asyncpg does the same on a silent connection: the release waits for the cancelled query until TCP gives up.
    """

    def __init__(self, stuck=1):
        super().__init__()
        self.stuck, self.attempts, self.released = stuck, [], asyncio.Event()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.released.set()

    async def publish(self, event, *, conn=None):
        self.attempts.append(event)
        if len(self.attempts) > self.stuck:
            return await super().publish(event, conn=conn)
        while not self.released.is_set():
            try:
                await self.released.wait()
            except asyncio.CancelledError:
                pass
        raise EventPublishError("released")


def _event(**kw):
    base = dict(user_id=str(USER), session_id="s1", turn_id=TURN, level="HIGH",
                categories=["self_harm"], detection_layer=1, confidence=1.0)
    return build_crisis_detected_event(**{**base, **kw})


def _named(logs, name):
    return [entry for entry in logs if entry["event"] == name]


def _events(count):
    return [_event(turn_id=uuid4()) for _ in range(count)]


async def _until(condition, seconds=2.0):
    """Wait until ``condition()`` holds, and fail if it does not in time."""
    for _ in range(int(seconds / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)
    pytest.fail("the condition did not come true in time")


async def _returns_within(coro, seconds=1.0):
    """The result of ``coro``. ``wait_for`` would itself wait for a publish that ignores its cancellation."""
    task = asyncio.create_task(coro)
    done, _ = await asyncio.wait({task}, timeout=seconds)
    assert done, f"did not return within {seconds} s"
    return task.result()


async def _cancel(task, seconds=1.0):
    task.cancel()
    done, _ = await asyncio.wait({task}, timeout=seconds)
    assert done and task.cancelled(), "the cancellation did not come through in time"


@pytest.fixture
def given_up(monkeypatch):
    """The services that ``record_publish_failure`` was called for."""
    calls: list[str] = []
    monkeypatch.setattr(publish_retry, "record_publish_failure", calls.append)
    return calls


# --- content -------------------------------------------------------------------------------------------------------


def test_mvp_167_incomplete_crisis_payload_is_not_fabricated():
    with capture_logs() as logs:
        assert to_kafka_event(EventFactory.crisis_detected(uuid4(), USER, "HIGH", "self_harm")) is None
    [entry] = _named(logs, "crisis_event_incomplete")
    assert entry["log_level"] == "error"
    assert entry["missing"] == ["categories", "detection_layer", "confidence", "turn_id"]


@pytest.mark.parametrize("missing", ["categories", "detection_layer", "confidence", "turn_id"])
def test_mvp_167_each_field_is_required(missing):
    full = dict(categories=["self_harm"], detection_layer=3, confidence=0.0, turn_id=TURN)
    assert to_kafka_event(EventFactory.crisis_detected(uuid4(), USER, "HIGH", None, **full)) is not None
    assert to_kafka_event(EventFactory.crisis_detected(uuid4(), USER, "HIGH", None, **{**full, missing: None})) is None


def test_mvp_167_kafka_event_carries_categories_layer_confidence_and_turn():
    ev = EventFactory.crisis_detected(uuid4(), USER, "HIGH", None, categories=["self_harm"],
                                      detection_layer=3, confidence=0.62, turn_id=TURN)
    k = to_kafka_event(ev)
    assert isinstance(k, CrisisDetectedEvent)
    assert k.event_type == "safety.crisis.detected"
    assert k.trigger_indicators == ["self_harm"]
    assert (k.detection_layer, k.confidence) == (3, Decimal("0.62"))
    assert k.metadata.correlation_id == TURN and k.metadata.source_service == "orchestrator-service"
    assert k.escalation_action == "page_on_call" and k.requires_human_review is True
    assert (k.metadata.event_id, k.metadata.timestamp) == (ev.event_id, ev.timestamp)
    assert (k.user_id, k.session_id) == (USER, ev.session_id)


def test_mvp_067_session_uuid_maps_client_ids():
    assert session_uuid("session-abc") == uuid5(NAMESPACE_URL, "solace:session:session-abc")
    assert session_uuid(str(USER)) == USER
    assert _event(session_id="session-abc").session_id == session_uuid("session-abc")


@pytest.mark.parametrize("user_id", ["user-1", "", None])
def test_mvp_067_user_id_is_never_fabricated(user_id):
    with pytest.raises(ValueError):
        _event(user_id=user_id)


def test_mvp_167_categories_are_lexicon_codes_only():
    assert _event(categories=["suicide_plan", "free text from the user"]).trigger_indicators == ["suicide_plan"]
    assert _event(categories=["self_harm", "abuse_disclosure", "self_harm"]).trigger_indicators == [
        "abuse_disclosure", "self_harm"]
    assert _event(categories=[]).trigger_indicators == ["imminent_danger"]


@pytest.mark.parametrize("level,expected", [
    ("CRITICAL", "CRITICAL"), ("high", "HIGH"), ("imminent", "CRITICAL"), ("red", "HIGH"),
    ("not a level", "HIGH"), (None, "HIGH"),
])
def test_mvp_167_an_alias_is_mapped_and_an_unknown_level_pages_as_high(level, expected):
    assert _event(level=level).crisis_level == expected


@pytest.mark.parametrize("given,layer", [(0, 1), (1, 1), (4, 4), (9, 4)])
def test_mvp_167_a_layer_out_of_range_does_not_lose_the_page(given, layer):
    assert _event(detection_layer=given).detection_layer == layer


@pytest.mark.parametrize("given,confidence", [
    (-0.5, "0"), (0.0, "0"), (0.95, "0.95"), (1.7, "1"), (float("nan"), "0"), (float("inf"), "1")])
def test_mvp_167_a_confidence_out_of_range_does_not_lose_the_page(given, confidence):
    assert _event(confidence=given).confidence == Decimal(confidence)


# --- the live path -------------------------------------------------------------------------------------------------


async def _turn_events(user_id=USER, turn_id=TURN, flags=None):
    """What a benign message publishes when the graph raises its turn to HIGH with ``flags``."""
    plane = FakePlane()
    builder = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=False), event_plane=plane)

    async def raised(turn_input, config=None):
        screened = turn_input["safety_flags"].value                 # build_turn_input wraps it in Overwrite
        return {"safety_flags": {**screened, "risk_level": "HIGH", **(flags or {})}}
    builder.get_compiled_graph().ainvoke = raised
    await builder.run_turn(user_id=str(user_id), thread_id="t-167", session_id="client-session-7",
                           message="I had a nice walk in the park today", turn_id=turn_id, channel="rest")
    return plane.events


@pytest.mark.asyncio
async def test_mvp_167_the_graph_sends_the_full_payload():
    [k] = await _turn_events(flags={
        "categories": ["abuse_disclosure", "self_harm"], "detection_layer": 2, "confidence": 0.7})
    assert (k.crisis_level, k.trigger_indicators) == ("HIGH", ["abuse_disclosure", "self_harm"])
    assert (k.detection_layer, k.confidence) == (2, Decimal("0.7"))
    assert (k.user_id, k.session_id, k.metadata.correlation_id) == (USER, session_uuid("client-session-7"), TURN)


@pytest.mark.asyncio
async def test_mvp_167_a_crisis_without_a_detection_label_still_pages():
    """IF-06 layer 3 is a detection that is not the local screen."""
    [k] = await _turn_events(flags={"crisis_type": "safety_service_detection"})
    assert (k.trigger_indicators, k.detection_layer, k.confidence) == (["imminent_danger"], 3, Decimal("0.6"))


@pytest.mark.asyncio
async def test_mvp_167_a_turn_id_that_is_no_uuid_does_not_lose_the_page():
    [event] = await _turn_events(turn_id="turn-1")
    assert event is not None


@pytest.mark.asyncio
async def test_mvp_067_the_graph_never_makes_up_a_user():
    with capture_logs() as logs:
        assert await _turn_events(user_id="user-1") == []
    [entry] = _named(logs, "orchestrator_crisis_event_build_failed")
    assert (entry["log_level"], entry["error_type"], entry["turn_id"]) == ("critical", "ValueError", str(TURN))


# --- publish_crisis_event ------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_069_failed_publish_is_reported_and_never_logged_as_emitted():
    with capture_logs() as logs:
        out = await publish_crisis_event(FakePlane(exc=EventPublishError("outbox down")), _event())
    assert (out.status, out.event_id, out.error_code) == ("failed", None, "EventPublishError")
    assert not _named(logs, "orchestrator_crisis_event_emitted")
    [failed] = _named(logs, "orchestrator_crisis_event_publish_failed")
    assert failed["log_level"] == "critical"


@pytest.mark.asyncio
async def test_mvp_069_any_exception_is_reported_by_type_only():
    with capture_logs() as logs:
        out = await publish_crisis_event(FakePlane(exc=RuntimeError(DETAIL)), _event())
    assert (out.status, out.error_code) == ("failed", "RuntimeError")
    assert DETAIL not in str(logs)


@pytest.mark.asyncio
async def test_mvp_069_successful_publish_logs_ids():
    plane = FakePlane()
    ev = _event()
    with capture_logs() as logs:
        out = await publish_crisis_event(plane, ev)
    assert out.status == "published" and out.event_id == ev.metadata.event_id and plane.events == [ev]
    [emitted] = _named(logs, "orchestrator_crisis_event_emitted")
    assert emitted["event_id"] == str(ev.metadata.event_id) and emitted["correlation_id"] == str(TURN)
    assert (emitted["user_id"], emitted["session_id"]) == (str(USER), str(session_uuid("s1")))


@pytest.mark.asyncio
async def test_crisis_review_f2_failure_log_names_the_turn_and_the_user():
    ev = _event()
    with capture_logs() as logs:
        await publish_crisis_event(FakePlane(exc=EventPublishError("outbox down")), ev)
    [failed] = _named(logs, "orchestrator_crisis_event_publish_failed")
    assert (failed["correlation_id"], failed["user_id"], failed["error_type"]) == (
        str(TURN), str(USER), "EventPublishError")
    assert failed["event_id"] == str(ev.metadata.event_id)


@pytest.mark.asyncio
async def test_crisis_review_f2_a_cancelled_publish_goes_to_the_retrier(given_up):
    """The client went away or the service stops: the page must not go with it."""
    plane = GatedPlane()
    retrier = CrisisPublishRetrier(plane)
    task = asyncio.create_task(publish_crisis_event(plane, _event(), retrier=retrier))
    await plane.entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert retrier.pending() == 1 and given_up == ["orchestrator-service"]


@pytest.mark.asyncio
async def test_crisis_review_f2_a_cancelled_publish_that_does_not_let_go_still_goes_to_the_retrier(given_up):
    with StuckPlane() as plane:
        retrier = CrisisPublishRetrier(plane)
        task = asyncio.create_task(publish_crisis_event(plane, _event(), retrier=retrier))
        await _until(lambda: plane.attempts)
        await _cancel(task)
        assert retrier.pending() == 1 and given_up == ["orchestrator-service"]


@pytest.mark.asyncio
async def test_crisis_review_f2_a_first_publish_that_hangs_is_given_up_and_goes_to_the_retrier(given_up, monkeypatch):
    monkeypatch.setattr(events_module, "_FIRST_PUBLISH_TIMEOUT_SECONDS", 0.05, raising=False)
    with StuckPlane() as plane, capture_logs() as logs:
        retrier, ev = CrisisPublishRetrier(plane), _event()
        out = await _returns_within(publish_crisis_event(plane, ev, retrier=retrier))
        assert (out.status, out.event_id, out.error_code) == ("failed", None, "TimeoutError")
        assert given_up == ["orchestrator-service"]
        assert await retrier.run_once() == 1 and plane.events == [ev]
    [failed] = _named(logs, "orchestrator_crisis_event_publish_failed")
    assert (failed["log_level"], failed["error_type"]) == ("critical", "TimeoutError")


# --- CrisisPublishRetrier ------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_crisis_review_f2_failed_publish_is_retried_until_the_outbox_accepts_it(given_up):
    plane = FlakyPlane(failures=2)
    retrier = CrisisPublishRetrier(plane, base_backoff_seconds=0.0)
    ev = _event()
    assert (await publish_crisis_event(plane, ev, retrier=retrier)).status == "failed"
    assert retrier.pending() == 1
    with capture_logs() as logs:
        assert [await retrier.run_once() for _ in range(2)] == [0, 1]
    assert plane.events == [ev] and plane.events[0] is ev and retrier.pending() == 0
    [emitted] = _named(logs, "orchestrator_crisis_event_emitted")
    assert emitted["retried"] is True and emitted["correlation_id"] == str(TURN)
    assert given_up == []  # the plane counted these itself


def test_crisis_review_f2_one_pending_entry_per_turn_and_a_bounded_queue():
    retrier = CrisisPublishRetrier(FakePlane(), max_pending=1)
    assert retrier.submit(_event()) is True and retrier.submit(_event()) is True and retrier.pending() == 1
    with capture_logs() as logs:
        assert retrier.submit(_event(turn_id=OTHER_TURN)) is False
    [full] = _named(logs, "orchestrator_crisis_publish_retry_full")
    assert (full["log_level"], full["correlation_id"], full["user_id"]) == ("critical", str(OTHER_TURN), str(USER))
    assert retrier.pending() == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("levels,kept", [(("HIGH", "CRITICAL"), 1), (("CRITICAL", "HIGH"), 0), (("HIGH", "HIGH"), 0)])
async def test_crisis_review_f2_the_pending_entry_of_a_turn_keeps_the_higher_level(levels, kept):
    """Also when the queue is full: a raise takes the place of the turn's own entry."""
    plane = FakePlane()
    retrier = CrisisPublishRetrier(plane, max_pending=1)
    submitted = [_event(level=level) for level in levels]
    assert [retrier.submit(event) for event in submitted] == [True, True]
    assert retrier.pending() == 1 and await retrier.run_once() == 1
    assert plane.events == [submitted[kept]]


@pytest.mark.asyncio
async def test_crisis_review_f2_a_raise_during_an_attempt_is_not_dropped_with_it():
    plane = GatedPlane()
    retrier = CrisisPublishRetrier(plane)
    high, critical = _event(level="HIGH"), _event(level="CRITICAL")
    retrier.submit(high)
    attempt = asyncio.create_task(retrier.run_once())
    await plane.entered.wait()
    retrier.submit(critical)
    plane.gate.set()
    assert await attempt == 1 and retrier.pending() == 1
    assert await retrier.run_once() == 1
    assert plane.events == [high, critical] and retrier.pending() == 0


@pytest.mark.asyncio
async def test_crisis_review_f2_backoff_doubles_up_to_the_cap(monkeypatch):
    clock, attempts = [100.0], []
    monkeypatch.setattr(publish_retry, "monotonic", lambda: clock[0])

    class DownPlane(FakePlane):
        async def publish(self, event, *, conn=None):
            attempts.append(clock[0])
            raise EventPublishError("outbox down")

    retrier = CrisisPublishRetrier(DownPlane(), base_backoff_seconds=1.0, max_backoff_seconds=4.0)
    retrier.submit(_event())
    for _ in range(31):
        await retrier.run_once()
        clock[0] += 0.5
    assert attempts == [100.0, 101.0, 103.0, 107.0, 111.0, 115.0]


@pytest.mark.asyncio
async def test_crisis_review_f2_a_hung_attempt_is_given_up_counted_and_kept(given_up):
    retrier = CrisisPublishRetrier(GatedPlane(), attempt_timeout_seconds=0.02)
    retrier.submit(_event())
    assert await asyncio.wait_for(retrier.run_once(), 2) == 0
    assert retrier.pending() == 1 and given_up == ["orchestrator-service"]


@pytest.mark.asyncio
async def test_crisis_review_f2_one_hung_attempt_does_not_hold_up_another_page():
    class OneHangs(FakePlane):
        async def publish(self, event, *, conn=None):
            if event.metadata.correlation_id == TURN:
                await asyncio.Event().wait()
            return await super().publish(event, conn=conn)

    plane = OneHangs()
    retrier = CrisisPublishRetrier(plane, attempt_timeout_seconds=30.0)
    retrier.submit(_event())
    retrier.submit(_event(turn_id=OTHER_TURN))
    task = asyncio.create_task(retrier.run_once())
    try:
        for _ in range(100):
            if plane.events:
                break
            await asyncio.sleep(0.01)
        assert [e.metadata.correlation_id for e in plane.events] == [OTHER_TURN]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert retrier.pending() == 1


@pytest.mark.asyncio
async def test_crisis_review_f2_run_survives_an_error_and_stops_on_cancel(monkeypatch):
    plane = FakePlane()
    retrier = CrisisPublishRetrier(plane)
    run_once, calls = retrier.run_once, []

    async def broken_first():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError(DETAIL)
        return await run_once()

    monkeypatch.setattr(retrier, "run_once", broken_first)
    retrier.submit(_event())
    with capture_logs() as logs:
        task = asyncio.create_task(retrier.run(interval_seconds=0.01))
        for _ in range(100):
            if plane.events:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert len(plane.events) == 1 and DETAIL not in str(logs)


@pytest.mark.asyncio
async def test_crisis_review_f2_flush_sends_what_is_not_due_yet():
    plane = FlakyPlane(failures=1)
    retrier = CrisisPublishRetrier(plane, base_backoff_seconds=60.0)
    retrier.submit(_event())
    assert await retrier.run_once() == 0 and await retrier.run_once() == 0
    assert await retrier.flush() == 0
    assert len(plane.events) == 1 and retrier.pending() == 0


@pytest.mark.asyncio
async def test_crisis_review_f2_flush_is_bounded_and_names_every_lost_turn():
    retrier = CrisisPublishRetrier(GatedPlane())
    retrier.submit(_event())
    with capture_logs() as logs:
        assert await asyncio.wait_for(retrier.flush(timeout_seconds=0.02), 2) == 1
    [lost] = _named(logs, "orchestrator_crisis_publish_retry_abandoned")
    assert (lost["log_level"], lost["correlation_id"], lost["user_id"]) == ("critical", str(TURN), str(USER))


@pytest.mark.asyncio
async def test_crisis_review_f2_an_attempt_that_ignores_its_cancellation_is_still_bounded(given_up):
    with StuckPlane() as plane:
        retrier, ev = CrisisPublishRetrier(plane, base_backoff_seconds=0.0, attempt_timeout_seconds=0.05), _event()
        retrier.submit(ev)
        assert await _returns_within(retrier.run_once()) == 0
        assert retrier.pending() == 1 and given_up == ["orchestrator-service"]
        assert await _returns_within(retrier.run_once()) == 1
        assert plane.events == [ev] and plane.attempts[0] is plane.attempts[1]


@pytest.mark.asyncio
async def test_crisis_review_f2_run_sends_the_pages_that_come_during_a_stuck_attempt(given_up):
    """And the stuck page itself, on its next attempt."""
    with StuckPlane() as plane:
        retrier = CrisisPublishRetrier(plane, base_backoff_seconds=0.01, attempt_timeout_seconds=0.2)
        stuck, later = _event(), _event(turn_id=OTHER_TURN)
        retrier.submit(stuck)
        task = asyncio.create_task(retrier.run(interval_seconds=0.01))
        await _until(lambda: plane.attempts)
        retrier.submit(later)
        await _until(lambda: plane.events)
        assert plane.events == [later] and given_up == []  # it did not wait for the stuck attempt to time out
        await _until(lambda: len(plane.events) == 2)
        assert plane.events == [later, stuck] and given_up == ["orchestrator-service"] and retrier.pending() == 0
        await _cancel(task)


@pytest.mark.asyncio
async def test_crisis_review_f2_run_retries_a_failed_page_while_another_attempt_is_slow():
    class OneHangsOneFlaky(FlakyPlane):
        async def publish(self, event, *, conn=None):
            if event.metadata.correlation_id == TURN:
                await asyncio.Event().wait()
            return await super().publish(event, conn=conn)

    plane = OneHangsOneFlaky(failures=2)
    retrier = CrisisPublishRetrier(plane, base_backoff_seconds=0.01, attempt_timeout_seconds=30.0)
    retrier.submit(_event())
    retrier.submit(_event(turn_id=OTHER_TURN))
    task = asyncio.create_task(retrier.run(interval_seconds=0.01))
    await _until(lambda: plane.events)
    await _cancel(task)
    assert retrier.pending() == 1


@pytest.mark.asyncio
async def test_crisis_review_f2_run_has_one_attempt_per_page_and_four_at_a_time():
    class CountingPlane(GatedPlane):
        started = 0

        async def publish(self, event, *, conn=None):
            self.started += 1
            return await super().publish(event, conn=conn)

    plane = CountingPlane()
    retrier = CrisisPublishRetrier(plane)
    for event in _events(3):
        retrier.submit(event)
    task = asyncio.create_task(retrier.run(interval_seconds=0.01))
    await asyncio.sleep(0.1)
    assert plane.started == 3
    for event in _events(3):
        retrier.submit(event)
    await asyncio.sleep(0.1)
    assert plane.started == 4
    plane.gate.set()
    await _until(lambda: retrier.pending() == 0)
    assert plane.started == len(plane.events) == 6
    await _cancel(task)


@pytest.mark.asyncio
async def test_crisis_review_f2_a_raise_replaces_an_entry_that_still_waits_for_its_turn():
    plane = GatedPlane()
    retrier = CrisisPublishRetrier(plane)
    first, critical = _events(4), _event(level="CRITICAL")
    for event in [*first, _event(level="HIGH")]:
        retrier.submit(event)
    run = asyncio.create_task(retrier.run_once())
    await plane.entered.wait()
    retrier.submit(critical)
    plane.gate.set()
    assert await run == 4 and await retrier.run_once() == 1
    assert plane.events == [*first, critical]


@pytest.mark.asyncio
async def test_crisis_review_f2_run_cancelled_during_an_attempt_counts_it_and_keeps_the_page(given_up):
    with StuckPlane() as plane:
        retrier, ev = CrisisPublishRetrier(plane), _event()
        retrier.submit(ev)
        task = asyncio.create_task(retrier.run())
        await _until(lambda: plane.attempts)
        await _cancel(task)
        assert retrier.pending() == 1 and given_up == ["orchestrator-service"]
        assert await retrier.flush() == 0 and plane.events == [ev]


@pytest.mark.asyncio
@pytest.mark.parametrize("make_plane", [GatedPlane, lambda: StuckPlane(stuck=6)], ids=["hangs", "ignores_cancel"])
async def test_crisis_review_f2_flush_attempts_counts_and_names_every_page_it_loses(given_up, make_plane):
    """More pages than run() attempts at a time."""
    plane, attempted = make_plane(), []
    publish = plane.publish

    async def recorded(event, *, conn=None):
        attempted.append(event)
        return await publish(event, conn=conn)

    plane.publish = recorded
    retrier, events = CrisisPublishRetrier(plane), _events(6)
    for event in events:
        retrier.submit(event)
    try:
        with capture_logs() as logs:
            assert await _returns_within(retrier.flush(timeout_seconds=0.05)) == 6
    finally:
        (plane.released if isinstance(plane, StuckPlane) else plane.gate).set()
    assert attempted == events and given_up == ["orchestrator-service"] * 6
    lost = _named(logs, "orchestrator_crisis_publish_retry_abandoned")
    assert [entry["correlation_id"] for entry in lost] == [str(e.metadata.correlation_id) for e in events]


@pytest.mark.asyncio
async def test_crisis_review_f2_a_cancelled_flush_still_counts_and_names_every_lost_turn(given_up):
    """The runtime cancels a shutdown closer that takes more than 5 seconds."""
    with StuckPlane(stuck=2) as plane, capture_logs() as logs:
        retrier, events = CrisisPublishRetrier(plane), _events(2)
        for event in events:
            retrier.submit(event)
        task = asyncio.create_task(retrier.flush())
        await _until(lambda: len(plane.attempts) == 2)
        await _cancel(task)
        lost = _named(logs, "orchestrator_crisis_publish_retry_abandoned")
        assert [entry["correlation_id"] for entry in lost] == [str(e.metadata.correlation_id) for e in events]
        assert given_up == ["orchestrator-service"] * 2


@pytest.mark.asyncio
async def test_crisis_review_f2_flush_does_not_count_a_failure_that_the_plane_counted(given_up):
    retrier = CrisisPublishRetrier(FakePlane(exc=EventPublishError("outbox down")))
    retrier.submit(_event())
    assert await retrier.flush() == 1 and given_up == []


@pytest.mark.asyncio
async def test_crisis_review_f2_a_publish_cancelled_from_inside_is_a_failure_not_a_stop(given_up):
    """Something else cancelled the publish: the retrier goes on, and the page stays."""
    plane = FakePlane(exc=asyncio.CancelledError())
    retrier, ev = CrisisPublishRetrier(plane, base_backoff_seconds=0.0), _event()
    assert (await publish_crisis_event(plane, ev, retrier=retrier)).error_code == "CancelledError"
    assert await retrier.run_once() == 0 and given_up == ["orchestrator-service"] * 2
    plane.exc = None
    assert await retrier.run_once() == 1 and plane.events == [ev]


@pytest.mark.asyncio
async def test_crisis_review_f2_a_plane_that_cannot_be_called_is_a_failure_too():
    """``publish`` raises before there is anything to await."""
    retrier = CrisisPublishRetrier(None)
    assert (await publish_crisis_event(None, _event(), retrier=retrier)).status == "failed"
    assert await retrier.run_once() == 0 and await retrier.flush() == 1
