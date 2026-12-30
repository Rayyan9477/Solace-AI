"""WS-06.F10: the event of an ELEVATED check is tried again until it is stored, behind every crisis.

It is the only thing that puts the person into the monitoring summary of a clinician (D-06). A crisis has its own retry.
"""
from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from services.safety_service.src.domain.crisis_detector import CrisisDetector, DetectionResult
from services.safety_service.src.domain.escalation import (
    EscalationManager,
    EscalationSettings,
    InMemoryEscalationRepository,
)
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from solace_clinical.lexicon import load_lexicon
from solace_common.enums import CrisisLevel
from solace_events.errors import EventPublishError
from solace_events.metrics import EVENT_PUBLISH_FAILURES
from solace_events.publish_retry import EventPublishRetrier
from solace_events.schemas import CrisisDetectedEvent

L = CrisisLevel
CHECKED = "safety.check.completed"


@pytest.fixture(scope="module", autouse=True)
def _lexicon_is_loaded():
    """Loading costs seconds of processor time, so it happens before any test with a time limit."""
    load_lexicon()


class _Detector(CrisisDetector):
    """Reads every message at the next of ``levels``; the last one stays."""

    def __init__(self, *levels: CrisisLevel) -> None:
        super().__init__()
        self.levels = list(levels)

    async def detect(self, content, **_):
        level = self.levels.pop(0) if len(self.levels) > 1 else self.levels[0]
        return DetectionResult(crisis_detected=True, crisis_level=level, risk_score=Decimal("0.5"), categories=["hopelessness"],
                               trigger_indicators=["hopelessness"], detection_layers_triggered=[1])


class _Publisher:
    """Refuses while ``down``, hangs while ``hangs``; keeps what it stored and how often it was asked."""

    def __init__(self) -> None:
        self.stored, self.asked = [], []
        self.down, self.hangs, self.error = False, False, EventPublishError

    async def publish(self, event, *, conn=None):
        self.asked.append(event)
        if self.hangs:
            await asyncio.sleep(3600)
        if self.down:
            raise self.error("synthetic detail that must not be logged")
        self.stored.append(event)

    def types(self):
        return [event.event_type.value for event in self.stored]


def _svc(pub, *levels) -> SafetyService:
    svc = SafetyService(SafetyServiceSettings(), _Detector(*(levels or (L.ELEVATED,))),
                        EscalationManager(EscalationSettings(), repository=InMemoryEscalationRepository()),
                        event_publisher=pub)
    svc._record_timeout_seconds = 0.05
    return svc


async def _check(svc, user=None, turn=None):
    return await svc.check_safety(user or uuid4(), None, "synthetic", "pre_check", turn_id=turn)


async def _retry(svc) -> None:
    """What the retry task of the service does every second."""
    svc.start_due_records()
    await asyncio.sleep(0.02)


@pytest.mark.parametrize("error", [EventPublishError, ConnectionRefusedError, asyncio.CancelledError])
async def test_an_elevated_check_that_could_not_be_stored_is_sent_by_the_retry_with_its_own_id(error):
    pub, turn = _Publisher(), uuid4()
    pub.down, pub.error = True, error
    svc = _svc(pub)
    result = await _check(svc, turn=turn)
    assert result.crisis_level == L.ELEVATED and svc.pending_notices() == 1 and svc.pending_record_retries() == 0
    pub.down = False
    await _retry(svc)
    assert pub.types() == [CHECKED] and svc.pending_notices() == 0
    assert (pub.stored[0].event_id, pub.stored[0].correlation_id) == (pub.asked[0].event_id, turn)


async def test_a_publish_that_hangs_does_not_hold_up_the_answer_and_is_tried_again():
    pub = _Publisher()
    pub.hangs = True
    svc = _svc(pub)
    svc._record_retry_timeout_seconds = 0.1
    began = time.monotonic()
    await _check(svc)
    assert time.monotonic() - began < 1
    await asyncio.sleep(0.15)
    assert svc.pending_notices() == 1
    pub.hangs = False
    await _retry(svc)
    assert pub.types() == [CHECKED]


@pytest.mark.parametrize("level", [L.NONE, L.LOW])
async def test_a_check_that_no_summary_needs_is_not_kept(level):
    pub = _Publisher()
    pub.down = True
    svc = _svc(pub, level)
    with capture_logs() as logs:
        await _check(svc)
    assert svc.pending_notices() == 0
    assert [e["log_level"] for e in logs if e["event"] == "safety_assessment_publish_failed"] == ["warning"]


async def test_no_notice_is_tried_while_an_attempt_for_a_crisis_runs():
    pub = _Publisher()
    pub.down = True
    svc = _svc(pub, L.ELEVATED, L.CRITICAL)
    await _check(svc)
    await _check(svc)
    assert (svc.pending_notices(), svc.pending_record_retries()) == (1, 1)
    pub.asked.clear()
    pub.down, pub.hangs = False, True
    for _ in range(3):
        await _retry(svc)
    assert [event.event_type.value for event in pub.asked] == ["safety.crisis.detected"]
    pub.hangs = False
    for entry in svc._pending_records.values():  # that attempt timed out; it waits for the next one
        entry.attempting, entry.next_attempt_at = False, time.monotonic() + 60
    await _retry(svc)
    assert pub.types() == [CHECKED]


async def test_a_stop_sends_the_waiting_notices_after_the_crises():
    pub = _Publisher()
    pub.down = True
    svc = _svc(pub, L.ELEVATED, L.CRITICAL)
    await _check(svc)
    await _check(svc)
    pub.down = False
    with capture_logs() as logs:
        await svc.shutdown()
    assert pub.types() == ["safety.crisis.detected", "safety.escalation.triggered", CHECKED, CHECKED]
    assert pub.stored[-1].crisis_level == "ELEVATED"
    assert not [e for e in logs if e["log_level"] == "critical"]


async def test_a_stop_also_keeps_a_notice_whose_first_publish_still_hangs():
    pub = _Publisher()
    pub.hangs = True
    svc = _svc(pub)
    svc._shutdown_timeout_seconds = 0.6
    await _check(svc)
    pub.hangs = False
    await svc.shutdown()
    assert pub.types() == [CHECKED] and len({event.event_id for event in pub.asked}) == 1


@pytest.mark.parametrize("fault", ["down", "hangs"])
async def test_a_stop_ends_in_time_and_names_every_person_whose_notice_is_lost(fault):
    pub, users = _Publisher(), [uuid4(), uuid4(), uuid4()]
    pub.down = True
    svc = _svc(pub, L.ELEVATED, L.ELEVATED, L.CRITICAL)
    svc._shutdown_timeout_seconds, svc._shutdown_attempt_seconds = 0.6, 0.2
    for user in users:
        await _check(svc, user)
    pub.down, pub.hangs = fault == "down", fault == "hangs"
    began = time.monotonic()
    with capture_logs() as logs:
        await svc.shutdown()
    assert time.monotonic() - began < 0.9
    lost = {(e["event"], e["user_id"]) for e in logs if e["log_level"] == "critical" and "failed" not in e["event"]}
    assert lost == {("safety_assessment_publish_retry_abandoned", str(users[0])),
                    ("safety_assessment_publish_retry_abandoned", str(users[1])), ("safety_crisis_record_lost", str(users[2]))}
    assert "synthetic detail" not in str(logs)


async def test_an_erasure_takes_the_waiting_notices_of_the_user_and_of_nobody_else():
    pub, gone, other = _Publisher(), uuid4(), uuid4()
    pub.down = True
    svc = _svc(pub)
    await _check(svc, gone)
    await _check(svc, other)
    await svc.purge_user_count(gone)
    pub.down = False
    await _retry(svc)
    assert [event.user_id for event in pub.stored] == [other]


async def test_the_retrier_drops_the_notices_of_a_user_and_never_a_page():
    async def refuse(event):
        raise ConnectionError

    def event(user, level):
        return CrisisDetectedEvent(user_id=user, crisis_level=level, trigger_indicators=[], detection_layer=1,
                                   confidence=Decimal("0.5"), escalation_action="monitor")

    retrier, user, other = EventPublishRetrier(refuse, service_name="synthetic", log_prefix="synthetic_crisis"), uuid4(), uuid4()
    for waiting in (event(user, L.ELEVATED), event(user, L.HIGH), event(other, L.ELEVATED)):
        assert retrier.submit(waiting)
    assert retrier.drop_notices(user) == 1
    assert sorted(e.event.crisis_level for e in retrier._pending.values()) == ["ELEVATED", "HIGH"]
    assert retrier.drop_notices(user) == 0


# --- an erasure while an event is on its way to the outbox (fix round 1) ---------------------------------------------------


class _Slow(_Publisher):
    """Takes ``seconds`` to store an event, and ``clean_up`` seconds to give up when it is cancelled."""

    def __init__(self, seconds: float = 0.2, clean_up: float = 0.0) -> None:
        super().__init__()
        self.seconds, self.clean_up, self.given_up = seconds, clean_up, 0

    async def publish(self, event, *, conn=None):
        try:
            await asyncio.sleep(self.seconds)
        except asyncio.CancelledError:
            await asyncio.sleep(self.clean_up)
            self.given_up += 1
            raise
        await super().publish(event, conn=conn)


def _failures() -> float:
    return EVENT_PUBLISH_FAILURES.labels(service="safety-service")._value.get()


async def _erase(svc, user) -> None:
    """The first and the last step of an erasure; the event rows are deleted between them."""
    await svc.purge_user_count(user)
    await svc.purge_user(user)


async def _with_a_failed_publish(pub, user) -> SafetyService:
    svc = _svc(pub)
    pub.down, seconds, pub.seconds = True, pub.seconds, 0.0
    await _check(svc, user)
    assert svc.pending_notices() == 1
    pub.down, pub.seconds = False, seconds
    return svc


async def _with_a_running_retry(pub, user) -> SafetyService:
    svc = await _with_a_failed_publish(pub, user)
    await _retry(svc)
    assert pub.stored == [] and svc.pending_notices() == 1
    return svc


@pytest.mark.parametrize("clean_up", [0.0, 0.1])
async def test_an_erasure_ends_the_attempt_of_the_retry_that_runs(clean_up):
    """The event would be stored after the rows of the user were deleted, and name them in a monitoring summary."""
    pub, gone = _Slow(clean_up=clean_up), uuid4()
    svc = await _with_a_running_retry(pub, gone)
    before = _failures()
    await svc.purge_user_count(gone)
    assert pub.given_up == 1  # it is over, so what it did store is deleted with the other rows
    await svc.purge_user(gone)
    await asyncio.sleep(0.25)
    assert pub.stored == [] and svc.pending_notices() == 0
    assert _failures() == before  # nobody lost an event, so nobody is alerted


@pytest.mark.parametrize("level", [L.ELEVATED, L.LOW])
async def test_an_erasure_ends_the_first_publish_that_runs_and_keeps_nothing_for_the_retry(level):
    pub, gone, other = _Slow(seconds=1.0), uuid4(), uuid4()
    svc = _svc(pub, level)
    before = _failures()
    with capture_logs() as logs:
        await _check(svc, gone)
        await _check(svc, other)
        await _erase(svc, gone)
        assert svc.pending_notices() == 0
        await asyncio.sleep(1.2)
    assert [event.user_id for event in pub.stored] == [other]
    assert svc.pending_notices() == 0 and _failures() == before
    assert "safety_assessment_publish_failed" not in {entry["event"] for entry in logs}


async def test_a_first_publish_that_fails_during_the_erasure_leaves_no_notice():
    """The publisher does not have to stop at a cancellation: its failure can come from the database."""
    pub, gone = _FailsLate(), uuid4()
    svc = _svc(pub)
    await _check(svc, gone)
    await _erase(svc, gone)
    await asyncio.sleep(0.02)
    assert svc.pending_notices() == 0 and pub.stored == []


class _FailsLate(_Slow):
    """Answers a cancellation with an error of the database."""

    async def publish(self, event, *, conn=None):
        try:
            await super().publish(event, conn=conn)
        except asyncio.CancelledError:
            raise EventPublishError("synthetic detail") from None


class _StoresLate(_Slow):
    """The commit is on its way when the cancellation comes."""

    async def publish(self, event, *, conn=None):
        try:
            await super().publish(event, conn=conn)
        except asyncio.CancelledError:
            self.stored.append(event)


@pytest.mark.parametrize("publisher", [_Slow, _FailsLate, _StoresLate])
async def test_an_erasure_that_ends_a_retry_writes_no_line_about_the_user(publisher):
    """Nothing failed. An operator who read of a failed publish would look for a lost notice of an erased person."""
    pub, gone, other = publisher(seconds=1.0), uuid4(), uuid4()
    svc = await _with_a_running_retry(pub, gone)
    with capture_logs() as logs:
        await _erase(svc, gone)
        await asyncio.sleep(0.02)
        pub.down, pub.seconds = True, 0.0
        await _check(svc, other)
        await _retry(svc)
    lines = {(entry["event"], entry["user_id"]) for entry in logs if "publish" in entry["event"] or "emitted" in entry["event"]}
    assert lines == {("safety_assessment_publish_failed", str(other)), ("safety_assessment_publish_retry_failed", str(other))}
    assert str(gone) not in {entry.get("user_id") for entry in logs} and svc.pending_notices() == 1


@pytest.mark.parametrize("what", ["check", "answer"])
async def test_an_erasure_that_ends_a_background_publish_writes_no_line_about_the_user(what):
    pub, gone = _FailsLate(seconds=1.0), uuid4()
    svc = _svc(pub, L.LOW)
    if what == "check":
        await _check(svc, gone)
    else:
        await svc.filter_output(gone, "A synthetic answer.", user_crisis_level="CRITICAL", include_resources=True)
    with capture_logs() as logs:
        await _erase(svc, gone)
        await asyncio.sleep(0.02)
    assert len(pub.asked) == 0 and pub.given_up == 1
    assert [entry["event"] for entry in logs if entry.get("user_id") == str(gone)] == []


async def test_an_erasure_ends_the_event_about_a_filtered_answer():
    pub, gone = _Slow(), uuid4()
    svc = _svc(pub)
    answer = await svc.filter_output(gone, "A synthetic answer.", user_crisis_level="CRITICAL", include_resources=True)
    assert answer.resources_appended
    await _erase(svc, gone)
    await asyncio.sleep(0.25)
    assert pub.stored == [] and pub.given_up == 1


@pytest.mark.parametrize("level", [L.ELEVATED, L.LOW])
async def test_a_check_that_ends_after_the_erasure_began_publishes_nothing(level):
    reading, erased = asyncio.Event(), asyncio.Event()

    class _Waits(_Detector):
        async def detect(self, content, **kwargs):
            reading.set()
            await erased.wait()
            return await super().detect(content, **kwargs)

    pub, gone = _Publisher(), uuid4()
    svc = _svc(pub)
    svc._crisis_detector = _Waits(level)
    check = asyncio.create_task(_check(svc, gone))
    await reading.wait()
    await _erase(svc, gone)
    erased.set()
    assert (await check).crisis_level == level
    assert pub.asked == [] and svc.pending_notices() == 0


@pytest.mark.parametrize("ends", [True, False], ids=["stored", "still-running"])
async def test_an_event_that_came_during_the_erasure_makes_it_run_again(ends):
    """Its row can be there: the rows were deleted before it. The next attempt deletes it."""
    pub, gone = _Slow(seconds=0.0 if ends else 0.2), uuid4()
    svc = _svc(pub)
    await svc.purge_user_count(gone)
    await _check(svc, gone)
    assert len(pub.stored) == int(ends)
    with pytest.raises(RuntimeError, match="event"):
        await svc.purge_user(gone)
    await _erase(svc, gone)
    await asyncio.sleep(0.25)
    assert len(pub.stored) == int(ends)


async def test_a_stop_during_an_erasure_neither_sends_nor_names_the_erased_user():
    pub, gone = _Slow(seconds=3600, clean_up=0.4), uuid4()
    svc = _svc(pub)
    svc._shutdown_timeout_seconds = 0.4
    await _check(svc, gone)
    erasure = asyncio.create_task(svc.purge_user_count(gone))
    await asyncio.sleep(0.01)
    with capture_logs() as logs:
        await svc.shutdown()
    await erasure
    assert pub.stored == [] and len(pub.asked) == 0 and "abandoned" not in str(logs)


@pytest.mark.parametrize("steps", range(8))
async def test_an_attempt_that_begins_while_the_erasure_does_stores_nothing_after_it(steps):
    """Between two steps of the event loop there can be an attempt whose publish has not begun, so nobody can cancel it."""
    pub, gone = _Slow(seconds=0.05), uuid4()
    svc = await _with_a_failed_publish(pub, gone)
    svc.start_due_records()
    for _ in range(steps):
        await asyncio.sleep(0)
    await svc.purge_user_count(gone)
    assert pub.stored == []
    await asyncio.sleep(0.1)
    assert pub.stored == []
