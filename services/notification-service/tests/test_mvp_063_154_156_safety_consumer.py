"""MVP-063/151/154/156 (+MVP-086/181 notification side): one plane subscription; crisis never waits on monitoring mail."""
from __future__ import annotations

import asyncio
import re
import sys
import time
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import structlog
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import src.main as main
from notification_fakes import START, FakeNotifier, FakeRoster, FixedClock, clinician, make_pager
from solace_events.consumer import ProcessingStatus
from solace_events.schemas import (
    CrisisDetectedEvent,
    CrisisLevel,
    EscalationTriggeredEvent,
    EventMetadata,
    RiskFactor,
    SafetyAssessmentEvent,
    SessionStartedEvent,
)
from src import consumers
from src.consumers import handle_safety_event, register_safety_handlers
from src.domain import crisis_paging, monitoring, recipients
from src.domain.crisis_paging import CrisisPager
from src.domain.monitoring import RiskDigest, run_periodic
from src.domain.recipients import RosterClient
from src.domain.templates import TemplateType

C1 = clinician("clin-c1@test.invalid")
C2 = clinician("clin-c2@test.invalid")
BACKUP = clinician("clin-backup@test.invalid", backup=True)
FALLBACK = "fallback-oncall@test.invalid"
NOT_CLASSIFIED = "not classified (open the patient record)"
FREE_TEXT = "synthetic free text"


@pytest.fixture(autouse=True)
def _fresh_loggers(monkeypatch) -> None:
    """``capture_logs`` sees a module's logger whatever an earlier lifespan configured."""
    for module in (consumers, crisis_paging, monitoring):
        monkeypatch.setattr(module, "logger", structlog.get_logger(f"{module.__name__}.test"))


class _RecordingPlane:
    def __init__(self) -> None:
        self.subscriptions: list = []

    def subscribe(self, topic, event_types, handler, *, group_id, max_attempts=5) -> None:
        self.subscriptions.append((topic, tuple(event_types), group_id))


def _env(notifier, clock=None, roster=None, fallback=FALLBACK):
    clock, roster = clock or FixedClock(), roster or FakeRoster(on_call=[C1])
    pager, episodes, deliveries = make_pager(roster=roster, notifier=notifier, clock=clock, fallback=fallback)
    digest = RiskDigest(episodes=episodes, deliveries=deliveries, roster=roster, notifier=notifier,
                        settings=pager.settings, clock=clock, monotonic=clock.monotonic)
    return pager, digest, episodes, clock


def _assessment(user, level=CrisisLevel.ELEVATED, *evidence: str) -> SafetyAssessmentEvent:
    factors = [RiskFactor(factor_type="keyword", severity=Decimal("0.6"), evidence=e, confidence=Decimal("0.6")) for e in evidence]
    return SafetyAssessmentEvent(user_id=user, risk_level=level, risk_score=Decimal("0.6"), risk_factors=factors, detection_layer=1,
                                 recommended_action="monitor", metadata=EventMetadata(source_service="safety-service"))


def _crisis(user, level=CrisisLevel.CRITICAL, *indicators: str) -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=user, crisis_level=level, trigger_indicators=list(indicators), detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call",
                               metadata=EventMetadata(source_service="safety-service"))


def _escalation(user, priority: str, reason: str) -> EscalationTriggeredEvent:
    return EscalationTriggeredEvent(user_id=user, priority=priority, escalation_reason=reason,
                                    metadata=EventMetadata(source_service="safety-service"))


def _digests(outcome: str) -> float:
    return REGISTRY.get_sample_value("solace_monitoring_alert_delivery_total", {"outcome": outcome}) or 0.0


def _line(body: str, prefix: str) -> str:
    [line] = [line for line in body.splitlines() if line.startswith(prefix)]
    return line.removeprefix(prefix).strip()


# --- the subscription ---------------------------------------------------------------------------------------------


def test_mvp_063_handlers_subscribe_once_through_the_plane() -> None:
    plane = _RecordingPlane()
    register_safety_handlers(plane, pager=object(), digest=object())
    assert plane.subscriptions == [("solace.safety", ("safety.crisis.detected", "safety.escalation.triggered",
                                                      "safety.assessment.completed"), "solace-group-notifications")]


def test_mvp_063_no_local_dead_letter_path_or_kafka_gate_remains() -> None:
    for name in ("SafetyEventConsumer", "DeadLetterStore", "DeadLetterStoreSeam", "initialize_safety_consumer",
                 "UserServiceSettings", "_safety_consumer"):
        assert not hasattr(consumers, name), name
    source = Path(main.__file__).read_text(encoding="utf-8")
    assert "KafkaConfig" not in source and "_require_crisis_consumer" not in source


async def test_mvp_063_the_watched_group_and_topic_are_the_ones_consumed() -> None:
    """The lag alert (CRISIS_LAG_WATCH) and the consumer must name the same group, or a stalled pager is never seen."""
    from solace_events.service_plane import CRISIS_LAG_WATCH
    assert (consumers.NOTIFICATION_GROUP, consumers.SAFETY_TOPIC) in CRISIS_LAG_WATCH


async def test_w063_cri_1_the_planes_consumer_gives_a_page_its_worst_case() -> None:
    """A handler that outlasts the consumer's limit is cancelled and re-run, so the limit must hold a whole page."""
    from solace_events.service_plane import ServiceEventPlane
    pager, digest, _, _ = _env(FakeNotifier())
    plane = ServiceEventPlane("notification-service-test", pool=None, strict=False, use_mock=True)
    register_safety_handlers(plane, pager=pager, digest=digest)
    limit = plane._groups[consumers.NOTIFICATION_GROUP].consumer._handler_timeout_seconds
    attempt = crisis_paging.CRISIS_DELIVERY_TIMEOUT_SECONDS + 0.5
    assert limit >= 30 and recipients.ROSTER_LOOKUP_TIMEOUT_SECONDS + 2 * attempt < limit - 5


async def test_b4_an_event_whose_handler_failed_is_retried_and_then_kept_as_a_dead_letter(monkeypatch) -> None:
    """B-4: a failed crisis event is never recorded as processed. The plane retries it, then stores it."""
    from solace_events.service_plane import ServiceEventPlane
    pager, digest, episodes, _ = _env(FakeNotifier())
    calls = []
    async def down(tx, user_id):
        calls.append(user_id)
        raise ConnectionError("pool closed")
    monkeypatch.setattr(episodes, "lock_user", down)
    plane = ServiceEventPlane("notification-service-test", pool=None, strict=False, use_mock=True)
    register_safety_handlers(plane, pager=pager, digest=digest)
    event = _crisis(uuid4(), CrisisLevel.CRITICAL, "suicidal_ideation")
    consumer = plane._groups[consumers.NOTIFICATION_GROUP].consumer
    result = await consumer._process_message(consumers.SAFETY_TOPIC, 0, 0, event.to_dict())
    assert result.status is ProcessingStatus.FAILED and len(calls) == 5
    assert not await plane._idempotency_store.was_processed(event.metadata.event_id, consumers.NOTIFICATION_GROUP)
    assert await plane._dlq_store.count_unresolved_by_group([consumers.NOTIFICATION_GROUP]) == {consumers.NOTIFICATION_GROUP: 1}


# --- what an event leads to ---------------------------------------------------------------------------------------


async def test_mvp_154_monitoring_events_never_send_mail_inline() -> None:
    notifier = FakeNotifier()
    pager, digest, episodes, clock = _env(notifier)
    t0 = time.monotonic()
    await handle_safety_event(_assessment(uuid4()), pager=pager, monitor=digest.record)
    assert time.monotonic() - t0 < 0.1 and notifier.sent == []
    assert await episodes.due_risk_windows(now=clock(), window_seconds=0) != []


async def test_mvp_154_a_hanging_relay_cannot_stall_the_crisis_handler(monkeypatch) -> None:
    monkeypatch.setattr(crisis_paging, "CRISIS_DELIVERY_TIMEOUT_SECONDS", 0.2)
    pager, digest, episodes, _ = _env(FakeNotifier(hang={C1.email, FALLBACK}))
    event = CrisisDetectedEvent(user_id=uuid4(), crisis_level=CrisisLevel.CRITICAL, trigger_indicators=["suicidal_ideation"],
                                detection_layer=1, confidence=Decimal("0.9"), escalation_action="page_on_call",
                                metadata=EventMetadata(source_service="safety-service"))
    t0 = time.monotonic()
    await handle_safety_event(event, pager=pager, monitor=digest.record)          # returns; the sweep owns the retry (crisis-review F1)
    assert time.monotonic() - t0 < 1.5
    [episode] = await episodes.list_episodes(statuses=["open"])
    assert episode.page_count == 0 and episode.pages_requested == 1


async def test_high_assessment_folds_into_the_crisis_episode() -> None:
    notifier = FakeNotifier()
    pager, digest, _, _ = _env(notifier)
    user, turn = uuid4(), uuid4()
    meta = EventMetadata(correlation_id=turn, source_service="safety-service")
    crisis = CrisisDetectedEvent(user_id=user, crisis_level=CrisisLevel.HIGH, trigger_indicators=["self_harm"], detection_layer=1,
                                 confidence=Decimal("0.8"), escalation_action="page_on_call", metadata=meta)
    await handle_safety_event(crisis, pager=pager, monitor=digest.record)
    await handle_safety_event(_assessment(user, CrisisLevel.HIGH).model_copy(update={"metadata": meta}), pager=pager, monitor=digest.record)
    assert len(notifier.sent) == 1


USER = UUID("00000000-0000-4000-a000-000000000001")


@pytest.mark.parametrize(("event", "level", "categories"), [
    (_crisis(USER, CrisisLevel.ELEVATED, "hopelessness", FREE_TEXT), "ELEVATED", ["hopelessness"]),
    (_assessment(USER, CrisisLevel.ELEVATED, "self_harm", "hopelessness", FREE_TEXT), "ELEVATED", ["hopelessness", "self_harm"]),
    (_escalation(USER, "MEDIUM", "auto:ELEVATED:hopelessness"), "ELEVATED", ["hopelessness"]),
    (_escalation(USER, "LOW", FREE_TEXT), "LOW", []),
])
async def test_below_high_is_monitored_with_category_codes_only(event, level, categories) -> None:
    pager, _, episodes, _ = _env(FakeNotifier())
    monitored = []
    async def monitor(**kw):
        monitored.append(kw)
    with structlog.testing.capture_logs() as logs:
        await handle_safety_event(event, pager=pager, monitor=monitor)
    assert monitored == [{"user_id": USER, "level": level, "categories": categories,
                          "correlation_id": event.metadata.correlation_id}]
    assert await episodes.count_open() == 0 and FREE_TEXT not in repr(logs)


@pytest.mark.parametrize("event", [
    _crisis(USER, CrisisLevel.LOW, "hopelessness"), _crisis(USER, CrisisLevel.NONE), _assessment(USER, CrisisLevel.LOW),
    _assessment(USER, CrisisLevel.NONE), SessionStartedEvent(user_id=USER, session_number=1)])
async def test_lower_levels_and_other_events_do_nothing(event) -> None:
    pager, _, episodes, _ = _env(FakeNotifier())
    async def monitor(**kw):
        pytest.fail("monitored")
    await handle_safety_event(event, pager=pager, monitor=monitor)
    assert await episodes.count_open() == 0


@pytest.mark.parametrize("event", [
    _crisis(USER, CrisisLevel.HIGH, FREE_TEXT), _crisis(USER, CrisisLevel.CRITICAL), _escalation(USER, "HIGH", FREE_TEXT)],
    ids=["free_text", "unknown_flag", "manual_escalation"])
async def test_a_crisis_without_a_category_code_pages_as_not_classified(event) -> None:
    """A producer that has no code for a flag sends none: "none reported" would read as an alert with no basis."""
    notifier = FakeNotifier()
    pager, digest, _, _ = _env(notifier)
    with structlog.testing.capture_logs() as logs:
        await handle_safety_event(event, pager=pager, monitor=digest.record)
    assert _line(notifier.sent[0].body, "Categories:") == NOT_CLASSIFIED
    assert FREE_TEXT not in notifier.sent[0].body + repr(logs)


async def test_mvp_151_the_same_event_again_pages_nobody_again() -> None:
    notifier = FakeNotifier()
    pager, digest, _, _ = _env(notifier, roster=FakeRoster(on_call=[C1, C2]))
    event = _crisis(uuid4(), CrisisLevel.CRITICAL, "suicidal_ideation")
    for _ in range(3):
        await handle_safety_event(event, pager=pager, monitor=digest.record)
    assert sorted(s.address for s in notifier.sent) == [C1.email, C2.email]


# --- the monitoring digest ----------------------------------------------------------------------------------------


async def test_mvp_086_elevated_assessments_coalesce_into_one_risk_alert() -> None:
    notifier = FakeNotifier()
    pager, digest, _, clock = _env(notifier)
    user = uuid4()
    for _ in range(5):
        await handle_safety_event(_assessment(user), pager=pager, monitor=digest.record)
        clock.advance(120)
    assert await digest.send_due() == 0
    clock.advance(300)
    assert await digest.send_due() == 1
    assert notifier.sent[0].subject == "[Solace RISK ELEVATED] monitoring summary - 5 assessment(s)"
    assert await digest.send_due() == 0


async def test_mvp_156_risk_alert_failure_is_counted_logged_and_retried() -> None:
    notifier = FakeNotifier(reject={C1.email, FALLBACK})
    pager, digest, episodes, clock = _env(notifier)
    user = uuid4()
    await digest.record(user_id=user, level="ELEVATED", categories=["hopelessness"], correlation_id=uuid4())
    clock.advance(900)
    before = REGISTRY.get_sample_value("solace_monitoring_alert_delivery_total", {"outcome": "failed"}) or 0.0
    with structlog.testing.capture_logs() as logs:
        assert await digest.send_due() == 0
    assert (REGISTRY.get_sample_value("solace_monitoring_alert_delivery_total", {"outcome": "failed"}) or 0.0) - before == 1.0
    failed = [entry for entry in logs if entry["event"] == "risk_alert_delivery_failed"]
    assert failed and failed[0]["log_level"] == "error" and "test.invalid" not in repr(logs)
    notifier.reject.clear()
    assert await digest.send_due() == 1


async def test_mvp_156_a_risk_alert_that_nobody_gets_is_loud_and_stays_owed(monkeypatch) -> None:
    """It gave up here until WS-13.F7: see ``test_ws13_f7_digest_outage.py``."""
    monkeypatch.setattr(monitoring, "RISK_DIGEST_CRITICAL_ATTEMPTS", 2)
    notifier = FakeNotifier(reject={C1.email, FALLBACK})
    pager, digest, episodes, clock = _env(notifier)
    await digest.record(user_id=uuid4(), level="ELEVATED", categories=[], correlation_id=uuid4())
    clock.advance(900)
    with structlog.testing.capture_logs() as logs:
        await digest.send_due()
        await digest.send_due()
    assert any(entry["event"] == "risk_alert_undeliverable" and entry["log_level"] == "critical" for entry in logs)
    notifier.reject.clear()
    clock.advance(3600)
    assert await digest.send_due() == 1


async def test_mvp_156_the_digest_says_who_when_how_often_and_why() -> None:
    notifier, user = FakeNotifier(), uuid4()
    pager, digest, _, clock = _env(notifier)
    await digest.record(user_id=user, level="ELEVATED", categories=["hopelessness"], correlation_id=uuid4())
    clock.advance(60)
    await digest.record(user_id=user, level="ELEVATED", categories=["self_harm"], correlation_id=uuid4())
    clock.advance(900)
    delivered = _digests("delivered")
    assert await digest.send_due() == 1 and _digests("delivered") - delivered == 1.0
    body = notifier.sent[0].body
    assert [_line(body, p) for p in ("Level:", "Categories:", "Assessments:", "User id:")] == [
        "ELEVATED", "hopelessness, self_harm", "2", str(user)]
    assert _line(body, "Window start (UTC):") == START.strftime("%Y-%m-%dT%H:%M:%SZ") == "2026-10-19T08:00:00Z"
    assert _line(body, "Window end (UTC):") == "2026-10-19T08:01:00Z"


async def test_mvp_156_a_digest_without_codes_never_says_none_reported() -> None:
    """The window stores codes only, so it cannot tell "nothing sent" from "something withheld"."""
    notifier = FakeNotifier()
    pager, digest, _, clock = _env(notifier)
    await handle_safety_event(_assessment(uuid4(), CrisisLevel.ELEVATED, FREE_TEXT), pager=pager, monitor=digest.record)
    clock.advance(900)
    assert await digest.send_due() == 1
    assert _line(notifier.sent[0].body, "Categories:") == NOT_CLASSIFIED


@pytest.mark.parametrize(("roster", "reject", "reached"), [
    (FakeRoster(on_call=[C1, C2, BACKUP]), set(), {C1.email, C2.email}),
    (FakeRoster(on_call=[C1, C2, BACKUP]), {C1.email}, {C2.email}),
    (FakeRoster(on_call=[C1, BACKUP]), {C1.email}, {FALLBACK}),
    (FakeRoster(on_call=[BACKUP]), set(), {FALLBACK}),
    (FakeRoster(on_call=[C1], fail_on_call=True), set(), {FALLBACK}),
], ids=["clinicians", "one_is_enough", "all_rejected", "only_a_backup", "roster_down"])
async def test_mvp_156_the_digest_goes_to_the_clinicians_on_call_then_the_fallback(roster, reject, reached) -> None:
    notifier = FakeNotifier(reject=reject)
    _, digest, _, clock = _env(notifier, roster=roster)
    await digest.record(user_id=uuid4(), level="ELEVATED", categories=[], correlation_id=uuid4())
    clock.advance(900)
    assert await digest.send_due() == 1
    assert {s.address for s in notifier.sent} == reached and len(notifier.sent) == len(reached)


async def test_mvp_156_without_any_recipient_the_digest_fails_loudly() -> None:
    _, digest, _, clock = _env(FakeNotifier(), roster=FakeRoster(), fallback="")
    await digest.record(user_id=uuid4(), level="ELEVATED", categories=[], correlation_id=uuid4())
    clock.advance(900)
    failed = _digests("failed")
    with structlog.testing.capture_logs() as logs:
        assert await digest.send_due() == 0
    assert _digests("failed") - failed == 1.0 and any(entry["event"] == "risk_alert_delivery_failed" for entry in logs)


async def test_mvp_150_every_digest_attempt_is_recorded_without_an_address() -> None:
    notifier, user = FakeNotifier(reject={C1.email}), uuid4()
    clock, roster = FixedClock(), FakeRoster(on_call=[C1])
    pager, episodes, deliveries = make_pager(roster=roster, notifier=notifier, clock=clock)
    digest = RiskDigest(episodes=episodes, deliveries=deliveries, roster=roster, notifier=notifier, settings=pager.settings, clock=clock, monotonic=clock.monotonic)
    await digest.record(user_id=user, level="ELEVATED", categories=[], correlation_id=uuid4())
    clock.advance(900)
    await digest.send_due()
    assert [(r.kind, r.channel, r.template_id, r.subject_user_id, r.recipient_role, r.status) for r in deliveries.records()] == [
        ("risk_digest", "email", "risk_alert", user, "on_call", "FAILED"),
        ("risk_digest", "email", "risk_alert", user, "fallback", "DELIVERED")]
    assert "test.invalid" not in repr(deliveries.records())


async def test_mvp_156_an_assessment_during_the_send_is_reported_by_the_next_digest(monkeypatch) -> None:
    notifier, user = FakeNotifier(), uuid4()
    _, digest, _, clock = _env(notifier)
    await digest.record(user_id=user, level="ELEVATED", categories=[], correlation_id=uuid4())
    clock.advance(900)
    original = notifier.deliver_one
    async def one_more_meanwhile(*args, **kw):
        monkeypatch.setattr(notifier, "deliver_one", original)
        await digest.record(user_id=user, level="ELEVATED", categories=["self_harm"], correlation_id=uuid4())
        return await original(*args, **kw)
    monkeypatch.setattr(notifier, "deliver_one", one_more_meanwhile)
    assert [await digest.send_due() for _ in range(3)] == [1, 1, 0]
    assert [_line(s.body, "Assessments:") for s in notifier.sent] == ["1", "2"]


async def test_mvp_156_a_window_that_breaks_does_not_stop_the_next_one(monkeypatch) -> None:
    notifier = FakeNotifier()
    _, digest, _, clock = _env(notifier)
    for _ in range(2):
        await digest.record(user_id=uuid4(), level="ELEVATED", categories=[], correlation_id=uuid4())
        clock.advance(1)
    clock.advance(900)
    original, calls = notifier.render, []
    def breaks_once(*args, **kw):
        calls.append(args)
        if len(calls) == 1:
            raise RuntimeError(f"text that quotes {C1.email}")
        return original(*args, **kw)
    monkeypatch.setattr(notifier, "render", breaks_once)
    failed = _digests("failed")
    with structlog.testing.capture_logs() as logs:
        assert await digest.send_due() == 1
    assert _digests("failed") - failed == 1.0 and "test.invalid" not in repr(logs)
    assert await digest.send_due() == 1                                            # the broken one is still owed


async def test_mvp_154_a_hanging_relay_holds_a_digest_for_two_attempts_only(monkeypatch) -> None:
    monkeypatch.setattr(monitoring, "RISK_DELIVERY_TIMEOUT_SECONDS", 0.1)
    _, digest, _, clock = _env(FakeNotifier(hang={C1.email, C2.email, FALLBACK}), roster=FakeRoster(on_call=[C1, C2]))
    await digest.record(user_id=uuid4(), level="ELEVATED", categories=[], correlation_id=uuid4())
    clock.advance(900)
    t0 = time.monotonic()
    assert await digest.send_due() == 0 and time.monotonic() - t0 < 1.0


# --- the sweeps ---------------------------------------------------------------------------------------------------


async def test_run_periodic_survives_every_failure_and_ends_only_when_cancelled() -> None:
    calls = []
    async def fn() -> int:
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError(f"text that quotes {C1.email}")
        return 0
    with structlog.testing.capture_logs() as logs:
        task = asyncio.create_task(run_periodic("risk_digest", fn, interval_seconds=0.01))
        async with asyncio.timeout(5):
            while len(calls) < 4:
                await asyncio.sleep(0.01)
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    failures = [entry for entry in logs if entry["event"] == "periodic_task_failed"]
    assert [(f["log_level"], f["task"], f["error_type"]) for f in failures] == [("error", "risk_digest", "ConnectionError")] * 2
    assert "test.invalid" not in repr(logs)


async def test_crisis_review_f1_a_page_nobody_got_is_sent_by_the_sweep() -> None:
    notifier = FakeNotifier(reject={C1.email, FALLBACK})
    pager, digest, episodes, clock = _env(notifier)
    await handle_safety_event(_crisis(uuid4(), CrisisLevel.CRITICAL, "suicidal_ideation"), pager=pager, monitor=digest.record)
    assert notifier.sent == []
    notifier.reject.clear()
    clock.advance(crisis_paging.CRISIS_PAGE_RETRY_SWEEP_SECONDS)
    task = asyncio.create_task(run_periodic("crisis_page_retry", pager.retry_pending_pages, interval_seconds=60))
    async with asyncio.timeout(5):
        while not notifier.sent:
            await asyncio.sleep(0.01)
    task.cancel()
    assert [s.address for s in notifier.sent] == [C1.email]                        # the first pass runs at start-up


async def test_run_periodic_ends_between_two_runs_when_it_is_told_to_stop() -> None:
    calls, stop = [], asyncio.Event()
    async def fn() -> int:
        calls.append(1)
        return 0
    task = asyncio.create_task(run_periodic("risk_digest", fn, interval_seconds=60, stop=stop))
    async with asyncio.timeout(5):
        while not calls:
            await asyncio.sleep(0.01)
        stop.set()
        await task                                                                 # it does not sleep the minute out
    assert calls == [1]


# --- shutdown -----------------------------------------------------------------------------------------------------


class _SlowRelay(FakeNotifier):
    """Accepts a mail after ``seconds``. ``in_hand`` counts the mails the relay is still busy with."""

    def __init__(self, seconds: float) -> None:
        super().__init__()
        self.seconds, self.in_hand = seconds, 0

    async def deliver_one(self, channel_type, target, rendered, *, timeout_seconds, metadata=None):
        self.in_hand += 1
        try:
            await asyncio.sleep(self.seconds)
            return await super().deliver_one(channel_type, target, rendered, timeout_seconds=timeout_seconds, metadata=metadata)
        finally:
            self.in_hand -= 1


async def _stop_during_a_sweep(pager, digest, episodes, relay: _SlowRelay, *, mails: int) -> int:
    """Start the sweeps on the real runtime and plane and stop it with ``mails`` in hand.

    Returns how many mails were still in hand when a datastore closed.
    """
    from solace_events.service_plane import ServiceEventPlane
    from solace_infrastructure.runtime.bootstrap import ServiceRuntime, stop_service_runtime
    runtime, closed = ServiceRuntime(main.SPEC), []
    async def datastore() -> None:
        closed.append(relay.in_hand)
    runtime.register_shutdown("datastore", datastore)
    plane = runtime.event_plane = ServiceEventPlane("notification-service-test", pool=None, strict=False, use_mock=True)
    await plane.start()
    runtime.register_shutdown("event_plane", plane.stop)
    main._start_crisis_consumer(runtime, pager=pager, digest=digest)
    tasks = main._start_sweeps(runtime, main.Alerting(episodes, pager._deliveries, pager._roster, pager, digest))
    async with asyncio.timeout(5):
        while relay.in_hand < mails:
            await asyncio.sleep(0.01)
    assert runtime.dead_background_task() is None
    await stop_service_runtime(runtime)
    assert all(task.done() for task in tasks.values()) and len(closed) == 1
    return closed[0]


async def _pending_pages(episodes, pager, count: int) -> None:
    """``count`` crises whose first pass reached nobody."""
    pager._notifier.reject = {C1.email, FALLBACK}
    seconds, pager._notifier.seconds = pager._notifier.seconds, 0
    for _ in range(count):
        await handle_safety_event(_crisis(uuid4(), CrisisLevel.CRITICAL, "suicidal_ideation"), pager=pager, monitor=None)
    pager._notifier.reject, pager._notifier.seconds = set(), seconds
    pager._notifier.attempts.clear()
    assert len(await episodes.pending_pages(limit=100)) == count


async def test_a_page_the_sweep_has_in_hand_is_finished_and_recorded_on_shutdown() -> None:
    relay = _SlowRelay(0.4)
    pager, digest, episodes, _ = _env(relay)
    await _pending_pages(episodes, pager, 1)
    assert await _stop_during_a_sweep(pager, digest, episodes, relay, mails=1) == 0
    assert [s.address for s in relay.sent] == [C1.email]
    assert await episodes.pending_pages(limit=100) == []                           # so the next process pages nobody again


async def test_on_shutdown_the_sweep_starts_no_other_page() -> None:
    """A page that starts late would be cut off; the next process sends it instead."""
    relay, at_once = _SlowRelay(0.4), crisis_paging.MAX_CONCURRENT_RETRIES
    pager, digest, episodes, _ = _env(relay)
    await _pending_pages(episodes, pager, at_once + 3)
    await _stop_during_a_sweep(pager, digest, episodes, relay, mails=at_once)
    assert len(relay.sent) == len(relay.attempts) == at_once
    assert len(await episodes.pending_pages(limit=100)) == 3


async def test_a_digest_in_hand_is_finished_on_shutdown_and_no_other_is_started() -> None:
    relay = _SlowRelay(0.4)
    pager, digest, episodes, clock = _env(relay)
    for _ in range(2):
        await handle_safety_event(_assessment(uuid4()), pager=pager, monitor=digest.record)
    clock.advance(901)
    await _stop_during_a_sweep(pager, digest, episodes, relay, mails=1)
    assert len(relay.sent) == 1
    assert len(await episodes.due_risk_windows(now=clock(), window_seconds=900)) == 1


async def test_a_relay_that_hangs_holds_the_shutdown_for_a_bounded_time_and_the_page_stays_pending(monkeypatch) -> None:
    from solace_infrastructure.runtime.bootstrap import SHUTDOWN_STEP_TIMEOUT_SECONDS
    assert monitoring.SWEEP_STOP_SECONDS < SHUTDOWN_STEP_TIMEOUT_SECONDS          # else the runtime cuts the wait off
    monkeypatch.setattr(monitoring, "SWEEP_STOP_SECONDS", 0.2)
    monkeypatch.setattr(main, "logger", structlog.get_logger("main.test"))
    relay = _SlowRelay(60)
    pager, digest, episodes, _ = _env(relay)
    await _pending_pages(episodes, pager, 1)
    with structlog.testing.capture_logs() as logs:
        async with asyncio.timeout(3):
            assert await _stop_during_a_sweep(pager, digest, episodes, relay, mails=1) == 0
    assert [(e["log_level"], e["tasks"]) for e in logs if e["event"] == "sweeps_cut_off"] == [("warning", ["crisis_page_retry"])]
    assert relay.sent == [] and len(await episodes.pending_pages(limit=100)) == 1


# --- composition --------------------------------------------------------------------------------------------------


def test_escalation_alert_is_gone_with_its_free_text() -> None:
    """Escalations page through CRISIS_ALERT. The old template printed the raw reason, which can be message text."""
    assert "escalation_alert" not in {t.value for t in TemplateType}
    source = (Path(main.__file__).parent / "domain" / "templates.py").read_text(encoding="utf-8")
    assert "escalation_reason" not in source


def test_mvp_063_lifespan_wires_the_plane_and_the_digest(monkeypatch) -> None:
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    with TestClient(main.app):
        state = main.app.state
        assert isinstance(state.pager, CrisisPager)
        assert not state.background_tasks["risk_digest"].done()
        assert not state.background_tasks["crisis_page_retry"].done()          # crisis-review F1


def test_mvp_063_with_events_off_the_service_boots_and_says_it_does_not_consume(monkeypatch) -> None:
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    with TestClient(main.app) as client:
        assert client.get("/live").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 503 and ready.json()["checks"]["safety_consumer"]["ok"] is False


def test_mvp_011_the_lifespan_gives_the_roster_a_service_token(monkeypatch) -> None:
    """Without a token every roster lookup fails, and every page goes to the fallback mailbox only."""
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    monkeypatch.setenv("AUTH_SECRET_KEY", "unit-test-key-that-is-long-enough-0123456789")
    monkeypatch.setenv("SERVICE_USER_SERVICE_URL", "http://user-service:8001")
    with TestClient(main.app) as client:
        roster = main.app.state.pager._roster
        assert isinstance(roster, RosterClient) and roster._base_url == "http://user-service:8001"
        async def headers():
            return await roster._headers()
        sent = client.portal.call(headers)
    assert re.fullmatch(r"Bearer \S+\.\S+\.\S+", sent["Authorization"])
