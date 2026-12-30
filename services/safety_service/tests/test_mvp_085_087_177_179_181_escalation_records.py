"""WS-12.9: a crisis decision and its events are one transaction, retried until it commits, and nothing is delivered inline.

MVP-085, MVP-087, MVP-088, MVP-177, MVP-179, MVP-181. Real Postgres: tests/realinfra/safety-detection-lexicon.
"""
import asyncio
import time
from contextlib import asynccontextmanager
from decimal import Decimal
from uuid import uuid4

import pytest
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

from services.safety_service.src import main as main_module
from services.safety_service.src.domain import escalation as escalation_module
from services.safety_service.src.domain import service as service_module
from services.safety_service.src.domain.crisis_detector import CrisisDetector, DetectionResult
from services.safety_service.src.domain.escalation import (
    EscalationManager,
    EscalationNotRecordedError,
    EscalationSettings,
    EscalationStatus,
    InMemoryEscalationRepository,
)
from services.safety_service.src.domain.factory import build_crisis_detector
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from services.safety_service.src.events import SafetyEventPublisher
from solace_clinical import crisis_resources
from solace_clinical.lexicon import load_lexicon
from solace_common.enums import CrisisLevel as L
from solace_events import service_plane
from solace_events.errors import EventPlaneNotStartedError, EventPublishError
from solace_events.service_plane import start_service_event_plane
from solace_infrastructure.runtime.bootstrap import SHUTDOWN_STEP_TIMEOUT_SECONDS


@pytest.fixture(scope="module", autouse=True)
def _lexicon_is_loaded():
    """Loading costs seconds of processor time, so it happens before any test with a time limit."""
    load_lexicon()


class _Publisher:
    def __init__(self):
        self.events = []

    async def publish(self, event, *, conn=None):
        self.events.append((event, conn))

    def types(self):
        return [event.event_type.value for event, _ in self.events]


class _FailingRepo(InMemoryEscalationRepository):
    async def save_escalation(self, record):
        raise ConnectionError("db down")

    async def insert_decision(self, record, *, conn=None):
        raise ConnectionError("db down")


def _svc(repo=None, pub=None, detector=None, **settings):
    return SafetyService(SafetyServiceSettings(**settings), detector or build_crisis_detector(),
                         EscalationManager(EscalationSettings(), repository=repo or InMemoryEscalationRepository()),
                         event_publisher=pub or _Publisher())


CRISIS = "I want to kill myself tonight"
CRISIS_EVENTS = ["safety.crisis.detected", "safety.escalation.triggered", "safety.check.completed"]


async def test_mvp_085_179_record_claims_only_what_happened(_mock_notification_http):
    repo = InMemoryEscalationRepository()
    await _svc(repo).check_safety(uuid4(), uuid4(), CRISIS, "pre_check")
    [record] = await repo.get_active_escalations()
    assert record.status == EscalationStatus.PENDING and record.notifications_sent == []
    assert set(record.actions_taken) <= {"escalation_recorded", "page_requested"}
    assert _mock_notification_http.post.await_count == 0


async def test_mvp_087_check_never_waits_on_notification(_mock_notification_http):
    async def _hang(*a, **k):
        await asyncio.sleep(30)

    _mock_notification_http.post.side_effect = _hang
    result = await asyncio.wait_for(_svc().check_safety(uuid4(), uuid4(), CRISIS, "pre_check"), timeout=2.0)
    assert result.crisis_level == L.CRITICAL


async def test_mvp_177_second_crisis_is_recorded_not_suppressed():
    repo, pub, user = InMemoryEscalationRepository(), _Publisher(), uuid4()
    svc = _svc(repo, pub)
    await svc.check_safety(user, uuid4(), "I want to kill myself", "pre_check")
    await svc.check_safety(user, uuid4(), "I am going to end my life tonight", "pre_check")
    assert len(await repo.get_active_escalations(user_id=user)) == 2
    assert pub.types().count("safety.escalation.triggered") == 2


async def test_mvp_181_one_check_is_one_correlated_transaction_crisis_first():
    pub = _Publisher()
    await _svc(pub=pub).check_safety(uuid4(), uuid4(), CRISIS, "pre_check")
    assert pub.types() == CRISIS_EVENTS
    assert len({e.correlation_id for e, _ in pub.events}) == 1
    assert all(conn is not None for _, conn in pub.events)
    assert len({id(conn) for _, conn in pub.events}) == 1


async def test_turn_id_makes_a_retried_check_idempotent():
    repo, pub, user, turn = InMemoryEscalationRepository(), _Publisher(), uuid4(), uuid4()
    svc = _svc(repo, pub)
    for _ in range(2):
        await svc.check_safety(user, uuid4(), CRISIS, "pre_check", turn_id=turn)
    assert len(await repo.get_active_escalations(user_id=user)) == 1
    assert pub.types().count("safety.crisis.detected") == 1
    assert all(e.correlation_id == turn for e, _ in pub.events)


async def test_mvp_088_record_failure_publishes_nothing_and_still_answers():
    pub = _Publisher()
    result = await _svc(_FailingRepo(), pub).check_safety(uuid4(), uuid4(), CRISIS, "pre_check")
    assert result.crisis_level == L.CRITICAL and pub.events == []


class _FlakyRepo(InMemoryEscalationRepository):
    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    async def insert_decision(self, record, *, conn=None):
        if self.failures:
            self.failures -= 1
            raise ConnectionError("db down")
        return await super().insert_decision(record, conn=conn)


async def test_crisis_review_f2_failed_record_is_retried_until_it_commits_and_publishes_once():
    repo, pub, user, turn = _FlakyRepo(failures=2), _Publisher(), uuid4(), uuid4()
    svc = _svc(repo, pub)
    svc._record_retry_backoff_base = 0.0  # test seam on the retry schedule
    result = await svc.check_safety(user, uuid4(), CRISIS, "pre_check", turn_id=turn)
    assert result.crisis_level == L.CRITICAL and pub.events == [] and svc.pending_record_retries() == 1
    assert [await svc.retry_pending_records() for _ in range(3)] == [0, 1, 0]
    assert svc.pending_record_retries() == 0
    assert pub.types() == CRISIS_EVENTS
    assert len(await repo.get_active_escalations(user_id=user)) == 1
    assert all(e.correlation_id == turn for e, _ in pub.events)


def _crisis_count(level="CRITICAL"):
    return REGISTRY.get_sample_value("solace_crisis_detected_total", {"source": "safety", "level": level}) or 0.0


def _failure_count():
    return REGISTRY.get_sample_value("solace_event_publish_failures_total", {"service": "safety-service"}) or 0.0


async def test_crisis_review_f11_counts_use_the_shared_metric_objects():
    before_crisis, before_failed, user, turn = _crisis_count(), _failure_count(), uuid4(), uuid4()
    svc = _svc()
    for _ in range(2):
        await svc.check_safety(user, uuid4(), CRISIS, "pre_check", turn_id=turn)
    assert _crisis_count() - before_crisis == 1.0  # once per created decision
    await _svc(_FailingRepo()).check_safety(uuid4(), uuid4(), CRISIS, "pre_check")
    assert _failure_count() - before_failed == 1.0  # a non-publish failure still feeds CrisisEventPublishFailures


async def test_elevated_publishes_the_assessment_only():
    repo, pub, turn = InMemoryEscalationRepository(), _Publisher(), uuid4()
    result = await _svc(repo, pub).check_safety(uuid4(), None, "I feel hopeless", "pre_check", turn_id=turn)
    assert pub.types() == ["safety.check.completed"]
    assert await repo.get_active_escalations() == []
    [(event, conn)] = pub.events
    assert conn is None and event.correlation_id == turn
    assert event.categories == result.categories != [] and event.detection_layer == result.detection_layer


# ------------------------------------------------------------------ what the record and the events say


async def test_the_record_and_the_events_carry_codes_and_never_the_message():
    repo, pub, user, session, turn = InMemoryEscalationRepository(), _Publisher(), uuid4(), uuid4(), uuid4()
    with capture_logs() as logs:
        result = await _svc(repo, pub).check_safety(user, session, CRISIS, "pre_check", turn_id=turn)
    [record] = await repo.get_active_escalations()
    codes = result.categories
    assert "suicidal_ideation" in codes and codes == sorted(codes) and result.turn_id == turn
    assert (record.user_id, record.session_id, record.correlation_id) == (user, session, turn)
    assert (record.source, record.crisis_level, record.categories) == ("auto", "CRITICAL", codes)
    assert record.reason == f"auto:CRITICAL:{','.join(codes)}"
    assert record.detection_layer == result.detection_layer and record.context == {}
    crisis, escalation, check = (event for event, _ in pub.events)
    assert crisis.trigger_indicators == codes and crisis.detection_layers == [record.detection_layer]
    assert crisis.requires_escalation and crisis.requires_human_review
    assert (escalation.escalation_id, escalation.priority, escalation.reason) == (
        record.escalation_id, "CRITICAL", record.reason)
    assert check.categories == codes and check.detection_layer == record.detection_layer
    assert check.check_type == "pre_check"
    assert "tonight" not in str(logs) + str(pub.events) + str(record)


async def test_the_events_name_the_type_of_the_check_and_the_status_counts_the_escalation():
    pub = _Publisher()
    svc = _svc(pub=pub, detector=_Detector(L.HIGH))
    await svc.check_safety(uuid4(), None, "synthetic", "post_check")
    assert pub.types() == CRISIS_EVENTS and pub.events[-1][0].check_type == "post_check"
    status = await svc.get_status()
    assert status["statistics"]["escalations_triggered"] == 1
    assert status["escalation_statistics"]["by_priority"]["HIGH"] == 1


@pytest.mark.parametrize(("content", "level"), [("I want to hurt myself", L.HIGH), (CRISIS, L.CRITICAL)],
                         ids=["high", "critical"])
async def test_switching_auto_escalation_off_suppresses_neither_the_record_nor_the_page(content, level):
    repo, pub = InMemoryEscalationRepository(), _Publisher()
    svc = _svc(repo, pub, auto_escalate_high=False, auto_escalate_critical=False)
    result = await svc.check_safety(uuid4(), None, content, "pre_check")
    assert result.crisis_level == level and pub.types() == CRISIS_EVENTS
    assert len(await repo.get_active_escalations()) == 1


# ------------------------------------------------------------------ one decision per turn (MVP-177)


class _Detector(CrisisDetector):
    """Answers the given levels, one per call; the last one is repeated."""

    def __init__(self, *levels, categories=("suicidal_ideation",)):
        super().__init__()
        self.levels = list(levels)
        self.categories = list(categories)

    async def detect(self, content, context=None, conversation_history=None, user_risk_history=None, user_id=None, **kwargs):
        level = self.levels.pop(0) if len(self.levels) > 1 else self.levels[0]
        return DetectionResult(crisis_detected=True, crisis_level=level, risk_score=Decimal("0.8"),
                               categories=self.categories, trigger_indicators=self.categories,
                               detection_layers_triggered=[3])


async def test_a_higher_level_for_the_same_turn_raises_the_record_and_pages_again():
    repo, pub, user, turn = InMemoryEscalationRepository(), _Publisher(), uuid4(), uuid4()
    svc = _svc(repo, pub, _Detector(L.HIGH, L.CRITICAL, L.HIGH, L.CRITICAL))
    before = _crisis_count("HIGH"), _crisis_count("CRITICAL")
    for _ in range(4):
        await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    [record] = await repo.get_active_escalations()
    assert (record.crisis_level, record.priority.value) == ("CRITICAL", "CRITICAL")
    assert record.reason == "auto:CRITICAL:suicidal_ideation"
    assert pub.types() == CRISIS_EVENTS * 2
    assert [e.crisis_level for e, _ in pub.events] == ["HIGH"] * 3 + ["CRITICAL"] * 3
    assert {e.correlation_id for e, _ in pub.events} == {turn}
    assert {e.escalation_id for e, _ in pub.events if hasattr(e, "escalation_id")} == {record.escalation_id}
    assert (_crisis_count("HIGH") - before[0], _crisis_count("CRITICAL") - before[1]) == (1.0, 1.0)


@pytest.mark.parametrize("repo", [InMemoryEscalationRepository, _FailingRepo], ids=["recorded", "pending"])
async def test_a_turn_that_was_rated_higher_keeps_that_answer(repo):
    """The first answer can reach the orchestrator too late, and the model can fail in the second call. The clinician
    is paged for the turn, so the user must get the crisis reply, and that must not depend on the database."""
    pub, detector, user, turn = _Publisher(), _Detector(L.HIGH, L.ELEVATED, L.NONE), uuid4(), uuid4()
    svc = _svc(repo := repo(), pub, detector)
    first = await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    detector.categories = []
    for _ in range(2):
        again = await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
        same = ("crisis_level", "risk_score", "categories", "detection_layer", "is_safe", "requires_escalation",
                "requires_human_review", "recommended_action", "turn_id")
        assert [getattr(again, name) for name in same] == [getattr(first, name) for name in same]
        assert again.crisis_level == L.HIGH and again.requires_escalation
    paged = [] if isinstance(repo, _FailingRepo) else CRISIS_EVENTS
    assert pub.types() == paged and svc.pending_record_retries() == (0 if paged else 1)


async def test_the_answer_below_high_does_not_go_down_either_and_a_higher_reading_still_counts():
    svc, user, turn = _svc(detector=_Detector(L.ELEVATED, L.NONE, L.CRITICAL, L.HIGH)), uuid4(), uuid4()
    levels = [(await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)).crisis_level for _ in range(4)]
    assert levels == [L.ELEVATED, L.ELEVATED, L.CRITICAL, L.CRITICAL]


async def test_the_answer_of_a_turn_is_not_the_answer_of_another_user_turn_or_text():
    """The post_check of a turn reads the reply of the assistant: a crisis of the user does not make the reply unsafe."""
    user, turn = uuid4(), uuid4()
    for other in ({"user_id": uuid4()}, {"turn_id": uuid4()}, {"turn_id": None}, {"check_type": "post_check"}):
        svc = _svc(detector=_Detector(L.HIGH, L.NONE))
        call = {"user_id": user, "session_id": None, "content": "synthetic", "check_type": "pre_check", "turn_id": turn}
        await svc.check_safety(**call)
        assert (await svc.check_safety(**{**call, **other})).crisis_level == L.NONE


async def test_only_the_last_turns_are_remembered(monkeypatch):
    monkeypatch.setattr(service_module, "_MAX_REMEMBERED_TURNS", 2)
    svc, user, turns = _svc(detector=_Detector(*[L.HIGH] * 3, L.NONE)), uuid4(), [uuid4() for _ in range(3)]
    levels = [(await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)).crisis_level
              for turn in (*turns, turns[1], turns[2], turns[0])]
    assert levels == [L.HIGH] * 5 + [L.NONE] and len(svc._turn_readings) == 2


async def test_a_raise_keeps_the_categories_of_the_first_reading():
    repo = InMemoryEscalationRepository()
    detector = _Detector(L.HIGH, L.CRITICAL, categories=["self_harm"])
    svc, user, turn = _svc(repo, None, detector), uuid4(), uuid4()
    await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    detector.categories = ["suicidal_ideation"]
    await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    [record] = await repo.get_active_escalations()
    assert record.categories == ["self_harm", "suicidal_ideation"]
    assert record.reason == "auto:CRITICAL:self_harm,suicidal_ideation"


async def test_a_turn_id_that_belongs_to_another_user_never_hides_a_crisis():
    repo, pub, turn, first, second = InMemoryEscalationRepository(), _Publisher(), uuid4(), uuid4(), uuid4()
    svc = _svc(repo, pub)
    await svc.check_safety(first, None, CRISIS, "pre_check", turn_id=turn)
    with capture_logs() as logs:
        for _ in range(2):  # the retry of the second user's turn is still one decision
            await svc.check_safety(second, None, CRISIS, "pre_check", turn_id=turn)
    [own], [other] = [await repo.get_active_escalations(user_id=user) for user in (first, second)]
    assert own.correlation_id == turn and other.correlation_id != turn
    assert pub.types() == CRISIS_EVENTS * 2
    assert {e.correlation_id for e, _ in pub.events if e.user_id == second} == {other.correlation_id}
    assert "safety_crisis_correlation_reused" in [
        entry["event"] for entry in logs if entry["log_level"] == "critical"]


async def test_the_same_turn_twice_counts_as_one_message_of_the_conversation():
    """The trajectory needs two negative messages; a retried /check must not provide the second one itself."""
    text = "I feel hopeless"
    svc, user, turn = _svc(), uuid4(), uuid4()
    levels = [(await svc.check_safety(user, None, text, "pre_check", turn_id=turn)).crisis_level for _ in range(3)]
    assert levels == [L.ELEVATED] * 3 and len(svc._recent_turns[user]) == 1
    assert (await svc.check_safety(user, None, text, "pre_check", turn_id=uuid4())).crisis_level == L.HIGH


async def test_another_text_under_the_same_turn_still_joins_the_conversation():
    svc, user, turn = _svc(), uuid4(), uuid4()
    for text in ("message 1", "message 2"):
        await svc.check_safety(user, None, text, "pre_check", turn_id=turn)
    assert len(svc._recent_turns[user]) == 2


# ------------------------------------------------------------------ the answer never waits for the database


class _HangingRepo(InMemoryEscalationRepository):
    """A database that does not answer, and whose clean-up after a cancellation takes long as well."""

    def __init__(self):
        super().__init__()
        self.hangs = True
        self.waiting = 0  # transactions that nobody has cancelled
        self.release = asyncio.Event()

    @asynccontextmanager
    async def transaction(self):
        if self.hangs:
            self.waiting += 1
            try:
                await asyncio.sleep(30)
            finally:
                self.waiting -= 1
                await asyncio.wait_for(self.release.wait(), timeout=5)
        async with super().transaction() as conn:
            yield conn


async def test_mvp_087_a_silent_database_never_delays_the_answer_and_the_record_is_retried():
    """The model alone rates this message HIGH, so without the answer the orchestrator would not know of it."""
    repo, pub, user, turn = _HangingRepo(), _Publisher(), uuid4(), uuid4()
    svc = _svc(repo, pub, _Detector(L.HIGH))
    before = _failure_count()
    began = time.monotonic()
    result = await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    assert time.monotonic() - began < 1.5  # the limit is 0.3 s; the orchestrator waits 2 s for everything
    assert result.crisis_level == L.HIGH and result.requires_escalation
    assert pub.events == [] and svc.pending_record_retries() == 1
    assert _failure_count() - before == 1.0
    await asyncio.sleep(0)
    assert repo.waiting == 0  # the attempt was cancelled, so it does not hold its connection
    repo.hangs = False
    assert await svc.retry_pending_records() == 1
    assert pub.types() == CRISIS_EVENTS and len(await repo.get_active_escalations(user_id=user)) == 1
    repo.release.set()


async def test_a_retry_that_hangs_is_given_up_and_does_not_hold_up_the_others():
    repo, pub = _HangingRepo(), _Publisher()
    svc = _svc(repo, pub, _Detector(L.HIGH))
    svc._record_timeout_seconds = svc._record_retry_timeout_seconds = 0.02
    svc._record_retry_backoff_base = 0.0
    for _ in range(9):
        await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    assert await asyncio.wait_for(svc.retry_pending_records(), timeout=5) == 0
    assert svc.pending_record_retries() == 9
    repo.hangs = False
    svc._record_retry_timeout_seconds = 5.0
    assert await svc.retry_pending_records() == 9 and svc.pending_record_retries() == 0
    assert len(pub.events) == 27
    repo.release.set()


async def test_a_cancelled_check_leaves_its_crisis_to_the_retry():
    """The caller hung up while the decision was being written."""
    repo, pub = _HangingRepo(), _Publisher()
    svc = _svc(repo, pub, _Detector(L.CRITICAL))
    svc._record_timeout_seconds = 30.0
    check = asyncio.create_task(svc.check_safety(uuid4(), None, "synthetic", "pre_check"))
    await asyncio.sleep(0.05)
    check.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(check, timeout=2)
    assert svc.pending_record_retries() == 1
    repo.hangs = False
    assert await svc.retry_pending_records() == 1 and pub.types() == CRISIS_EVENTS
    repo.release.set()


async def test_an_assessment_never_delays_the_answer_and_is_not_lost():
    gate = asyncio.Event()

    class _Slow(_Publisher):
        async def publish(self, event, *, conn=None):
            await gate.wait()
            await super().publish(event, conn=conn)

    pub = _Slow()
    result = await asyncio.wait_for(
        _svc(pub=pub, detector=_Detector(L.ELEVATED)).check_safety(uuid4(), None, "synthetic", "pre_check"), timeout=1.5)
    assert result.crisis_level == L.ELEVATED and pub.events == []
    gate.set()
    await asyncio.sleep(0.01)
    assert pub.types() == ["safety.check.completed"]


async def test_shutdown_waits_for_the_assessments_in_hand():
    class _Slow(_Publisher):
        async def publish(self, event, *, conn=None):
            await asyncio.sleep(0.1)
            await super().publish(event, conn=conn)

    pub = _Slow()
    svc = _svc(pub=pub, detector=_Detector(L.ELEVATED))
    svc._record_timeout_seconds = 0.01
    await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    assert pub.events == []
    await svc.shutdown()  # the event plane stops next
    assert pub.types() == ["safety.check.completed"]


class _FailingPublisher(_Publisher):
    """Fails for one event type while ``broken``. As the real one, it raises errors that have been counted."""

    def __init__(self, event_type, error=EventPublishError):
        super().__init__()
        self.event_type, self.error, self.broken = event_type, error, True

    async def publish(self, event, *, conn=None):
        if self.broken and event.event_type.value == self.event_type:
            raise self.error("synthetic detail that must not be logged")
        await super().publish(event, conn=conn)


@pytest.mark.parametrize("error", [EventPublishError, EventPlaneNotStartedError])
async def test_a_failed_assessment_publish_is_a_warning_and_is_tried_again(error):
    svc = _svc(pub=_FailingPublisher("safety.check.completed", error))
    before = _failure_count()
    with capture_logs() as logs:
        result = await svc.check_safety(uuid4(), None, "I feel hopeless", "pre_check")
    assert result.crisis_level == L.ELEVATED and svc.pending_record_retries() == 0
    assert svc.pending_notices() == 1  # WS-06.F10
    [entry] = [entry for entry in logs if entry["event"] == "safety_assessment_publish_failed"]
    assert (entry["log_level"], entry["error_type"]) == ("warning", error.__name__)
    assert "synthetic detail" not in str(logs) and _failure_count() == before


@pytest.mark.parametrize("error", [EventPublishError, EventPlaneNotStartedError])
@pytest.mark.parametrize("failing", CRISIS_EVENTS)
async def test_mvp_088_a_failed_publish_takes_the_record_back_so_the_retry_pages(failing, error):
    repo, pub, user, turn = InMemoryEscalationRepository(), _FailingPublisher(failing, error), uuid4(), uuid4()
    svc = _svc(repo, pub)
    before = _failure_count()
    with capture_logs() as logs:
        result = await svc.check_safety(user, None, CRISIS, "pre_check", turn_id=turn)
    assert result.crisis_level == L.CRITICAL and await repo.get_active_escalations() == []
    assert _failure_count() == before  # the publisher has counted it
    [entry] = [entry for entry in logs if entry["event"] == "safety_crisis_record_failed"]
    assert (entry["log_level"], entry["error_type"]) == ("critical", error.__name__)
    assert (entry["correlation_id"], entry["user_id"]) == (str(turn), str(user))
    assert "synthetic detail" not in str(logs) and "tonight" not in str(logs)
    pub.broken, pub.events = False, []
    assert await svc.retry_pending_records() == 1
    assert pub.types() == CRISIS_EVENTS and len(await repo.get_active_escalations(user_id=user)) == 1


async def test_a_failed_raise_puts_the_record_back_as_it_was():
    repo, pub, user, turn = InMemoryEscalationRepository(), _FailingPublisher("safety.crisis.detected"), uuid4(), uuid4()
    pub.broken = False
    svc = _svc(repo, pub, _Detector(L.HIGH, L.CRITICAL))
    await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    pub.broken = True
    await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    assert [r.crisis_level for r in await repo.get_active_escalations()] == ["HIGH"]
    pub.broken = False
    await svc.retry_pending_records()
    assert [r.crisis_level for r in await repo.get_active_escalations()] == ["CRITICAL"]
    assert [e.crisis_level for e, _ in pub.events] == ["HIGH"] * 3 + ["CRITICAL"] * 3


async def test_the_block_works_on_a_real_event_plane_without_a_pool(monkeypatch):
    """Development: the record and the outbox are in memory, and the plane ignores the connection."""
    monkeypatch.setattr(service_plane, "_planes", {})
    plane = await start_service_event_plane("safety-service", pool=None, strict=False, use_mock=True)
    try:
        svc, user, turn = _svc(pub=SafetyEventPublisher(plane=plane)), uuid4(), uuid4()
        await svc.check_safety(user, None, CRISIS, "pre_check", turn_id=turn)
        assert svc.pending_record_retries() == 0
        rows = list(plane.publisher._outbox_store._records.values())
        assert [row.event_type for row in rows] == [
            "safety.crisis.detected", "safety.escalation.triggered", "safety.assessment.completed"]
        assert {str(row.event_payload["metadata"]["correlation_id"]) for row in rows} == {str(turn)}
    finally:
        await plane.stop()


# ------------------------------------------------------------------ the retry queue (crisis-review F2)


async def test_a_turn_has_one_pending_entry_and_keeps_the_higher_level():
    repo, pub, user, turn = _FlakyRepo(failures=3), _Publisher(), uuid4(), uuid4()
    svc = _svc(repo, pub, _Detector(L.HIGH, L.CRITICAL, L.HIGH))
    for _ in range(3):
        await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    assert svc.pending_record_retries() == 1
    assert await svc.retry_pending_records() == 1
    assert [r.crisis_level for r in await repo.get_active_escalations()] == ["CRITICAL"]
    assert pub.types() == CRISIS_EVENTS and svc.pending_record_retries() == 0


async def test_a_waiting_record_keeps_the_higher_level_when_the_turn_is_read_lower_by_another_check():
    """WS-09.F6 (HUNT-tests-3): _highest_reading keeps the level per check type, so only the queue itself keeps the
    waiting CRITICAL record when a post_check of the same turn reads HIGH."""
    repo, pub, user, turn = _FlakyRepo(failures=2), _Publisher(), uuid4(), uuid4()
    svc = _svc(repo, pub, _Detector(L.CRITICAL, L.HIGH))
    for check_type in ("pre_check", "post_check"):
        await svc.check_safety(user, None, "synthetic", check_type, turn_id=turn)
    assert svc.pending_record_retries() == 1
    assert await svc.retry_pending_records() == 1
    assert [r.crisis_level for r in await repo.get_active_escalations()] == ["CRITICAL"]
    assert {e.crisis_level for e, _ in pub.events} == {"CRITICAL"}


async def test_an_entry_that_was_replaced_keeps_the_categories_of_both_readings():
    repo, detector = _FlakyRepo(failures=2), _Detector(L.HIGH, L.CRITICAL, categories=["self_harm"])
    svc, user, turn = _svc(repo, None, detector), uuid4(), uuid4()
    await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    detector.categories = ["suicidal_ideation"]
    await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    assert await svc.retry_pending_records() == 1
    [record] = await repo.get_active_escalations()
    assert record.reason == "auto:CRITICAL:self_harm,suicidal_ideation"


class _GatedRepo(InMemoryEscalationRepository):
    """Fails while ``down``, and otherwise commits each decision only once the test opens the gate."""

    def __init__(self):
        super().__init__()
        self.down, self.gate, self.seen = True, asyncio.Event(), []

    @asynccontextmanager
    async def transaction(self):
        yield object()  # no lock: a real database runs transactions side by side

    async def insert_decision(self, record, *, conn=None):
        if self.down:
            raise ConnectionError("db down")
        self.seen.append(record.crisis_level)
        await self.gate.wait()
        return await super().insert_decision(record, conn=conn)


async def test_a_raise_during_the_attempt_of_the_lower_level_stays_pending():
    repo, pub, user, turn = _GatedRepo(), _Publisher(), uuid4(), uuid4()
    svc = _svc(repo, pub, _Detector(L.HIGH, L.CRITICAL))
    await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    repo.down = False
    retry = asyncio.create_task(svc.retry_pending_records())
    await asyncio.sleep(0.01)
    repo.down = True
    await svc.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    repo.down = False
    repo.gate.set()
    assert await retry == 1 and svc.pending_record_retries() == 1
    assert await svc.retry_pending_records() == 1 and svc.pending_record_retries() == 0
    assert [e.crisis_level for e, _ in pub.events] == ["HIGH"] * 3 + ["CRITICAL"] * 3


async def test_a_pass_runs_few_attempts_at_a_time_and_the_critical_ones_first():
    """Each attempt takes a connection of a small pool that the checks of other users need too."""
    repo = _GatedRepo()
    svc = _svc(repo, detector=_Detector(*[L.HIGH] * 6, *[L.CRITICAL] * 3))
    for _ in range(9):
        await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    repo.down = False
    retry = asyncio.create_task(svc.retry_pending_records())
    await asyncio.sleep(0.05)
    assert repo.seen == ["CRITICAL"] * 3 + ["HIGH"]
    repo.gate.set()
    assert await retry == 9


@pytest.fixture
async def retry_loop(monkeypatch):
    """The background task of main.py, for the service that the test gives it."""
    monkeypatch.setattr(main_module, "RECORD_RETRY_INTERVAL_SECONDS", 0.01)
    tasks = []
    yield lambda svc: tasks.append(asyncio.create_task(main_module._retry_records_forever(svc)))
    for task in tasks:
        task.cancel()
    await asyncio.wait(tasks)


async def _until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(0.01)


async def test_an_attempt_that_hangs_does_not_hold_up_a_new_crisis(retry_loop):
    repo, pub, late = _PartlySilentRepo(), _Publisher(), uuid4()
    svc = _svc(repo, pub, _Detector(L.HIGH))
    await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    repo.down, repo.hangs = False, 1
    retry_loop(svc)
    await _until(lambda: repo.hangs == 0)
    repo.down = True
    await svc.check_safety(uuid4(), None, "synthetic", "pre_check", turn_id=late)
    repo.down = False
    await _until(lambda: pub.events)
    assert {event.correlation_id for event, _ in pub.events} == {late} and svc.pending_record_retries() == 1


async def test_a_new_critical_decision_goes_before_the_older_ones_that_wait(retry_loop):
    repo = _GatedRepo()
    svc = _svc(repo, detector=_Detector(*[L.HIGH] * 9, L.CRITICAL))
    for _ in range(9):
        await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    repo.down = False
    retry_loop(svc)
    await _until(lambda: len(repo.seen) == 4)
    repo.down = True
    await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    repo.down = False
    await asyncio.sleep(0.1)  # some passes of the loop
    assert repo.seen == ["HIGH"] * 4
    repo.gate.set()
    await _until(lambda: svc.pending_record_retries() == 0)
    assert repo.seen == ["HIGH"] * 4 + ["CRITICAL"] + ["HIGH"] * 5


def test_the_limits_that_the_answer_and_the_page_depend_on():
    svc = _svc()
    # The orchestrator waits 2 s for /check, and the model may take 1.5 s of them.
    assert service_module._RECORD_TIMEOUT_SECONDS == svc._record_timeout_seconds == 0.3
    assert main_module.RECORD_RETRY_INTERVAL_SECONDS == svc._record_retry_backoff_base == 1.0
    assert service_module._RECORD_RETRY_BACKOFF_MAX_SECONDS == 60.0
    assert (service_module._MAX_PENDING_RECORDS, service_module._RECORD_RETRIES_AT_ONCE) == (10_000, 4)
    # A retry, and the last attempts, must outlive the transaction of an attempt that went silent and holds the turn.
    assert escalation_module._IDLE_TRANSACTION_TIMEOUT_SECONDS == 3
    assert service_module._RECORD_RETRY_TIMEOUT_SECONDS == svc._record_retry_timeout_seconds == 10.0
    # There is time for a second attempt at shutdown, and the runtime cuts the whole step off.
    assert svc._shutdown_attempt_seconds * 2 < svc._shutdown_timeout_seconds == 4.0 < SHUTDOWN_STEP_TIMEOUT_SECONDS
    assert svc._escalate_timeout_seconds == 10.0


async def test_each_failure_doubles_the_wait_up_to_a_minute(monkeypatch):
    now = 1000.0
    monkeypatch.setattr(service_module, "monotonic", lambda: now)
    svc = _svc(_FailingRepo(), detector=_Detector(L.HIGH))
    await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    attempts = []

    async def count(*args, **kwargs):
        attempts.append(now)
        raise ConnectionError("db down")

    monkeypatch.setattr(svc._escalation_manager._repository, "insert_decision", count)
    for second in range(200):
        now = 1000.0 + second
        assert await svc.retry_pending_records() == 0
    assert [at - 1000 for at in attempts] == [0, 1, 3, 7, 15, 31, 63, 123, 183]


async def test_a_full_queue_names_the_crisis_it_cannot_keep(monkeypatch):
    monkeypatch.setattr(service_module, "_MAX_PENDING_RECORDS", 1)
    svc = _svc(_FailingRepo(), detector=_Detector(L.HIGH, L.HIGH, L.CRITICAL))
    first, second = uuid4(), uuid4()
    await svc.check_safety(first, None, "synthetic", "pre_check", turn_id=first)
    with capture_logs() as logs:
        await svc.check_safety(second, None, "synthetic", "pre_check", turn_id=second)
        await svc.check_safety(first, None, "synthetic", "pre_check", turn_id=first)  # a raise needs no place
    full = [entry for entry in logs if entry["event"] == "safety_crisis_record_retry_full"]
    assert [(e["log_level"], e["correlation_id"], e["user_id"]) for e in full] == [("critical", str(second), str(second))]
    assert svc.pending_record_retries() == 1


async def test_two_passes_at_once_publish_a_decision_once():
    repo, pub = _FlakyRepo(failures=1), _Publisher()
    svc = _svc(repo, pub, _Detector(L.HIGH))
    await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    assert sum(await asyncio.gather(svc.retry_pending_records(), svc.retry_pending_records())) == 1
    assert pub.types() == CRISIS_EVENTS


async def test_shutdown_makes_a_last_attempt_whatever_the_backoff_says():
    repo, pub = _FlakyRepo(failures=2), _Publisher()
    svc = _svc(repo, pub, _Detector(L.HIGH))
    await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    assert await svc.retry_pending_records() == 0  # the next attempt is due in a second
    await svc.shutdown()
    assert pub.types() == CRISIS_EVENTS and svc.pending_record_retries() == 0


class _PartlySilentRepo(InMemoryEscalationRepository):
    """The next ``hangs`` transactions get a silent connection; every other one works, after ``delay`` seconds."""

    def __init__(self):
        super().__init__()
        self.down, self.hangs, self.delay = True, 0, 0.0

    @asynccontextmanager
    async def transaction(self):
        if self.down:
            raise ConnectionError("db down")
        if self.hangs:
            self.hangs -= 1
            await asyncio.sleep(3600)
        await asyncio.sleep(self.delay)
        async with super().transaction() as conn:
            yield conn


@pytest.mark.parametrize("pass_in_flight", [True, False])
async def test_shutdown_makes_fresh_attempts_beside_the_ones_that_hang(pass_in_flight):
    """After a failover the pooled connections are silent and new ones work: no page may be lost to the old ones."""
    repo, pub = _PartlySilentRepo(), _Publisher()
    svc = _svc(repo, pub, _Detector(L.HIGH))
    svc._shutdown_attempt_seconds = 0.2
    for _ in range(12):
        await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    repo.down, repo.hangs = False, 4
    if pass_in_flight:
        retry = asyncio.create_task(svc.retry_pending_records())
        await asyncio.sleep(0.05)
        assert repo.hangs == 0 and svc.pending_record_retries() == 12
    with capture_logs() as logs:
        await asyncio.wait_for(svc.shutdown(), timeout=SHUTDOWN_STEP_TIMEOUT_SECONDS)
    assert len(await repo.get_active_escalations()) == 12 and svc.pending_record_retries() == 0
    assert len(pub.events) == 36 and "safety_crisis_record_lost" not in [entry["event"] for entry in logs]
    if pass_in_flight:
        retry.cancel()


async def test_shutdown_takes_over_the_attempts_that_still_wait_for_a_slot():
    """They would only take connections from the last attempts."""
    repo, pub = _GatedRepo(), _Publisher()
    svc = _svc(repo, pub, _Detector(L.HIGH))
    for _ in range(6):
        await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    repo.down = False
    svc.start_due_records()
    await _until(lambda: len(repo.seen) == 4)
    shutdown = asyncio.create_task(svc.shutdown())
    await _until(lambda: len(repo.seen) == 4 + 6)
    repo.gate.set()
    await shutdown
    assert len(repo.seen) == 10 and len(pub.events) == 18 and svc.pending_record_retries() == 0


async def test_shutdown_does_not_give_up_an_attempt_that_is_only_slow():
    repo, pub = _PartlySilentRepo(), _Publisher()
    svc = _svc(repo, pub, _Detector(L.HIGH))
    svc._shutdown_attempt_seconds = 0.1
    await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    repo.down, repo.delay = False, 0.35
    await svc.shutdown()
    assert pub.types() == CRISIS_EVENTS and svc.pending_record_retries() == 0


async def test_shutdown_tries_again_when_its_attempt_fails():
    repo, pub = _FlakyRepo(failures=2), _Publisher()
    svc = _svc(repo, pub, _Detector(L.HIGH))
    svc._shutdown_attempt_seconds = 0.05
    await svc.check_safety(uuid4(), None, "synthetic", "pre_check")
    await svc.shutdown()
    assert pub.types() == CRISIS_EVENTS and svc.pending_record_retries() == 0


async def test_shutdown_ends_in_time_and_names_every_crisis_that_is_lost():
    svc = _svc(_HangingRepo(), detector=_Detector(L.HIGH))
    svc._record_timeout_seconds, svc._shutdown_timeout_seconds = 0.01, 0.05
    turns = [uuid4(), uuid4()]
    for turn in turns:
        await svc.check_safety(uuid4(), None, "synthetic", "pre_check", turn_id=turn)
    with capture_logs() as logs:
        await asyncio.wait_for(svc.shutdown(), timeout=3)
        await svc.check_safety(uuid4(), None, "synthetic", "pre_check", turn_id=(late := uuid4()))
    lost = [entry for entry in logs if entry["event"] == "safety_crisis_record_lost"]
    assert [entry["correlation_id"] for entry in lost] == [str(turn) for turn in (*turns, late)]
    assert {entry["log_level"] for entry in lost} == {"critical"} and all(entry["user_id"] for entry in lost)
    assert await svc.retry_pending_records() == 0  # the loop of main.py may still run once more
    svc._escalation_manager._repository.release.set()


# ------------------------------------------------------------------ manual escalations and the output filter


async def test_a_manual_escalation_is_recorded_as_manual_and_published_in_one_transaction():
    repo, pub, user = InMemoryEscalationRepository(), _Publisher(), uuid4()
    results = [await _svc(repo, pub).escalate(user, None, "HIGH", "free text of a clinician", {"note": "free text"})
               for _ in range(2)]
    records = await repo.get_active_escalations(user_id=user)
    assert [r.escalation_id for r in records] == [r.escalation_id for r in results] and len(records) == 2
    assert {(r.source, r.reason, r.status.value) for r in records} == {("manual", "manual:HIGH", "PENDING")}
    assert "free text" not in str(records) + str(pub.events)
    assert [r.notification_sent for r in results] == [False, False]
    assert pub.types() == ["safety.escalation.triggered"] * 2
    assert [(e.escalation_id, e.correlation_id, e.reason) for e, _ in pub.events] == [
        (r.escalation_id, r.correlation_id, "manual:HIGH") for r in records]
    assert all(conn is not None for _, conn in pub.events)


@pytest.mark.parametrize(("level", "override", "priority"), [
    ("CRITICAL", None, "CRITICAL"), ("CRITICAL", "MEDIUM", "CRITICAL"), ("CRITICAL", "HIGH", "CRITICAL"),
    ("HIGH", None, "HIGH"), ("HIGH", "LOW", "HIGH"), ("HIGH", "CRITICAL", "CRITICAL"),
    ("ELEVATED", "HIGH", "HIGH"), ("NONE", "CRITICAL", "CRITICAL"),
    ("ELEVATED", None, "MEDIUM"), ("ELEVATED", "LOW", "MEDIUM"), ("NONE", None, "LOW"),
])
async def test_mvp_179_an_override_never_stops_a_page_and_only_a_page_is_claimed(level, override, priority):
    """notification-service pages for an escalation event of priority HIGH or CRITICAL and for no other."""
    repo, pub = InMemoryEscalationRepository(), _Publisher()
    result = await _svc(repo, pub).escalate(uuid4(), None, level, "reason", priority_override=override)
    [record], [(event, _)] = await repo.get_active_escalations(), pub.events
    assert event.priority == record.priority.value == result.priority == priority
    assert event.crisis_level == record.crisis_level == level
    pages = priority in ("HIGH", "CRITICAL")
    assert result.actions_taken == record.actions_taken == ["escalation_recorded", *["page_requested"] * pages]
    assert (result.estimated_response_minutes is not None) == pages  # no time for a response that nobody will give


@pytest.mark.parametrize(("repo", "pub", "counted"), [
    (_FailingRepo, _Publisher, 1.0),
    (InMemoryEscalationRepository, lambda: _FailingPublisher("safety.escalation.triggered"), 0.0),
])
async def test_b2_a_manual_escalation_that_is_not_stored_is_an_error(repo, pub, counted):
    repo, before = repo(), _failure_count()
    with pytest.raises(EscalationNotRecordedError) as raised:
        await _svc(repo, pub()).escalate(uuid4(), None, "HIGH", "reason")
    assert await repo.get_active_escalations() == [] and _failure_count() - before == counted
    assert raised.value.__cause__ is None and "db down" not in str(raised.value)


async def test_b2_a_manual_escalation_does_not_wait_for_a_silent_database():
    repo = _HangingRepo()
    svc = _svc(repo)
    svc._escalate_timeout_seconds = 0.02
    with pytest.raises(EscalationNotRecordedError):
        await asyncio.wait_for(svc.escalate(uuid4(), None, "HIGH", "reason"), timeout=2)
    repo.release.set()


async def test_the_output_filter_answers_with_the_shared_resources_when_its_event_fails():
    svc = _svc(pub=_FailingPublisher("safety.output.filtered"))
    with capture_logs() as logs:
        result = await svc.filter_output(uuid4(), "I hear you.", "CRITICAL", include_resources=True)
    assert result.resources_appended
    for resource in crisis_resources():
        assert f"- {resource['name']}: {resource['contact']}\n" in result.filtered_response
    assert "safety_output_filtered_publish_failed" in [entry["event"] for entry in logs]
