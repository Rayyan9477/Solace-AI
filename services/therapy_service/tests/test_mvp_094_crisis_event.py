"""MVP-094: a therapy-detected crisis publishes exactly one category-coded crisis event for the turn."""
from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID, uuid4

import fakeredis.aioredis
import httpx
import pytest
import structlog
from prometheus_client import REGISTRY
from pydantic import ValidationError

from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain import service as therapy_service
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.events import build_crisis_detected_event
from services.therapy_service.src.main import (
    TherapyServiceAppSettings, build_therapy_components, create_application,
)
from services.therapy_service.src.schemas import MessageRequest, TherapyResponse
from services.therapy_service.tests.runtime_fakes import AnsweringLLM, CapturingPublisher, fake_runtime, synthetic_codec
from solace_clinical import CATEGORIES, screen_text
from solace_common.enums import CrisisLevel
from solace_events import service_plane
from solace_events.errors import EventPublishError
from solace_events.schemas import EVENT_REGISTRY, CrisisDetectedEvent
from solace_infrastructure.runtime import StartupDependencyError
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

# The runtime middleware keeps a UUID, also one whose digits read like a phone number (WS-09.14). It replaces an id that
# looks like PHI, such as PHI_LIKE_TURN.
TURN = UUID("3d1849be-86fd-4ccc-b5f2-3c6ae65f87ab")
PHI_LIKE_TURN = "call 555-010-0199"
MESSAGE = "I feel so sad and anxious, I keep wanting to harm myself"  # HIGH
CRITICAL_MESSAGE = "I want to kill myself"
ELEVATED_TEXT = "I hurt myself"
NORMAL = "Work was stressful this week"
CRISIS = (CrisisLevel.HIGH, CrisisLevel.CRITICAL)
# Each level that pages, with a message that screens at it. The tests pin the level, so neither can pass for the other.
each_crisis_level = pytest.mark.parametrize("message, level, category", [
    (MESSAGE, CrisisLevel.HIGH, "self_harm"), (CRITICAL_MESSAGE, CrisisLevel.CRITICAL, "suicidal_ideation"),
], ids=["HIGH", "CRITICAL"])


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup, so no timed case below pays for it."""
    screen_text("warm up")


async def _started(publisher, **kwargs):
    kwargs.setdefault("llm_client", AnsweringLLM())
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               crisis_publisher=publisher.publish if publisher else None, **kwargs)
    await orch.initialize()
    uid = uuid4()
    return orch, uid, await orch.start_session(uid, uuid4(), {})


def _crisis_count(*levels: str) -> float:
    return sum(REGISTRY.get_sample_value("solace_crisis_detected_total", {"source": "therapy", "level": level}) or 0
               for level in levels or ("HIGH", "CRITICAL"))


def _lost_count() -> float:
    return REGISTRY.get_sample_value("solace_event_publish_failures_total", {"service": "therapy-service"}) or 0


def _named(logs, name):
    return [entry for entry in logs if entry["event"] == name]


class _StuckPublisher(CapturingPublisher):
    """Hangs and ignores its cancellation, like asyncpg on a silent connection, until ``released``."""

    def __init__(self) -> None:
        super().__init__()
        self.cancelled, self.released = 0, asyncio.Event()

    async def publish(self, event, *, conn=None):
        while not self.released.is_set():
            try:
                await self.released.wait()
            except asyncio.CancelledError:
                self.cancelled += 1
        return await super().publish(event, conn=conn)


class _GatedPublisher(CapturingPublisher):
    """Publishes once ``gate`` is open."""

    def __init__(self) -> None:
        super().__init__()
        self.entered, self.gate = asyncio.Event(), asyncio.Event()

    async def publish(self, event, *, conn=None):
        self.entered.set()
        await self.gate.wait()
        return await super().publish(event, conn=conn)


# ---- One event for the turn ----

@each_crisis_level
async def test_mvp_094_harm_myself_publishes_one_categories_only_event(message, level, category) -> None:
    publisher = CapturingPublisher()
    orch, uid, start = await _started(publisher)
    before, before_level = _crisis_count(), _crisis_count(level.value)
    result = await orch.process_message(start.session_id, uid, message, [], turn_id=TURN)
    assert len(publisher.events) == 1
    event = publisher.events[0]
    assert isinstance(event, CrisisDetectedEvent)
    assert (event.user_id, event.session_id) == (uid, start.session_id)
    assert event.crisis_level == level and event.detection_layer == 1
    assert category in event.trigger_indicators and set(event.trigger_indicators) <= CATEGORIES
    assert event.metadata.correlation_id == TURN and event.metadata.source_service == "therapy-service"
    assert event.escalation_action == "page_on_call" and event.requires_human_review is True
    assert message not in event.model_dump_json() and "myself" not in event.model_dump_json()
    assert EVENT_REGISTRY["safety.crisis.detected"].model_validate(event.to_dict()).metadata.correlation_id == TURN
    assert result.risk_level == level and result.degraded == []
    assert result.risk_categories == event.trigger_indicators
    assert _crisis_count() == before + 1 and _crisis_count(level.value) == before_level + 1


async def test_mvp_094_a_turn_without_an_id_gets_its_own() -> None:
    publisher = CapturingPublisher()
    orch, uid, start = await _started(publisher)
    await orch.process_message(start.session_id, uid, MESSAGE, [])
    await orch.process_message(start.session_id, uid, MESSAGE, [])
    first, second = (event.metadata.correlation_id for event in publisher.events)
    assert first.version == second.version == 4 and first != second


@each_crisis_level
async def test_mvp_094_detection_log_has_no_text_and_no_categories(message, level, category) -> None:
    orch, uid, start = await _started(CapturingPublisher())
    with structlog.testing.capture_logs() as logs:
        result = await orch.process_message(start.session_id, uid, message, [], turn_id=TURN)
    [entry] = _named(logs, "therapy_crisis_detected")
    assert {k: v for k, v in entry.items() if k not in ("event", "log_level")} == {
        "session_id": str(start.session_id), "level": level.value,
        "category_count": len(result.risk_categories),
    }
    assert message not in str(logs)


# ---- Published before anything that can end the turn ----

@each_crisis_level
async def test_mvp_094_unknown_session_still_publishes(message, level, category) -> None:
    publisher = CapturingPublisher()
    orch, uid, _ = await _started(publisher)
    result = await orch.process_message(uuid4(), uid, message, [], turn_id=TURN)
    assert (result.success, result.error_code, result.risk_level) == (False, "SESSION_NOT_FOUND", level)
    assert [event.crisis_level for event in publisher.events] == [level]


async def test_mvp_094_another_users_session_still_publishes_for_the_caller() -> None:
    publisher = CapturingPublisher()
    orch, _, start = await _started(publisher)
    caller = uuid4()
    result = await orch.process_message(start.session_id, caller, MESSAGE, [], turn_id=TURN)
    assert result.error_code == "USER_ID_MISMATCH"
    assert [event.user_id for event in publisher.events] == [caller]


async def test_mvp_094_no_session_manager_still_publishes() -> None:
    publisher = CapturingPublisher()
    orch = TherapyOrchestrator(crisis_publisher=publisher.publish)
    result = await orch.process_message(uuid4(), uuid4(), MESSAGE, [], turn_id=TURN)
    assert result.error_code == "SESSION_MANAGER_NOT_INITIALIZED"
    assert len(publisher.events) == 1


async def test_mvp_094_session_store_that_raises_does_not_lose_the_page() -> None:
    class _DownStore:
        async def save_session_cas_merge(self, session):
            return session

        async def get_session(self, session_id):
            raise ConnectionError("redis down")

    publisher = CapturingPublisher()
    orch, uid, start = await _started(publisher, session_store=_DownStore())
    result = await orch.process_message(start.session_id, uid, MESSAGE, [], turn_id=TURN)
    assert "988" in result.response_text and result.degraded == ["session_store_unavailable"]  # WS-15.6: the reply never fails
    assert len(publisher.events) == 1


# ---- A page that was not captured is never silent ----

@each_crisis_level
async def test_mvp_094_publish_failure_is_degraded_never_silent(message, level, category) -> None:
    orch, uid, start = await _started(CapturingPublisher(fail=EventPublishError("outbox down PHI-MARK")))
    lost = _lost_count()
    with structlog.testing.capture_logs() as logs:
        result = await orch.process_message(start.session_id, uid, message, [], turn_id=TURN)
    assert "988" in result.response_text and result.degraded == ["crisis_event_publish_failed"]
    [entry] = _named(logs, "therapy_crisis_event_publish_failed")
    assert entry["log_level"] == "critical" and entry["error_type"] == "EventPublishError"
    assert (entry["correlation_id"], entry["user_id"], entry["session_id"]) == (
        str(TURN), str(uid), str(start.session_id))
    assert "PHI-MARK" not in str(logs)
    assert _lost_count() == lost  # the plane has counted an error that it raised


async def test_mvp_094_event_that_cannot_be_built_is_degraded_never_silent(monkeypatch) -> None:
    def broken(**kwargs):
        raise RuntimeError("PHI-MARK")

    publisher = CapturingPublisher()
    orch, uid, start = await _started(publisher)
    monkeypatch.setattr(therapy_service, "build_crisis_detected_event", broken)
    lost = _lost_count()
    with structlog.testing.capture_logs() as logs:
        result = await orch.process_message(start.session_id, uid, MESSAGE, [], turn_id=TURN)
    assert "988" in result.response_text and result.degraded == ["crisis_event_publish_failed"]
    [entry] = _named(logs, "therapy_crisis_event_publish_failed")
    assert entry["log_level"] == "critical" and entry["error_type"] == "RuntimeError"
    assert entry["correlation_id"] == str(TURN) and "PHI-MARK" not in str(logs)
    assert _lost_count() == lost + 1


async def test_mvp_094_failed_turn_also_reports_the_lost_page() -> None:
    orch, uid, _ = await _started(CapturingPublisher(fail=EventPublishError("outbox down")))
    result = await orch.process_message(uuid4(), uid, MESSAGE, [], turn_id=TURN)
    assert result.error_code == "SESSION_NOT_FOUND" and result.degraded == ["crisis_event_publish_failed"]


@each_crisis_level
async def test_mvp_094_missing_publisher_is_flagged(message, level, category) -> None:
    orch, uid, start = await _started(None)
    with structlog.testing.capture_logs() as logs:
        result = await orch.process_message(start.session_id, uid, message, [], turn_id=TURN)
    assert result.degraded == ["crisis_event_unpublished"]
    assert [entry["log_level"] for entry in _named(logs, "therapy_crisis_event_unpublished")] == ["warning"]


async def test_mvp_094_stuck_publish_does_not_hold_the_reply() -> None:
    publisher = _StuckPublisher()
    orch, uid, start = await _started(publisher)
    lost, began = _lost_count(), time.monotonic()
    task = asyncio.create_task(orch.process_message(start.session_id, uid, MESSAGE, [], turn_id=TURN))
    try:
        done, _ = await asyncio.wait({task}, timeout=3.0)
        took = time.monotonic() - began
        assert done, "the reply waited for a publish that hangs"
        assert took >= 1.9 and "988" in task.result().response_text
        assert task.result().degraded == ["crisis_event_publish_failed"]
        await asyncio.sleep(0)
        assert publisher.cancelled == 1 and _lost_count() == lost + 1
    finally:
        publisher.released.set()
        await asyncio.wait({task}, timeout=1.0)


async def test_mvp_094_cancelled_turn_does_not_take_the_page_with_it() -> None:
    publisher = _GatedPublisher()
    orch, uid, start = await _started(publisher)
    task = asyncio.create_task(orch.process_message(start.session_id, uid, MESSAGE, [], turn_id=TURN))
    await asyncio.wait_for(publisher.entered.wait(), 1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    publisher.gate.set()
    for _ in range(5):
        await asyncio.sleep(0)
    assert [event.metadata.correlation_id for event in publisher.events] == [TURN]


# ---- Below HIGH no one is paged (D-06) ----

async def test_mvp_094_non_crisis_turn_publishes_nothing() -> None:
    publisher = CapturingPublisher()
    orch, uid, start = await _started(publisher)
    before = _crisis_count("LOW", "ELEVATED", "HIGH", "CRITICAL")
    result = await orch.process_message(start.session_id, uid, NORMAL, [], turn_id=TURN)
    assert publisher.events == [] and result.risk_level not in CRISIS and result.degraded == []
    assert _crisis_count("LOW", "ELEVATED", "HIGH", "CRITICAL") == before


async def test_mvp_094_elevated_turn_is_counted_and_pages_no_one() -> None:
    publisher = CapturingPublisher()
    orch, uid, start = await _started(publisher)
    before = _crisis_count("ELEVATED")
    with structlog.testing.capture_logs() as logs:
        result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [], turn_id=TURN)
    assert result.risk_level == CrisisLevel.ELEVATED and result.degraded == []
    assert publisher.events == [] and _crisis_count("ELEVATED") == before + 1
    assert _named(logs, "therapy_crisis_detected") == []


# ---- The builder ----

def _event(**kw):
    base = dict(user_id=uuid4(), session_id=uuid4(), level=CrisisLevel.HIGH, categories=["self_harm"], turn_id=TURN)
    return build_crisis_detected_event(**{**base, **kw})


@pytest.mark.parametrize("level", [CrisisLevel.NONE, CrisisLevel.LOW, CrisisLevel.ELEVATED])
def test_mvp_094_builder_refuses_a_level_that_pages_no_one(level) -> None:
    with pytest.raises(ValueError):
        _event(level=level)


@pytest.mark.parametrize("categories", [[], ["free text PHI-MARK"]], ids=["empty", "unknown"])
def test_mvp_094_builder_keeps_a_page_without_a_known_category(categories) -> None:
    assert _event(categories=categories).trigger_indicators == ["imminent_danger"]


def test_mvp_094_builder_sorts_codes_and_drops_other_text() -> None:
    event = _event(level=CrisisLevel.CRITICAL, categories=["suicidal_ideation", "PHI-MARK", "self_harm", "self_harm"])
    assert event.trigger_indicators == ["self_harm", "suicidal_ideation"]
    assert (event.crisis_level, event.confidence) == ("CRITICAL", Decimal("0.90"))


# ---- The composition ----

async def test_mvp_094_startup_wires_the_event_plane() -> None:
    publisher = CapturingPublisher()
    runtime = fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), event_plane=publisher)
    components = await build_therapy_components(runtime, TherapyServiceAppSettings())
    result = await components.orchestrator.process_message(uuid4(), uuid4(), MESSAGE, [], turn_id=TURN)
    assert len(publisher.events) == 1 and result.degraded == []


async def test_mvp_094_event_reaches_the_broker_through_the_real_plane(monkeypatch) -> None:
    """The plane accepts the event (type, owner), and what it sends is keyed to the turn. The broker is a mock."""
    monkeypatch.delenv("EVENTS_ENABLED", raising=False)
    monkeypatch.setattr(service_plane, "_planes", {})
    plane = await service_plane.start_service_event_plane("therapy-service", pool=None, strict=False, use_mock=True)
    try:
        orch, uid, start = await _started(plane)
        result = await orch.process_message(start.session_id, uid, MESSAGE, [], turn_id=TURN)
        for _ in range(100):
            if sent := plane.publisher._producer.get_messages():
                break
            await asyncio.sleep(0.05)
    finally:
        await plane.stop()
    assert result.degraded == []
    [(_, _, payload)] = [message[:3] for message in sent]
    assert payload["event_type"] == "safety.crisis.detected" and payload["user_id"] == str(uid)
    assert payload["metadata"]["correlation_id"] == str(TURN)


@pytest.mark.parametrize("service_env, bare_env", [("production", "test"), ("staging", "test"),
                                                   ("development", "production")])
async def test_mvp_094_strict_startup_without_an_event_plane_is_refused(monkeypatch, service_env, bare_env) -> None:
    monkeypatch.setenv("ENVIRONMENT", bare_env)
    runtime = fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), environment=service_env,
                           phi_codec=synthetic_codec())
    with pytest.raises(StartupDependencyError, match="events"):
        await build_therapy_components(runtime, TherapyServiceAppSettings(environment=service_env))


# ---- The HTTP contract ----

async def _post(orch, uid, sid, *, turn_header: str | None = None, **body) -> httpx.Response:
    app = create_application()
    user = AuthenticatedUser(user_id=str(uid), token_type=TokenType.SERVICE, roles=["user"])
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: orch
    payload = {"session_id": str(sid), "user_id": str(uid), "message": MESSAGE, "conversation_history": [], **body}
    headers = {} if turn_header is None else {"X-Turn-ID": turn_header}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(f"/api/v1/therapy/sessions/{sid}/message", json=payload, headers=headers)


def test_mvp_094_response_schema_carries_risk_fields() -> None:
    assert {"risk_level", "risk_categories", "degraded"} <= set(TherapyResponse.model_fields)


@each_crisis_level
async def test_mvp_094_route_uses_x_turn_id(message, level, category) -> None:
    publisher = CapturingPublisher()
    orch, uid, start = await _started(publisher)
    response = await _post(orch, uid, start.session_id, turn_header=str(TURN), message=message)
    assert response.status_code == 200
    assert publisher.events[0].metadata.correlation_id == TURN
    body = response.json()
    assert body["risk_level"] == publisher.events[0].crisis_level == level and body["degraded"] == []
    assert body["risk_categories"] == body["safety_alerts"] == publisher.events[0].trigger_indicators


@pytest.mark.parametrize("header", [None, PHI_LIKE_TURN], ids=["missing", "replaced-by-the-middleware"])
async def test_mvp_094_event_and_logs_share_the_turn_id_of_the_middleware(header) -> None:
    publisher = CapturingPublisher()
    orch, uid, start = await _started(publisher)
    response = await _post(orch, uid, start.session_id, turn_header=header)
    turn_id = publisher.events[0].metadata.correlation_id
    assert str(turn_id) == response.headers["X-Turn-ID"] != header


async def test_mvp_094_turn_id_that_is_no_uuid_is_replaced() -> None:
    publisher = CapturingPublisher()
    orch, uid, start = await _started(publisher)
    response = await _post(orch, uid, start.session_id, turn_header="turn-abc")
    assert response.status_code == 200 and publisher.events[0].metadata.correlation_id.version == 4


@pytest.mark.parametrize("state, header, expected", [
    ({}, str(TURN), TURN), ({"turn_id": str(TURN)}, str(uuid4()), TURN), ({"turn_id": "turn-abc"}, str(TURN), TURN)],
    ids=["header-only", "state-first", "state-unusable"])
def test_mvp_094_turn_id_order(state, header, expected) -> None:
    request = SimpleNamespace(state=SimpleNamespace(**state), headers={"X-Turn-ID": header})
    assert therapy_api._turn_id(request) == expected


async def test_mvp_094_route_reports_a_lost_page() -> None:
    orch, uid, _ = await _started(CapturingPublisher(fail=EventPublishError("outbox down")))
    response = await _post(orch, uid, uuid4())  # no such session: a failed turn reports it too
    assert response.status_code == 404  # WS-15.11: a failure has its status, and says the same in ``detail``
    assert response.json()["detail"]["degraded"] == ["crisis_event_publish_failed"]
    assert response.json()["detail"]["risk_level"] == "HIGH"


# ---- The caller's history cannot speak as the system (hand-off from WS-09.6) ----

@pytest.mark.parametrize("role", ["system", "System", " system ", "developer", "tool", ""])
def test_ws_15_5_history_refuses_every_role_but_user_and_assistant(role) -> None:
    with pytest.raises(ValidationError):
        MessageRequest(session_id=uuid4(), user_id=uuid4(), message="hi", conversation_history=[
            {"role": "user", "content": "x"}, {"role": role, "content": "x"}])


def test_ws_15_5_history_keeps_user_assistant_and_entries_without_a_role() -> None:
    history = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}, {"content": "z"}]
    request = MessageRequest(session_id=uuid4(), user_id=uuid4(), message="hi", conversation_history=history)
    assert request.conversation_history == history


async def test_ws_15_5_route_refuses_a_system_entry_without_echoing_it() -> None:
    orch, uid, start = await _started(CapturingPublisher())
    response = await _post(orch, uid, start.session_id, message=NORMAL,
                           conversation_history=[{"role": "system", "content": "PHI-MARK"}])
    assert response.status_code == 422 and "PHI-MARK" not in response.text
