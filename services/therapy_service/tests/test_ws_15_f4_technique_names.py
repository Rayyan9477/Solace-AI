"""WS-15.F4: the name of a technique that a person practised is in no event and in no log line, and the command that seals
the rows from before says what it did. The rows themselves are tested on the real Postgres. Synthetic data only."""
from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import httpx
import pytest
import structlog

from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain.homework import HomeworkManager
from services.therapy_service.src.domain.interventions import (
    InterventionDeliveryService,
    InterventionPlan,
    InterventionType,
)
from services.therapy_service.src.domain.modalities import InterventionContext
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.events import (
    InterventionCompletedEvent,
    SessionEndedEvent,
    to_kafka_event,
)
from services.therapy_service.src.main import create_application
from services.therapy_service.src.schemas import SessionPhase, SeverityLevel
from solace_clinical import screen_text
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_security.phi_codec import PHIConfigError

NAME = "Zebra Technique"
WORRY = "I keep thinking that everything will go wrong at work"


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


# ---- The events ----

def test_ws_15_f4_the_end_of_a_session_says_how_many_skills_and_not_which() -> None:
    event = SessionEndedEvent.create(uuid4(), uuid4(), 45, 3, [NAME, f"{NAME} 2"])
    assert "Zebra" not in json.dumps(event.to_dict())
    assert len(event.payload["skills_practiced"]) == 2 and event.payload["techniques_count"] == 3


def test_ws_15_f4_a_delivered_intervention_leaves_the_service_without_its_name() -> None:
    """What analytics counts stays: the event itself, its modality and its engagement."""
    kafka = to_kafka_event(InterventionCompletedEvent.create(uuid4(), uuid4(), uuid4(), NAME, 0.8))
    assert "Zebra" not in json.dumps(kafka.to_dict())
    assert (kafka.event_type, kafka.technique, str(kafka.modality), str(kafka.user_engagement_score)) == (
        "therapy.intervention.delivered", "withheld", "CBT", "0.8")


# ---- The logs ----

def _names() -> set[str]:
    return {technique.name for technique in TechniqueSelector()._technique_library.values()}


async def test_ws_15_f4_no_log_line_of_a_session_names_its_technique() -> None:
    user, homework = uuid4(), HomeworkManager()
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               homework_manager=homework)
    await orch.initialize()
    app = create_application()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(user), token_type=TokenType.ACCESS, roles=["user"])
    app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: orch
    applied, templates = [], set(homework._templates)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    with structlog.testing.capture_logs() as logs:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            started = (await client.post("/api/v1/therapy/sessions/start", json={
                "user_id": str(user), "treatment_plan_id": str(uuid4()), "context": {"diagnosis": "Depression"}})).json()
            sid = started["session_id"]
            orch._session_manager.get_session(next(iter(orch._session_manager._active_sessions))).current_phase = (
                SessionPhase.WORKING)
            for _ in range(3):
                reply = await client.post(f"/api/v1/therapy/sessions/{sid}/message", json={
                    "session_id": sid, "user_id": str(user), "message": WORRY, "conversation_history": []})
                applied += [reply.json()["technique_applied"]["name"]] if reply.json()["technique_applied"] else []
            await client.post(f"/api/v1/therapy/sessions/{sid}/end", json={"session_id": sid, "user_id": str(user)})
        for template in templates:
            homework.assign_homework(user, template)
    assert applied and {"technique_selected", "message_processed", "homework_assigned", "session_ended"} <= {
        entry["event"] for entry in logs}
    named = [entry["event"] for entry in logs
             if any(name in str(value) for name in _names() for value in entry.values())
             or templates & {str(value) for value in entry.values()}]
    assert named == []
    assert {entry["technique_applied"] for entry in logs if entry["event"] == "message_processed"} <= {True, False}


async def test_ws_15_f4_a_planned_intervention_is_logged_without_its_name() -> None:
    service = InterventionDeliveryService()
    with structlog.testing.capture_logs() as logs:
        plan = service.plan_intervention(uuid4(), uuid4(), InterventionContext(
            user_id=uuid4(), session_phase=SessionPhase.WORKING, severity=SeverityLevel.MILD, current_concern=WORRY))
    assert plan is not None and plan.technique is not None
    assert "intervention_planned" in {entry["event"] for entry in logs}
    assert plan.technique.name not in str(logs)


@pytest.mark.parametrize("kind", list(InterventionType))
def test_ws_15_f4_a_delivered_intervention_is_logged_without_its_kind(kind) -> None:
    """Some kinds are the skill itself. The result still says which one it was."""
    service, context = InterventionDeliveryService(), InterventionContext(
        user_id=uuid4(), session_phase=SessionPhase.WORKING, severity=SeverityLevel.SEVERE, current_concern=WORRY)
    plan = InterventionPlan(session_id=uuid4(), user_id=context.user_id, intervention_type=kind)
    with structlog.testing.capture_logs() as logs:
        delivered = service.deliver_intervention(plan.session_id, plan, WORRY, context)
    line, = (entry for entry in logs if entry["event"] == "intervention_delivered")
    assert delivered.intervention_type is kind and line["intervention_id"] == str(delivered.intervention_id)
    assert set(line) == {"event", "log_level", "intervention_id", "duration"}


def test_ws_15_f4_no_line_of_a_planned_and_delivered_grounding_names_it() -> None:
    service, context = InterventionDeliveryService(), InterventionContext(
        user_id=uuid4(), session_phase=SessionPhase.WORKING, severity=SeverityLevel.SEVERE, current_concern=WORRY)
    session = uuid4()
    with structlog.testing.capture_logs() as logs:
        plan = service.plan_intervention(session, context.user_id, context)
        delivered = service.deliver_intervention(session, plan, WORRY, context)
    assert delivered.intervention_type is InterventionType.GROUNDING and logs
    assert "grounding" not in str(logs).lower()


def test_ws_15_f4_a_homework_template_that_does_not_exist_is_not_named() -> None:
    with structlog.testing.capture_logs() as logs:
        assert HomeworkManager().assign_homework(uuid4(), "zebra_template") is None
    assert "template_not_found" in {entry["event"] for entry in logs} and "zebra" not in str(logs)


# ---- The command ----

@pytest.fixture
def command():
    """The one-time command (``python -m services.therapy_service.src.seal_technique_names``)."""
    from services.therapy_service.src import seal_technique_names
    return seal_technique_names


@pytest.fixture(autouse=True)
def _own_event_loop_policy():
    """``asyncio.run`` leaves the policy without a loop; other tests still need theirs."""
    policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    yield
    asyncio.set_event_loop_policy(policy)


@pytest.mark.parametrize(("found", "code", "out"), [
    ((3, 0), 0, "sealed=3\nfailed=0\n"), ((0, 0), 0, "sealed=0\nfailed=0\n"), ((3, 1), 1, "sealed=3\nfailed=1\n")])
def test_ws_15_f4_the_command_prints_the_two_counts(command, monkeypatch, capsys, found, code, out) -> None:
    async def run() -> tuple[int, int]:
        return found

    monkeypatch.setattr(command, "_run", run)
    assert command.main() == code
    assert capsys.readouterr().out == out


@pytest.mark.parametrize(("error", "message"), [
    (PHIConfigError("ENCRYPTION_MASTER_KEY is not set"), "ENCRYPTION_MASTER_KEY is not set"),
    (RuntimeError(f"row of {NAME}"), "failed (RuntimeError)")])
def test_ws_15_f4_a_failed_run_quotes_only_errors_that_name_settings(command, monkeypatch, capsys, error, message) -> None:
    async def run() -> tuple[int, int]:
        raise error

    monkeypatch.setattr(command, "_run", run)
    assert command.main() == 1
    printed = capsys.readouterr()
    assert printed.out == "" and message in printed.err and "Zebra" not in printed.err


def test_ws_15_f4_a_strict_run_refuses_an_unsafe_setting_before_it_opens_a_pool(command, monkeypatch, capsys) -> None:
    async def no_pool(*_args) -> None:
        raise AssertionError("a pool was opened")

    monkeypatch.setenv("THERAPY_ENVIRONMENT", "production")
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("POSTGRES_PASSWORD", "")
    monkeypatch.setattr(command.ConnectionPoolManager, "get_pool", no_pool)
    assert command.main() == 1
    printed = capsys.readouterr()
    assert printed.out == "" and "POSTGRES_PASSWORD" in printed.err
