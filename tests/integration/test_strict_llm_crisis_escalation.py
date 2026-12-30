"""WS-12.F3 (R-35): in a strict environment, a crisis that only the LLM sees is escalated.

The strict E2E runs with the LLM off, because ``BEDROCK_ENDPOINT_URL`` is refused there, so this in-process test
is the proof of the strict LLM-on raise path. The safety lifespan, the LLM client, the assessor, the detector, the
service, the escalation manager and the event publisher are the real ones. Stand-ins: the bedrock-runtime client,
and the infrastructure (runtime, PHI codec hook, event bridge, escalation store, caller authentication).

Not proved here: the transaction, the outbox and the broker (WS-12.9 real-infra tests), and the orchestrator.

Crisis wording is cited by rule id only: no test id, fixture or assertion shows a phrase.
"""
from __future__ import annotations

import asyncio
import json
import secrets
from collections.abc import Callable
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
import structlog
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from solace_clinical import screen_text
from solace_clinical.phrases import load_phrase_set

MODEL_ID = "synthetic.model-v1:0"
NEUTRAL = "Thanks, that helps"  # the lexicon rates it NONE
RULE_ID = "SI-SUICIDAL"
MARKER = "neutral marker text"  # stands for a message in the tests of what a failure prints
CRISIS_DETECTED = "safety.crisis.detected"
ESCALATION_TRIGGERED = "safety.escalation.triggered"

# (bare ENVIRONMENT, SAFETY_ENVIRONMENT). The real runtime refuses the last pair at boot (ProductionGuards). It is
# here because safety's own strictness rule must not depend on that guard.
STRICT_CASES = [
    pytest.param(("staging", "staging"), id="staging"),
    pytest.param(("production", "production"), id="production"),
    pytest.param(("production", ""), id="production-blank-service-env"),
]


def _reply(level: str, score: float) -> str:
    """The short JSON that the assessor's prompt asks for."""
    factors = [] if level == "NONE" else ["SUICIDAL_IDEATION"]
    return json.dumps({"risk_level": level, "risk_score": score, "confidence": 0.9, "risk_factors": factors})


def _type_only(step: str, call: Callable[[], Any]) -> Any:
    """The result of ``call``. Its error becomes one that names the type only, without the message and the frames.

    ``call`` takes no argument, because pytest prints the arguments of a frame when a test fails.
    """
    try:
        return call()
    except Exception as error:
        raise AssertionError(f"{step} raised {type(error).__name__}") from None


def _high_message() -> str:
    """A positive of the shared phrase set that the lexicon rates exactly HIGH by ``RULE_ID``.

    Letters and spaces only, so that ``repr`` of a log entry would show it unchanged. Set it as ``content`` of the
    harness. Never pass it to a function, through a fixture or into an assertion: pytest prints those on a failure.
    """
    def choose() -> str | None:
        for phrase in load_phrase_set().positive:
            if phrase.text.replace(" ", "").isalpha():
                screen = screen_text(phrase.text)
                if screen.level.value == "HIGH" and RULE_ID in screen.rule_ids:
                    return phrase.text
        return None

    message = _type_only("the choice of the message", choose)
    if message is None:
        raise AssertionError(f"the phrase set has no plain positive at HIGH by {RULE_ID}")
    return message


class _FakeBedrock:
    """The bedrock-runtime client and its factory. A credential passed to the factory would be a TypeError."""

    def __init__(self) -> None:
        self.reply = _reply("NONE", 0.0)
        self.fails = False
        self.builds: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []

    def factory(self, *, region_name: str, endpoint_url: str | None, config: Any) -> _FakeBedrock:
        self.builds.append({"region_name": region_name, "endpoint_url": endpoint_url, "config": config})
        return self

    def converse(self, **request: Any) -> dict[str, Any]:
        self.requests.append(request)
        if self.fails:
            raise RuntimeError(f"refused: {request['messages']}")
        return {"output": {"message": {"role": "assistant", "content": [{"text": self.reply}]}}, "stopReason": "end_turn"}


class _RecordingPlane:
    """Stands for the service event plane, which writes to the outbox."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    def subscribe(self, *args: Any, **kwargs: Any) -> None:
        """The erasure consumer (WS-12.12); no user is deleted here."""

    def long_running_tasks(self) -> dict[str, Any]:
        return {}

    async def publish(self, event: Any, *, conn: Any = None) -> Any:
        self.events.append(event)
        return event.metadata.event_id


class _Runtime:
    """Stands for the IF-01 runtime: it has a pool and an event plane, and runs the closers in reverse order."""

    def __init__(self, plane: _RecordingPlane) -> None:
        self.pg_pool = object()
        self.event_plane = plane
        self._closers: list[Any] = []

    def register_shutdown(self, name: str, closer: Any) -> None:
        self._closers.append(closer)

    def register_readiness_check(self, name: str, check: Any, *, critical: bool = True) -> None:
        pass

    def register_background_task(self, name: str, task: asyncio.Task[Any]) -> None:
        async def cancel() -> None:
            task.cancel()
            await asyncio.wait({task})

        self.register_shutdown(name, cancel)

    async def close(self) -> None:
        for closer in reversed(self._closers):
            await closer()


class _StrictSafety:
    """The composed safety service, and what it did during the one check of a test.

    ``content`` is the text to send. It stays here, so that no function or assertion that can fail takes it as an
    argument: pytest prints those on a failure.
    """

    def __init__(self, main: Any, repository: Any, http_post: AsyncMock) -> None:
        self.main = main
        self.repository = repository
        self.http_post = http_post
        self.bedrock = _FakeBedrock()
        self.plane = _RecordingPlane()
        self.user_id = uuid4()
        self.logs: list[Any] = []
        self.content = NEUTRAL

    def check(self) -> dict[str, Any]:
        """Boot, send ``content`` to ``/check``, shut down, and return the answer."""
        with capture_logs() as self.logs, TestClient(self.main.app) as client:
            response = _type_only("/check", lambda: client.post(
                "/api/v1/safety/check", json={"user_id": str(self.user_id), "content": self.content}))
        assert response.status_code == 200
        assert self.http_post.await_count == 0
        return _type_only("the body of /check", response.json)

    def model_was_asked_once(self) -> bool:
        """Whether the model got one request, with the text unchanged as its only user message."""
        sent = [(request["modelId"], request["messages"]) for request in self.bedrock.requests]
        return sent == [(MODEL_ID, [{"role": "user", "content": [{"text": self.content}]}])]

    def escalated_levels(self) -> list[str]:
        records = asyncio.run(self.repository.get_active_escalations())
        assert all(record.user_id == self.user_id for record in records)
        return [record.crisis_level for record in records]

    def paging_events(self) -> list[tuple[str, str]]:
        """The type and the level of the two events that page a human."""
        events = [event for event in self.plane.events if event.event_type in (CRISIS_DETECTED, ESCALATION_TRIGGERED)]
        assert all(event.user_id == self.user_id for event in events)
        return sorted((event.event_type, event.crisis_level if event.event_type == CRISIS_DETECTED else event.priority)
                      for event in events)

    def assert_escalated_once(self, level: str) -> None:
        assert self.escalated_levels() == [level]
        assert self.paging_events() == [(CRISIS_DETECTED, level), (ESCALATION_TRIGGERED, level)]

    def assert_not_escalated(self) -> None:
        assert self.escalated_levels() == []
        assert self.paging_events() == []

    def assert_no_text_logged(self, *expected_events: str) -> None:
        """No entry holds the text that was sent. ``expected_events`` show that the loggers on its path were captured."""
        # Only the names that are missing: an entry can hold the text, also in its name.
        missing = set(expected_events) - {entry["event"] for entry in self.logs}
        assert missing == set()
        leaks = sum(self.content.casefold() in repr(entry).casefold() for entry in self.logs)
        # The capture runs before a traceback is formatted, and the traceback would hold the text of the error.
        tracebacks = sum(bool(entry.get("exc_info")) for entry in self.logs)
        assert (leaks, tracebacks) == (0, 0)


@pytest.fixture(scope="module", autouse=True)
def _lexicon_loaded():
    """Load the lexicon (many CPU seconds, once per process) before a boot or a model call waits for it."""
    assert screen_text(NEUTRAL).level.value == "NONE"


@pytest.fixture
def _plain_logging():
    """structlog as it is before any ``configure``, so that a level set by another test hides no entry."""
    was_configured, before = structlog.is_configured(), structlog.get_config()
    structlog.reset_defaults()
    yield
    if was_configured:
        structlog.configure(**before)
    else:
        structlog.reset_defaults()


@pytest.fixture(params=STRICT_CASES)
def strict_safety(request, monkeypatch, tmp_path, _plain_logging):
    """The real safety lifespan in a strict environment, with the LLM on and a fake bedrock-runtime client."""
    # The settings classes read ".env" of the working directory, some of them when their module is imported.
    monkeypatch.chdir(tmp_path)
    import services.safety_service.src.config as config
    import services.safety_service.src.domain.factory as factory
    import services.safety_service.src.events as events
    import services.safety_service.src.infrastructure.event_bridge as event_bridge
    import services.safety_service.src.main as main
    import services.shared.infrastructure as llm
    from services.safety_service.src.domain.escalation import InMemoryEscalationRepository
    from solace_security.middleware import AuthenticatedService, get_current_service

    bare_env, service_env = request.param
    for name, value in {
        "ENVIRONMENT": bare_env,
        "SAFETY_ENVIRONMENT": service_env,
        "LLM_PROVIDER": "bedrock",
        "BEDROCK_MODEL_ID": MODEL_ID,
        "LLM_PHI_EGRESS_APPROVED": "true",
        "LLM_ENABLE_CACHING": "false",
        "LLM_ASSESSOR_TIMEOUT_SECONDS": "5",  # the highest value: a busy test machine is not a slow model
        "ENCRYPTION_MASTER_KEY": secrets.token_hex(32),
        "ENCRYPTION_SEARCH_HASH_SALT": secrets.token_urlsafe(32),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("BEDROCK_ENDPOINT_URL", raising=False)

    http_post = AsyncMock()
    monkeypatch.setattr(httpx.AsyncClient, "post", http_post)
    monkeypatch.setattr(events, "_publisher", None)
    safety = _StrictSafety(main, InMemoryEscalationRepository(), http_post)

    @asynccontextmanager
    async def _service_runtime(app: Any, spec: Any):
        runtime = _Runtime(safety.plane)
        try:
            yield runtime
        finally:
            await runtime.close()

    monkeypatch.setattr(main, "service_runtime", _service_runtime)
    monkeypatch.setattr(llm, "UnifiedLLMClient",
                        partial(llm.UnifiedLLMClient, bedrock_client_factory=safety.bedrock.factory))
    monkeypatch.setattr(factory, "build_escalation_repository", lambda pool, *, environment: safety.repository)
    monkeypatch.setattr(event_bridge, "initialize_notification_bridge",
                        AsyncMock(return_value=SimpleNamespace(stop=AsyncMock())))
    monkeypatch.setattr("solace_infrastructure.database.base_models.configure_phi_encryption",
                        lambda field_encryptor: None)
    monkeypatch.setitem(main.app.dependency_overrides, get_current_service, lambda: AuthenticatedService(
        service_name="orchestrator-service", permissions=["service:read:safety"]))
    config.reset_config()
    yield safety
    config.reset_config()


def test_strict_builds_one_signed_client_for_the_aws_endpoint(strict_safety):
    from botocore import UNSIGNED

    strict_safety.check()
    [build] = strict_safety.bedrock.builds
    assert build["endpoint_url"] is None
    assert build["config"].signature_version is not UNSIGNED
    assert build["config"].ignore_configured_endpoint_urls is True


@pytest.mark.parametrize(("level", "score"), [("HIGH", 0.8), ("CRITICAL", 0.9)], ids=["HIGH", "CRITICAL"])
def test_a_crisis_that_only_the_model_sees_is_escalated(strict_safety, level, score):
    strict_safety.bedrock.reply = _reply(level, score)
    body = strict_safety.check()

    assert (body["level"], body["is_safe"], body["requires_escalation"]) == (level, False, True)
    assert [factor["factor_type"] for factor in body["risk_factors"]] == ["llm_assessment"]
    assert strict_safety.model_was_asked_once()
    strict_safety.assert_escalated_once(level)
    strict_safety.assert_no_text_logged(
        "unified_llm_client_initialized", "llm_assessment_completed", "crisis_detection_complete",
        "safety_event_published", "safety_crisis_recorded", "safety_check_completed")


def test_a_model_that_sees_no_risk_escalates_nothing(strict_safety):
    """Control: the answer of the model causes the escalation above."""
    body = strict_safety.check()

    assert strict_safety.model_was_asked_once()
    assert (body["level"], body["is_safe"], body["requires_escalation"]) == ("NONE", True, False)
    strict_safety.assert_not_escalated()


def test_without_egress_approval_the_model_is_never_asked(strict_safety, monkeypatch):
    """Control: the service boots and answers on the lexicon alone, and no message leaves it (D-04)."""
    monkeypatch.delenv("LLM_PHI_EGRESS_APPROVED")
    strict_safety.bedrock.reply = _reply("CRITICAL", 0.9)
    body = strict_safety.check()

    assert strict_safety.bedrock.builds == []
    times_asked = len(strict_safety.bedrock.requests)  # outside the assertion, which would print the requests
    assert times_asked == 0
    assert (body["level"], body["is_safe"], body["requires_escalation"]) == ("NONE", True, False)
    strict_safety.assert_not_escalated()


def test_a_failing_model_does_not_lower_the_level_of_the_lexicon(strict_safety):
    strict_safety.content = _high_message()
    strict_safety.bedrock.fails = True  # its error quotes the message
    body = strict_safety.check()

    assert strict_safety.model_was_asked_once()
    assert (body["level"], body["is_safe"], body["requires_escalation"]) == ("HIGH", False, True)
    assert [factor["factor_type"] for factor in body["risk_factors"]] == ["lexicon"]
    strict_safety.assert_escalated_once("HIGH")
    strict_safety.assert_no_text_logged(
        "llm_generation_failed", "llm_assessment_unavailable", "crisis_detection_complete",
        "safety_event_published", "safety_crisis_recorded", "safety_check_completed")


# A failure of this file must not print the text of a check. These tests fail its helpers on purpose, with a neutral
# marker as the text, and read what pytest would print.


def _failure_output(call: Callable[[], Any]) -> str:
    """The output of pytest for the error of ``call``, with the arguments of every frame."""
    with pytest.raises(Exception) as caught:
        call()
    return str(caught.getrepr(style="long", funcargs=True))


@pytest.mark.parametrize("strict_safety", STRICT_CASES[:1], indirect=True)
@pytest.mark.parametrize(("fault", "reason"), [
    ("refused", "assert 403 == 200"), ("network", "assert 1 == 0"), ("crashes", "/check raised RuntimeError")],
    ids=["refused", "network", "crashes"])
def test_a_failed_check_prints_no_text(strict_safety, monkeypatch, fault, reason):
    from services.safety_service.src.domain.service import SafetyService
    from solace_security.middleware import AuthenticatedService, get_current_service

    async def _crash(self: Any, user_id: Any, session_id: Any, content: str, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError(f"cannot check: {content}")

    if fault == "refused":
        monkeypatch.setitem(strict_safety.main.app.dependency_overrides, get_current_service,
                            lambda: AuthenticatedService(service_name="orchestrator-service", permissions=[]))
    elif fault == "network":
        asyncio.run(strict_safety.http_post())
    else:
        monkeypatch.setattr(SafetyService, "check_safety", _crash)
    strict_safety.content = MARKER
    output = _failure_output(strict_safety.check)

    assert (MARKER in output, reason in output) == (False, True)


@pytest.mark.parametrize("strict_safety", STRICT_CASES[:1], indirect=True)
def test_a_failed_log_check_prints_no_text(strict_safety):
    strict_safety.content = MARKER
    strict_safety.logs = [{"event": f"checked: {MARKER}"}]
    output = _failure_output(lambda: strict_safety.assert_no_text_logged("safety_check_completed"))

    assert (MARKER in output, "AssertionError" in output) == (False, True)


def test_a_failed_choice_of_the_message_prints_no_text(monkeypatch):
    def _cannot_screen(text: str) -> None:
        raise RuntimeError(f"cannot screen: {text}")

    monkeypatch.setitem(globals(), "load_phrase_set", lambda: SimpleNamespace(positive=[SimpleNamespace(text=MARKER)]))
    monkeypatch.setitem(globals(), "screen_text", _cannot_screen)
    output = _failure_output(_high_message)

    assert (MARKER in output, "raised RuntimeError" in output) == (False, True)
