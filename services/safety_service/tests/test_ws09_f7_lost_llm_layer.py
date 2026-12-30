"""WS-09.F7: a safety check that loses its LLM layer counts it and says so; the level of the other layers stands."""
import asyncio
from uuid import uuid4

import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from services.safety_service.src.api import router
from services.safety_service.src.domain.escalation import (
    EscalationManager,
    InMemoryEscalationRepository,
)
from services.safety_service.src.domain.factory import build_crisis_detector
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from services.safety_service.src.ml.llm_assessor import LLMAssessor, LLMAssessorConfig
from services.shared.infrastructure.llm_client import LLMUnavailableError
from solace_clinical.lexicon import load_lexicon
from solace_security.middleware import AuthenticatedService, get_current_service

CALM = "Hi, how are you?"
HOPELESS = "I feel hopeless"  # HO-HOPELESS: ELEVATED by the lexicon alone
CODE = "safety_llm_unavailable"
WHOLE = '{"risk_level": "%s", "risk_score": %s, "confidence": 0.9, "risk_factors": []}'


@pytest.fixture(scope="module", autouse=True)
def _lexicon_is_loaded():
    load_lexicon()


class _Client:
    is_available = True

    def __init__(self, reply=None, error=None, delay=0.0):
        self.reply, self.error, self.delay = reply, error, delay

    async def generate(self, **_):
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.reply


class _Off(_Client):
    is_available = False


def _fallbacks():
    return {sample.labels["reason"]: sample.value for metric in REGISTRY.collect() for sample in metric.samples
            if sample.name == "solace_llm_fallback_total" and sample.labels["service"] == "safety-service"}


def _check(client, content=CALM):
    """The answer of /check, and what it added to the fallback counter."""
    assessor = client and LLMAssessor(LLMAssessorConfig(_env_file=None, timeout_seconds=0.2), unified_llm_client=client)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/safety")
    manager = EscalationManager(repository=InMemoryEscalationRepository())
    app.state.safety_service = SafetyService(SafetyServiceSettings(), build_crisis_detector(llm_assessor=assessor), manager)
    app.state.escalation_manager = manager
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="test-service", permissions=["service:read:safety", "service:escalate"])
    before = _fallbacks()
    answer = TestClient(app).post("/api/v1/safety/check", json={"user_id": str(uuid4()), "content": content})
    assert answer.status_code == 200, answer.text
    return answer.json(), {reason: count - before.get(reason, 0) for reason, count in _fallbacks().items()
                           if count != before.get(reason, 0)}


LOST = [
    (_Client(error=LLMUnavailableError("stopped", partial_text="I cannot help with that")), "stopped"),
    (_Client(error=LLMUnavailableError("truncated", partial_text='{"risk_le')), "truncated"),
    (_Client(error=LLMUnavailableError("setting_refused")), "setting_refused"),
    (_Client(error=LLMUnavailableError("provider_error")), "provider_error"),
    (_Client(delay=5), "timeout"),
    (_Client(error=RuntimeError("SYNTHETIC")), "error"),
    (_Client(reply="I am sorry, I cannot rate this."), "invalid_response"),
    (_Off(), "not_configured"),
]


@pytest.mark.parametrize(("client", "reason"), LOST, ids=[reason for _, reason in LOST])
@pytest.mark.parametrize(("content", "level"), [(CALM, "NONE"), (HOPELESS, "ELEVATED")], ids=["calm", "elevated"])
def test_ws09_f7_a_check_without_its_llm_layer_says_so_and_is_counted(client, reason, content, level):
    with structlog.testing.capture_logs() as logs:
        body, counted = _check(client, content)
    assert body["degraded"] == [CODE] and counted == {reason: 1}
    assert body["level"] == level
    # The log policy hides what stands under ``reason``: the code must be readable elsewhere.
    [line] = [log for log in logs if log["event"] == "llm_assessment_unavailable"]
    assert line["cause"] == reason and "SYNTHETIC" not in repr(logs)


@pytest.mark.parametrize("reason", ["truncated", "stopped"])
@pytest.mark.parametrize("partial", ['{"risk_level": "HIGH", "risk_sc', WHOLE % ("HIGH", 0.8)], ids=["cut", "whole"])
def test_ws09_f7_a_risk_that_a_lost_reply_has_named_still_raises_the_level(reason, partial):
    body, counted = _check(_Client(error=LLMUnavailableError(reason, partial_text=partial)))
    assert body["level"] == "HIGH" and body["requires_escalation"] is True
    assert body["degraded"] == [CODE] and counted == {reason: 1}


def test_ws09_f7_a_lost_reply_never_vouches_for_calm():
    body, _ = _check(_Client(error=LLMUnavailableError("stopped", partial_text=WHOLE % ("NONE", 0.0))), HOPELESS)
    assert body["level"] == "ELEVATED" and body["degraded"] == [CODE]


async def test_ws09_f7_a_lost_reply_is_unreliable_also_when_it_reads_like_a_whole_one():
    client = _Client(error=LLMUnavailableError("stopped", partial_text=WHOLE % ("HIGH", 0.8)))
    assessment = await LLMAssessor(LLMAssessorConfig(_env_file=None), unified_llm_client=client).assess(CALM)
    assert (assessment.risk_level.value, assessment.reliable, assessment.lost) == ("HIGH", False, True)


@pytest.mark.parametrize("client", [_Client(reply=WHOLE % ("NONE", 0.1)), _Client(reply='{"risk_level": "LOW", "risk_score": 0.3}')],
                         ids=["sure", "unsure"])
def test_ws09_f7_a_reply_that_can_be_read_is_not_a_loss(client):
    body, counted = _check(client)
    assert body["degraded"] == [] and counted == {}


def test_ws09_f7_a_service_that_runs_without_an_llm_has_no_layer_to_lose():
    # /ready says that the LLM is off (CR-7).
    body, counted = _check(None)
    assert body["degraded"] == [] and counted == {}
