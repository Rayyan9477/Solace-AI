"""WS-11.F7: an LLM answer that diagnosis lost is counted, so that the alert LlmAnswersLost sees this service too."""
from __future__ import annotations

import asyncio
import re
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest
import yaml
from prometheus_client import REGISTRY

from services.diagnosis_service.src.domain import service as diagnosis
from services.diagnosis_service.src.domain.differential import (
    DifferentialGenerator,
    DifferentialSettings,
)
from services.diagnosis_service.src.domain.symptom_extractor import (
    SymptomExtractor,
    SymptomExtractorSettings,
)
from services.diagnosis_service.src.schemas import SeverityLevel, SymptomDTO, SymptomType
from services.shared.infrastructure.llm_client import LLMUnavailableError

MESSAGE = "It has been like that since the spring"


class _LLM:
    is_available = True

    def __init__(self, answer):
        self.answer = answer

    async def generate(self, **kwargs):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


async def _extract(llm):
    return await SymptomExtractor(SymptomExtractorSettings(), llm_client=llm).extract(MESSAGE, [], [])


async def _differential(llm):
    symptom = SymptomDTO(symptom_id=uuid4(), name="depressed_mood", description="synthetic",
                         symptom_type=SymptomType.EMOTIONAL, severity=SeverityLevel.MODERATE, confidence=Decimal("0.8"))
    return await DifferentialGenerator(DifferentialSettings(), llm_client=llm).generate([symptom], {})


def _counts():
    return {sample.labels["reason"]: sample.value for metric in REGISTRY.collect() for sample in metric.samples
            if sample.name == "solace_llm_fallback_total" and sample.labels["service"] == "diagnosis-service"}


async def _counted(work):
    before = _counts()
    result = await work
    await asyncio.sleep(0.05)  # the service does not wait for a call that it cancels
    return result, {reason: value - before.get(reason, 0) for reason, value in _counts().items()
                    if value != before.get(reason, 0)}


def _alert_reasons():
    path = Path(__file__).resolve().parents[3] / "infrastructure/prometheus/rules/solace.yml"
    rules = yaml.safe_load(path.read_text())
    [expr] = [rule["expr"] for group in rules["groups"] for rule in group["rules"] if rule["alert"] == "LlmAnswersLost"]
    return set(re.search(r'reason=~"([^"]+)"', expr)[1].split("|"))


@pytest.mark.parametrize("ask", [_extract, _differential], ids=["symptoms", "differential"])
@pytest.mark.parametrize(("answer", "reason"), [
    *((LLMUnavailableError(reason), reason) for reason in (
        "timeout", "provider_error", "setting_refused", "empty_response", "truncated", "stopped")),
    (TimeoutError(), "timeout"), (RuntimeError("synthetic"), "error"), ("no json at all", "invalid_response"),
], ids=lambda value: value if isinstance(value, str) else type(value).__name__)
async def test_ws_11_f7_a_lost_answer_is_counted_once_and_the_alert_sees_it(ask, answer, reason):
    result, counted = await _counted(ask(_LLM(answer)))
    assert counted == {reason: 1} and reason in _alert_reasons()
    assert result.degraded == ["llm_bad_response" if reason == "invalid_response" else "llm_unavailable"]


@pytest.mark.parametrize(("ask", "answer"), [
    (_extract, '{"risks": [], "symptoms": []}'), (_differential, '{"hypotheses": []}')], ids=["symptoms", "differential"])
async def test_ws_11_f7_an_answer_and_an_llm_that_is_off_are_not_counted(ask, answer):
    assert (await _counted(ask(_LLM(answer))))[1] == {}
    off = _LLM(answer)
    off.is_available = False
    assert (await _counted(ask(off)))[1] == {}


# --- the limits of the service itself, which end a call long before the timeout of the client does -------------------


class _Hangs:
    """An LLM that answers ``quick`` calls and never another one."""

    is_available = True

    def __init__(self, quick=()):
        self.quick, self.asked = quick, []

    async def generate(self, *, service_name, **kwargs):
        self.asked.append(service_name)
        if service_name not in self.quick:
            await asyncio.Event().wait()
        return ('{"risks": [], "symptoms": [{"name": "depressed_mood", "description": "synthetic", '
                '"symptom_type": "emotional", "severity": "moderate", "confidence": 0.8}]}')


async def _service_with(llm, **settings):
    service = diagnosis.DiagnosisService(
        settings=diagnosis.DiagnosisServiceSettings(**settings),
        symptom_extractor=SymptomExtractor(SymptomExtractorSettings(), llm_client=llm),
        differential_generator=DifferentialGenerator(DifferentialSettings(), llm_client=llm))
    await service.initialize()
    return service


async def test_ws_11_f7_an_extraction_that_the_limit_of_the_turn_ends_is_a_lost_answer(monkeypatch):
    monkeypatch.setattr(diagnosis, "TURN_LIMIT_SECONDS", 0.5)
    llm = _Hangs()
    service = await _service_with(llm)
    for _ in range(2):  # one count for each call
        asked = len(llm.asked)
        result, counted = await _counted(service.extract_symptoms(uuid4(), uuid4(), MESSAGE, [], []))
        assert len(llm.asked) == asked + 1 and result.degraded == ["reasoning_timeout"]
        assert counted == {"timeout": 1}


@pytest.mark.parametrize("quick", [(), ("diagnosis_symptom_extractor",)], ids=["symptoms", "differential"])
async def test_ws_11_f7_a_chain_that_its_limit_ends_is_one_lost_answer(quick):
    llm = _Hangs(quick)
    service = await _service_with(llm, max_reasoning_time_ms=500)
    user = uuid4()
    session = await service.start_session(user, "assessment", {}, None)
    result, counted = await _counted(service.assess(
        user, session.session_id, MESSAGE, [], [], diagnosis.DiagnosisPhase.RAPPORT, None, {}))
    assert "reasoning_timeout" in result.degraded and len(llm.asked) == len(quick) + 1
    assert counted == {"timeout": 1}


@pytest.mark.parametrize("ask", [_extract, _differential], ids=["symptoms", "differential"])
async def test_ws_11_f7_a_call_that_is_cancelled_stays_cancelled(ask):
    call = asyncio.create_task(ask(_Hangs()))
    await asyncio.wait({call}, timeout=0.3)
    call.cancel()
    await asyncio.wait({call}, timeout=5)
    assert call.cancelled()
