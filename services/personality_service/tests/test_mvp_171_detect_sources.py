"""MVP-171: requested sources drive what runs and what is reported (WS-18.6)."""
from __future__ import annotations

from uuid import uuid4

import pytest
import structlog
from fastapi.testclient import TestClient

from services.personality_service.src import main as personality_main
from services.personality_service.src.domain.service import (
    PersonalityOrchestrator,
    PersonalityServiceSettings,
)
from services.personality_service.src.domain.trait_detector import (
    TextBasedDetector,
    TraitDetector,
    TraitDetectorSettings,
)
from services.personality_service.src.schemas import AssessmentSource as S
from services.personality_service.src.schemas import DetectPersonalityRequest, PersonalityTrait
from services.shared.infrastructure.llm_client import LLMUnavailableError

LONG_TEXT = ("I keep a careful plan for every week and I like to finish my work early so that I can "
             "relax with friends and talk about the new ideas we discovered together")
REPLY = ('{"openness": 0.9, "conscientiousness": 0.8, "extraversion": 0.7, "agreeableness": 0.6, '
         '"neuroticism": 0.2, "evidence": ["planning"]}')


class _FakeLLM:
    is_available = True

    def __init__(self, error: Exception | None = None, reply: str = REPLY) -> None:
        self.error, self.reply, self.calls = error, reply, 0

    async def generate(self, **kwargs) -> str:
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


def _orch(llm, **detector_settings) -> PersonalityOrchestrator:
    detector = TraitDetector(TraitDetectorSettings(**detector_settings), llm_client=llm)
    return PersonalityOrchestrator(settings=PersonalityServiceSettings(), trait_detector=detector, llm_client=llm)


async def _detect(llm, sources=None, **detector_settings):
    orch = _orch(llm, **detector_settings)
    await orch.initialize()
    request = DetectPersonalityRequest(user_id=uuid4(), text=LONG_TEXT)
    if sources is not None:
        # model_copy skips validation: one case here passes the empty list that the schema refuses.
        request = request.model_copy(update={"sources": sources})
    return await orch.detect_personality(request)


async def _liwc_openness() -> float:
    return (await TextBasedDetector().detect(LONG_TEXT)).scores[PersonalityTrait.OPENNESS]


@pytest.mark.parametrize("sources,calls,label", [
    ([S.TEXT_ANALYSIS, S.LLM_ZERO_SHOT], 1, S.ENSEMBLE),
    ([S.LLM_ZERO_SHOT], 1, S.LLM_ZERO_SHOT),
    ([S.ENSEMBLE], 1, S.ENSEMBLE),
    ([S.LIWC_FEATURES], 0, S.LIWC_FEATURES),
    ([S.LIWC_FEATURES, S.LLM_ZERO_SHOT], 1, S.ENSEMBLE),
])
async def test_mvp_171_requested_sources_decide_what_runs(sources, calls, label) -> None:
    llm = _FakeLLM()
    response = await _detect(llm, sources)
    assert (llm.calls, response.assessment_source) == (calls, label)


@pytest.mark.parametrize("source,runs_liwc,runs_llm", [
    (S.ENSEMBLE, True, True),
    (S.LIWC_FEATURES, True, False),
    (S.TEXT_ANALYSIS, True, False),
    (S.LLM_ZERO_SHOT, False, True),
    (S.VOICE_ANALYSIS, False, False),
    (S.BEHAVIORAL, False, False),
    (S.SELF_REPORT, False, False),
])
async def test_mvp_171_each_source_asks_for_its_own_detectors_only(source, runs_liwc, runs_llm) -> None:
    """Each source is paired with one that already gives a result, so the LIWC fallback hides nothing."""
    with_llm = await _detect(_FakeLLM(), [source, S.LLM_ZERO_SHOT])
    assert with_llm.assessment_source == (S.ENSEMBLE if runs_liwc else S.LLM_ZERO_SHOT)
    llm = _FakeLLM()
    with_liwc = await _detect(llm, [source, S.LIWC_FEATURES])
    assert (llm.calls, with_liwc.assessment_source) == (
        (1, S.ENSEMBLE) if runs_llm else (0, S.LIWC_FEATURES))


@pytest.mark.parametrize("error,reply", [
    (RuntimeError("provider down"), REPLY),
    (LLMUnavailableError("provider_error"), REPLY),
    (None, ""),
], ids=["provider-exception", "cr7-llm-unavailable", "cr7-empty-reply"])
async def test_mvp_171_llm_failure_adds_no_placeholder_and_is_labelled_honestly(error, reply) -> None:
    response = await _detect(_FakeLLM(error=error, reply=reply))
    assert response.assessment_source == S.LIWC_FEATURES
    assert response.ocean_scores.openness == pytest.approx(await _liwc_openness())


@pytest.mark.parametrize("sources", [
    [S.LLM_ZERO_SHOT], [S.VOICE_ANALYSIS], [S.BEHAVIORAL], [S.SELF_REPORT], [],
])
async def test_mvp_171_no_requested_detector_result_falls_back_to_liwc(sources) -> None:
    response = await _detect(_FakeLLM(error=LLMUnavailableError("timeout")), sources)
    assert response.assessment_source == S.LIWC_FEATURES
    assert response.ocean_scores.openness == pytest.approx(await _liwc_openness())


def _reply(**overrides: str) -> str:
    fields = {"openness": "0.9", "conscientiousness": "0.8", "extraversion": "0.7",
              "agreeableness": "0.6", "neuroticism": "0.2", **overrides}
    return "{" + ", ".join(f'"{k}": {v}' for k, v in fields.items() if v) + "}"


@pytest.mark.parametrize("reply", [
    _reply(neuroticism=""),
    _reply(openness='"high"'),
    _reply(openness="true"),
    _reply(openness="NaN"),
    _reply(openness="7"),
    _reply(openness="-0.5"),
    "I cannot assess this.",
    "{not json}",
    None,
], ids=["missing-trait", "text-value", "bool-value", "nan", "above-one", "below-zero", "no-object",
        "bad-json", "no-reply"])
async def test_mvp_171_a_reply_without_five_scores_is_no_result(reply) -> None:
    response = await _detect(_FakeLLM(reply=reply))
    assert response.assessment_source == S.LIWC_FEATURES
    assert response.ocean_scores.openness == pytest.approx(await _liwc_openness())


async def test_mvp_171_the_bounds_of_the_scale_are_accepted() -> None:
    response = await _detect(_FakeLLM(reply=_reply(openness="1", neuroticism="0")), [S.LLM_ZERO_SHOT])
    assert response.assessment_source == S.LLM_ZERO_SHOT
    assert (response.ocean_scores.openness, response.ocean_scores.neuroticism) == (1.0, 0.0)


async def test_mvp_171_evidence_that_is_not_text_is_dropped() -> None:
    reply = _reply(evidence='[1, {"a": "b"}, "open to ideas"]').replace('{"a": "b"}', "null")
    response = await _detect(_FakeLLM(reply=reply), [S.LLM_ZERO_SHOT])
    assert response.assessment_source == S.LLM_ZERO_SHOT


async def test_mvp_171_an_unavailable_client_is_not_called() -> None:
    llm = _FakeLLM()
    llm.is_available = False
    response = await _detect(llm, [S.LLM_ZERO_SHOT])
    assert (llm.calls, response.assessment_source) == (0, S.LIWC_FEATURES)


async def test_mvp_171_disabled_llm_detection_is_not_called() -> None:
    llm = _FakeLLM()
    response = await _detect(llm, [S.LLM_ZERO_SHOT], enable_llm_detection=False)
    assert (llm.calls, response.assessment_source) == (0, S.LIWC_FEATURES)


async def test_mvp_171_assess_names_the_contributors_and_detect_returns_its_scores() -> None:
    detector = TraitDetector(TraitDetectorSettings(), llm_client=_FakeLLM())
    await detector.initialize()
    outcome = await detector.assess(LONG_TEXT)
    assert outcome.contributing_sources == (S.LIWC_FEATURES, S.LLM_ZERO_SHOT)
    assert (await detector.detect(LONG_TEXT)).openness == pytest.approx(outcome.scores.openness)
    assert (await detector.assess("too short")).contributing_sources == ()


@pytest.mark.parametrize("sources,label", [([S.LLM_ZERO_SHOT], S.LLM_ZERO_SHOT), ([], S.ENSEMBLE)])
async def test_mvp_171_short_text_keeps_the_requested_label(sources, label) -> None:
    llm = _FakeLLM()
    orch = _orch(llm)
    await orch.initialize()
    # model_copy skips validation: the schema refuses an empty list, the domain service still labels it.
    request = DetectPersonalityRequest(user_id=uuid4(), text="short but valid")
    response = await orch.detect_personality(request.model_copy(update={"sources": sources}))
    assert (llm.calls, response.assessment_source) == (0, label)


async def test_mvp_171_failures_log_no_exception_text(monkeypatch) -> None:
    secret = "quoted user words"

    async def _fail(*args, **kwargs):
        raise ValueError(secret)

    detector = TraitDetector(TraitDetectorSettings(ensemble_weights_roberta=0.3),  # RoBERTa runs only when
                             llm_client=_FakeLLM(error=RuntimeError(secret)))   # weighted and trained
    await detector.initialize()
    monkeypatch.setattr(type(detector._roberta), "is_trained", True)
    monkeypatch.setattr(detector._text_detector._liwc, "process", _fail)
    monkeypatch.setattr(detector._roberta, "detect", _fail)
    with structlog.testing.capture_logs() as logs:
        await detector.assess(LONG_TEXT)
    failed = {e["event"]: e.get("error_type") for e in logs if e["event"].endswith("_failed")}
    assert failed == {"liwc_detection_failed": "ValueError", "llm_detection_failed": "RuntimeError",
                      "roberta_detection_failed": "ValueError"}
    assert secret not in str(logs)


def _llm_ready_check(monkeypatch) -> dict:
    monkeypatch.setattr(personality_main, "SETTINGS",
                        personality_main.SETTINGS.model_copy(update={"events_enabled": False}))
    with TestClient(personality_main.app) as client:
        return client.get("/ready").json()["checks"]["llm"]


def test_cr7_llm_readiness_is_registered_and_non_critical(monkeypatch) -> None:
    assert _llm_ready_check(monkeypatch)["critical"] is False


@pytest.mark.parametrize("ok,detail", [(False, "disabled: sentinel reason"), (True, "sentinel ok")])
def test_cr7_llm_check_reports_what_the_services_own_client_says(monkeypatch, ok, detail) -> None:
    asked = []

    async def _readiness(self) -> tuple[bool, str]:
        asked.append(self)
        return ok, detail

    monkeypatch.setattr(personality_main.UnifiedLLMClient, "readiness", _readiness)
    assert _llm_ready_check(monkeypatch) == {"ok": ok, "critical": False, "detail": detail}
    assert set(map(id, asked)) == {id(personality_main.app.state.llm_client)}


async def test_mvp_171_no_positive_weight_gives_neutral_scores_not_zeros() -> None:
    response = await _detect(None, [S.LIWC_FEATURES], ensemble_weights_liwc=0.0)
    assert (response.ocean_scores.openness, response.ocean_scores.neuroticism) == (0.5, 0.5)
