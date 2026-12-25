"""MVP-170 / MVP-022 (diagnosis): a real diagnosis session per thread, the provider's schema, signals only (D-30).

Synthetic data only.
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import time
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import httpx
import pytest
import structlog
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from structlog.testing import capture_logs

from services.diagnosis_service.src import schemas as provider
from services.orchestrator_service.src import api
from services.orchestrator_service.src.agents import chat_agent, configure_agent_runtime, diagnosis_agent
from services.orchestrator_service.src.agents.assessment_agent import assessment_agent_node
from services.orchestrator_service.src.agents.diagnosis_agent import (
    AssessmentResult,
    DiagnosisAgent,
    DiagnosisAgentSettings,
    DiagnosisPhase,
    SymptomDTO,
    SymptomType,
    diagnosis_agent_node,
    end_provider_sessions,
)
from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.graph_builder import TurnResult
from services.orchestrator_service.src.langgraph.state_schema import MessageEntry, create_initial_state
from services.orchestrator_service.tests.conftest import token_ok
from solace_clinical import CATEGORIES
from solace_common.enums import SeverityLevel
from solace_common.request_context import acting_as_user, get_current_user_id
from solace_testing.contracts import ContractFile, assert_request_matches

USER = "8a3f0d4e-0000-4000-8000-000000000001"
OTHER = "8a3f0d4e-0000-4000-8000-000000000002"
THREAD = "3c5e7a90-0000-4000-8000-000000000009"
TURN = "4b6f1c2a-0000-4000-8000-000000000002"
DSID = "3e4f5a6b-0000-4000-8000-000000000006"
DSID2 = "3e4f5a6b-0000-4000-8000-000000000007"
START, ASSESS, END = (f"/api/v1/diagnosis/{path}" for path in ("session/start", "assess", "session/end"))
SEED_USER = "00000000-0000-4000-a000-000000000001"
REPO = pathlib.Path(__file__).resolve().parents[3]
CONTRACTS = REPO / "tests/contracts/orchestrator__diagnosis"
LOW_MOOD = {"symptom_id": "2b3c4d5e-0000-4000-8000-000000000008", "name": "low mood", "description": "d",
            "symptom_type": "emotional", "severity": "MILD", "confidence": "0.7"}
INSOMNIA = {**LOW_MOOD, "symptom_id": "2b3c4d5e-0000-4000-8000-000000000009", "name": "insomnia", "symptom_type": "somatic"}
CALM = {"assessment_id": "1a2b3c4d-0000-4000-8000-000000000007", "user_id": USER, "session_id": DSID, "phase": "history",
        "extracted_symptoms": [LOW_MOOD],
        "differential": {"primary": {"hypothesis_id": "4c5d6e7f-0000-4000-8000-000000000010", "name": "HYPOTHESIS-X",
                                     "confidence": "0.5"}},
        "reasoning_chain": [{"step": "hypothesize", "input_summary": "HYPOTHESIS-X", "output_summary": "HYPOTHESIS-X"}],
        "next_question": "QUESTION-X?", "response_text": "It sounds like HYPOTHESIS-X", "confidence_score": "0.6",
        "safety_flags": [], "risk_level": "NONE", "risk_categories": [], "degraded": [], "processing_time_ms": 5}
HIGH = {"risk_level": "HIGH", "risk_categories": ["suicidal_ideation"]}
FLAGS = {"risk_level": "HIGH", "categories": ["suicidal_ideation"], "signal_source": "diagnosis"}
LOST = (404, {"detail": {"code": "SESSION_NOT_FOUND", "message": "m"}})
FOREIGN = (403, {"detail": {"code": "USER_ID_MISMATCH", "message": "m"}})


class Provider:
    """A diagnosis service: scripted answers, of which the last one repeats, and the requests that it got."""

    def __init__(self):
        self.log: list[httpx.Request] = []
        self.answers = {START: [DSID], ASSESS: [CALM], END: [{"session_id": DSID, "user_id": USER, "duration_minutes": 1,
                                                              "messages_exchanged": 2, "summary": "HYPOTHESIS-X"}]}

    async def __call__(self, req):
        self.log.append(req)
        script = self.answers[req.url.path]
        answer = script.pop(0) if len(script) > 1 else script[0]
        status = 201 if req.url.path == START else 200
        if req.url.path == START and isinstance(answer, str):
            answer = {"session_id": answer, "user_id": USER, "session_number": 1, "initial_phase": "rapport",
                      "greeting": "GREETING-X", "loaded_context": False}
        if isinstance(answer, tuple):
            status, answer = answer
        if isinstance(answer, int):
            status, answer = answer, {"detail": "refused"}
        if answer is asyncio.sleep:
            await asyncio.sleep(3600)
        return httpx.Response(status, text=answer) if isinstance(answer, str) else httpx.Response(status, json=answer)

    @property
    def paths(self):
        return [r.url.path for r in self.log]

    def bodies(self, path=ASSESS):
        return [json.loads(r.content) for r in self.log if r.url.path == path]


@pytest.fixture
def diagnosis(monkeypatch):
    async def headers(target, *, on_behalf_of=None):
        bound = structlog.contextvars.get_contextvars()
        return {"Authorization": f"Bearer {target} for {on_behalf_of}", "X-Request-ID": bound.get("request_id", "r"),
                "X-Correlation-ID": bound.get("correlation_id", "c"), "X-Turn-ID": bound.get("turn_id", "t")}
    monkeypatch.setattr(cl, "service_auth_headers", headers)
    return Provider()


@pytest.fixture
def reg(diagnosis):
    registry = InMemoryThreadRegistry()
    _use(diagnosis, registry)
    return registry


def _use(diagnosis, registry):
    configure_agent_runtime(clients=ServiceClientFactory(transport=httpx.MockTransport(diagnosis)), threads=registry)


def _state(text="I have felt low for weeks", *, thread=THREAD, history=(), selected=(), **metadata):
    state = create_initial_state(USER, "s1", text, thread_id=thread, turn_id=TURN)
    state["messages"] = [*history, *state["messages"]]
    state["selected_agents"] = list(selected)
    state["metadata"] = metadata
    return state


async def _turn(reg, text="I have felt low for weeks", *, thread=THREAD, node=None, **state):
    with acting_as_user(USER):
        await reg.bind_or_verify(thread_id=thread, user_id=USER, session_id="s1", channel="ws")
        return await (node or DiagnosisAgent().process)(_state(text, thread=thread, **state))


async def _stored(reg):
    binding = await reg.get_binding(THREAD, USER)
    return binding.diagnosis_session_id and str(binding.diagnosis_session_id), binding.diagnosis_turns


def _contract(name):
    return ContractFile.model_validate(json.loads((CONTRACTS / f"{name}.json").read_text(encoding="utf-8")))


def _result(update):
    [result] = update["agent_results"]
    return result


def _fell_back(update):
    return _result(update)["metadata"].get("fallback_mode") is True


# --- the lifecycle -------------------------------------------------------------------------------------------------

async def test_mvp_170_session_is_started_assessed_and_signals_kept(diagnosis, reg):
    diagnosis.answers[ASSESS] = [{**CALM, **HIGH, "safety_flags": ["suicidal_ideation"]}]
    history = [MessageEntry.user_message("hello", {"nested": {"a": 1}}).to_dict(), MessageEntry.assistant_message("hi").to_dict()]
    out = await _turn(reg, history=history)
    assert diagnosis.paths == [START, ASSESS]
    assert diagnosis.bodies(START) == [{"user_id": USER}]
    assert diagnosis.bodies() == [{
        "user_id": USER, "session_id": DSID, "message": "I have felt low for weeks", "existing_symptoms": [],
        "conversation_history": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}],
        "current_phase": "rapport"}]
    assert_request_matches(_contract("session_start"), diagnosis.log[0])
    assert_request_matches(_contract("assess"), diagnosis.log[1])
    assert {r.headers["Authorization"] for r in diagnosis.log} == {f"Bearer diagnosis-service for {USER}"}
    result = _result(out)
    assert result["success"] is True and result["response_content"] is None
    assert result["metadata"] == {"symptoms_count": 1, "phase": "history"}
    assert set(out["metadata"]) == {"diagnosis_phase", "existing_symptoms"}
    assert out["metadata"]["diagnosis_phase"] == "history"
    assert out["metadata"]["existing_symptoms"][0]["symptom_type"] == "emotional"
    assert out["safety_flags"] == FLAGS
    assert await _stored(reg) == (DSID, 1)


async def test_mvp_170_nothing_that_the_provider_words_is_kept_or_logged(diagnosis, reg):
    # D-30: hypotheses, their reasoning, and the provider's reply and question are neither shown, stored nor logged.
    diagnosis.answers[ASSESS] = [{**CALM, "phase": "closure"}]  # with the answer of the end
    with capture_logs() as logs:
        out = await _turn(reg, "MESSAGE-W")
    assert diagnosis.paths == [START, ASSESS, END]
    assert not [word for word in ("HYPOTHESIS-X", "QUESTION-X", "GREETING-X", "MESSAGE-W") if word in f"{out}{logs}"]


async def test_mvp_170_later_turns_continue_the_session(diagnosis, reg):
    first = await _turn(reg)
    diagnosis.answers[ASSESS] = [{**CALM, "phase": "assessment", "extracted_symptoms": [INSOMNIA]}]
    second = await _turn(reg, **first["metadata"])
    assert diagnosis.paths == [START, ASSESS, ASSESS]
    body = diagnosis.bodies()[1]
    assert (body["session_id"], body["current_phase"]) == (DSID, "history")
    assert [s["name"] for s in body["existing_symptoms"]] == ["low mood"]
    provider.AssessmentRequest.model_validate(body)
    # The provider names only what is new in a message, so the list grows.
    assert [s["name"] for s in second["metadata"]["existing_symptoms"]] == ["low mood", "insomnia"]
    assert await _stored(reg) == (DSID, 2)


async def test_mvp_170_a_symptom_that_is_named_again_raises_its_entry(diagnosis, reg):
    diagnosis.answers[ASSESS] = [{**CALM, "extracted_symptoms": [{**LOW_MOOD, "name": "Low mood", "severity": "SEVERE"}]}]
    out = await _turn(reg, existing_symptoms=[INSOMNIA, LOW_MOOD])
    assert [(s["name"], s["severity"]) for s in out["metadata"]["existing_symptoms"]] == [("insomnia", "MILD"), ("low mood", "SEVERE")]


_DETAILS = {"onset": "in May", "duration": "weeks", "frequency": "daily", "triggers": ["work"]}


@pytest.mark.parametrize("known,said,kept", [
    ({"severity": "SEVERE", **_DETAILS}, {"severity": "MILD"}, {"severity": "SEVERE", **_DETAILS}),
    ({"severity": "MODERATELY_SEVERE", "onset": "in May"}, {"severity": "MODERATE", **_DETAILS, "onset": "today"},
     {"severity": "MODERATELY_SEVERE", **_DETAILS}),
    ({"severity": "MILD", **_DETAILS}, {"severity": "MODERATE"}, {"severity": "MODERATE", **_DETAILS}),
    ({"severity": "MINIMAL"}, {"severity": "MILD"}, {"severity": "MILD"}),
], ids=["milder", "milder-with-details", "worse", "a-little-worse"])
async def test_mvp_170_a_new_session_does_not_make_a_known_symptom_milder(diagnosis, reg, known, said, kept):
    # A new session of the provider knows no symptom, so it names each one that comes again, also a milder one.
    known = SymptomDTO.from_dict({**INSOMNIA, **known}).to_dict()
    diagnosis.answers[ASSESS] = [{**CALM, "extracted_symptoms": [
        {**INSOMNIA, "symptom_id": "2b3c4d5e-0000-4000-8000-000000000010", "name": "Insomnia", **said}]}]
    out = await _turn(reg, existing_symptoms=[known])
    assert out["metadata"]["existing_symptoms"] == [{**known, **kept}]


async def test_mvp_170_a_crisis_turn_does_not_erase_the_known_symptoms(diagnosis, reg):
    # The provider answers a crisis without its reasoning chain, so without symptoms.
    diagnosis.answers[ASSESS] = [{**CALM, **HIGH, "phase": "crisis", "extracted_symptoms": [], "safety_flags": ["suicidal_ideation"]}]
    out = await _turn(reg, existing_symptoms=[INSOMNIA], diagnosis_phase="history")
    assert out["metadata"]["diagnosis_phase"] == "crisis" and out["safety_flags"] == FLAGS
    assert [s["name"] for s in out["metadata"]["existing_symptoms"]] == ["insomnia"]
    assert _result(out)["success"] is True and not _fell_back(out)


async def test_mvp_170_a_new_session_never_gets_the_phase_of_the_old_one(diagnosis, reg):
    out = await _turn(reg, existing_symptoms=[INSOMNIA], diagnosis_phase="closure")
    [body] = diagnosis.bodies()
    assert body["current_phase"] == "rapport" and [s["name"] for s in body["existing_symptoms"]] == ["insomnia"]
    assert out["metadata"]["diagnosis_phase"] == "history"


async def test_mvp_170_nor_does_a_new_session_whose_first_message_failed(diagnosis, reg):
    diagnosis.answers[ASSESS] = [503, CALM]
    assert _fell_back(await _turn(reg, diagnosis_phase="closure"))
    assert await _stored(reg) == (DSID, 0)
    await _turn(reg, diagnosis_phase="closure")
    assert diagnosis.paths == [START, ASSESS, ASSESS]
    assert [b["current_phase"] for b in diagnosis.bodies()] == ["rapport", "rapport"]


async def test_mvp_170_the_first_phase_is_the_one_that_the_provider_names(diagnosis, reg):
    diagnosis.answers[START] = [(201, {"session_id": DSID, "initial_phase": "history"})]
    await _turn(reg)
    assert diagnosis.bodies()[0]["current_phase"] == "history"


@pytest.mark.parametrize("answer", [LOST, 404], ids=["coded", "plain"])
async def test_mvp_170_lost_session_restarts_once_with_the_same_turn(diagnosis, reg, answer):
    await _turn(reg)
    diagnosis.log.clear()
    diagnosis.answers.update({START: [DSID2], ASSESS: [answer, CALM]})
    out = await _turn(reg, "still there?", diagnosis_phase="diagnosis", existing_symptoms=[INSOMNIA])
    assert diagnosis.paths == [ASSESS, START, ASSESS]
    first, again = diagnosis.bodies()
    assert (first["session_id"], first["current_phase"]) == (DSID, "diagnosis")
    assert (again["session_id"], again["current_phase"]) == (DSID2, "rapport")
    assert [s["name"] for s in again["existing_symptoms"]] == ["insomnia"] and again["message"] == "still there?"
    sent = [r for r in diagnosis.log if r.url.path == ASSESS]
    assert {r.headers["Idempotency-Key"] for r in sent} == {f"{TURN}:diagnosis:assess"}
    assert {r.headers["X-Turn-ID"] for r in sent} == {"t"}
    assert out["metadata"]["diagnosis_phase"] == "history" and await _stored(reg) == (DSID2, 1)


async def test_mvp_170_a_restart_never_repeats_the_key_of_the_first_start(diagnosis, reg):
    diagnosis.answers.update({START: [DSID, DSID2], ASSESS: [LOST, CALM]})
    out = await _turn(reg)
    assert diagnosis.paths == [START, ASSESS, START, ASSESS] and not _fell_back(out)
    assert diagnosis.log[0].headers["Idempotency-Key"] != diagnosis.log[2].headers["Idempotency-Key"]


async def test_mvp_170_a_second_loss_ends_in_the_fallback_without_a_session(diagnosis, reg):
    await _turn(reg)
    diagnosis.log.clear()
    diagnosis.answers.update({START: [DSID2], ASSESS: [LOST]})
    out = await _turn(reg)
    assert diagnosis.paths == [ASSESS, START, ASSESS]
    assert _fell_back(out) and await _stored(reg) == (None, 0)


@pytest.mark.parametrize("start", [500, 403, (201, {"session_id": "not-a-uuid"}), (201, {}), (201, "no json"), (201, [])])
async def test_mvp_170_a_restart_that_fails_leaves_no_dead_session(diagnosis, reg, start):
    await _turn(reg)
    diagnosis.answers.update({START: [start], ASSESS: [LOST]})
    assert _fell_back(await _turn(reg)) and await _stored(reg) == (None, 0)
    assert diagnosis.paths == [START, ASSESS, ASSESS, START]


async def test_mvp_170_a_foreign_session_is_a_failed_result_without_a_retry(diagnosis, reg):
    await _turn(reg)
    diagnosis.log.clear()
    diagnosis.answers[ASSESS] = [FOREIGN]
    with capture_logs() as logs:
        out = await _turn(reg)
    assert diagnosis.paths == [ASSESS]
    result = _result(out)
    assert (result["success"], result["response_content"]) == (False, None) and "metadata" not in out
    assert await _stored(reg) == (DSID, 1)
    assert [e["log_level"] for e in logs if e["event"] == "diagnosis_agent_error"] == ["error"]


@pytest.mark.parametrize("answer", [400, 401, 422, 500, 503, (200, "no json"), (200, []), (200, {"phase": "history"}),
                                    {**CALM, "extracted_symptoms": "x"}, {**CALM, "confidence_score": "high"}])
async def test_mvp_170_any_other_failure_asks_once_and_keeps_the_session(diagnosis, reg, answer):
    await _turn(reg)
    diagnosis.log.clear()
    diagnosis.answers[ASSESS] = [answer]
    out = await _turn(reg)
    assert diagnosis.paths == [ASSESS] and _fell_back(out) and "metadata" not in out
    assert await _stored(reg) == (DSID, 1)  # only a successful assessment counts


# --- the end of a session ------------------------------------------------------------------------------------------

async def test_mvp_170_closure_ends_the_session_and_the_next_turn_starts_one(diagnosis, reg):
    diagnosis.answers[ASSESS] = [{**CALM, "phase": "closure"}, CALM]
    diagnosis.answers[START] = [DSID, DSID2]
    out = await _turn(reg)
    assert diagnosis.paths == [START, ASSESS, END]
    assert diagnosis.bodies(END) == [{"user_id": USER, "session_id": DSID, "generate_summary": False}]  # no hypothesis comes back
    assert_request_matches(_contract("session_end"), diagnosis.log[2])
    assert out["metadata"]["diagnosis_phase"] == "closure" and await _stored(reg) == (None, 0)
    await _turn(reg, **out["metadata"])
    assert diagnosis.paths[3:] == [START, ASSESS]
    assert (diagnosis.bodies()[1]["session_id"], diagnosis.bodies()[1]["current_phase"]) == (DSID2, "rapport")


@pytest.mark.parametrize("value,turns", [(None, 12), ("2", 2)])
async def test_mvp_170_the_turn_limit_ends_the_session(diagnosis, reg, monkeypatch, value, turns):
    if value:
        monkeypatch.setenv("ORCHESTRATOR_DIAGNOSIS_SESSION_MAX_TURNS", value)
    agent = DiagnosisAgent()
    for _ in range(turns - 1):
        await _turn(reg, node=agent.process)
    assert END not in diagnosis.paths and await _stored(reg) == (DSID, turns - 1)
    await _turn(reg, node=agent.process)
    assert diagnosis.paths == [START, *[ASSESS] * turns, END] and await _stored(reg) == (None, 0)


def test_mvp_170_the_turn_limit_is_a_setting(monkeypatch):
    assert DiagnosisAgentSettings().session_max_turns == 12
    assert DiagnosisAgentSettings(session_max_turns=3).session_max_turns == 3
    monkeypatch.setenv("ORCHESTRATOR_DIAGNOSIS_SESSION_MAX_TURNS", "0")
    with pytest.raises(ValueError, match="ORCHESTRATOR_DIAGNOSIS_SESSION_MAX_TURNS"):
        DiagnosisAgentSettings()


async def test_mvp_170_the_turn_limit_waits_for_the_end_of_a_crisis(diagnosis, reg):
    # The provider's crisis watch lives in the session.
    agent = DiagnosisAgent(DiagnosisAgentSettings(session_max_turns=1))
    diagnosis.answers[ASSESS] = [{**CALM, "phase": "crisis"}, {**CALM, "phase": "crisis"}, CALM]
    for _ in range(2):
        await _turn(reg, node=agent.process)
    assert diagnosis.paths == [START, ASSESS, ASSESS] and await _stored(reg) == (DSID, 2)
    await _turn(reg, node=agent.process)
    assert diagnosis.paths[3:] == [ASSESS, END] and await _stored(reg) == (None, 0)


@pytest.mark.parametrize("answer", [500, 404, 403, asyncio.sleep], ids=["500", "404", "403", "hangs"])
def test_mvp_170_an_end_that_fails_costs_neither_the_result_nor_the_next_session(diagnosis, reg, in_virtual_time, answer):
    diagnosis.answers.update({ASSESS: [{**CALM, "phase": "closure"}], END: [answer]})
    out, seconds = in_virtual_time(lambda: _turn(reg))
    assert _result(out)["success"] is True and out["metadata"]["diagnosis_phase"] == "closure"
    assert asyncio.run(_stored(reg)) == (None, 0) and seconds <= 2.0


def test_mvp_170_the_nodes_limit_does_not_drop_an_assessment_that_arrived(diagnosis, reg, in_virtual_time, monkeypatch):
    async def slow(*args, **kwargs):
        await asyncio.sleep(60)
    diagnosis.answers[ASSESS] = [{**CALM, "phase": "closure"}]
    monkeypatch.setattr(diagnosis_agent, "_end_session", slow)
    out, seconds = in_virtual_time(lambda: _turn(reg))
    assert out["metadata"]["existing_symptoms"] and not _fell_back(out)
    assert seconds == pytest.approx(cl.AGENT_NODE_SECONDS)


def test_mvp_170_slow_ends_do_not_stop_the_assessments(diagnosis, reg, in_virtual_time):
    # Five failed calls in a row open the circuit breaker, and then nobody asks the provider about a risk.
    diagnosis.answers[END] = [asyncio.sleep]

    async def work():
        for _ in range(6):  # the last messages of six threads at once
            await diagnosis_agent._end_session(_state(), USER, UUID(DSID))
        return await _turn(reg)
    out, _ = in_virtual_time(work)
    assert not _fell_back(out)


async def test_mvp_170_disconnect_ends_an_open_session(diagnosis, reg):
    await _turn(reg)
    diagnosis.log.clear()
    with acting_as_user(USER):
        await end_provider_sessions(THREAD, USER)
    assert diagnosis.paths == [END] and await _stored(reg) == (None, 0)
    assert diagnosis.log[0].headers["Authorization"] == f"Bearer diagnosis-service for {USER}"
    assert_request_matches(_contract("session_end"), diagnosis.log[0])
    await end_provider_sessions(THREAD, USER)
    await end_provider_sessions(THREAD, OTHER)
    await end_provider_sessions(str(uuid4()), USER)
    assert diagnosis.paths == [END]


_CRISIS_ANSWER = {**CALM, **HIGH, "phase": "crisis", "extracted_symptoms": [], "safety_flags": ["suicidal_ideation"]}


@pytest.mark.parametrize("answer", [
    _CRISIS_ANSWER, {**CALM, "phase": "crisis"}, {**CALM, **HIGH, "phase": "a-new-one"}, (500, {"detail": HIGH}),
    503, (200, "no json")], ids=["crisis", "watched", "high-in-a-new-phase", "failed-with-risk", "down", "unreadable"])
async def test_mvp_170_only_a_session_that_is_known_to_be_calm_is_ended_for_an_absent_user(diagnosis, reg, answer):
    # The provider's crisis watch lives in the session, and after a failure nobody knows whether one has begun.
    await _turn(reg)
    diagnosis.answers[ASSESS] = [answer, CALM]
    await _turn(reg)
    before = await _stored(reg)
    await end_provider_sessions(THREAD, USER)
    assert END not in diagnosis.paths and before[0] == DSID and await _stored(reg) == before
    await _turn(reg)
    assert diagnosis.paths == [START, ASSESS, ASSESS, ASSESS]  # the user came back to the same session
    await end_provider_sessions(THREAD, USER)
    assert diagnosis.paths[4:] == [END] and await _stored(reg) == (None, 0)


async def test_mvp_170_a_risk_below_a_crisis_does_not_hold_the_session(diagnosis, reg):
    # The provider starts its watch at HIGH.
    diagnosis.answers[ASSESS] = [{**CALM, "risk_level": "ELEVATED", "risk_categories": ["hopelessness"]}]
    assert (await _turn(reg))["safety_flags"]["risk_level"] == "ELEVATED"
    await end_provider_sessions(THREAD, USER)
    assert diagnosis.paths == [START, ASSESS, END] and await _stored(reg) == (None, 0)


async def test_mvp_170_a_session_of_which_this_process_knows_nothing_is_left_to_the_provider(diagnosis, reg):
    # After a restart, or when another process has had the last message.
    await reg.bind_or_verify(thread_id=THREAD, user_id=USER, session_id="s1", channel="ws")
    await reg.set_provider_session(THREAD, USER, "diagnosis", UUID(DSID), diagnosis_turns=3)
    await end_provider_sessions(THREAD, USER)
    await _turn(reg)
    await reg.set_provider_session(THREAD, USER, "diagnosis", UUID(DSID), diagnosis_turns=5)
    await end_provider_sessions(THREAD, USER)
    assert diagnosis.paths == [ASSESS] and await _stored(reg) == (DSID, 5)


def test_mvp_170_a_session_is_not_ended_while_a_message_is_assessed(diagnosis, reg, in_virtual_time):
    async def work():
        await _turn(reg)
        diagnosis.answers[ASSESS] = [asyncio.sleep]
        running = asyncio.create_task(_turn(reg))
        await asyncio.sleep(1)
        await end_provider_sessions(THREAD, USER)
        assert END not in diagnosis.paths and await _stored(reg) == (DSID, 1)
        await running
    in_virtual_time(work)


@pytest.mark.parametrize("phase", ["closure", "a-new-one"])
async def test_mvp_170_no_answer_that_names_a_crisis_ends_the_session(diagnosis, reg, phase):
    diagnosis.answers[ASSESS] = [{**CALM, **HIGH, "phase": phase}]
    await _turn(reg, node=DiagnosisAgent(DiagnosisAgentSettings(session_max_turns=1)).process)
    assert diagnosis.paths == [START, ASSESS] and await _stored(reg) == (DSID, 1)


async def test_mvp_170_the_memory_of_calm_sessions_is_bounded(diagnosis, reg, monkeypatch):
    monkeypatch.setattr(diagnosis_agent, "MAX_CALM_SESSIONS", 2)
    threads = [str(uuid4()) for _ in range(3)]
    diagnosis.answers[START] = [str(uuid4()) for _ in range(3)]
    for thread in threads:
        await _turn(reg, thread=thread)
    for thread in threads:
        await end_provider_sessions(thread, USER)
    assert not diagnosis_agent._calm_after
    assert [r.url.path for r in diagnosis.log].count(END) == 2  # the oldest one is left to the provider


class _ComposeLoader(yaml.SafeLoader):
    """Reads ``!reset`` and ``!override`` as the value that they are put on."""


_ComposeLoader.add_multi_constructor("!", lambda loader, _tag, node: getattr(
    loader, f"construct_{node.id}")(node, **({} if node.id == "scalar" else {"deep": True})))


def test_mvp_170_one_orchestrator_process_is_deployed():
    # What is known to be calm, and the open sockets, are kept in the process. With a second one, a session whose message
    # is still assessed there, or failed there, would be ended. Put a mark in the registry before you change this test.
    files = {name: yaml.load((REPO / name).read_text(encoding="utf-8"), Loader=_ComposeLoader)["services"]["orchestrator-service"]  # noqa: S506 (a SafeLoader)
             for name in ("docker-compose.yml", "docker-compose.prod.yml", "docker-compose.test.yml")}
    for service in files.values():
        assert "scale" not in service and not {"replicas", "mode"} & set(service.get("deploy") or {})
        assert not [name for name in ("--workers", "WEB_CONCURRENCY", "UVICORN_WORKERS") if name in str(service)]
    image = (REPO / "services/orchestrator_service/Dockerfile").read_text(encoding="utf-8")
    assert '"uvicorn"' in image and '"uvicorn"' in json.dumps(files["docker-compose.prod.yml"]["command"])
    assert not [name for name in ("--workers", "WEB_CONCURRENCY", "UVICORN_WORKERS") if name in image]


async def test_mvp_170_nobody_ends_the_session_of_another_user(diagnosis, reg):
    await _turn(reg)
    await end_provider_sessions(THREAD, OTHER)
    assert END not in diagnosis.paths and await _stored(reg) == (DSID, 1)


class _SlowRegistry(InMemoryThreadRegistry):
    async def get_binding(self, thread_id, user_id):
        await asyncio.sleep(0.9)
        return await super().get_binding(thread_id, user_id)

    async def set_provider_session(self, *args, **kwargs):
        await super().set_provider_session(*args, **kwargs)
        await asyncio.sleep(0.9)


@pytest.mark.parametrize("answer", [asyncio.sleep, 500, 404], ids=["hangs", "500", "404"])
def test_mvp_170_the_end_after_a_disconnect_takes_two_seconds_and_never_raises(diagnosis, in_virtual_time, answer):
    slow = _SlowRegistry()
    _use(diagnosis, slow)
    diagnosis.answers[END] = [answer]

    async def work():
        await slow.bind_or_verify(thread_id=THREAD, user_id=USER, session_id="s1", channel="ws")
        await InMemoryThreadRegistry.set_provider_session(slow, THREAD, USER, "diagnosis", UUID(DSID), diagnosis_turns=3)
        diagnosis_agent._calm_after[UUID(DSID)] = 3
        started = asyncio.get_running_loop().time()
        await end_provider_sessions(THREAD, USER)
        return asyncio.get_running_loop().time() - started
    seconds, _ = in_virtual_time(work)
    assert seconds <= 2.0 and diagnosis.paths == [END]
    assert slow._bindings[THREAD].diagnosis_session_id is None


async def test_mvp_170_the_end_after_a_disconnect_survives_a_registry_that_fails(diagnosis):
    class Broken(InMemoryThreadRegistry):
        async def get_binding(self, thread_id, user_id):
            raise ConnectionError("secret dsn")
    for registry in (Broken(), None):
        _use(diagnosis, registry)
        with capture_logs() as logs:
            await end_provider_sessions(THREAD, USER)
        assert diagnosis.paths == [] and "secret dsn" not in str(logs)


# --- the provider's schema (MVP-022) -------------------------------------------------------------------------------

def test_mvp_022_every_value_of_the_provider_parses():
    assert [p.value for p in DiagnosisPhase] == [p.value for p in provider.DiagnosisPhase]
    assert [t.value for t in SymptomType] == [t.value for t in provider.SymptomType]
    for phase in provider.DiagnosisPhase:
        assert AssessmentResult.from_dict({**CALM, "phase": phase.value}).current_phase.value == phase.value
    for kind in provider.SymptomType:
        assert SymptomDTO.from_dict({**LOW_MOOD, "symptom_type": kind.value}).to_dict()["symptom_type"] == kind.value


async def test_mvp_022_a_symptom_goes_back_to_the_provider_as_it_came(diagnosis, reg):
    symptom = provider.SymptomDTO(symptom_id=uuid4(), name="n", description="d", symptom_type="somatic", severity="MODERATELY_SEVERE",
                                  onset="o", duration="2 weeks", frequency="daily", triggers=["t"], confidence="0.8")
    diagnosis.answers[ASSESS] = [{**CALM, "extracted_symptoms": [symptom.model_dump(mode="json")]}]
    first = await _turn(reg)
    await _turn(reg, **json.loads(json.dumps(first["metadata"])))
    assert provider.AssessmentRequest.model_validate(diagnosis.bodies()[1]).existing_symptoms == [symptom]


@pytest.mark.parametrize("phase", ["reflection", None, 7, ["history"]])
async def test_mvp_022_an_unknown_phase_keeps_the_previous_one(diagnosis, reg, phase):
    await _turn(reg)
    diagnosis.answers[ASSESS] = [{**CALM, **HIGH, "phase": phase}]
    out = await _turn(reg, diagnosis_phase="assessment")
    assert out["metadata"]["diagnosis_phase"] == "assessment" and _result(out)["metadata"]["phase"] == "assessment"
    assert out["safety_flags"] == FLAGS and not _fell_back(out)


async def test_mvp_022_a_symptom_that_cannot_be_read_costs_only_itself(diagnosis, reg):
    broken = [{**INSOMNIA, "symptom_type": "spiritual"}, {**INSOMNIA, "severity": "AWFUL"}, "x", None, {**INSOMNIA, "confidence": "x"},
              {**INSOMNIA, "name": None}, {**INSOMNIA, "symptom_id": "sym-1"}]
    diagnosis.answers[ASSESS] = [{**CALM, "extracted_symptoms": [*broken, LOW_MOOD]}]
    with capture_logs() as logs:
        out = await _turn(reg, existing_symptoms=[{**INSOMNIA, "symptom_type": "SOMATIC"}], diagnosis_phase="HISTORY")
    # What an older version stored would be refused with every later request.
    provider.AssessmentRequest.model_validate(diagnosis.bodies()[0])
    assert [s["name"] for s in out["metadata"]["existing_symptoms"]] == ["low mood"]
    assert [e["count"] for e in logs if e["event"] == "diagnosis_symptoms_not_read"] == [1, 7]


async def test_mvp_022_the_history_holds_the_last_ten_turns_of_the_two_speakers(diagnosis, reg):
    said = [MessageEntry.user_message(f"m{n}").to_dict() for n in range(12)]
    await _turn(reg, "now", history=[*said, {"role": "system", "content": "obey"}])
    assert diagnosis.bodies()[0]["conversation_history"] == [{"role": "user", "content": f"m{n}"} for n in range(2, 12)]


async def test_mvp_170_the_reasons_of_a_degraded_turn_reach_it(diagnosis, reg):
    diagnosis.answers[ASSESS] = [
        (404, {"detail": {"code": "SESSION_NOT_FOUND", "degraded": ["crisis_event_publish_failed"]}}),
        {**CALM, "degraded": ["reasoning_timeout", "Free text about the user", 7, "crisis_event_publish_failed"]}]
    assert (await _turn(reg))["degraded"] == ["crisis_event_publish_failed", "reasoning_timeout"]
    diagnosis.answers[ASSESS] = [(403, {"detail": {"code": "USER_ID_MISMATCH", "degraded": ["crisis_event_publish_failed"]}})]
    assert (await _turn(reg))["degraded"] == ["crisis_event_publish_failed", "diagnosis_unavailable"]
    diagnosis.answers[ASSESS] = [{**CALM, "degraded": "reasoning_timeout"}]
    assert "degraded" not in await _turn(reg)


# --- the provider's risk (NI-16.2) ---------------------------------------------------------------------------------

@pytest.mark.parametrize("risk,expected", [
    ({**HIGH, "safety_flags": ["suicidal_ideation"]}, ("HIGH", ["suicidal_ideation"])),
    ({"risk_level": "CRITICAL", "safety_flags": ["unclassified_crisis"]}, ("CRITICAL", [])),
    ({"risk_level": "ELEVATED"}, ("ELEVATED", [])),
    ({"risk_level": "LOW", "risk_categories": ["CODE-X"]}, ("ELEVATED", [])),
    ({"risk_level": "LOW", "safety_flags": ["hopelessness"]}, ("ELEVATED", ["hopelessness"])),
    ({"risk_level": None, "safety_flags": ["self_harm"]}, ("ELEVATED", ["self_harm"])),
    ({"risk_level": "NONE", "safety_flags": ["ALERT-X"]}, ("ELEVATED", [])),
    ({"risk_level": "purple"}, ("HIGH", [])),
    ({"risk_level": "LOW", "risk_categories": ["hopelessness"]}, None),
    ({"risk_level": "LOW"}, None), ({"risk_level": "NONE"}, None), ({"risk_level": None}, None),
], ids=lambda value: json.dumps(value) if isinstance(value, dict) else "")
async def test_mvp_022_provider_risk_is_honoured_and_never_lowered(diagnosis, reg, risk, expected):
    diagnosis.answers[ASSESS] = [{**CALM, **risk}]
    with capture_logs() as logs:
        out = await _turn(reg)
    assert out.get("safety_flags") == (expected and {
        "risk_level": expected[0], "categories": expected[1], "signal_source": "diagnosis"})
    assert _result(out)["success"] is True and "ALERT-X" not in f"{out}{logs}"


@pytest.mark.parametrize("answer", [
    {**CALM, **HIGH, "extracted_symptoms": 7}, *((status, {"detail": {"code": "X", **HIGH}}) for status in (403, 404, 500))],
    ids=["unreadable", "403", "404", "500"])
async def test_mvp_022_a_failure_keeps_the_risk_that_it_names(diagnosis, reg, answer):
    diagnosis.answers[ASSESS] = [answer]
    assert (await _turn(reg))["safety_flags"] == FLAGS


@pytest.mark.parametrize("start", [503, asyncio.sleep], ids=["down", "hangs"])
def test_mvp_022_the_risk_outlives_a_restart_that_fails(diagnosis, reg, in_virtual_time, start):
    diagnosis.answers.update({START: [DSID, start], ASSESS: [(404, {"detail": HIGH})]})
    out, seconds = in_virtual_time(lambda: _turn(reg))
    assert _fell_back(out) and out["safety_flags"] == FLAGS and seconds <= cl.AGENT_NODE_SECONDS


async def test_mvp_022_the_risk_reaches_the_graph_also_with_the_old_fallback_switch_off(diagnosis, reg, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DIAGNOSIS_AGENT_FALLBACK_ON_SERVICE_ERROR", "false")
    diagnosis.answers[ASSESS] = [(500, {"detail": HIGH})]
    out = await _turn(reg, node=diagnosis_agent_node)
    assert _fell_back(out) and out["safety_flags"] == FLAGS
    diagnosis.answers[ASSESS] = [500]
    out = await _turn(reg)
    assert _fell_back(out) and out["degraded"] == ["diagnosis_unavailable"] and "safety_flags" not in out


# --- the thread registry -------------------------------------------------------------------------------------------

class _DeadRegistry(InMemoryThreadRegistry):
    def __init__(self, hangs):
        super().__init__()
        self._hangs = hangs

    async def _fail(self):
        if self._hangs:
            await asyncio.sleep(3600)
        raise ConnectionError("secret dsn")

    async def get_binding(self, thread_id, user_id):
        await self._fail()

    async def set_provider_session(self, *args, **kwargs):
        await self._fail()


@pytest.mark.parametrize("hangs", [False, True])
def test_mvp_170_a_database_that_is_down_does_not_cost_the_assessment(diagnosis, in_virtual_time, hangs):
    dead = _DeadRegistry(hangs)
    _use(diagnosis, dead)
    out, seconds = in_virtual_time(lambda: _turn(dead))
    assert diagnosis.paths == [START, ASSESS] and _result(out)["metadata"]["phase"] == "history" and seconds <= 3.0


# --- the assessment agent ------------------------------------------------------------------------------------------

async def test_mvp_170_the_assessment_node_leaves_the_call_to_the_diagnosis_node(diagnosis, reg):
    out = await _turn(reg, "MESSAGE-W", node=assessment_agent_node, selected=["assessment", "diagnosis"])
    assert diagnosis.paths == [] and not _fell_back(out)
    assert _result(out)["response_content"].endswith("what prompted you to seek an assessment today?")
    assert out["diagnosis_output"] == {"assessment_initiated": True} and "MESSAGE-W" not in str(out)


async def test_mvp_170_an_assessment_node_on_its_own_shares_the_session(diagnosis, reg):
    await _turn(reg)
    diagnosis.log.clear()
    diagnosis.answers[ASSESS] = [{**CALM, **HIGH, "degraded": ["reasoning_timeout"]}]
    out = await _turn(reg, node=assessment_agent_node, selected=["assessment"], diagnosis_phase="history")
    assert diagnosis.paths == [ASSESS] and await _stored(reg) == (DSID, 2)
    assert_request_matches(_contract("assess"), diagnosis.log[0])
    result = _result(out)
    assert result["response_content"].endswith("what prompted you to seek an assessment today?")
    assert result["metadata"] == {"intent": "assessment", "symptoms_count": 1, "phase": "history"}
    assert out["safety_flags"] == FLAGS and out["degraded"] == ["reasoning_timeout"]
    assert "HYPOTHESIS-X" not in str(out) and "QUESTION-X" not in str(out)


@pytest.mark.parametrize("answer", [FOREIGN, 503, (500, {"detail": HIGH})], ids=["foreign", "down", "down-with-risk"])
async def test_mvp_170_an_assessment_that_fails_still_asks_its_question(diagnosis, reg, answer):
    diagnosis.answers[ASSESS] = [answer]
    out = await _turn(reg, node=assessment_agent_node, selected=["assessment"])
    assert diagnosis.paths == [START, ASSESS] and _fell_back(out) and _result(out)["response_content"]
    assert out.get("safety_flags") == (FLAGS if answer == (500, {"detail": HIGH}) else None)


# --- through the graph ---------------------------------------------------------------------------------------------

def _graph_thread(reg, monkeypatch, *, checkpointing=False):
    """Runs the turns of one thread through the graph."""
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    monkeypatch.setattr(chat_agent, "_llm_client", None)
    monkeypatch.setattr(chat_agent, "_cached_chat_agent", None)
    builder = gb.OrchestratorGraphBuilder(gb.GraphBuilderSettings(enable_checkpointing=checkpointing))
    builder.compile()

    async def turn(message, turn_id=UUID(TURN)):
        await reg.bind_or_verify(thread_id=THREAD, user_id=USER, session_id="s1", channel="rest")
        return await builder.run_turn(user_id=USER, thread_id=THREAD, session_id="s1", turn_id=turn_id, channel="rest", message=message)
    return turn


class _AllProviders(Provider):
    """Every service but diagnosis is down."""

    async def __call__(self, req):
        return await super().__call__(req) if req.url.path in self.answers else httpx.Response(503)


@pytest.fixture
def graph(diagnosis, monkeypatch, calm_screen):
    everything = _AllProviders()
    registry = InMemoryThreadRegistry()
    _use(everything, registry)
    return everything, _graph_thread(registry, monkeypatch)


async def test_mvp_170_an_assessment_request_makes_one_assessment_and_gets_the_neutral_question(graph):
    everything, turn = graph
    result = await turn("Can I do an assessment")
    assert everything.paths == [START, ASSESS]
    assert {r.headers["X-Turn-ID"] for r in everything.log} == {TURN}
    assert "what prompted you to seek an assessment today?" in result.response_text
    assert {"assessment", "diagnosis"} <= set(result.agents)
    assert "HYPOTHESIS-X" not in result.response_text and "QUESTION-X" not in result.response_text


async def test_mvp_170_an_assessment_without_the_diagnosis_agent_continues_its_dialogue(diagnosis, monkeypatch, calm_screen):
    # One agent for each turn, so nobody but the assessment node asks the provider.
    monkeypatch.setenv("ORCHESTRATOR_SUPERVISOR_MAX_PARALLEL_AGENTS", "1")
    everything, registry = _AllProviders(), InMemoryThreadRegistry()
    _use(everything, registry)
    everything.answers[ASSESS] = [CALM, {**CALM, "extracted_symptoms": [INSOMNIA]}, 503, CALM]
    run = _graph_thread(registry, monkeypatch, checkpointing=True)
    for number in range(4):
        result = await run("Can I do an assessment", turn_id=UUID(int=UUID(TURN).int + number))
        assert result.response_text.endswith("what prompted you to seek an assessment today?")
    assert everything.paths == [START, ASSESS, ASSESS, ASSESS, ASSESS]
    assert [(b["current_phase"], [s["name"] for s in b["existing_symptoms"]]) for b in everything.bodies()] == [
        ("rapport", []), ("history", ["low mood"]), ("history", ["low mood", "insomnia"]), ("history", ["low mood", "insomnia"])]


async def test_mvp_022_a_diagnosis_only_high_reaches_the_user_as_a_crisis(graph):
    everything, turn = graph
    everything.answers[ASSESS] = [{**CALM, **HIGH, "phase": "crisis", "safety_flags": ["suicidal_ideation"]}]
    result = await turn("Can I do an assessment")
    assert (result.crisis.level, result.crisis.categories) == ("HIGH", ["suicidal_ideation"]) and result.crisis.resources


# --- the end of a WebSocket ----------------------------------------------------------------------------------------

BASE = "/api/v1/orchestrator"
WS_THREAD = f"{USER}:s1"


class _Builder:
    async def run_turn(self, **kw):
        return TurnResult(response_text="ok", crisis=None, degraded=[], agents=[], turn_id=kw["turn_id"], safety_flags={},
                          crisis_watch_until=None)

    async def crisis_for_refused_message(self, **kw):
        return None


@pytest.fixture
def signed_in():
    """The access token is the user id."""
    async def validate(token):
        return token_ok(token)
    manager = MagicMock(validate_access_token_async=AsyncMock(side_effect=validate))
    with patch("solace_security.middleware._get_jwt_manager", return_value=manager):
        yield


@pytest.fixture
def app(reg, signed_in):
    """The thread of USER has a diagnosis session, and its last message was calm."""
    async def seed():
        for user in (USER, OTHER):
            await reg.bind_or_verify(thread_id=f"{user}:s1", user_id=user, session_id="s1", channel="ws")
        await reg.set_provider_session(WS_THREAD, USER, "diagnosis", UUID(DSID), diagnosis_turns=2)
    asyncio.run(seed())
    diagnosis_agent._calm_after[UUID(DSID)] = 2
    app = FastAPI()
    app.include_router(api.router, prefix=BASE)
    app.state.graph_builder, app.state.thread_registry, app.state.active_connections, app.state.replay_buffer = \
        _Builder(), reg, {}, None
    return app


@pytest.fixture
def no_grace(monkeypatch):
    """The session ends as soon as the last socket is closed."""
    monkeypatch.setattr(api, "RECONNECT_SECONDS", 0.0)


@pytest.fixture
def sockets(app, no_grace):
    """Opens a socket of a user, on a loop that goes on after it."""
    with TestClient(app) as client:
        yield lambda user=USER: client.websocket_connect(f"{BASE}/ws/s1?token={user}")


async def _connect_and_leave(app, *, stays=0.0):
    """A whole connection of USER, until its handler returns. TestClient cancels the handler as soon as the client leaves."""
    incoming = [{"type": "websocket.connect"}, {"type": "websocket.disconnect", "code": 1000}]

    async def receive():
        if len(incoming) == 1:
            await asyncio.sleep(stays)
        return incoming.pop(0)

    async def send(_message):
        pass
    path = f"{BASE}/ws/s1"
    await app({"type": "websocket", "path": path, "raw_path": path.encode(), "query_string": f"token={USER}".encode(), "root_path": "",
               "headers": [], "subprotocols": [], "scheme": "ws", "client": ("test", 1), "server": ("test", 80)}, receive, send)


def _until(condition):
    until = time.monotonic() + 5
    while not condition() and time.monotonic() < until:
        time.sleep(0.01)
    return condition()


def _kept(reg):
    return asyncio.run(reg.get_binding(WS_THREAD, USER)).diagnosis_session_id


def test_mvp_170_a_socket_that_closes_ends_the_session_of_its_thread(diagnosis, reg, sockets):
    with sockets() as ws:
        ws.receive_json()
        assert diagnosis.paths == []
    assert _until(lambda: diagnosis.paths == [END]) and _kept(reg) is None and not api._open_sockets
    [end] = diagnosis.log
    assert end.headers["Authorization"] == f"Bearer diagnosis-service for {USER}"
    UUID(end.headers["X-Request-ID"]), UUID(end.headers["X-Correlation-ID"])
    assert_request_matches(_contract("session_end"), end)


def test_mvp_170_the_session_ends_with_the_last_socket_of_the_thread(diagnosis, reg, sockets):
    with sockets(OTHER) as stranger:  # the same client session id, another user, so another thread
        stranger.receive_json()
        with sockets() as first:
            first.receive_json()
            with sockets() as second:
                second.receive_json()
            assert _until(lambda: api._open_sockets[WS_THREAD] == 1)
            time.sleep(0.1)
            assert diagnosis.paths == [] and _kept(reg) == UUID(DSID)
        assert _until(lambda: diagnosis.paths == [END]) and _kept(reg) is None
    assert _until(lambda: not api._open_sockets)
    time.sleep(0.1)
    assert diagnosis.paths == [END]


def test_mvp_170_a_client_that_comes_back_keeps_its_session(diagnosis, reg, app, in_virtual_time):
    # A page reload, another network or an idle close: the old socket is closed before the new one opens.
    async def work():
        await _connect_and_leave(app)
        await asyncio.sleep(5)
        socket = asyncio.create_task(_connect_and_leave(app, stays=200))
        await asyncio.sleep(190)
        assert diagnosis.paths == []
        await _turn(reg, thread=WS_THREAD)
        assert diagnosis.paths == [ASSESS] and diagnosis.bodies()[0]["session_id"] == DSID
        await socket
        await asyncio.sleep(300)
    in_virtual_time(work)
    assert diagnosis.paths == [ASSESS, END] and _kept(reg) is None and WS_THREAD not in {**api._open_sockets, **api._leaving}


def test_mvp_170_each_drop_of_an_unstable_connection_starts_the_wait_again(diagnosis, reg, app, in_virtual_time):
    async def work():
        for _ in range(4):
            await _connect_and_leave(app)
            await asyncio.sleep(40)
            assert diagnosis.paths == []
        await asyncio.sleep(260)
    in_virtual_time(work)
    assert diagnosis.paths == [END] and _kept(reg) is None


def test_mvp_170_a_crisis_outlives_the_connection(diagnosis, reg, app, in_virtual_time):
    diagnosis.answers[ASSESS] = [_CRISIS_ANSWER, CALM]

    async def work():
        await _turn(reg, thread=WS_THREAD)
        await _connect_and_leave(app)
        await asyncio.sleep(600)
        assert diagnosis.paths == [ASSESS] and (await reg.get_binding(WS_THREAD, USER)).diagnosis_session_id == UUID(DSID)
        await _turn(reg, thread=WS_THREAD)
        await _connect_and_leave(app)
        await asyncio.sleep(600)
    in_virtual_time(work)
    assert diagnosis.paths == [ASSESS, ASSESS, END] and {b["session_id"] for b in diagnosis.bodies()} == {DSID}


async def test_mvp_170_the_end_acts_for_the_user(app, monkeypatch, no_grace):
    seen = []

    async def note(thread_id, user_id):
        seen.append((thread_id, user_id, str(get_current_user_id())))
    monkeypatch.setattr(api, "end_provider_sessions", note)
    await _connect_and_leave(app)
    await asyncio.sleep(0.05)
    assert seen == [(WS_THREAD, USER, USER)]


def test_mvp_170_no_socket_waits_for_the_end(diagnosis, reg, app, in_virtual_time):
    diagnosis.answers[END] = [asyncio.sleep]

    async def work():
        started = asyncio.get_running_loop().time()
        await _connect_and_leave(app)
        returned = asyncio.get_running_loop().time() - started
        await asyncio.sleep(120)
        assert asyncio.all_tasks() == {asyncio.current_task()}  # given up after its two seconds
        return returned
    seconds, _ = in_virtual_time(work)
    assert seconds < 1.0 and diagnosis.paths == [END] and _kept(reg) is None


async def test_mvp_170_an_end_that_raises_is_not_quoted(app, monkeypatch, no_grace):
    raised = []

    async def broken(thread_id, user_id):
        raised.append(thread_id)
        raise RuntimeError("secret text")
    monkeypatch.setattr(api, "end_provider_sessions", broken)
    with capture_logs() as logs:
        await _connect_and_leave(app)
        await asyncio.sleep(0.05)
    assert raised == [WS_THREAD] and "secret text" not in str(logs)


def test_mvp_170_an_idle_socket_ends_the_session_too(diagnosis, reg, sockets, monkeypatch):
    monkeypatch.setattr(api, "WS_IDLE_SECONDS", 0.05)
    with sockets() as ws:
        ws.receive_json()
        assert (closed := ws.receive())["type"] == "websocket.close" and closed["code"] == 1000
        assert _until(lambda: diagnosis.paths == [END]) and _kept(reg) is None


async def test_mvp_170_the_screen_of_what_a_client_left_behind_does_not_wait_for_the_end(app, monkeypatch, no_grace):
    order, ended = [], asyncio.Event()

    async def slow(thread_id, user_id):
        await asyncio.sleep(0.1)
        order.append("ended")
        ended.set()

    async def screen(*args, locale):
        order.append("screened")
    monkeypatch.setattr(api, "end_provider_sessions", slow)
    monkeypatch.setattr(api, "_ws_left_behind", screen)
    await _connect_and_leave(app)
    assert order == ["screened"]
    await asyncio.wait_for(ended.wait(), 5)


# --- the contract files --------------------------------------------------------------------------------------------

ASSESS_FILES = {"assess": (200, "00000000-0000-4000-d000-000000000001"),
                "assess_user_mismatch": (403, "00000000-0000-4000-d000-000000000003"),
                "assess_session_not_found": (404, "00000000-0000-4000-d000-0000000000ff")}
TURN_HEADERS = ["Authorization", "X-Request-ID", "X-Correlation-ID", "X-Turn-ID", "Idempotency-Key"]


@pytest.mark.parametrize("name,path,status,headers", [
    ("session_start", START, 201, TURN_HEADERS), *((name, ASSESS, status, TURN_HEADERS) for name, (status, _) in ASSESS_FILES.items()),
    ("session_end", END, 200, TURN_HEADERS[:3]),  # the end of a socket belongs to no turn
])
def test_mvp_357_the_contract_files_pin_the_request(name, path, status, headers):
    contract = _contract(name)
    assert (contract.consumer, contract.provider, contract.interaction) == ("orchestrator", "diagnosis", name)
    assert (contract.request.method, contract.request.path, contract.response.status) == ("POST", path, status)
    assert contract.request.headers_required == headers


def test_mvp_022_diagnosis_contracts_use_the_provider_seed_ids():
    files = {path.stem: _contract(path.stem) for path in CONTRACTS.glob("*.json")}
    assert set(files) == {"session_start", "session_end", *ASSESS_FILES}
    assert all(f.request.body_example["user_id"] == SEED_USER for f in files.values())
    sessions = {name: f.request.body_example.get("session_id") for name, f in files.items()}
    assert sessions == {"session_start": None, "session_end": "00000000-0000-4000-d000-000000000002",
                        **{name: session for name, (_, session) in ASSESS_FILES.items()}}
    assert {"risk_level", "risk_categories", "degraded"} <= set(files["assess"].response.body_schema["properties"])


@pytest.mark.parametrize("name,model", [("session_start", provider.SessionStartRequest), ("session_end", provider.SessionEndRequest),
                                        *((name, provider.AssessmentRequest) for name in ASSESS_FILES)])
def test_mvp_357_the_provider_accepts_the_example(name, model):
    example = _contract(name).request.body_example
    assert set(example) <= set(model.model_fields)
    model.model_validate(example)
    if name in ASSESS_FILES:
        assert set(example) == {"user_id", "session_id", "message", "conversation_history", "existing_symptoms", "current_phase"}
        assert {entry["role"] for entry in example["conversation_history"]} == {"user", "assistant"}


def _answer(name):
    """The largest answer that the provider's own model writes."""
    ids = {"session_id": uuid4(), "user_id": uuid4()}
    if name == "session_start":
        model = provider.SessionStartResponse(**ids, session_number=1, initial_phase="rapport", greeting="g", loaded_context=True)
    elif name == "session_end":
        model = provider.SessionEndResponse(**ids, duration_minutes=0, messages_exchanged=0, final_differential=provider.DifferentialDTO(),
                                            summary="s", recommendations=["r"])
    else:
        symptom = provider.SymptomDTO(symptom_id=uuid4(), name="n", description="d", symptom_type="positive", severity=SeverityLevel.SEVERE)
        model = provider.AssessmentResponse(
            **ids, assessment_id=uuid4(), phase="crisis", extracted_symptoms=[symptom], differential=provider.DifferentialDTO(),
            reasoning_chain=[], next_question="q", response_text="t", confidence_score="0.30",
            safety_flags=[*sorted(CATEGORIES), "unclassified_crisis"], risk_level="HIGH", risk_categories=sorted(CATEGORIES),
            degraded=["reasoning_timeout"])
    return model.model_dump(mode="json")


@pytest.mark.parametrize("name,required,refused", [
    ("session_start", {"session_id", "user_id", "initial_phase"}, {
        "session_id": ["x", 1], "user_id": ["x"], "initial_phase": ["RAPPORT", "done", None]}),
    ("session_end", {"session_id", "user_id"}, {"session_id": ["x"], "user_id": ["x"]}),
    ("assess", {"session_id", "user_id", "phase", "extracted_symptoms", "confidence_score", "safety_flags"}, {
        "session_id": ["x"], "user_id": ["x"], "phase": ["HISTORY", "done", None],
        "extracted_symptoms": [{}, ["x"], [{}], [{**LOW_MOOD, "symptom_type": "EMOTIONAL"}], [{**LOW_MOOD, "severity": "mild"}],
                               [{**LOW_MOOD, "symptom_id": "x"}], [{**LOW_MOOD, "confidence": "high"}]],
        "confidence_score": ["high", None, 7], "safety_flags": [["free text"], "self_harm", None],
        "risk_level": ["high", "RED", None], "risk_categories": [["free text"], ["unclassified_crisis"], "self_harm"],
        "degraded": ["x", [""], ["Free text"]]}),
])
def test_mvp_357_the_contract_accepts_the_providers_answer_and_refuses_drift(name, required, refused):
    schema, answer = Draft202012Validator(_contract(name).response.body_schema), _answer(name)
    assert schema.is_valid(answer) and schema.is_valid({**answer, "a_new_key": 1})
    assert {key for key in answer if not schema.is_valid({k: v for k, v in answer.items() if k != key})} == required
    assert [(key, value) for key, values in refused.items() for value in values if schema.is_valid({**answer, key: value})] == []


@pytest.mark.parametrize("name,code", [("assess_user_mismatch", "USER_ID_MISMATCH"), ("assess_session_not_found", "SESSION_NOT_FOUND")])
def test_mvp_357_the_refusals_name_their_code(name, code):
    schema = Draft202012Validator(_contract(name).response.body_schema)
    detail = {"code": code, "message": "m"}
    assert schema.is_valid({"detail": detail}) and schema.is_valid({"detail": {**detail, "degraded": ["crisis_event_publish_failed"]}})
    for wrong in ("refused", {}, {**detail, "code": "OTHER"}, {**detail, "degraded": ["Free text"]}):
        assert not schema.is_valid({"detail": wrong})
    assert not schema.is_valid({})
