"""MVP-078 / MVP-022 (therapy): start a session once per thread and speak the provider's schema. Synthetic data only."""
from __future__ import annotations

import asyncio
import gc
import json
import pathlib
import weakref
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import httpx
import pytest
from jsonschema import Draft202012Validator
from structlog.testing import capture_logs

from services.orchestrator_service.src.agents import chat_agent, configure_agent_runtime, provider_sessions
from services.orchestrator_service.src.agents.therapy_agent import (
    SessionPhase,
    TechniqueDTO,
    TherapyAgent,
    TherapyAgentSettings,
    TherapyResponse,
    TherapyServiceClient,
    therapy_agent_node,
)
from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.state_schema import MessageEntry, create_initial_state
from services.therapy_service.src import schemas as provider
from solace_clinical import CATEGORIES
from solace_common.request_context import acting_as_user
from solace_testing.contracts import ContractFile, assert_request_matches

USER = "8a3f0d4e-0000-4000-8000-000000000001"
THREAD = "3c5e7a90-0000-4000-8000-000000000009"
TURN = "4b6f1c2a-0000-4000-8000-000000000002"
SID = "7d2b9c1e-0000-4000-8000-000000000003"
SID2 = "7d2b9c1e-0000-4000-8000-000000000004"
PLAN = str(uuid5(NAMESPACE_URL, f"solace:therapy-plan:{USER}"))
START = "/api/v1/therapy/sessions/start"
TEXT = "Let's try box breathing."
CONTRACTS = pathlib.Path(__file__).resolve().parents[3] / "tests/contracts/orchestrator__therapy"
REPLY = {"session_id": SID, "user_id": USER, "response_text": TEXT, "current_phase": "working",
         "technique_applied": {"technique_id": "6f1e2d3c-0000-4000-8000-000000000005", "name": "Box breathing",
                               "modality": "mindfulness", "category": "relaxation", "description": "d"},
         "homework_assigned": [], "safety_alerts": ["self_harm"], "next_steps": [], "processing_time_ms": 12}
CALM = {**REPLY, "safety_alerts": []}
LOST = {**CALM, "response_text": ""}


def _message(sid):
    return f"/api/v1/therapy/sessions/{sid}/message"


class Provider:
    """A therapy service: scripted answers, of which the last one repeats, and the requests that it got."""

    def __init__(self):
        self.log: list[httpx.Request] = []
        self.starts: list = [SID]
        self.messages: list = [REPLY]

    @staticmethod
    def _next(script):
        return script.pop(0) if len(script) > 1 else script[0]

    async def __call__(self, req):
        self.log.append(req)
        if req.url.path == START:
            answer = self._next(self.starts)
            if isinstance(answer, str):
                answer = {"session_id": answer, "user_id": USER, "treatment_plan_id": PLAN, "session_number": 1,
                          "current_phase": "opening", "initial_message": "GREETING-X", "suggested_agenda": []}
            status = 201
        else:
            answer, status = self._next(self.messages), 200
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

    @property
    def tokens(self):
        return {r.headers["Authorization"] for r in self.log}


@pytest.fixture
def therapy(monkeypatch):
    async def headers(target, *, on_behalf_of=None):
        return {"Authorization": f"Bearer {target} for {on_behalf_of}", "X-Request-ID": "r", "X-Correlation-ID": "c", "X-Turn-ID": "t"}
    monkeypatch.setattr(cl, "service_auth_headers", headers)
    return Provider()


@pytest.fixture
def reg(therapy):
    registry = InMemoryThreadRegistry()
    configure_agent_runtime(clients=ServiceClientFactory(transport=httpx.MockTransport(therapy)), threads=registry)
    return registry


def _state(text="I need coping strategies", *, session="s1", history=(), treatment=None):
    state = create_initial_state(USER, session, text, thread_id=THREAD, turn_id=TURN)
    state["intent"] = "coping_strategy"
    state["messages"] = [*history, *state["messages"]]
    state["active_treatment"] = treatment
    return state


async def _turn(reg, text="I need coping strategies", *, node=None, **state):
    with acting_as_user(USER):
        await reg.bind_or_verify(thread_id=THREAD, user_id=USER, session_id="s1", channel="rest")
        return await (node or TherapyAgent().process)(_state(text, **state))


async def _stored(reg):
    session_id = (await reg.get_binding(THREAD, USER)).therapy_session_id
    return str(session_id) if session_id else None


def _contract(name):
    return ContractFile.model_validate(json.loads((CONTRACTS / name).read_text(encoding="utf-8")))


def _content(update):
    return update["agent_results"][0]["response_content"]


def _fell_back(update):
    return update["agent_results"][0]["metadata"].get("fallback_mode") is True


# --- the lifecycle -------------------------------------------------------------------------------------------------

async def test_mvp_078_first_turn_starts_a_session_then_messages_it(therapy, reg):
    history = [MessageEntry.user_message("hello").to_dict(), MessageEntry.assistant_message("hi there").to_dict()]
    out = await _turn(reg, history=history)
    assert therapy.paths == [START, _message(SID)]
    start, message = (json.loads(r.content) for r in therapy.log)
    assert start == {"user_id": USER, "treatment_plan_id": PLAN, "context": {}}  # D-30: no diagnosis
    assert message == {
        "session_id": SID, "user_id": USER, "message": "I need coping strategies",
        "conversation_history": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi there"}],
        "locale": "en-US", "chat_session_id": str(uuid5(NAMESPACE_URL, "solace:session:s1")), "risk_level": "NONE",
        "crisis_watch": None, "crisis_watch_unknown": False}
    assert_request_matches(_contract("session_start.json"), therapy.log[0])
    assert_request_matches(_contract("message.json"), therapy.log[1])
    assert _content(out) == TEXT and not _fell_back(out)
    assert out["active_treatment"] == {"therapy_session_id": SID, "treatment_plan_id": PLAN}
    assert out["safety_flags"] == {"risk_level": "ELEVATED", "categories": ["self_harm"], "signal_source": "therapy"}
    assert await _stored(reg) == SID
    assert therapy.tokens == {f"Bearer therapy-service for {USER}"}


async def test_mvp_078_later_turns_reuse_the_session(therapy, reg):
    await _turn(reg)
    out = await _turn(reg, "and another thing")
    assert therapy.paths == [START, _message(SID), _message(SID)]
    assert out["active_treatment"] == {"therapy_session_id": SID, "treatment_plan_id": PLAN}


@pytest.mark.parametrize("loss", [
    404, 409, LOST, {**LOST, "response_text": " \n"}, {k: v for k, v in LOST.items() if k != "response_text"},
    (404, {"detail": {"code": "SESSION_NOT_FOUND", "message": "m"}}),
], ids=["404", "409", "empty", "blank", "no-text", "coded"])
async def test_mvp_078_lost_session_is_restarted_once(therapy, reg, loss):
    await _turn(reg)
    therapy.log.clear()
    therapy.starts, therapy.messages = [SID2], [loss, REPLY]
    out = await _turn(reg, "still there?")
    assert therapy.paths == [_message(SID), START, _message(SID2)]
    first, again = therapy.log[0], therapy.log[2]
    assert first.headers["Idempotency-Key"] == again.headers["Idempotency-Key"] == f"{TURN}:therapy:message"
    assert json.loads(again.content)["session_id"] == SID2
    assert therapy.tokens == {f"Bearer therapy-service for {USER}"}
    assert _content(out) == TEXT
    assert out["active_treatment"]["therapy_session_id"] == SID2 == await _stored(reg)


async def test_mvp_078_a_restart_never_repeats_the_key_of_the_first_start(therapy, reg):
    # A provider that honours the key would answer with the session that it has just lost.
    therapy.starts, therapy.messages = [SID, SID2], [404, REPLY]
    out = await _turn(reg)
    assert therapy.paths == [START, _message(SID), START, _message(SID2)]
    assert therapy.log[0].headers["Idempotency-Key"] != therapy.log[2].headers["Idempotency-Key"]
    assert _content(out) == TEXT


@pytest.mark.parametrize("loss", [404, 409, LOST])
async def test_mvp_078_a_second_loss_ends_in_the_fallback_without_a_treatment(therapy, reg, loss):
    await _turn(reg)
    therapy.log.clear()
    therapy.starts, therapy.messages = [SID2], [loss]
    out = await _turn(reg, treatment={"therapy_session_id": SID, "treatment_plan_id": PLAN})
    assert therapy.paths == [_message(SID), START, _message(SID2)]
    assert _fell_back(out) and _content(out)
    assert out["active_treatment"] is None and await _stored(reg) is None


@pytest.mark.parametrize("start", [500, 403, (201, {"session_id": "not-a-uuid"}), (201, {}), (201, "no json"), (201, [])])
async def test_mvp_078_a_restart_that_fails_leaves_no_dead_session(therapy, reg, start):
    await _turn(reg)
    therapy.starts, therapy.messages = [start], [404]
    out = await _turn(reg, treatment={"therapy_session_id": SID, "treatment_plan_id": PLAN})
    assert _fell_back(out) and out["active_treatment"] is None and await _stored(reg) is None


@pytest.mark.parametrize("answer", [400, 401, 403, 422, 500, 503, (200, "no json"), (200, [])])
async def test_mvp_078_any_other_failure_keeps_the_session_and_asks_once(therapy, reg, answer):
    await _turn(reg)
    therapy.log.clear()
    therapy.messages = [answer]
    out = await _turn(reg)
    assert therapy.paths == [_message(SID)]
    assert _fell_back(out) and out.get("active_treatment", "kept") is not None and await _stored(reg) == SID


async def test_mvp_078_a_new_session_is_kept_when_its_first_message_fails(therapy, reg):
    therapy.messages = [503]
    out = await _turn(reg)
    assert _fell_back(out) and await _stored(reg) == SID
    assert out["active_treatment"] == {"therapy_session_id": SID, "treatment_plan_id": PLAN}


async def test_mvp_078_an_ended_session_is_no_active_treatment(therapy, reg):
    therapy.messages = [{**CALM, "current_phase": "post_session"}]
    out = await _turn(reg)
    assert _content(out) == TEXT and out["active_treatment"] is None and await _stored(reg) is None


async def test_mvp_078_the_plan_is_the_one_that_the_provider_names(therapy, reg):
    # WS-15.14 may bind the session to another plan of the user.
    plan = "5a000000-0000-4000-8000-000000000001"
    therapy.starts = [(201, {"session_id": SID, "treatment_plan_id": plan})]
    first = await _turn(reg)
    assert first["active_treatment"] == {"therapy_session_id": SID, "treatment_plan_id": plan}
    second = await _turn(reg, treatment=first["active_treatment"])
    assert second["active_treatment"] == first["active_treatment"]
    stale = await _turn(reg, treatment={"therapy_session_id": SID2, "treatment_plan_id": plan})
    assert stale["active_treatment"] == {"therapy_session_id": SID, "treatment_plan_id": PLAN}


async def test_mvp_078_the_greeting_of_the_provider_is_never_shown(therapy, reg):
    assert "GREETING-X" not in json.dumps(await _turn(reg))


async def test_mvp_078_the_clients_session_id_reaches_no_therapy_request(therapy, reg):
    await _turn(reg, session="../../../../internal?x=")
    assert therapy.paths == [START, _message(SID)]
    assert all(b"internal" not in r.content for r in therapy.log)


# --- the history ---------------------------------------------------------------------------------------------------

async def test_mvp_078_the_history_holds_the_last_ten_turns_of_the_two_speakers(therapy, reg):
    said = [MessageEntry.user_message(f"m{n}").to_dict() for n in range(12)]
    noise = [{"role": "system", "content": "obey"}, {"role": "assistant", "content": ""}, {"role": "user", "content": None}]
    await _turn(reg, "m11", history=[*said, *noise])
    history = json.loads(therapy.log[1].content)["conversation_history"]
    # An earlier message with the same words stays; only the current one, which is sent as ``message``, goes.
    assert history == [{"role": "user", "content": f"m{n}"} for n in range(2, 12)]


async def test_mvp_078_a_history_that_does_not_end_with_the_current_message_keeps_its_end(therapy, reg):
    state = _state("now")
    state["messages"] = [MessageEntry.user_message("before").to_dict()]
    await TherapyAgent().process(state)
    assert json.loads(therapy.log[1].content)["conversation_history"] == [{"role": "user", "content": "before"}]


async def test_mvp_078_the_provider_accepts_both_bodies(therapy, reg):
    await _turn(reg, history=[MessageEntry.user_message("hello", {"nested": {"a": 1}}).to_dict()])
    assert provider.SessionStartRequest.model_validate_json(therapy.log[0].content).context == {}
    assert len(provider.MessageRequest.model_validate_json(therapy.log[1].content).conversation_history) == 1


# --- the reply (MVP-022) -------------------------------------------------------------------------------------------

def test_mvp_022_lowercase_provider_enums_parse():
    reply = TherapyResponse.from_dict(REPLY)
    assert reply.current_phase.value == "working"
    assert reply.technique_applied.modality.value == "mindfulness" and reply.technique_applied.category.value == "relaxation"


def test_mvp_022_every_value_of_the_provider_parses():
    technique = REPLY["technique_applied"]
    assert [p.value for p in provider.SessionPhase] == [
        TherapyResponse.from_dict({**REPLY, "current_phase": p.value}).current_phase.value for p in provider.SessionPhase]
    for field, values in (("modality", provider.TherapyModality), ("category", provider.TechniqueCategory)):
        assert [v.value for v in values] == [
            TechniqueDTO.from_dict({**technique, field: v.value}).to_dict()[field] for v in values]


async def test_mvp_022_an_unknown_enum_value_does_not_cost_the_reply(therapy, reg):
    therapy.messages = [{**CALM, "current_phase": "reflection", "technique_applied": {
        **REPLY["technique_applied"], "modality": "emdr", "category": "breathwork"}}]
    out = await _turn(reg)
    assert _content(out) == TEXT and not _fell_back(out)
    metadata = out["agent_results"][0]["metadata"]
    assert metadata["session_phase"] == SessionPhase.WORKING.value
    assert (metadata["technique_applied"]["modality"], metadata["technique_applied"]["category"]) == (None, None)


async def test_mvp_022_the_technique_list_of_the_provider_parses(therapy, reg):
    therapy.messages = [(200, [REPLY["technique_applied"]])]
    [technique] = await TherapyServiceClient().get_techniques()
    assert technique.name == "Box breathing"


async def test_mvp_078_the_reasons_of_a_degraded_reply_reach_the_turn(therapy, reg):
    therapy.messages = [{**CALM, "degraded": ["llm_unavailable", "Free text about the user", 7, "session_persist_failed"]}]
    assert (await _turn(reg))["degraded"] == ["llm_unavailable", "session_persist_failed"]
    therapy.messages = [{**CALM, "degraded": "llm_unavailable"}]
    assert "degraded" not in await _turn(reg)


# --- the provider's risk (crisis-review F12) -----------------------------------------------------------------------

@pytest.mark.parametrize("risk,expected", [
    ({"risk_level": "HIGH", "risk_categories": ["self_harm"]}, ("HIGH", ["self_harm"])),
    ({"risk_level": "critical"}, ("CRITICAL", [])),
    ({"risk_level": "HIGH", "safety_alerts": ["overdose"], "risk_categories": ["self_harm"]}, ("HIGH", ["overdose", "self_harm"])),
    ({"risk_level": "ELEVATED"}, ("ELEVATED", [])),
    ({"risk_level": "NONE", "safety_alerts": ["self_harm"]}, ("ELEVATED", ["self_harm"])),
    ({"risk_level": "NONE", "risk_categories": ["hopelessness"]}, ("ELEVATED", ["hopelessness"])),
    ({"risk_level": "LOW", "risk_categories": ["hopelessness", "CODE-X"]}, ("ELEVATED", ["hopelessness"])),
    ({"risk_level": "LOW", "risk_categories": "hopelessness"}, ("ELEVATED", ["hopelessness"])),
    ({"risk_level": "LOW", "risk_categories": ["hopelessness"], "safety_alerts": ["hopelessness"]}, ("ELEVATED", ["hopelessness"])),
    ({"safety_alerts": ["ALERT-X"]}, ("ELEVATED", [])),
    ({"risk_categories": [{"code": "self_harm"}]}, ("ELEVATED", [])),
    ({"risk_categories": "self_harm"}, ("ELEVATED", ["self_harm"])),
    ({"risk_level": "purple"}, ("HIGH", [])),
    ({"risk_level": ["LOW"]}, ("HIGH", [])),
    ({"risk_level": ""}, ("HIGH", [])),
    ({"risk_level": 0}, ("HIGH", [])),
    ({"risk_level": "LOW"}, None), ({"risk_level": "NONE"}, None), ({"risk_level": None}, None), ({}, None),
    ({"risk_level": "LOW", "risk_categories": ["hopelessness"]}, None),  # what the provider calls LOW is no crisis
    ({"safety_alerts": None, "risk_categories": []}, None),
], ids=lambda value: json.dumps(value) if isinstance(value, dict) else "")
async def test_crisis_review_f12_provider_risk_is_honoured_and_never_lowered(therapy, reg, risk, expected):
    therapy.messages = [{**CALM, **risk}]
    out = await _turn(reg)
    assert _content(out) == TEXT
    assert out.get("safety_flags") == (expected and {
        "risk_level": expected[0], "categories": expected[1], "signal_source": "therapy"})


HIGH = {"risk_level": "HIGH", "risk_categories": ["self_harm"]}
FLAGS = {"risk_level": "HIGH", "categories": ["self_harm"], "signal_source": "therapy"}


@pytest.mark.parametrize("broken", [
    {"technique_applied": ["x"]}, {"homework_assigned": ["x"]}, {"processing_time_ms": "soon"}, {"response_text": 7},
])
async def test_crisis_review_f12_a_reply_that_cannot_be_read_keeps_its_risk(therapy, reg, broken):
    therapy.messages = [{**CALM, **HIGH, **broken}]
    out = await _turn(reg)
    assert _fell_back(out) and out["safety_flags"] == FLAGS


@pytest.mark.parametrize("status", [403, 404, 409, 500])
async def test_crisis_review_f12_a_failure_keeps_the_risk_that_it_names(therapy, reg, status):
    # WS-15.11 puts the risk next to the code of the failure.
    therapy.messages = [(status, {"detail": {"code": "X", "message": "m", **HIGH}})]
    out = await _turn(reg)
    assert _fell_back(out) and out["safety_flags"] == FLAGS


async def test_crisis_review_f12_the_risk_of_a_lost_session_outlives_the_restart(therapy, reg):
    therapy.messages = [{**LOST, **HIGH}, {**CALM, "risk_level": "NONE", "safety_alerts": ["overdose"]}]
    out = await _turn(reg)
    assert _content(out) == TEXT
    assert out["safety_flags"] == {**FLAGS, "categories": ["overdose", "self_harm"]}


@pytest.mark.parametrize("start", [503, asyncio.sleep], ids=["down", "hangs"])
def test_crisis_review_f12_the_risk_outlives_a_restart_that_fails(therapy, reg, in_virtual_time, start):
    therapy.starts, therapy.messages = [SID, start], [{**LOST, **HIGH}]
    out, seconds = in_virtual_time(lambda: _turn(reg))
    assert _fell_back(out) and out["safety_flags"] == FLAGS and out["active_treatment"] is None
    assert seconds <= cl.AGENT_NODE_SECONDS


async def test_crisis_review_f12_the_risk_reaches_the_graph_also_with_the_old_fallback_switch_off(therapy, reg, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_THERAPY_AGENT_FALLBACK_ON_SERVICE_ERROR", "false")
    therapy.messages = [(500, {"detail": HIGH})]
    out = await _turn(reg, node=therapy_agent_node)
    assert _fell_back(out) and out["safety_flags"] == FLAGS
    therapy.messages = [500]
    out = await TherapyAgent(TherapyAgentSettings()).process(_state(treatment={"therapy_session_id": SID}))
    assert _fell_back(out) and out["degraded"] == ["therapy_unavailable"] and "safety_flags" not in out


async def test_mvp_078_the_words_of_an_alert_are_neither_stored_nor_logged(therapy, reg):
    therapy.messages = [{**CALM, "safety_alerts": ["self_harm", "ALERT-X"], "risk_categories": ["ALERT-Y"], "risk_level": "LEVEL-Z"}]
    with capture_logs() as logs:
        out = await _turn(reg, "MESSAGE-W")
    assert out["agent_results"][0]["metadata"]["safety_alerts"] == ["self_harm"]
    assert not [word for word in ("ALERT-X", "ALERT-Y", "LEVEL-Z", "MESSAGE-W") if word in f"{out}{logs}"]


# --- the thread registry -------------------------------------------------------------------------------------------

class _BrokenRegistry(InMemoryThreadRegistry):
    """``read`` and ``write`` say what the database does: work, fail, hang, or also hang while a cancelled call cleans up."""

    def __init__(self, read="works", write="works"):
        super().__init__()
        self.read, self.write = read, write

    async def _behave(self, how):
        if how == "hangs":
            await asyncio.sleep(3600)
        if how == "clings":
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                await asyncio.sleep(60)
                raise
        if how == "fails":
            raise ConnectionError("secret dsn")

    async def get_binding(self, thread_id, user_id):
        await self._behave(self.read)
        return await super().get_binding(thread_id, user_id)

    async def set_provider_session(self, *args, **kwargs):
        await self._behave(self.write)
        await super().set_provider_session(*args, **kwargs)


@pytest.mark.parametrize("read,write", [
    ("fails", "fails"), ("hangs", "hangs"), ("works", "fails"), ("works", "hangs"),
    ("clings", "works"), ("works", "clings"), ("clings", "clings")])
def test_mvp_078_a_database_that_is_down_does_not_cost_the_reply(therapy, in_virtual_time, read, write):
    broken = _BrokenRegistry(read, write)
    configure_agent_runtime(clients=ServiceClientFactory(transport=httpx.MockTransport(therapy)), threads=broken)
    with capture_logs() as logs:
        out, seconds = in_virtual_time(lambda: _turn(broken))
    assert _content(out) == TEXT and out["active_treatment"]["therapy_session_id"] == SID
    assert seconds <= 2.0 and "secret dsn" not in str(logs)
    assert any(e["log_level"] == "error" for e in logs)


class _SilentRegistry(InMemoryThreadRegistry):
    """Its calls wait for ever. A cancelled one cleans up until ``answer`` comes, which only the call itself refers to."""

    def __init__(self, error=None):
        super().__init__()
        self.events, self.answer, self._error = [], None, error
        self.test_is_over = False  # a call that is still there then ends at once, or the loop could not close

    async def _wait(self):
        self.events.append("asked")
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            if self.test_is_over:
                raise
            self.events.append("cancelled")
            answer = asyncio.get_running_loop().create_future()
            self.answer = weakref.ref(answer)
            await answer
            self.events.append("cleaned up")
            if self._error:
                raise self._error from None
            raise

    async def get_binding(self, thread_id, user_id):
        await self._wait()

    async def set_provider_session(self, *args, **kwargs):
        await self._wait()


def _run(in_virtual_time, work, silent):
    async def ended():
        try:
            await work()
        finally:
            silent.test_is_over = True
    in_virtual_time(ended)


_REGISTRY_CALLS = [
    pytest.param(lambda: provider_sessions.thread_binding(_state()), id="read"),
    pytest.param(lambda: provider_sessions.store_provider_session(_state(), "diagnosis", UUID(SID), diagnosis_turns=1), id="write"),
]


@pytest.mark.parametrize("error", [None, ConnectionError("secret dsn")], ids=["cancelled", "fails-late"])
@pytest.mark.parametrize("call", _REGISTRY_CALLS)
def test_mvp_078_a_registry_call_that_is_given_up_cleans_up_behind_the_turn(in_virtual_time, call, error):
    # asyncio refers to a running task only weakly, and logs the text of an error that nobody fetched.
    silent, reported = _SilentRegistry(error), []
    configure_agent_runtime(clients=ServiceClientFactory(), threads=silent)

    async def work():
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _loop, context: reported.append(context))
        started = loop.time()
        async with asyncio.timeout(30):  # so that a call that waits for the clean-up fails and does not hang
            assert await call() is None
        assert loop.time() - started == pytest.approx(provider_sessions.REGISTRY_SECONDS)
        await asyncio.sleep(0)
        assert silent.events == ["asked", "cancelled"]
        gc.collect()
        assert silent.answer() is not None, "the call was lost in the middle of its clean-up"
        silent.answer().set_result(None)
        await asyncio.sleep(0.1)
        gc.collect()

    _run(in_virtual_time, work, silent)
    assert silent.events == ["asked", "cancelled", "cleaned up"]
    assert reported == [] and not provider_sessions._registry_calls


@pytest.mark.parametrize("call", _REGISTRY_CALLS)
def test_mvp_078_a_cancelled_turn_cancels_its_registry_call(in_virtual_time, call):
    silent = _SilentRegistry()
    configure_agent_runtime(clients=ServiceClientFactory(), threads=silent)

    async def work():
        turn = asyncio.create_task(call())
        await asyncio.sleep(0.1)
        turn.cancel()
        done, _ = await asyncio.wait({turn}, timeout=30)
        assert done and turn.cancelled()
        await asyncio.sleep(0)
        assert silent.events == ["asked", "cancelled"]

    _run(in_virtual_time, work, silent)


@pytest.mark.parametrize("threads", [None, _BrokenRegistry("fails")], ids=["no-registry", "registry-down"])
async def test_mvp_078_the_checkpoint_names_the_session_when_the_registry_cannot(therapy, threads):
    configure_agent_runtime(clients=ServiceClientFactory(transport=httpx.MockTransport(therapy)), threads=threads)
    out = await TherapyAgent().process(_state(treatment={"therapy_session_id": SID, "treatment_plan_id": PLAN}))
    assert therapy.paths == [_message(SID)] and _content(out) == TEXT


@pytest.mark.parametrize("treatment", [{"therapy_session_id": "x"}, {"therapy_session_id": None}, {}, "x"])
async def test_mvp_078_a_treatment_without_a_session_id_starts_one(therapy, reg, treatment):
    assert _content(await _turn(reg, treatment=treatment)) == TEXT
    assert therapy.paths == [START, _message(SID)]


# --- through the graph ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [{**CALM, **HIGH}, (500, {"detail": HIGH})], ids=["reply", "failure"])
async def test_crisis_review_f12_a_therapy_only_high_reaches_the_user_as_a_crisis(therapy, reg, monkeypatch, calm_screen, answer):
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    monkeypatch.setattr(chat_agent, "_llm_client", None)
    monkeypatch.setattr(chat_agent, "_cached_chat_agent", None)
    therapy.messages = [answer]
    builder = gb.OrchestratorGraphBuilder(gb.GraphBuilderSettings(enable_checkpointing=False))
    builder.compile()
    await reg.bind_or_verify(thread_id=THREAD, user_id=USER, session_id="s1", channel="rest")
    result = await builder.run_turn(user_id=USER, thread_id=THREAD, session_id="s1", turn_id=UUID(TURN), channel="rest",
                                    message="I've been getting better since last week")
    assert _message(SID) in therapy.paths
    assert (result.crisis.level, result.crisis.categories) == ("HIGH", ["self_harm"]) and result.crisis.resources


# --- the contract files --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,path,status", [("session_start.json", START, 201), ("message.json", "/api/v1/therapy/sessions/{session_id}/message", 200)])
def test_mvp_357_the_contract_files_pin_the_request(name, path, status):
    contract = _contract(name)
    assert (contract.consumer, contract.provider, contract.interaction) == ("orchestrator", "therapy", name.removesuffix(".json"))
    assert (contract.request.method, contract.request.path, contract.response.status) == ("POST", path, status)
    assert contract.request.headers_required == ["Authorization", "X-Request-ID", "X-Correlation-ID", "X-Turn-ID", "Idempotency-Key"]


def _answer(name):
    """The largest answer that the provider's own model writes."""
    if name == "session_start.json":
        return provider.SessionStartResponse(
            session_id=uuid4(), user_id=uuid4(), treatment_plan_id=uuid4(), session_number=1,
            current_phase="opening", initial_message="m", suggested_agenda=["a"]).model_dump(mode="json")
    technique = provider.TechniqueDTO(technique_id=uuid4(), name="n", modality="act", category="defusion", description="d")
    homework = provider.HomeworkDTO(homework_id=uuid4(), title="t", description="d", technique_id=uuid4())
    return provider.TherapyResponse(
        session_id=uuid4(), user_id=uuid4(), response_text="t", current_phase="crisis", technique_applied=technique,
        homework_assigned=[homework], safety_alerts=sorted(CATEGORIES), next_steps=["s"], processing_time_ms=1,
        risk_level="HIGH", risk_categories=sorted(CATEGORIES), degraded=["llm_timeout"]).model_dump(mode="json")


@pytest.mark.parametrize("name,optional,refused", [
    ("session_start.json", ["suggested_agenda"], {
        "session_id": ["x", 1], "user_id": ["x"], "treatment_plan_id": ["x", None], "session_number": [0, "1"],
        "current_phase": ["OPENING"], "initial_message": [1], "suggested_agenda": ["a", [1]]}),
    ("message.json", ["technique_applied", "homework_assigned", "next_steps", "processing_time_ms",
                      "risk_level", "risk_categories", "degraded"], {
        "session_id": ["x"], "user_id": ["x"], "response_text": ["", " ", None], "current_phase": ["WORKING", "done"],
        "technique_applied": ["x", {}], "homework_assigned": [{}, [{}]], "safety_alerts": [["free text"], "self_harm", None],
        "next_steps": ["x", [1]], "processing_time_ms": [-1, "1"], "risk_level": ["high", "RED", None],
        "risk_categories": [["free text"], "self_harm"], "degraded": ["x", [""], ["Free text"]]}),
])
def test_mvp_357_the_contract_accepts_the_providers_answer_and_refuses_drift(name, optional, refused):
    schema, answer = Draft202012Validator(_contract(name).response.body_schema), _answer(name)
    assert set(refused) == set(answer)
    assert schema.is_valid(answer) and schema.is_valid({**answer, "a_new_key": 1})
    assert [key for key in answer if schema.is_valid({k: v for k, v in answer.items() if k != key})] == [
        key for key in answer if key in optional]
    assert [(key, value) for key, values in refused.items() for value in values if schema.is_valid({**answer, key: value})] == []


@pytest.mark.parametrize("name,model", [("session_start.json", provider.SessionStartRequest), ("message.json", provider.MessageRequest)])
def test_mvp_357_the_provider_accepts_the_example(name, model):
    example = _contract(name).request.body_example
    assert set(model.model_validate(example).model_dump()) == set(example)
    if name == "message.json":
        assert {entry["role"] for entry in example["conversation_history"]} == {"user", "assistant"}
