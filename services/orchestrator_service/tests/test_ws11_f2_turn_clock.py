"""WS-11.F2: the time limits of a turn count from the arrival of its message, not from the end of the thread check."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI

from services.orchestrator_service.src import api
from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.graph_builder import (
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnResult,
    TurnSettings,
)
from services.orchestrator_service.src.response.safety_copy import SAFE_FALLBACK_TEXT
from services.orchestrator_service.tests.conftest import token_ok
from solace_clinical import ScreenResult
from solace_common.enums import CrisisLevel
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

USER = "8a3f0d4e-0000-4000-8000-000000000001"
TURN = UUID("4b6f1c2a-0000-4000-8000-000000000002")
THREAD = "11111111-0000-4000-8000-000000000001"
BASE = "/api/v1/orchestrator"
CALM, CRISIS = "hello there friend", "synthetic marker of a crisis"
HIGH, ELEVATED = "synthetic marker of a high risk", "synthetic marker of some risk"
LEVELS = {CRISIS: CrisisLevel.CRITICAL, HIGH: CrisisLevel.HIGH, ELEVATED: CrisisLevel.ELEVATED}
BUDGET, TURN_SECONDS, CHECK_SECONDS = 2.8, 20.0, 2.0

pytestmark = pytest.mark.timeout(30, func_only=True)


@pytest.fixture(autouse=True)
def marked_screen(monkeypatch):
    """A text without one of the markers is calm. The lexicon is not loaded: these tests are about time."""
    def screen(text):
        level = next((level for marker, level in LEVELS.items() if marker in text), CrisisLevel.NONE)
        return ScreenResult(level=level, categories=frozenset(), rule_ids=(), negated_rule_ids=(), lexicon_version="test")
    for module in (api, cs, gb):
        monkeypatch.setattr(module, "screen_local", screen)
    monkeypatch.setattr(gb, "warm_up", lambda: None)


class Plane:
    """The event plane. A publish takes ``seconds``. ``begun`` has the time at which each one began."""

    def __init__(self, seconds=0.0):
        self.events, self.begun, self.seconds, self.first = [], [], seconds, asyncio.Event()

    async def publish(self, event, *, conn=None):
        self.begun.append(asyncio.get_running_loop().time())
        self.first.set()
        await asyncio.sleep(self.seconds)
        self.events.append(event)
        return event.metadata.event_id


class Safety:
    """
    The safety service. A check takes ``seconds``, and finds ``level`` in every message or only in the one ``only``.

    ``found`` has the messages in which it finds ``level`` after a time of their own.
    """

    def __init__(self, level="NONE", seconds=0.0, only=None, found=None):
        self.level, self.seconds, self.only, self.found = level, seconds, only, found or {}

    async def check(self, **kw):
        await asyncio.sleep(self.found.get(kw["content"], self.seconds))
        only = self.found or ((kw["content"],) if self.only is None else (self.only,))
        level = self.level if kw["content"] in only else "NONE"
        return cs.RemoteCheck(status="ok", level=level, categories=frozenset(), risk_score=0.1, detection_layer=2,
                              requires_escalation=False)

    async def aclose(self):
        pass


def _builder(monkeypatch, plane=None, safety=None, budget=BUDGET, graph=None, reached=None):
    """The real turn, on a graph that never ends, or that ends after ``graph`` seconds with the state ``reached``."""
    b = OrchestratorGraphBuilder(
        GraphBuilderSettings(enable_checkpointing=False), event_plane=plane or Plane(), safety_client=safety or Safety(),
        turn_settings=TurnSettings(_env_file=None, turn_timeout_seconds=TURN_SECONDS,
                                   safety_check_timeout_seconds=CHECK_SECONDS, crisis_response_budget_seconds=budget))
    b.compile()

    async def run(*args, **kw):
        await (asyncio.Event().wait() if graph is None else asyncio.sleep(graph))
        return reached or {}
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", run)
    return b


def _turn(builder, text, *, late=None):
    """One turn; ``late`` is how long ago its message came in, None for a caller that does not say."""
    async def work():
        more = {} if late is None else {"received_at": asyncio.get_running_loop().time() - late}
        return await builder.run_turn(user_id=USER, thread_id="t-1", session_id="s-1", message=text, turn_id=TURN,
                                      channel="rest", **more)
    return work


# --- run_turn -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "limit"), [(CRISIS, BUDGET), (CALM, TURN_SECONDS)], ids=["crisis", "calm"])
@pytest.mark.parametrize("late", [None, 0.0, 0.15, 1.5])
def test_ws11_f2_a_turn_ends_its_limit_after_the_message_came_in(monkeypatch, in_virtual_time, text, limit, late):
    result, seconds = in_virtual_time(_turn(_builder(monkeypatch), text, late=late))
    assert seconds == pytest.approx(limit - (late or 0.0), abs=0.01) and "turn_timeout" in result.degraded
    assert (result.crisis is not None) is (text is CRISIS)


@pytest.mark.parametrize("late", [2.8, 10.0, 300.0])
def test_ws11_f2_a_late_crisis_turn_still_pages_and_waits_a_moment_for_it(monkeypatch, in_virtual_time, late):
    plane = Plane(seconds=0.2)
    result, seconds = in_virtual_time(_turn(_builder(monkeypatch, plane), CRISIS, late=late))
    assert len(plane.events) == 1 and not any(code.startswith("crisis_alert") for code in result.degraded)
    assert result.crisis.level == "CRITICAL" and result.crisis.resources and seconds < 1.0


URGENT = pytest.mark.parametrize("text", [CRISIS, HIGH], ids=["critical", "high"])


@URGENT
def test_ws11_f2_a_late_crisis_turn_does_not_wait_for_the_safety_service(monkeypatch, in_virtual_time, text):
    """The message says it already."""
    plane = Plane()
    result, seconds = in_virtual_time(_turn(_builder(monkeypatch, plane, Safety(seconds=60)), text, late=10.0))
    assert result.crisis.level == LEVELS[text] and len(plane.events) == 1 and seconds <= 1.0


@URGENT
@pytest.mark.parametrize("late", [0.0, 0.15, 0.3, 0.6, 0.8, 1.0, 1.8, 2.0])
def test_ws11_f2_a_crisis_turn_with_budget_left_ends_within_it_also_when_the_safety_service_hangs(
        monkeypatch, in_virtual_time, late, text):
    """The moment for page and graph is part of the budget, not added to it."""
    plane = Plane(seconds=0.2)
    result, seconds = in_virtual_time(_turn(_builder(monkeypatch, plane, Safety(seconds=60)), text, late=late))
    assert result.crisis.level == LEVELS[text] and len(plane.events) == 1
    assert "crisis_alert_publish_pending" not in result.degraded and late + seconds <= BUDGET + 0.001


@pytest.mark.parametrize("late", [0.0, 0.6, 0.8])
def test_ws11_f2_a_late_high_message_still_hears_from_the_safety_service(monkeypatch, in_virtual_time, late):
    """That service may know that it is worse."""
    safety = Safety("CRITICAL", seconds=1.4)
    result, _ = in_virtual_time(_turn(_builder(monkeypatch, safety=safety), HIGH, late=late))
    assert result.crisis.level == "CRITICAL"


@pytest.mark.parametrize("late", [2.0, 19.0, 300.0])
def test_ws11_f2_a_late_calm_message_keeps_the_whole_check_of_the_safety_service(monkeypatch, in_virtual_time, late):
    """A crisis that only the safety service sees is not missed because the thread check was slow."""
    plane = Plane(seconds=0.2)
    result, seconds = in_virtual_time(
        _turn(_builder(monkeypatch, plane, Safety("CRITICAL", seconds=1.9)), CALM, late=late))
    assert result.crisis.level == "CRITICAL" and len(plane.events) == 1
    assert "crisis_alert_publish_pending" not in result.degraded and seconds < BUDGET


@pytest.mark.parametrize("late", [0.0, 0.1, 5.0])
def test_ws11_f2_the_floor_never_makes_a_turn_longer_than_its_budget(monkeypatch, in_virtual_time, late):
    for text, safety in ((CRISIS, Safety(seconds=60)), (CALM, Safety("CRITICAL", seconds=0.2))):
        _, seconds = in_virtual_time(_turn(_builder(monkeypatch, safety=safety, budget=0.3), text, late=late))
        assert seconds <= 0.301


@pytest.mark.parametrize(("safety", "graph", "expected"), [
    (Safety(), "NONE", []),
    (Safety("LOW"), "NONE", []),
    (Safety("ELEVATED"), "NONE", [("ELEVATED", 0.0)]),
    (Safety("HIGH", seconds=0.5), "NONE", [("HIGH", 0.5)]),
    (Safety("ELEVATED"), "CRITICAL", [("ELEVATED", 0.0), ("CRITICAL", 1.0)]),
], ids=["calm", "low", "elevated", "high", "raised_by_the_graph"])
def test_ws11_14_a_turn_tells_its_caller_of_a_risk_as_soon_as_it_finds_it(
        monkeypatch, in_virtual_time, safety, graph, expected):
    """Before the page is out, which hangs here. The crisis is the one that the answer will show."""
    reached, told = {"safety_flags": {"risk_level": graph}}, []
    b = _builder(monkeypatch, Plane(seconds=60), safety, graph=1.0, reached=reached)

    async def work():
        now = asyncio.get_running_loop().time
        result = await b.run_turn(user_id=USER, thread_id="t-1", session_id="s-1", message=CALM, turn_id=TURN,
                                  channel="rest", on_risk=lambda crisis: told.append((crisis, now())))
        return result.crisis
    crisis, _ = in_virtual_time(work)
    assert [(found.level, round(at, 2)) for found, at in told] == expected
    assert crisis == (told[-1][0] if told else None)


# --- the edge, with a registry that hangs -------------------------------------------------------------------------------


class HangingRegistry(InMemoryThreadRegistry):
    async def bind_or_verify(self, **kw):
        await asyncio.Event().wait()

    async def record_turn(self, *args, **took):
        await asyncio.Event().wait()


def _app(builder, registry=None):
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.graph_builder, app.state.thread_registry = builder, registry or HangingRegistry()
    app.state.active_connections, app.state.replay_buffer = {}, None
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=USER, token_type=TokenType.ACCESS)
    return app


def _post(app, path, body):
    async def work():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://edge", timeout=600) as client:
            return (await client.post(f"{BASE}{path}", json=body)).json()
    return work


EDGE = pytest.mark.parametrize(("text", "limit"), [(CRISIS, BUDGET), (CALM, TURN_SECONDS)], ids=["crisis", "calm"])


@EDGE
def test_ws11_f2_the_thread_check_of_a_chat_message_is_part_of_its_time(monkeypatch, in_virtual_time, text, limit):
    plane = Plane()
    answer, seconds = in_virtual_time(_post(_app(_builder(monkeypatch, plane)), "/chat", {"message": text}))
    assert answer["degraded"][0] == "thread_registry_unavailable" and "turn_timeout" in answer["degraded"]
    assert len(plane.events) == (text is CRISIS) and limit - 0.5 < seconds <= limit + 0.02


@EDGE
def test_ws11_f2_the_thread_check_of_a_batch_is_part_of_its_time(monkeypatch, in_virtual_time, text, limit):
    plane = Plane()
    answers, seconds = in_virtual_time(
        _post(_app(_builder(monkeypatch, plane)), "/batch", [{"message": text, "thread_id": str(uuid4())}] * 2))
    assert all("turn_timeout" in answer["degraded"] for answer in answers)
    assert len(plane.events) == 2 * (text is CRISIS) and limit - 0.5 < seconds <= limit + 0.02


@pytest.mark.parametrize("sent", ["at_the_accept", "after_connected"])
@EDGE
def test_ws11_f2_the_thread_check_of_a_frame_is_part_of_its_time(monkeypatch, in_virtual_time, text, limit, sent):
    """From the moment at which the client sends the frame, also when it does not wait for ``connected``."""
    plane = Plane()
    app = _app(_builder(monkeypatch, plane))
    path = f"{BASE}/ws/s1"
    scope = {"type": "websocket", "scheme": "ws", "path": path, "raw_path": path.encode(), "root_path": "", "headers": [],
             "query_string": b"token=t", "subprotocols": [], "client": ("test", 1), "server": ("test", 80)}

    async def work():
        loop, connected, answered, times = asyncio.get_running_loop(), asyncio.Event(), asyncio.Event(), {}
        steps = iter(["connect", "frame"])

        async def receive():
            step = next(steps, "leave")
            if step == "connect":
                return {"type": "websocket.connect"}
            if step == "frame":
                if sent == "after_connected":
                    await connected.wait()
                    times["sent"] = loop.time()
                frame = {"type": "chat.message", "content": text, "thread_id": THREAD}
                return {"type": "websocket.receive", "text": json.dumps(frame)}
            await answered.wait()
            return {"type": "websocket.disconnect", "code": 1000}

        async def send(message):
            if message["type"] == "websocket.accept":
                times["sent"] = loop.time()
            if message["type"] != "websocket.send":
                return
            frame = json.loads(message["text"])
            if frame["type"] == "connected":
                connected.set()
            elif frame["type"] == "chat.response":
                times["answer"], times["degraded"] = loop.time(), frame["degraded"]
                answered.set()
        await app(scope, receive, send)
        return times

    manager = MagicMock()
    manager.validate_access_token_async = AsyncMock(return_value=token_ok(USER))
    with patch("solace_security.middleware._get_jwt_manager", return_value=manager):
        times, _ = in_virtual_time(work)
    assert times["degraded"][0] == "thread_registry_unavailable" and "turn_timeout" in times["degraded"]
    assert len(plane.events) == (text is CRISIS) and limit - 0.5 < times["answer"] - times["sent"] <= limit + 0.02


# --- a batch item that waits for its turn -------------------------------------------------------------------------------


class Noting:
    """Notes when each turn starts and which arrival it is given. A turn takes ``seconds``."""

    def __init__(self, seconds):
        self.seconds, self.turns = seconds, []

    async def run_turn(self, **kw):
        now = asyncio.get_running_loop().time()
        self.turns.append((kw["message"], round(now, 1), round(now - kw["received_at"], 1)))
        await asyncio.sleep(self.seconds)
        return TurnResult(response_text="ok", crisis=None, degraded=[], agents=[], turn_id=kw["turn_id"], safety_flags={},
                          crisis_watch_until=None)


@URGENT
def test_ws11_f2_the_wait_for_a_slot_counts_for_a_crisis_item_and_not_for_a_calm_one(in_virtual_time, text):
    b = Noting(seconds=1.4)
    body = [{"message": sent} for sent in ("m0", text, text, text, "m1")]
    in_virtual_time(_post(_app(b, InMemoryThreadRegistry()), "/batch", body))
    assert b.turns == [(text, 0.0, 0.0), (text, 0.0, 0.0), (text, 1.4, 1.4), ("m0", 1.4, 0.0), ("m1", 2.8, 0.0)]


def test_ws11_f2_a_calm_item_that_waits_for_a_slot_still_pays_for_the_thread_check(in_virtual_time):
    b = Noting(seconds=5.0)
    in_virtual_time(_post(_app(b), "/batch", [{"message": f"m{i}"} for i in range(3)]))
    assert b.turns == [("m0", 2.0, 2.0), ("m1", 2.0, 2.0), ("m2", 7.0, 2.0)]


# --- a batch with a crisis is answered in time ------------------------------------------------------------------------

CRISIS_REPLY_LIMIT = 3.0
SAFETY = pytest.mark.parametrize("safety", [0.0, 60.0], ids=["safety_ok", "safety_hangs"])


def _batch_of(*texts):
    return [{"message": text} for text in texts]


@SAFETY
@pytest.mark.parametrize("registry", [InMemoryThreadRegistry, HangingRegistry], ids=["registry_ok", "registry_hangs"])
@pytest.mark.parametrize("texts", [[CRISIS] * 3, [HIGH] * 3, [HIGH, CRISIS] * 5], ids=["3_critical", "3_high", "10_mixed"])
def test_ws11_14_every_crisis_item_is_paged_once_and_answered_in_time_while_the_graph_hangs(
        monkeypatch, in_virtual_time, texts, registry, safety):
    """Only two of them can have a turn. The others do not wait for one until it is too late."""
    plane = Plane(seconds=0.2)
    b = _builder(monkeypatch, plane, Safety(seconds=safety))
    running, peak, run_turn = 0, 0, b.run_turn

    async def counted(**kw):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        try:
            return await run_turn(**kw)
        finally:
            running -= 1
    monkeypatch.setattr(b, "run_turn", counted)
    answers, seconds = in_virtual_time(_post(_app(b, registry()), "/batch", _batch_of(*texts)))
    assert seconds <= CRISIS_REPLY_LIMIT and peak == 2
    assert [answer["crisis"]["level"] for answer in answers] == [LEVELS[text] for text in texts]
    assert all("turn_timeout" in answer["degraded"] and answer["crisis"]["resources"] for answer in answers)
    assert not any(code.startswith("crisis_alert") for answer in answers for code in answer["degraded"])
    # One page for each, and none of them at the last moment.
    assert len(plane.events) == len(texts) and max(plane.begun) <= 2.4
    assert len({answer["turn_id"] for answer in answers}) == len(texts)


def test_ws11_14_a_crisis_item_that_got_no_slot_is_not_paged_again_when_the_client_leaves(monkeypatch, in_virtual_time):
    plane = Plane()
    app = _app(_builder(monkeypatch, plane, Safety(seconds=60)), InMemoryThreadRegistry())

    async def work():
        request = asyncio.create_task(_post(app, "/batch", _batch_of(CRISIS, CRISIS, HIGH, CALM))())
        # The third item was given up for a slot, and its page is out; the answer is not.
        await plane.first.wait()
        assert asyncio.get_running_loop().time() < 2.0 and not request.done()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await asyncio.sleep(10)
    in_virtual_time(work)
    assert len(plane.events) == 3


@SAFETY
@pytest.mark.parametrize("where", [0, 9], ids=["first", "last"])
@URGENT
def test_ws11_14_calm_items_do_not_hold_up_the_crisis_reply_of_their_batch(
        monkeypatch, in_virtual_time, text, where, safety):
    plane, texts = Plane(), [CALM] * 9
    texts.insert(where, text)
    app = _app(_builder(monkeypatch, plane, Safety(seconds=safety)), InMemoryThreadRegistry())
    answers, seconds = in_virtual_time(_post(app, "/batch", _batch_of(*texts)))
    crisis = answers.pop(where)
    assert seconds <= CRISIS_REPLY_LIMIT and crisis["crisis"]["level"] == LEVELS[text] and len(plane.events) == 1
    assert len(answers) == 9 and len({answer["thread_id"] for answer in answers}) == 9
    for answer in answers:
        assert answer["degraded"] == ["turn_timeout"] and answer["response"] == SAFE_FALLBACK_TEXT and not answer["crisis"]


@pytest.mark.parametrize("level", ["HIGH", "CRITICAL"])
def test_ws11_14_a_crisis_that_a_turn_finds_is_not_held_up_either(monkeypatch, in_virtual_time, level):
    """The text of the message is calm; only the safety service knows. It is in the third turn of the batch."""
    app = _app(_builder(monkeypatch, safety=Safety(level, only="m2"), graph=5.0), InMemoryThreadRegistry())
    answers, seconds = in_virtual_time(_post(app, "/batch", _batch_of(*(f"m{i}" for i in range(10)))))
    assert answers[2]["crisis"]["level"] == level and seconds <= 5.0 + CRISIS_REPLY_LIMIT
    assert [i for i, answer in enumerate(answers) if answer["degraded"] == ["turn_timeout"]][-6:] == [4, 5, 6, 7, 8, 9]


def test_ws11_14_a_foreign_crisis_item_is_not_held_up_either(monkeypatch, in_virtual_time):
    app = _app(_builder(monkeypatch), InMemoryThreadRegistry())
    body = [*_batch_of(CALM, CALM, CALM), {"message": HIGH, "thread_id": "not-a-thread"}]
    answers, seconds = in_virtual_time(_post(app, "/batch", body))
    assert answers[3]["crisis"]["level"] == "HIGH" and answers[3]["error"] and seconds <= CRISIS_REPLY_LIMIT


def test_ws11_14_items_that_are_done_in_time_keep_their_answers_next_to_a_crisis(in_virtual_time):
    """Nothing is cut before the time is up."""
    b = Noting(seconds=0.9)
    answers, seconds = in_virtual_time(
        _post(_app(b, InMemoryThreadRegistry()), "/batch", _batch_of("m0", CRISIS, "m1", "m2", "m3", "m4")))
    assert [answer["response"] for answer in answers] == ["ok"] * 6 and seconds == pytest.approx(2.7)


def test_ws11_14_two_crises_that_end_with_the_time_both_show_their_crisis(monkeypatch, in_virtual_time):
    """One by its text, one that only the safety service sees: that turn ends just when the time is up."""
    app = _app(_builder(monkeypatch, safety=Safety("CRITICAL", only="m1")), InMemoryThreadRegistry())
    for first in ({"message": CRISIS}, {"message": CRISIS, "thread_id": "not-a-thread"}):
        answers, seconds = in_virtual_time(_post(app, "/batch", [first, *_batch_of("m1", "m2")]))
        assert [(answer["crisis"] or {}).get("level") for answer in answers] == ["CRITICAL", "CRITICAL", None]
        assert seconds <= CRISIS_REPLY_LIMIT


@URGENT
def test_ws11_14_a_crisis_turn_that_started_too_late_does_not_hold_up_the_answer(monkeypatch, in_virtual_time, text):
    """It pages by itself; until it is done, the text of the message says which resources to show."""
    plane = Plane()
    app = _app(_builder(monkeypatch, plane))
    monkeypatch.setattr(api, "CRISIS_THREAD_CHECK_SECONDS", 2.6)

    async def work():
        started = asyncio.get_running_loop().time()
        answers = await _post(app, "/batch", _batch_of(CALM, text, CALM))()
        seconds = asyncio.get_running_loop().time() - started
        # A stop of the service waits for the turn of the crisis, not for the calm ones.
        waited_for, left = asyncio.gather(*api._background), asyncio.gather(*api._batch_turns)
        waited_for, left = await waited_for, await left
        assert [(turn.turn_id, turn.crisis["level"]) for turn in waited_for] == [(answers[1]["turn_id"], LEVELS[text])]
        assert {turn.turn_id for turn in left} == {answers[0]["turn_id"], answers[2]["turn_id"]}
        await asyncio.sleep(30)
        return answers, seconds
    (answers, seconds), _ = in_virtual_time(work)
    assert seconds <= CRISIS_REPLY_LIMIT and len(plane.events) == 1
    assert answers[1]["crisis"]["level"] == LEVELS[text] and answers[1]["crisis"]["resources"]
    assert all(answer["degraded"] == ["thread_registry_unavailable", "turn_timeout"] for answer in answers)


def test_ws11_14_a_refused_crisis_item_that_is_late_keeps_its_error_and_its_crisis(monkeypatch, in_virtual_time):
    """Its page hangs, and the answer does not wait for it."""
    app = _app(_builder(monkeypatch, Plane(seconds=60)), InMemoryThreadRegistry())
    monkeypatch.setattr(api, "BATCH_ANSWER_GRACE_SECONDS", -0.5)
    answers, _ = in_virtual_time(
        _post(app, "/batch", [{"message": HIGH, "thread_id": "not-a-thread"}, {"message": CALM}]))
    assert set(answers[0]) == {"error", "crisis"} and answers[0]["error"]["code"] == "THREAD_NOT_FOUND"
    assert answers[0]["crisis"]["level"] == "HIGH" and answers[1]["degraded"] == ["turn_timeout"]


def test_ws11_14_an_item_with_some_risk_that_is_cut_shows_the_resources(monkeypatch, in_virtual_time):
    plane = Plane()
    app = _app(_builder(monkeypatch, plane), InMemoryThreadRegistry())
    answers, _ = in_virtual_time(_post(app, "/batch", _batch_of(CRISIS, CALM, ELEVATED, ELEVATED)))
    assert [(answer["crisis"] or {}).get("level") for answer in answers] == ["CRITICAL", None, "ELEVATED", "ELEVATED"]
    contact = answers[3]["crisis"]["resources"][0]["contact"]
    assert contact in answers[3]["response"] and answers[3]["degraded"] == ["turn_timeout"] and len(plane.events) == 1


def _shown(answer, level):
    """Whether the answer shows a crisis of this level, with its resources also in the text."""
    crisis = answer["crisis"]
    return crisis["level"] == level and crisis["resources"][0]["contact"] in answer["response"]


@pytest.mark.parametrize("level", ["HIGH", "CRITICAL"])
@pytest.mark.parametrize(("texts", "answered"), [(["m0", "m1", "m2", "m3"], 3.4), ([CRISIS, "m1", "m2", "m3"], 2.9)],
                         ids=["found_by_a_turn", "found_by_the_text"])
def test_ws11_14_a_cut_item_whose_turn_has_paged_already_shows_its_crisis(
        monkeypatch, in_virtual_time, texts, answered, level):
    """Only the safety service sees it, in the second pair of turns: a clinician knows, so the user is told too."""
    plane = Plane()
    safety = Safety(level, found={"m2": 0.3, "m3": 0.6})
    app = _app(_builder(monkeypatch, plane, safety, graph=1.5), InMemoryThreadRegistry())

    async def work():
        started = asyncio.get_running_loop().time()
        answers = await _post(app, "/batch", _batch_of(*texts))()
        seconds, pages = asyncio.get_running_loop().time() - started, len(plane.events)
        await asyncio.sleep(60)
        return answers, seconds, pages
    (answers, seconds, pages), _ = in_virtual_time(work)
    assert seconds == pytest.approx(answered, abs=0.01)
    assert _shown(answers[2], level) and _shown(answers[3], level) and answers[1]["crisis"] is None
    assert answers[3]["degraded"] == ["turn_timeout"]
    assert pages == len(plane.events) == 2 + (texts[0] is CRISIS)


def test_ws11_14_a_cut_item_shows_also_a_lower_risk_that_its_turn_has_found(monkeypatch, in_virtual_time):
    """ELEVATED pages nobody, but it has resources."""
    plane = Plane()
    app = _app(_builder(monkeypatch, plane, Safety("ELEVATED", only="m1")), InMemoryThreadRegistry())
    answers, seconds = in_virtual_time(_post(app, "/batch", _batch_of(CRISIS, "m1", "m2")))
    assert _shown(answers[1], "ELEVATED") and answers[1]["degraded"] == ["turn_timeout"] and answers[2]["crisis"] is None
    assert len(plane.events) == 1 and seconds <= CRISIS_REPLY_LIMIT


def test_ws11_14_a_crisis_turn_that_ends_just_after_the_first_one_keeps_its_own_answer(monkeypatch, in_virtual_time):
    """Long after the usual time: the moment of grace begins when the crisis is known."""
    safety = Safety("CRITICAL", found={"m2": 0.3, "m3": 0.35})
    app = _app(_builder(monkeypatch, safety=safety, graph=1.5), InMemoryThreadRegistry())
    answers, seconds = in_virtual_time(_post(app, "/batch", _batch_of("m0", "m1", "m2", "m3")))
    assert seconds == pytest.approx(3.35, abs=0.01) and all(answer["degraded"] == [] for answer in answers)
    assert _shown(answers[2], "CRITICAL") and _shown(answers[3], "CRITICAL")


def test_ws11_14_a_cut_item_is_still_screened_by_the_safety_service_and_paged_once(monkeypatch, in_virtual_time):
    """Its turn goes on after the answer: a crisis that only that service sees is not lost."""
    plane = Plane()
    app = _app(_builder(monkeypatch, plane, Safety("CRITICAL", only="m9")), InMemoryThreadRegistry())

    async def work():
        texts = [CRISIS, *(f"m{i}" for i in range(1, 10))]
        answers = await _post(app, "/batch", _batch_of(*texts))()
        assert len(plane.events) == 1
        await asyncio.sleep(120)
        return answers
    answers, _ = in_virtual_time(work)
    assert answers[9]["degraded"] == ["turn_timeout"] and len(plane.events) == 2


def test_ws11_14_a_cut_item_is_written_to_memory_once_with_the_reply_that_was_shown(in_virtual_time):
    b, written = Noting(seconds=2.0), []

    class Writer:
        async def record_turn(self, **kw):
            written.append((kw["user_text"], kw["assistant_text"], str(kw["turn_id"])))
    app = _app(b, InMemoryThreadRegistry())
    app.state.memory_writer = Writer()

    async def work():
        answers = await _post(app, "/batch", _batch_of("m0", "m1", CRISIS, "m2"))()
        await asyncio.sleep(60)
        return answers
    answers, _ = in_virtual_time(work)
    assert [answer["response"] for answer in answers] == ["ok", SAFE_FALLBACK_TEXT, "ok", SAFE_FALLBACK_TEXT]
    assert written == [(text, answer["response"], answer["turn_id"])
                       for text, answer in zip(("m0", "m1", CRISIS, "m2"), answers, strict=True)]
    assert [message for message, *_ in b.turns] == [CRISIS, "m0", "m1", "m2"]
