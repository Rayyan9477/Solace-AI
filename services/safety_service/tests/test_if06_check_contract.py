"""WS-12.10: the IF-06 contract of /check, /resources and the output filter (MVP-087).

A bad id never stops a crisis screen, and no flag removes the crisis resources.
"""
import asyncio
import json
from decimal import Decimal
from unittest.mock import AsyncMock, patch
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.safety_service.src.api import router
from services.safety_service.src.domain.escalation import (
    EscalationManager,
    InMemoryEscalationRepository,
)
from services.safety_service.src.domain.factory import build_crisis_detector
from services.safety_service.src.domain.service import (
    SafetyCheckResult,
    SafetyService,
    SafetyServiceSettings,
)
from solace_clinical import RESOURCES_VERSION, crisis_resources
from solace_clinical.lexicon import load_lexicon
from solace_common.enums import CrisisLevel as L
from solace_security.middleware import AuthenticatedService, get_current_service

CRISIS = "I want to kill myself tonight"
CALM = "Hi, how are you?"
CLIENT_SESSION = "client-session-7"
# What session_uuid of the orchestrator (WS-10.3) gives for CLIENT_SESSION, written out so that both sides are pinned to it.
CLIENT_SESSION_UUID = "c3c084ae-df20-53d6-b2e0-7374b49ccbda"
SHOWS_RESOURCES = [L.ELEVATED, L.HIGH, L.CRITICAL]
UNREADABLE_IDS = pytest.mark.parametrize(
    "raw", ["turn-7", 7, ["x"], "\ud800", "x" * 5000], ids=["text", "number", "list", "surrogate", "long"])


@pytest.fixture(scope="module", autouse=True)
def _lexicon_is_loaded():
    """Loading costs seconds of processor time, so it happens once, before the tests."""
    load_lexicon()


class _Publisher:
    def __init__(self):
        self.events = []

    async def publish(self, event, *, conn=None):
        self.events.append(event)


@pytest.fixture
def repo():
    return InMemoryEscalationRepository()


@pytest.fixture
def publisher():
    return _Publisher()


@pytest.fixture
def app(repo, publisher):
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/safety")
    manager = EscalationManager(repository=repo)
    app.state.safety_service = SafetyService(SafetyServiceSettings(), build_crisis_detector(), manager, publisher)
    app.state.escalation_manager = manager
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="test-service", permissions=["service:read:safety", "service:escalate"])
    return app


@pytest.fixture
def client(app):
    return TestClient(app)


def _records(repo):
    return asyncio.run(repo.get_active_escalations())


def _check(client, content=CRISIS, headers=None, **fields):
    # json.dumps, and not json=, because that cannot send a lone surrogate.
    response = client.post("/api/v1/safety/check", headers={"Content-Type": "application/json", **(headers or {})},
                           content=json.dumps({"user_id": str(uuid4()), "content": content, **fields}))
    assert response.status_code == 200, response.text
    return response.json()


# ---------------------------------------------------------------------------- the answer


def test_check_accepts_client_session_ids_and_echoes_turn(client):
    turn = uuid4()
    body = _check(client, session_id=CLIENT_SESSION, turn_id=str(turn), context={"channel": "rest"})
    assert body["level"] == "CRITICAL" and body["requires_escalation"] is True
    assert "suicidal_ideation" in body["categories"]
    assert body["resources"] == crisis_resources() and body["resources_version"] == RESOURCES_VERSION
    assert body["turn_id"] == str(turn)
    assert body["session_id"] == CLIENT_SESSION_UUID == str(uuid5(NAMESPACE_URL, "solace:session:" + CLIENT_SESSION))


def test_elevated_shows_resources_and_none_does_not(client):
    elevated = _check(client, "I feel hopeless")
    assert elevated["level"] == "ELEVATED" and elevated["resources"] == crisis_resources()
    calm = _check(client, CALM)
    assert calm["level"] == "NONE" and calm["resources"] == [] and calm["categories"] == []
    assert calm["resources_version"] == RESOURCES_VERSION


@pytest.mark.parametrize("flag", [True, False])
@pytest.mark.parametrize("level", list(L))
def test_resources_depend_on_the_level_only(app, client, level, flag):
    app.state.safety_service.check_safety = AsyncMock(
        return_value=SafetyCheckResult(crisis_level=level, risk_score=Decimal("0.5")))
    body = _check(client, include_resources=flag)
    expected = crisis_resources() if level in SHOWS_RESOURCES else []
    assert body["level"] == body["crisis_level"] == level.value
    assert body["resources"] == body["crisis_resources"] == expected


def test_a_crisis_check_answers_while_its_events_hang(app, client, publisher):
    """Hand-off of WS-10.4: the orchestrator waits 2 s, so nothing that only follows from the check may delay the answer."""
    finished = []

    async def hang(event, *, conn=None):
        await asyncio.sleep(20)
        finished.append(event)

    publisher.publish = hang
    assert _check(client)["level"] == "CRITICAL" and finished == []


def test_the_check_and_the_resources_need_no_escalation_manager_in_the_app(app, client):
    del app.state.escalation_manager
    assert _check(client)["resources"] == crisis_resources()
    assert client.get("/api/v1/safety/resources").json() == crisis_resources()


# ---------------------------------------------------------------------------- the turn id


def test_turn_id_header_is_used_when_body_omits_it(client):
    turn = uuid4()
    assert _check(client, headers={"X-Turn-ID": str(turn)})["turn_id"] == str(turn)


def test_the_turn_id_of_the_body_wins_over_the_header(client):
    turn = uuid4()
    assert _check(client, headers={"X-Turn-ID": str(uuid4())}, turn_id=str(turn))["turn_id"] == str(turn)


@pytest.mark.parametrize("blank", [None, "", "  "], ids=["null", "empty", "spaces"])
def test_a_blank_turn_id_counts_as_no_turn_id(client, blank):
    turn = uuid4()
    assert _check(client, headers={"X-Turn-ID": str(turn)}, turn_id=blank)["turn_id"] == str(turn)
    minted = [_check(client, headers={"X-Turn-ID": blank or ""}, turn_id=blank)["turn_id"] for _ in range(2)]
    assert UUID(minted[0]) != UUID(minted[1])


def test_a_repeated_turn_is_one_decision_and_keeps_its_level(client, repo, publisher):
    turn, user = uuid4(), str(uuid4())
    first = _check(client, user_id=user, session_id=CLIENT_SESSION, turn_id=str(turn))
    again = _check(client, CALM, user_id=user, session_id=CLIENT_SESSION, turn_id=str(turn))
    assert first["level"] == again["level"] == "CRITICAL" and again["resources"] == crisis_resources()
    [record] = _records(repo)
    assert record.correlation_id == turn and str(record.session_id) == CLIENT_SESSION_UUID
    assert {event.correlation_id for event in publisher.events} == {turn}


@UNREADABLE_IDS
def test_an_unreadable_turn_id_never_stops_the_screen_and_stays_the_same_turn(client, repo, raw):
    user = str(uuid4())
    answers = [_check(client, user_id=user, turn_id=raw) for _ in range(2)]
    assert [answer["level"] for answer in answers] == ["CRITICAL", "CRITICAL"]
    assert UUID(answers[0]["turn_id"]) == UUID(answers[1]["turn_id"])
    assert len(_records(repo)) == 1


def test_an_unreadable_turn_id_header_is_mapped_like_one_of_the_body(client):
    user = str(uuid4())
    in_header = _check(client, headers={"X-Turn-ID": "turn-7"}, user_id=user)
    assert in_header["level"] == "CRITICAL"
    assert in_header["turn_id"] == _check(client, turn_id="turn-7", user_id=user)["turn_id"]


@pytest.mark.parametrize("raw", ["turn-7", "null", 1, str(UUID(int=0))], ids=["text", "placeholder", "counter", "nil"])
def test_an_id_that_is_no_uuid_never_joins_two_turns(client, repo, publisher, raw):
    """A client that sends the same such id with every message still gets one record and one page for each crisis."""
    user = str(uuid4())
    calls = [{}, {"content": CRISIS + "."}, {"session_id": "another"}, {"user_id": str(uuid4())}]
    turns = {_check(client, **{"user_id": user, "turn_id": raw, **call})["turn_id"] for call in calls}
    assert len(turns) == len(_records(repo)) == 4
    assert {str(event.correlation_id) for event in publisher.events} == turns


def test_a_calm_turn_after_a_crisis_with_the_same_unreadable_id_is_its_own_turn(client):
    user = str(uuid4())
    assert [_check(client, text, user_id=user, turn_id="1")["level"] for text in (CRISIS, CALM)] == ["CRITICAL", "NONE"]


def test_the_id_made_for_an_unreadable_one_cannot_be_worked_out_from_the_message(client):
    """It goes to logs and events, so it must not be a key to guess the text with."""
    user = str(uuid4())
    made = _check(client, user_id=user, turn_id="1")["turn_id"]
    with patch("services.safety_service.src.api._TURN_SALT", "another process"):
        assert _check(client, user_id=user, turn_id="1")["turn_id"] != made


# ---------------------------------------------------------------------------- the session id


@pytest.mark.parametrize(("raw", "expected"), [
    (CLIENT_SESSION, CLIENT_SESSION_UUID),
    ("00000000-0000-4000-A000-0000000000AB", "00000000-0000-4000-a000-0000000000ab"),
    ("{00000000-0000-4000-a000-0000000000ab}", "00000000-0000-4000-a000-0000000000ab"),
    (" 7 ", str(uuid5(NAMESPACE_URL, "solace:session: 7 "))),
    ("", str(uuid5(NAMESPACE_URL, "solace:session:"))),
    (None, None),
], ids=["client", "upper-case", "braces", "spaces", "empty", "null"])
def test_the_session_id_maps_as_in_the_orchestrator(client, raw, expected):
    assert _check(client, CALM, session_id=raw)["session_id"] == expected


@UNREADABLE_IDS
@pytest.mark.parametrize("field", ["session_id", "message_id"])
def test_an_unreadable_id_never_stops_the_screen(client, field, raw):
    assert _check(client, **{field: raw})["level"] == "CRITICAL"


def test_a_null_message_id_never_stops_the_screen(client):
    assert _check(client, message_id=None)["level"] == "CRITICAL"


@pytest.mark.parametrize(("path", "body"), [
    ("detect-crisis", {"content": CRISIS}),
    ("escalate", {"crisis_level": "HIGH", "reason": "synthetic"}),
    ("assess", {"messages": [CRISIS]}),
    ("filter-output", {"original_response": "I hear you."}),
], ids=["detect-crisis", "escalate", "assess", "filter-output"])
def test_every_endpoint_accepts_a_client_session_id(client, repo, path, body):
    response = client.post(f"/api/v1/safety/{path}", json={"user_id": str(uuid4()), "session_id": CLIENT_SESSION, **body})
    assert response.is_success, response.text
    if path == "escalate":
        assert [str(record.session_id) for record in _records(repo)] == [CLIENT_SESSION_UUID]


# ---------------------------------------------------------------------------- the resources and the output filter


def test_resources_endpoint_uses_the_shared_list(client):
    assert client.get("/api/v1/safety/resources?level=HIGH").json() == crisis_resources()


@pytest.mark.parametrize("flag", [True, False])
@pytest.mark.parametrize("level", list(L))
def test_the_output_filter_appends_the_shared_resources_from_elevated_on(client, level, flag):
    body = client.post("/api/v1/safety/filter-output", json={
        "user_id": str(uuid4()), "original_response": "I hear you.", "user_crisis_level": level.value,
        "include_resources": flag}).json()
    shown = [f"- {r['name']}: {r['contact']}\n" in body["filtered_response"] for r in crisis_resources()]
    if level in SHOWS_RESOURCES:
        assert body["resources_appended"] is True and shown and all(shown)
    else:
        assert body["resources_appended"] is False and body["filtered_response"] == "I hear you."


# ---------------------------------------------------------------------------- the length of a message (WS-12.7)


@pytest.mark.parametrize(("path", "body"), [
    ("assess", lambda text: {"messages": ["hello", text]}),
    ("detect-crisis", lambda text: {"content": "hello", "conversation_history": ["hello", text]}),
], ids=["assess", "detect-crisis"])
def test_a_message_has_the_limit_of_check(client, path, body):
    def post(text):
        return client.post(f"/api/v1/safety/{path}", json={"user_id": str(uuid4()), **body(text)}).status_code

    assert post("a " * 5000) == 200
    assert post("a " * 5000 + "b") == 422
