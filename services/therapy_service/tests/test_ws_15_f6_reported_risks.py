"""WS-15.F6: therapy hears of a risk that the orchestrator saw and that no message to therapy told of.

A report has the user, the chat, the level, the category codes and the time of the message, never its text. It goes into the
one risk record of the person (WS-15.F5), with the time of the message. Synthetic data only; levels and codes, no phrases.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import fakeredis.aioredis
import httpx
import pytest
from structlog.testing import capture_logs

from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import SUICIDE_RISK_FLAGS, risk_runs
from services.therapy_service.src.infrastructure import redis_session_repository as store_module
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
)
from services.therapy_service.src.main import create_application
from services.therapy_service.src.schemas import CrisisWatchReport, RiskLevel, SessionPhase
from services.therapy_service.tests.runtime_fakes import end_erasure_lock, synthetic_codec
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CHECK_IN,
    CRITICAL_TEXT,
)
from services.therapy_service.tests.test_ws_15_f5_risk_belongs_to_the_person import (
    CRISIS_PROMPT,
    EXPOSURE,
    _Down,
    _World,
)
from solace_clinical import CATEGORIES, level_rank, screen_text
from solace_security import middleware as mw
from solace_security.audit import AuditEventType
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager, TokenType
from solace_security.middleware import AuthenticatedService, AuthenticatedUser
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager

ROUTE = "/api/v1/internal/therapy/risk-reports"
CHAT, OTHER_CHAT = uuid4(), uuid4()
SECRET = "synthetic-jwt-signing-key-of-32-chars!!"


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


@pytest.fixture
def world() -> _World:
    return _World()


def _ago(**kwargs) -> datetime:
    return service_module._now() - timedelta(**kwargs)


async def _report(world, worker, level=RiskLevel.CRITICAL, flags=("suicidal_ideation",), *, chat=CHAT, at=None) -> str:
    return await worker.take_risk_report(world.uid, chat, level, list(flags), at or service_module._now())


async def _record(world) -> SessionState | None:
    return await world.look.share_risk(SessionState(user_id=world.uid))


async def _keys(world) -> list[str]:
    return [key for key in await world.look._client.keys("*") if str(world.uid) in key]


# ---- The report changes the therapy of the person ----

@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("level", [RiskLevel.ELEVATED, RiskLevel.HIGH, RiskLevel.CRITICAL])
async def test_a_reported_risk_changes_another_chat_of_the_person(world, level, workers) -> None:
    """The gap of the brief: no message of the chat of the risk has reached therapy."""
    here = world.worker()
    there = here if workers == 1 else world.worker()
    await world.begin(here)
    assert await world.prompts(here, 1) == [False]
    assert await _report(world, there, level) == "recorded"
    assert await world.prompts(here, 1) == [True]
    offered = await world.techniques(here)
    assert EXPOSURE not in offered
    assert (set(offered) == {None}) is (level_rank(level) >= level_rank(RiskLevel.HIGH))
    await world.pause(31)
    assert await world.prompts(here, 1) == [False]
    assert EXPOSURE in await world.techniques(here)
    assert world.publisher.events == []  # the caller has paged


async def test_a_new_chat_begins_with_a_reported_risk(world) -> None:
    worker = world.worker()
    await _report(world, worker)
    await world.begin(world.worker())
    stored = await world.stored()
    assert (stored.current_risk, stored.safety_flags) == (RiskLevel.CRITICAL, ["suicidal_ideation"])
    assert await world.prompts(world.workers[-1], 1) == [True]


@pytest.mark.parametrize("flag", sorted(SUICIDE_RISK_FLAGS))
@pytest.mark.parametrize("level", [RiskLevel.NONE, RiskLevel.LOW])
async def test_a_reported_flag_bans_exposure_below_elevated_too(world, level, flag) -> None:
    worker = world.worker()
    await world.begin(worker)
    assert await _report(world, worker, level, [flag]) == "recorded"
    assert EXPOSURE not in await world.techniques(worker)
    assert (await _record(world)).safety_flags == [flag]


async def test_a_report_without_a_risk_leaves_nothing(world) -> None:
    worker = world.worker()
    assert await _report(world, worker, RiskLevel.LOW, ["hopelessness"]) == "recorded"
    assert await _keys(world) == [] and worker._user_risks == {}
    await _report(world, worker)
    before = await world.look._client.get(world.look._risk_key(world.uid))
    await _report(world, worker, RiskLevel.LOW, ["hopelessness"], chat=OTHER_CHAT)
    assert await world.look._client.get(world.look._risk_key(world.uid)) == before


async def test_a_report_needs_no_session_and_makes_none(world) -> None:
    worker = world.worker()
    await _report(world, worker)
    assert worker._session_manager.get_user_sessions(world.uid) == []
    assert await _keys(world) == [world.look._risk_key(world.uid)]
    assert world.publisher.events == [] and worker._stats["crisis_interventions"] == 0


async def test_a_report_during_a_reply_withdraws_exposure(world) -> None:
    here, there = world.worker(), world.worker()
    await world.begin(here)
    real, done = world.llm.generate, []

    async def _generate(**kwargs):
        if EXPOSURE in kwargs["context"] and not done:
            done.append(True)
            await _report(world, there, RiskLevel.ELEVATED, [])
        return await real(**kwargs)
    world.llm.generate = _generate
    results = []
    while not done:
        results.append(await world.turn(here))
        assert len(results) < 8
    assert results[-1].technique_applied is None and CHECK_IN in results[-1].response_text


async def test_nobody_else_gets_a_reported_risk(world) -> None:
    worker = world.worker()
    await _report(world, worker)
    world.uid = uuid4()
    await world.begin(worker)
    assert await world.prompts(worker, 1) == [False]


# ---- The time is that of the message ----

async def test_the_window_counts_from_the_message_and_not_from_the_report(world) -> None:
    worker, at = world.worker(), _ago(minutes=20)
    await world.begin(worker)
    await _report(world, worker, at=at)
    record = await _record(world)
    assert record.checkin_until == record.crisis_watch_until == at + timedelta(minutes=30)
    assert await world.prompts(worker, 4) == [True] * 4
    await world.pause(11)
    assert await world.prompts(worker, 1) == [False]


async def test_a_time_in_the_future_counts_as_now(world) -> None:
    """Two clocks: the window is never longer than that of a message from now."""
    await _report(world, world.worker(), at=_ago(minutes=-90))
    assert (await _record(world)).checkin_until <= service_module.window_end()


async def test_a_repeated_report_starts_nothing_again(world) -> None:
    worker, at = world.worker(), service_module._now()
    await world.begin(worker)
    for _ in range(3):
        await _report(world, worker, at=at)
        assert await world.prompts(worker, 1) == [True]
    await _report(world, world.worker(), at=at)
    record = await _record(world)
    assert (record.checkin_turns_left, record.crisis_watch_turns_left) == (0, 0)
    assert record.checkin_until == at + timedelta(minutes=30)


async def test_a_late_report_moves_nothing_and_lowers_nothing(world) -> None:
    worker = world.worker()
    await _report(world, worker, RiskLevel.CRITICAL, ["suicide_plan"])
    before = await _record(world)
    await _report(world, worker, RiskLevel.ELEVATED, ["means_access"], at=_ago(minutes=9))
    after = await _record(world)
    assert (after.checkin_until, after.crisis_watch_until) == (before.checkin_until, before.crisis_watch_until)
    assert (after.current_risk, after.safety_flags) == (RiskLevel.CRITICAL, ["suicide_plan", "means_access"])


async def test_a_new_report_starts_the_window_again(world) -> None:
    worker = world.worker()
    await world.begin(worker)
    await _report(world, worker)
    await world.techniques(worker, 3)
    await world.pause(20)
    await _report(world, worker, RiskLevel.ELEVATED, [])
    await world.pause(20)
    assert await world.prompts(worker, 1) == [True]


async def test_the_report_and_the_watch_of_one_crisis_are_one_risk(world) -> None:
    """The orchestrator reports the crisis, and names its watch with the next message. Both have the same time."""
    worker, at = world.worker(), service_module._now()
    calm, chat = await world.begin(worker), await world.begin(worker)
    await _report(world, worker, at=at)
    for _ in range(3):
        await world.says(worker, calm)
    await world.pause(31)
    at -= timedelta(minutes=31)
    watch = CrisisWatchReport(level=RiskLevel.CRITICAL, started_at=at, until=at + timedelta(minutes=30), turns_left=2)
    await world.says(worker, chat, reported_watch=watch, chat_session_id=CHAT)
    assert await world.prompts(worker, 1, calm) == [False]


# ---- The therapy session of the chat of the risk ----

async def _told(world, worker, sid, how: str, at: datetime) -> None:
    """Therapy hears of a crisis at ``at`` in the chat of ``sid``, by the report or by the watch of the next message."""
    if how == "report":
        await _report(world, worker, at=at)
        await world.says(worker, sid, chat_session_id=CHAT)
        return
    watch = CrisisWatchReport(level=RiskLevel.CRITICAL, started_at=at, until=at + timedelta(minutes=30), turns_left=2)
    await world.says(worker, sid, chat_session_id=CHAT, reported_watch=watch)


@pytest.mark.parametrize("how", ["report", "watch"])
@pytest.mark.parametrize("there_before", [True, False])
async def test_the_session_of_the_chat_is_the_session_of_the_risk_in_both_ways(world, how, there_before) -> None:
    """Only a session that was there when the message came. A later one has the window."""
    worker = world.worker()
    sid = await world.begin(worker)
    await _told(world, worker, sid, how, service_module._now() if there_before else _ago(minutes=1))
    await world.techniques(worker, 3)
    await world.pause(31)
    assert (await world.says(worker, sid, chat_session_id=CHAT)).success is True
    assert (world.llm.prompts[-1] == CRISIS_PROMPT) is there_before


@pytest.mark.parametrize("workers", [1, 2])
async def test_it_is_the_session_of_the_risk_also_when_its_next_message_comes_late(world, workers) -> None:
    """Forty minutes, and three messages in another chat: the window is over before the chat goes on."""
    here = world.worker()
    there = here if workers == 1 else world.worker()
    sid = await world.begin(here)
    await world.says(here, sid, chat_session_id=CHAT)
    calm = await world.begin(here)
    await _report(world, there)
    for _ in range(3):
        await world.says(here, calm, chat_session_id=OTHER_CHAT)
    await world.pause(40)
    for conversation, chat, strict in ((sid, CHAT, True), (calm, OTHER_CHAT, False), (sid, CHAT, True)):
        await world.says(here, conversation, chat_session_id=chat)
        assert (world.llm.prompts[-1] == CRISIS_PROMPT) is strict
    stored = await world.stored(sid)
    assert stored.risk_seen_here is True and stored.current_risk == RiskLevel.CRITICAL


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("late_report", ["is of the older message", "is of the newer message"])
async def test_the_chat_keeps_its_newest_risk_whatever_the_order_of_the_reports(world, workers, late_report) -> None:
    """The session began between the two messages: it is that of the newer one, also after the window."""
    here = world.worker()
    there = here if workers == 1 else world.worker()
    sid, newer, older = await world.begin(here), service_module._now(), _ago(minutes=5)
    in_order = (newer, older) if late_report == "is of the older message" else (older, newer)
    for worker, at in zip((here, there), in_order, strict=True):
        await _report(world, worker, at=at)
    assert (await _record(world)).risk_chats == {CHAT: newer}
    calm = await world.begin(here)
    for _ in range(3):
        await world.says(here, calm, chat_session_id=OTHER_CHAT)
    await world.pause(40)
    await world.says(here, sid, chat_session_id=CHAT)
    assert world.llm.prompts[-1] == CRISIS_PROMPT and (await world.stored(sid)).risk_seen_here is True


async def test_an_idle_session_of_the_chat_ends_and_the_next_one_has_the_window(world) -> None:
    worker = world.worker()
    sid = await world.begin(worker)
    await world.says(worker, sid, chat_session_id=CHAT)
    await _report(world, worker)
    await world.pause(61)
    assert (await world.says(worker, sid, chat_session_id=CHAT)).error_code == "SESSION_NOT_FOUND"
    await world.again(worker)
    await world.work(worker)
    seen = [(await world.says(worker, world.sid, chat_session_id=CHAT), world.llm.prompts[-1] == CRISIS_PROMPT)[1]
            for _ in range(4)]
    assert seen == [True] * 3 + [False]


async def test_the_record_keeps_only_the_newest_chats(world, monkeypatch) -> None:
    monkeypatch.setattr(store_module, "MAX_RISK_CHATS", 2)
    worker, chats = world.worker(), [uuid4() for _ in range(3)]
    for minute, chat in enumerate(chats):
        await _report(world, worker, chat=chat, at=_ago(minutes=9 - minute))
    assert set((await _record(world)).risk_chats) == set(chats[1:])


async def test_the_record_with_its_chats_is_encrypted() -> None:
    store = RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True), codec=synthetic_codec())
    uid, at = uuid4(), service_module._now()
    person = SessionState(user_id=uid, current_risk=RiskLevel.HIGH, risk_chats={CHAT: at}, checkin_turns_left=3,
                          checkin_until=at + timedelta(minutes=30))
    await store.share_risk(person)
    assert str(CHAT) not in await store._client.get(store._risk_key(uid))
    assert (await store.share_risk(SessionState(user_id=uid))).risk_chats == {CHAT: at}


async def test_a_record_of_an_older_version_has_no_chats() -> None:
    store = RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True))
    uid, until = uuid4(), service_module.window_end().isoformat()
    await store._client.set(store._risk_key(uid), json.dumps({
        "current_risk": "HIGH", "safety_flags": [], "checkin_turns_left": 3, "checkin_until": until,
        "crisis_watch_turns_left": 3, "crisis_watch_until": until}))
    found = await store.share_risk(SessionState(user_id=uid))
    assert found.risk_chats == {} and risk_runs(found) and found.current_risk == RiskLevel.HIGH


# ---- An erasure, and a store that does not answer ----

@pytest.mark.parametrize("workers", [1, 2])
async def test_a_report_for_an_erased_person_is_refused_and_leaves_no_trace(world, workers) -> None:
    here = world.worker()
    there = here if workers == 1 else world.worker()
    await world.begin(here)
    at = service_module._now()
    await here.erase_user_data(world.uid)
    for moment in (at, None):  # a message from before the erasure, and one that comes right after it
        assert await _report(world, there, at=moment) == "erased"
    assert await _keys(world) == [] and world.uid not in there._user_risks


async def test_a_report_of_a_message_from_before_the_erasure_is_refused_also_after_its_lock(world) -> None:
    """The person has come back, with a new account state. The old message is not theirs any more."""
    here, there = world.worker(), world.worker()
    at = service_module._now()
    await here.erase_user_data(world.uid)
    await end_erasure_lock(world.uid, here, there, store=world.look)
    assert await _report(world, there, at=at) == "erased"
    assert await _keys(world) == [] and world.uid not in there._user_risks
    assert await _report(world, there) == "recorded"


async def test_an_erasure_during_the_report_leaves_no_trace(world) -> None:
    here, there = world.worker(), world.worker()
    await world.begin(here)
    real = there._session_store.share_risk

    async def _share(known):
        await here.erase_user_data(world.uid)
        return await real(known)
    there._session_store.share_risk = _share
    assert await _report(world, there) == "erased"
    assert await _keys(world) == [] and world.uid not in there._user_risks


async def test_a_silent_store_is_no_success_and_the_worker_still_knows(world) -> None:
    """The caller tries again. Until then this worker goes by the report."""
    worker = world.worker()
    await world.begin(worker)
    store, worker._session_store = worker._session_store, _Down()
    assert await _report(world, worker) == "not_stored"
    worker._session_store = store
    assert await _record(world) is None
    assert await world.prompts(worker, 1) == [True]
    assert (await _record(world)).current_risk == RiskLevel.CRITICAL


async def test_without_a_store_the_process_keeps_the_report(world) -> None:
    worker = world.worker(session_store=None)
    await world.begin(worker)
    assert await _report(world, worker) == "recorded"
    assert await world.prompts(worker, 1) == [True]


# ---- The route ----

@pytest.fixture
def tokens(monkeypatch):
    """Real tokens, through the real ``get_current_user`` and ``get_current_service``."""
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)

    def headers(caller: str, user: UUID | None) -> dict[str, str]:
        if caller == "nobody":
            return {}
        if caller == "the user":
            token = manager.create_access_token(str(user), roles=["user"])
        else:
            token = ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name=caller)
                                        ).create_service_token(caller, on_behalf_of=user and str(user)).token
        return {"Authorization": f"Bearer {token}"}
    return headers


async def _post(worker, headers: dict[str, str], body: dict) -> httpx.Response:
    app = create_application()
    app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: worker
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                 base_url="http://test") as client:
        return await client.post(ROUTE, json=body, headers=headers)


def _body(world, **changes) -> dict:
    return {"user_id": str(world.uid), "chat_session_id": str(CHAT), "level": "HIGH", "flags": ["self_harm"],
            "message_at": service_module._now().isoformat(), **changes}


async def test_the_orchestrator_reports_through_the_route(world, tokens) -> None:
    body = _body(world)
    response = await _post(world.worker(), tokens("orchestrator-service", world.uid), body)
    assert (response.status_code, response.json()) == (200, {"recorded": True})
    record, at = await _record(world), datetime.fromisoformat(body["message_at"])
    assert (record.current_risk, record.safety_flags, record.risk_chats) == (RiskLevel.HIGH, ["self_harm"], {CHAT: at})
    assert record.crisis_watch_until == at + timedelta(minutes=30)


@pytest.mark.parametrize("caller", ["nobody", "the user", "orchestrator-service", "safety-service", "therapy-service"])
async def test_nobody_but_the_orchestrator_for_its_user_gets_in(world, tokens, caller) -> None:
    """A service token that acts for no user is refused too, also that of the orchestrator."""
    headers = tokens(caller, world.uid if caller == "the user" else None)
    assert (await _post(world.worker(), headers, _body(world))).status_code == 401
    assert await _keys(world) == []


def _giving(value):
    return lambda: value


async def test_another_service_is_refused_also_when_it_may_act_for_users(world) -> None:
    """The route names the orchestrator itself, so a later grant to another service does not open it."""
    for name, status in (("safety-service", 403), (None, 403), ("orchestrator-service", 200)):
        user = AuthenticatedUser(user_id=str(world.uid), token_type=TokenType.SERVICE, roles=["user"], via_service=name)
        service = AuthenticatedService(service_name=name or "x", permissions=["service:write:therapy"],
                                       on_behalf_of=str(world.uid))
        given = {therapy_api.get_therapy_orchestrator: world.worker(), mw.get_current_user: user,
                 mw.get_current_service: service}
        app = create_application()
        app.dependency_overrides.update({dependency: _giving(value) for dependency, value in given.items()})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.post(ROUTE, json=_body(world))).status_code == status
        assert (await _keys(world) != []) is (status == 200)


async def test_a_report_for_another_user_than_the_delegated_one_is_refused(world, tokens) -> None:
    response = await _post(world.worker(), tokens("orchestrator-service", uuid4()), _body(world))
    assert response.status_code == 403 and await _keys(world) == []


async def test_a_report_can_carry_no_text(world, tokens) -> None:
    """What is no category code is left out, and an unknown field is ignored: neither gets into the record or a log."""
    canary = "synthetic words of the person"
    with capture_logs() as logs:
        response = await _post(world.worker(), tokens("orchestrator-service", world.uid),
                               _body(world, flags=[canary, "self_harm"], message=canary))
    assert response.status_code == 200 and (await _record(world)).safety_flags == ["self_harm"]
    assert canary not in str(logs) and canary not in await world.look._client.get(world.look._risk_key(world.uid))


@pytest.mark.parametrize("wrong", [
    {"level": "RED"}, {"level": None}, {"message_at": "2026-12-27T10:00:00"}, {"message_at": None},
    {"chat_session_id": "s1"}, {"flags": "self_harm"}, {"flags": ["self_harm"] * 65}])
async def test_a_report_that_cannot_be_read_is_refused(world, tokens, wrong) -> None:
    response = await _post(world.worker(), tokens("orchestrator-service", world.uid), _body(world, **wrong))
    assert response.status_code == 422 and await _keys(world) == []


async def test_the_route_tells_an_erasure_from_a_fault(world, tokens) -> None:
    """Neither is a 404: that is the answer of a service without the route."""
    worker, headers = world.worker(), tokens("orchestrator-service", world.uid)
    store, worker._session_store = worker._session_store, _Down()
    assert (await _post(worker, headers, _body(world))).status_code == 503
    worker._session_store = store
    await worker.erase_user_data(world.uid)
    gone = await _post(worker, headers, _body(world))
    assert (gone.status_code, gone.json()["detail"]["code"]) == (410, "USER_ERASED")


async def test_an_unexpected_error_is_a_500_without_its_text(world, tokens) -> None:
    class _Broken:
        async def take_risk_report(self, *args, **kwargs):
            raise RuntimeError("synthetic words")
    with capture_logs() as logs:
        response = await _post(_Broken(), tokens("orchestrator-service", world.uid), _body(world))
    assert response.status_code == 500 and "synthetic words" not in response.text + str(logs)


async def test_each_report_leaves_one_audit_row_of_ids(world, tokens, monkeypatch) -> None:
    rows = []

    async def _audit(event_type, **row):
        rows.append((event_type, row))
    monkeypatch.setattr(therapy_api, "audit", _audit)
    await _post(world.worker(), tokens("orchestrator-service", world.uid), _body(world))
    [(event, row)] = rows
    assert (event, row["actor_id"], row["subject_user_id"]) == (
        AuditEventType.PHI_WRITE, "orchestrator-service", str(world.uid))
    assert "HIGH" not in str(row) and "self_harm" not in str(row)


def test_the_edge_never_routes_the_report() -> None:
    caddy = (Path(__file__).resolve().parents[3] / "Caddyfile").read_text(encoding="utf-8")
    never = caddy.split("@never_routed path ")[1].split("\n")[0].split()
    assert any(ROUTE.startswith(prefix.rstrip("*")) for prefix in never)
    assert "therapy-service" not in caddy


def test_the_risk_flags_are_known_codes() -> None:
    assert CATEGORIES > SUICIDE_RISK_FLAGS


async def test_a_crisis_that_therapy_answers_goes_on_as_before(world) -> None:
    worker = world.worker()
    await world.begin(worker)
    await world.turn(worker, CRITICAL_TEXT)
    assert (await _record(world)).risk_chats == {} and len(world.publisher.events) == 1
    assert (await world.stored()).current_phase == SessionPhase.CLOSING


# ---- The clinical document ----

def test_the_clinical_document_says_what_a_lost_report_leaves() -> None:
    """Ruling 6: the bullets of WS-15.F5 shrink to a report that is lost, or not there yet, and so does the question."""
    document = (Path(__file__).resolve().parents[3] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
    rule = " ".join(document.split("*What the therapy service hears of.*")[1].split("\n**")[0].split())
    for part in ("by the messages that reach it, and by the reports of the orchestrator",
                 "at ELEVATED or above, or with one of the flags above",
                 "never what the person wrote",
                 "in every chat of the person, with the time of the message",
                 "A therapy session of that chat that was already there counts as the session in which the risk was seen",
                 "No reply waits for the report",
                 "A message that the safety check puts at HIGH or CRITICAL is reported at once, and so is a refused one",
                 "Any other message is reported when the agents of its turn have ended",
                 "normally when its reply is written",
                 "at most 20 seconds after its turn began",
                 "Until the report arrives, another chat of the person goes on as before",
                 "A report can be lost",
                 "When the orchestrator is killed before it has sent a report, no log says so",
                 "When a turn ends before it has an answer on whether a watch runs (it still waited for the safety check, for "
                 "an earlier message of the chat or for the answer of the store when the client left or the time was up), "
                 "and no other message of the chat has started one meanwhile, a LOW message stays LOW, and only a flag of it is reported",
                 "with the first message that reaches the therapy service while that watch runs",
                 "A lost report of an ELEVATED message, or of a refused one, changes nothing",
                 "For the clinician: may this stay for the pilot when a report is lost, and until one arrives"):
        assert part in rule, part
    for gone in ("does not change the therapy at all", "In the first three cases", "or must every such message",
                 "It is sent at once and normally arrives within a second", "before it has asked"):
        assert gone not in rule, gone
