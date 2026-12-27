"""WS-15.F2 / D-06: the crisis watch of a therapy session, and the resources in every answer to a turn at risk.

After a HIGH or CRITICAL message the watch holds for the next 3 user turns and 30 minutes and ends only when both have
passed, as in the orchestrator (WS-10.6) and in diagnosis (WS-16.6). Synthetic data; the texts at risk come from the
shared phrase set or from the constants of older tests.
"""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import fakeredis
import fakeredis.aioredis
import httpx
import pytest
from prometheus_client import REGISTRY
from pydantic import TypeAdapter, ValidationError
from structlog.testing import capture_logs

from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.response_generator import ResponseGenerator
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
    marker_key,
    merge_safety_fields,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.main import create_application
from services.therapy_service.src.schemas import RiskLevel, SessionPhase
from services.therapy_service.tests.runtime_fakes import AnsweringLLM, CapturingPublisher
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CHECK_IN,
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
    _Erasure,
    _orch,
    _store,
)
from services.therapy_service.tests.test_mvp_192_removed_sessions import _once
from services.therapy_service.tests.test_mvp_201_crisis_reply_integrity import HIGH_MESSAGE
from solace_clinical import crisis_resources, level_rank, screen_text
from solace_clinical.phrases import load_phrase_set
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_security.phi_codec import PHIDecryptError

START = datetime(2026, 1, 1, 12, tzinfo=UTC)
SECRET = "PHI-MARK"
TEXTS = {"calm": NORMAL, "elevated": ELEVATED_TEXT, "critical": CRITICAL_TEXT}
each_text = pytest.mark.parametrize("text", list(TEXTS.values()), ids=list(TEXTS))
each_crisis = pytest.mark.parametrize("crisis", [HIGH_MESSAGE, CRITICAL_TEXT], ids=["HIGH", "CRITICAL"])


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


@pytest.fixture(scope="module")
def low_text() -> str:
    return next(p.text for p in load_phrase_set().positive if screen_text(p.text).level is RiskLevel.LOW)


class _Clock:
    """The time of the crisis watch. Each look at it is a millisecond later, so no two watches start at once."""

    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        self.now += timedelta(milliseconds=1)
        return self.now

    def at(self, minutes: float) -> None:
        self.now = START + timedelta(minutes=minutes)


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(service_module, "_now", clock, raising=False)
    return clock


class _World:
    """The workers of one deployment, which share the stores, and one user with one session."""

    def __init__(self) -> None:
        self.uow, self.server, self.uid = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4()
        self.look, self.publisher = _store(self.server), CapturingPublisher()

    def worker(self, **kwargs):
        kwargs.setdefault("llm_client", AnsweringLLM())
        kwargs.setdefault("crisis_publisher", self.publisher.publish)
        return _orch(self.uow, self.server, user_data_erasure=_Erasure(self.uow, self.look), **kwargs)

    async def started(self, **kwargs):
        worker = self.worker(**kwargs)
        self.sid = (await worker.start_session(self.uid, uuid4(), {})).session_id
        return worker

    async def turn(self, worker, text: str = NORMAL, **kwargs):
        return await worker.process_message(self.sid, self.uid, text, [], **kwargs)

    async def post(
        self, worker, text: str = NORMAL, *, uid: UUID | None = None, locale: str | None = None, **body
    ) -> httpx.Response:
        """The same turn through the route."""
        uid = str(uid or self.uid)
        app = create_application()
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            user_id=uid, token_type=TokenType.SERVICE, roles=["user"], locale=locale)
        app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: worker
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                     base_url="http://test") as client:
            return await client.post(f"/api/v1/therapy/sessions/{self.sid}/message", json={
                "session_id": str(self.sid), "user_id": uid, "message": text, **body})


@pytest.fixture
def world(clock) -> _World:
    return _World()


def _lists(text: str, locale: str = "en-US") -> bool:
    return all(r["contact"] in text for r in crisis_resources(locale))


def _shows_resources(response: httpx.Response) -> bool:
    body = response.json()
    if response.status_code == 200:
        return _lists(body["response_text"])
    return isinstance(body["detail"], dict) and body["detail"].get("resources") == crisis_resources("en-US")


# ---- The window: 3 user turns and 30 minutes ----

@each_crisis
@pytest.mark.parametrize(("turn", "minutes", "watched"), [
    (1, 1, True), (3, 1, True), (4, 1, True), (4, 29, True), (4, 31, False),
    (1, 31, True), (3, 31, True), (5, 31, False),
])
async def test_the_watch_lasts_for_three_turns_and_thirty_minutes(world, clock, crisis, turn, minutes, watched) -> None:
    worker = await world.started()
    assert not _lists((await world.turn(worker)).response_text)
    await world.turn(worker, crisis)
    clock.at(minutes)
    for _ in range(turn - 1):
        await world.turn(worker)
    result = await world.turn(worker)
    assert result.success is True and _lists(result.response_text) is watched
    assert result.response_text.startswith("a reply") and result.risk_level == RiskLevel.NONE
    assert len(world.publisher.events) == 1  # the watch pages nobody


async def test_a_second_crisis_inside_the_watch_starts_it_again(world, clock) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    clock.at(20)
    for text in (NORMAL, NORMAL, HIGH_MESSAGE, NORMAL, NORMAL, NORMAL):
        await world.turn(worker, text)
    clock.at(49)
    assert _lists((await world.turn(worker)).response_text)
    clock.at(51)
    assert not _lists((await world.turn(worker)).response_text)
    assert len(world.publisher.events) == 2  # one for each crisis message


async def test_an_elevated_message_starts_no_watch_and_does_not_prolong_one(world, clock) -> None:
    worker = await world.started()
    assert _lists((await world.turn(worker, ELEVATED_TEXT)).response_text)
    assert not _lists((await world.turn(worker)).response_text)
    assert world.publisher.events == []
    await world.turn(worker, CRITICAL_TEXT)
    clock.at(29)
    for text in (NORMAL, NORMAL, ELEVATED_TEXT):
        assert _lists((await world.turn(worker, text)).response_text)
    clock.at(31)
    assert not _lists((await world.turn(worker)).response_text)
    assert len(world.publisher.events) == 1


async def test_the_watch_never_starts_again_by_itself(world, clock) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    clock.at(31)
    for _ in range(3):
        await world.turn(worker)
    clock.at(2)  # a clock that goes back: the turns are used up, and the time is not
    assert _lists((await world.turn(worker)).response_text)
    clock.at(32)
    assert not _lists((await world.turn(worker)).response_text)


async def test_a_low_message_counts_as_elevated_only_during_the_watch(world, clock, low_text) -> None:
    worker = await world.started()
    before = await world.turn(worker, low_text)
    assert before.risk_level == RiskLevel.LOW and not _lists(before.response_text)
    await world.turn(worker, CRITICAL_TEXT)
    during = await world.turn(worker, low_text)
    assert during.risk_level == RiskLevel.ELEVATED and _lists(during.response_text)
    assert during.risk_categories == before.risk_categories and during.safety_alerts == []
    assert len(world.publisher.events) == 1
    clock.at(31)
    for _ in range(3):
        await world.turn(worker)
    assert (await world.turn(worker, low_text)).risk_level == RiskLevel.LOW


async def test_the_resources_of_the_watch_follow_the_locale(world) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT, locale="fr-FR")
    text = (await world.turn(worker, locale="fr-FR")).response_text
    assert _lists(text, "fr-FR") and not _lists(text, "en-US")


async def test_a_crisis_during_a_calm_turn_loses_none_of_its_turns(world, clock) -> None:
    """The calm turn began before the crisis, so it is not one of the three turns after it. It shows the resources."""
    llm = AnsweringLLM()
    worker = await world.started(llm_client=llm)

    async def _crisis() -> None:
        await world.turn(worker, CRITICAL_TEXT)
    _once(llm, "generate", before=_crisis)
    assert _lists((await world.turn(worker)).response_text)
    clock.at(31)
    seen = [_lists((await world.turn(worker)).response_text) for _ in range(4)]
    assert seen == [True, True, True, False]


# ---- The check-in without an LLM ----

async def test_the_checkin_ends_with_the_watch_and_the_stored_risk_stays(world, clock) -> None:
    """D-06 has no permanent lock: without an LLM every later reply of the session was the same check-in."""
    worker = await world.started(llm_client=None)
    await world.turn(worker, CRITICAL_TEXT)
    clock.at(31)
    for _ in range(3):
        result = await world.turn(worker)
        assert CHECK_IN in result.response_text and _lists(result.response_text)
    after = await world.turn(worker)
    assert CHECK_IN not in after.response_text and after.success is True
    assert "Say whether you feel safe right now" not in after.next_steps
    assert (await world.look.get_session(world.sid)).current_risk == RiskLevel.CRITICAL
    again = await world.turn(worker, ELEVATED_TEXT)
    assert CHECK_IN in again.response_text and _lists(again.response_text)


async def test_the_checkin_of_a_risk_without_a_known_watch_goes_on(world, clock) -> None:
    worker = await world.started(llm_client=None)
    worker._session_manager.get_session(world.sid).current_risk = RiskLevel.HIGH
    clock.at(60 * 24)
    for _ in range(5):
        assert CHECK_IN in (await world.turn(worker)).response_text


@pytest.mark.parametrize(("turn", "minutes", "expected"), [
    (1, 1, True), (3, 1, True), (4, 1, True), (4, 29, True), (4, 31, False),
    (1, 31, True), (3, 31, True), (5, 31, False),
])
async def test_the_checkin_of_an_elevated_risk_ends_as_well(world, clock, turn, minutes, expected) -> None:
    """The ruling of 2026-12-24: it follows the last turn at ELEVATED or above for 3 user turns and 30 minutes."""
    worker = await world.started(llm_client=None)
    await world.turn(worker)
    assert CHECK_IN in (await world.turn(worker, ELEVATED_TEXT)).response_text
    clock.at(minutes)
    for _ in range(turn - 1):
        await world.turn(worker)
    result = await world.turn(worker)
    assert result.success is True and world.publisher.events == []
    assert (CHECK_IN in result.response_text) is _lists(result.response_text) is expected
    assert (result.next_steps == ResponseGenerator.generate_safety_next_steps()) is expected
    assert (await world.look.get_session(world.sid)).current_risk == RiskLevel.ELEVATED


async def test_an_elevated_message_after_the_watch_has_its_own_checkin_and_no_watch(world, clock) -> None:
    worker = await world.started(llm_client=None)
    await world.turn(worker, CRITICAL_TEXT)
    clock.at(31)
    for _ in range(3):
        await world.turn(worker)
    assert CHECK_IN not in (await world.turn(worker)).response_text
    await world.turn(worker, ELEVATED_TEXT)
    clock.at(62)
    seen = [CHECK_IN in (await world.turn(worker)).response_text for _ in range(4)]
    assert seen == [True, True, True, False]
    await world.turn(worker, ELEVATED_TEXT)
    worker._llm_client = AnsweringLLM()
    assert not _lists((await world.turn(worker)).response_text)  # no crisis watch
    assert len(world.publisher.events) == 1


async def test_an_elevated_message_inside_the_watch_prolongs_the_checkin_only(world, clock) -> None:
    worker = await world.started(llm_client=None)
    await world.turn(worker, CRITICAL_TEXT)
    clock.at(20)
    for text in (NORMAL, NORMAL, ELEVATED_TEXT, NORMAL, NORMAL, NORMAL):
        await world.turn(worker, text)
    clock.at(49)
    assert CHECK_IN in (await world.turn(worker)).response_text
    worker._llm_client = AnsweringLLM()
    assert not _lists((await world.turn(worker)).response_text)
    worker._llm_client = None
    clock.at(51)
    assert CHECK_IN not in (await world.turn(worker)).response_text


async def test_a_message_does_not_count_for_what_it_starts_itself(world, monkeypatch) -> None:
    """Also when the clock is too coarse to tell two moments of one turn apart."""
    monkeypatch.setattr(service_module, "_now", lambda: START)
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.turn(worker, ELEVATED_TEXT)
    stored = await world.look.get_session(world.sid)
    assert (stored.crisis_watch_turns_left, stored.checkin_turns_left) == (2, 3)


async def test_the_checkin_and_its_count_are_shared_by_two_workers_and_survive_a_restart(world, clock) -> None:
    here, there = await world.started(llm_client=None), world.worker(llm_client=None)
    await world.turn(there)  # it has a copy from before the message at risk
    await world.turn(here, ELEVATED_TEXT)
    clock.at(31)
    for worker in (there, here, world.worker(llm_client=None)):
        assert CHECK_IN in (await world.turn(worker)).response_text
    for worker in (here, there, world.worker(llm_client=None)):
        assert CHECK_IN not in (await world.turn(worker)).response_text


@pytest.mark.parametrize("text", [ELEVATED_TEXT, CRITICAL_TEXT], ids=["elevated", "critical"])
async def test_the_checkin_of_an_old_stored_risk_goes_on(world, clock, text) -> None:
    """A blob without the fields: nobody knows when the risk was, so it counts as inside."""
    await world.turn(await world.started(llm_client=None), text)
    key = world.look._session_key(world.sid)
    stored = json.loads(await world.look._client.get(key))
    old = {name: value for name, value in stored.items() if not name.startswith(("crisis_watch_", "checkin_"))}
    assert len(old) < len(stored)
    await world.look._client.set(key, json.dumps(old))
    await world.look._client.delete(world.look._risk_key(world.uid))  # that version did not write it either
    clock.at(60 * 24)
    worker = world.worker(llm_client=None)
    for _ in range(5):
        assert CHECK_IN in (await world.turn(worker)).response_text


@pytest.mark.parametrize("plan", ["missing", "unreadable"])
async def test_without_a_plan_the_checkin_ends_as_well(world, clock, plan) -> None:
    """After it the caller learns that the plan is gone, and can start a new session."""
    worker = await world.started()
    await world.turn(worker, ELEVATED_TEXT)
    clock.at(31)

    async def _no_plan(*args, **kwargs):
        if plan == "unreadable":
            raise ConnectionError(SECRET)
    worker._get_plan = _no_plan
    for _ in range(3):
        result = await world.turn(worker)
        assert CHECK_IN in result.response_text and result.degraded == ["treatment_plan_unavailable"]
    if plan == "missing":
        assert (await world.turn(worker)).error_code == "TREATMENT_PLAN_NOT_FOUND"
    else:
        with pytest.raises(ConnectionError):
            await world.turn(worker)
    assert CHECK_IN in (await world.turn(worker, ELEVATED_TEXT)).response_text


async def test_a_turn_without_a_plan_counts_for_the_watch(world, clock) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    clock.at(31)
    get_plan = worker._get_plan

    async def _no_plan(*args, **kwargs):
        return None
    worker._get_plan = _no_plan
    for left in (2, 1):
        assert _lists((await world.turn(worker)).response_text)
        assert worker._session_manager.get_session(world.sid).crisis_watch_turns_left == left
    worker._get_plan = get_plan
    assert [_lists((await world.turn(worker)).response_text) for _ in range(2)] == [True, False]


async def test_an_elevated_message_that_could_not_be_stored_still_starts_the_checkin(world) -> None:
    await world.started()
    worker = world.worker(llm_client=None)
    store, worker._session_store = worker._session_store, _DownStore()
    assert CHECK_IN in (await world.turn(worker, ELEVATED_TEXT)).response_text
    worker._session_store = store
    assert CHECK_IN in (await world.turn(worker)).response_text
    stored = await world.look.get_session(world.sid)
    assert (stored.current_risk, stored.crisis_watch_until) == (RiskLevel.ELEVATED, None)


# ---- Two workers, a restart and an old blob ----

async def test_the_watch_and_its_count_are_shared_by_two_workers_and_survive_a_restart(world, clock) -> None:
    here, there = await world.started(), world.worker()
    await world.turn(there)  # it has a copy from before the crisis
    await world.turn(here, CRITICAL_TEXT)
    clock.at(31)
    assert _lists((await world.turn(there)).response_text)
    assert _lists((await world.turn(here)).response_text)
    assert _lists((await world.turn(world.worker())).response_text)  # a restart
    for worker in (here, there, world.worker()):
        assert not _lists((await world.turn(worker)).response_text)
    assert len(world.publisher.events) == 1


async def test_a_write_of_a_copy_from_before_the_crisis_keeps_the_watch(world, clock) -> None:
    here, llm = await world.started(), AnsweringLLM()
    there = world.worker(llm_client=llm)

    async def _crisis() -> None:
        await world.turn(here, CRITICAL_TEXT)
    _once(llm, "generate", before=_crisis)
    await world.turn(there)  # its last write meets the crisis of the other worker
    stored = await world.look.get_session(world.sid)
    assert stored.crisis_watch_turns_left == 3 and stored.crisis_watch_until > START + timedelta(minutes=30)


@pytest.mark.parametrize("lost", ["store", "restart"])
async def test_a_crisis_that_could_not_be_stored_still_starts_the_watch(world, clock, lost) -> None:
    """The store was down for the crisis, and this worker had no copy of the session."""
    await world.started()
    worker = world.worker()
    store = worker._session_store
    worker._session_store = _DownStore()
    crisis = await world.turn(worker, CRITICAL_TEXT)
    assert crisis.degraded == ["session_store_unavailable"] and _lists(crisis.response_text)
    if lost == "store":  # still down: the next message is answered, and not with a bare error
        result = await world.turn(worker)
        assert result.success is True and _lists(result.response_text)
        assert result.degraded == ["session_store_unavailable", "therapy_turn_failed"]
    worker._session_store = store
    assert _lists((await world.turn(worker)).response_text)
    stored = await world.look.get_session(world.sid)
    assert stored.current_risk == RiskLevel.CRITICAL
    assert set(stored.safety_flags) == screen_text(CRITICAL_TEXT).categories
    assert stored.crisis_watch_until is not None and len(world.publisher.events) == 1


@pytest.mark.parametrize(("minutes", "answered"), [(29, 5), (31, 3)])
async def test_the_turns_count_also_while_the_session_cannot_be_read(world, clock, minutes, answered) -> None:
    await world.started()
    worker = world.worker()
    store, worker._session_store = worker._session_store, _DownStore()
    await world.turn(worker, CRITICAL_TEXT)
    clock.at(minutes)
    for _ in range(answered):
        assert _lists((await world.turn(worker)).response_text)
    clock.at(31)
    with pytest.raises(ConnectionError):
        await world.turn(worker)
    worker._session_store = store
    result = await world.turn(worker)
    assert result.success is True and not _lists(result.response_text)
    assert (await world.look.get_session(world.sid)).current_risk == RiskLevel.CRITICAL


async def test_two_crises_that_could_not_be_stored_keep_the_higher_risk(world) -> None:
    await world.started()
    worker = world.worker()
    store, worker._session_store = worker._session_store, _DownStore()
    await world.turn(worker, CRITICAL_TEXT)
    await world.turn(worker, HIGH_MESSAGE)
    worker._session_store = store
    await world.turn(worker)
    stored = await world.look.get_session(world.sid)
    assert stored.current_risk == RiskLevel.CRITICAL
    assert set(stored.safety_flags) == screen_text(CRITICAL_TEXT).categories | screen_text(HIGH_MESSAGE).categories


async def test_the_crises_that_wait_for_their_session_are_bounded_and_go_with_an_erasure(world, monkeypatch) -> None:
    monkeypatch.setattr(service_module, "MAX_UNSTORED_CRISES", 2, raising=False)
    worker = await world.started()
    worker._session_store = _DownStore()
    for _ in range(3):
        await worker.process_message(uuid4(), world.uid, CRITICAL_TEXT, [])
    assert len(worker._unstored_crises) == 2
    await worker.purge_user_caches(world.uid)
    assert len(worker._unstored_crises) == 0


async def test_an_old_stored_session_has_no_watch(world) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    key = world.look._session_key(world.sid)
    old = json.loads(await world.look._client.get(key))
    assert old.pop("crisis_watch_turns_left") == 3 and old.pop("crisis_watch_until")
    await world.look._client.set(key, json.dumps(old))
    await world.look._client.delete(world.look._risk_key(world.uid))  # that version did not write it either
    result = await world.turn(world.worker())
    assert result.success is True and not _lists(result.response_text)
    stored = await world.look.get_session(world.sid)
    assert (stored.crisis_watch_turns_left, stored.crisis_watch_until) == (0, None)


@pytest.mark.parametrize(("ours", "theirs", "merged"), [
    ((0, None), (3, 30), (3, 30)), ((3, 30), (0, None), (3, 30)), ((0, None), (0, None), (0, None)),
    ((1, 30), (3, 45), (3, 45)), ((3, 45), (1, 30), (3, 45)),  # the newest watch, whoever has it
    ((2, 30), (1, 30), (1, 30)), ((0, 30), (3, 30), (0, 30)),  # one watch: both have counted real turns
])
@pytest.mark.parametrize("window", ["crisis_watch", "checkin"])
def test_the_merge_keeps_the_newest_watch(ours, theirs, merged, window) -> None:
    def _fields(watch) -> dict:
        turns, minutes = watch
        until = None if minutes is None else START + timedelta(minutes=minutes)
        return {f"{window}_turns_left": turns, f"{window}_until": until}
    target = SessionState(**_fields(ours))
    merge_safety_fields(target, SessionState(**_fields(theirs)))
    other = "checkin" if window == "crisis_watch" else "crisis_watch"
    assert {name: getattr(target, name) for name in _fields(merged)} == _fields(merged)
    assert (getattr(target, f"{other}_turns_left"), getattr(target, f"{other}_until")) == (0, None)


async def test_a_write_at_an_equal_version_takes_over_the_stored_watch() -> None:
    """A key that was created again reaches a version that another worker knows from a lost write."""
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store, sid, uid = RedisSessionRepository(client=client), uuid4(), uuid4()
    await store.save_session_cas_merge(SessionState(
        session_id=sid, user_id=uid, crisis_watch_turns_left=2, crisis_watch_until=START,
        checkin_turns_left=1, checkin_until=START))
    ours = SessionState(session_id=sid, user_id=uid, version=1)
    assert await store.try_save_session(ours) is True
    assert (ours.crisis_watch_turns_left, ours.crisis_watch_until) == (2, START)
    assert (ours.checkin_turns_left, ours.checkin_until) == (1, START)


# ---- Each kind of failure ----

class _DownStore:
    """A Redis that does not answer."""

    def __getattr__(self, name):
        async def _call(*args, **kwargs):
            raise ConnectionError(SECRET)
        return _call


async def _unknown(world, worker):
    world.sid = uuid4()
    return worker


async def _ended_here(world, worker):
    await worker.end_session(world.sid, world.uid)
    return worker


async def _ended_elsewhere(world, worker):
    await world.worker().end_session(world.sid, world.uid)
    return worker


async def _ended_before_a_restart(world, worker):
    await worker.end_session(world.sid, world.uid)
    return world.worker()


async def _deleted_elsewhere(world, worker):
    await world.worker().delete_session(world.sid)
    return world.worker()


async def _erased_here(world, worker):
    await worker.erase_user_data(world.uid)
    return worker


async def _erased_elsewhere(world, worker):
    await world.worker().erase_user_data(world.uid)
    return world.worker()


async def _store_down_after_a_restart(world, worker):
    return world.worker(session_store=_DownStore())


async def _undecipherable_after_a_restart(world, worker):
    worker = world.worker()

    async def _raise(session_id):
        raise PHIDecryptError(SECRET)
    worker._session_store.get_session = _raise
    return worker


async def _selector_broken(world, worker):
    async def _raise(**kwargs):
        raise RuntimeError(SECRET)
    worker._technique_selector.select_technique = _raise
    worker._session_manager.get_session(world.sid).current_phase = SessionPhase.WORKING
    return worker


async def _domain_value_error(world, worker):
    """On this turn a ``ValueError`` of our own code is no fault of the caller either."""
    def _raise(*args, **kwargs):
        raise ValueError(SECRET)
    worker._session_manager.calculate_engagement_score = _raise
    return worker


FAILURES = {
    "unknown": (_unknown, 404), "ended-here": (_ended_here, 404), "ended-elsewhere": (_ended_elsewhere, 404),
    "ended-before-a-restart": (_ended_before_a_restart, 404), "deleted-elsewhere": (_deleted_elsewhere, 404),
    "erased-here": (_erased_here, 404), "erased-elsewhere": (_erased_elsewhere, 404),
    "store-down-after-a-restart": (_store_down_after_a_restart, 500),
    "undecipherable-after-a-restart": (_undecipherable_after_a_restart, 404), "selector-broken": (_selector_broken, 500),
    "value-error": (_domain_value_error, 400),
}
# An erased user, or a session that nobody can decrypt: nobody can say any more whether a watch was running.
UNKNOWABLE = ("erased-here", "erased-elsewhere", "undecipherable-after-a-restart")
each_failure = pytest.mark.parametrize("failure", list(FAILURES))


@each_text
@each_failure
async def test_every_answer_to_a_message_at_risk_has_the_resources(world, failure, text) -> None:
    fail, calm_status = FAILURES[failure]
    worker = await fail(world, await world.started())
    response = await world.post(worker, text)
    at_risk = text != NORMAL
    assert _shows_resources(response) is (at_risk or failure in UNKNOWABLE)
    assert len(world.publisher.events) == (text == CRITICAL_TEXT)
    assert SECRET not in response.text
    if at_risk:
        assert response.status_code in ((200, 404) if calm_status == 404 else (200,))
        risk = response.json() if response.status_code == 200 else response.json()["detail"]
        assert risk["risk_level"] == screen_text(text).level.value
    else:
        assert response.status_code == calm_status


@pytest.mark.parametrize("failure", [f for f in FAILURES if f not in ("unknown", "store-down-after-a-restart")])
async def test_a_calm_message_that_fails_inside_the_watch_has_the_resources(world, clock, failure) -> None:
    fail, calm_status = FAILURES[failure]
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    response = await world.post(await fail(world, worker))
    assert _shows_resources(response) and SECRET not in response.text
    assert response.status_code == (404 if calm_status == 404 else 200)
    assert len(world.publisher.events) == 1


@pytest.mark.parametrize("failure", ["ended-here", "ended-elsewhere", "ended-before-a-restart"])
async def test_a_calm_message_to_an_ended_session_after_the_watch_has_no_resources(world, clock, failure) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    clock.at(31)
    for _ in range(3):
        await world.turn(worker)
    response = await world.post(await FAILURES[failure][0](world, worker))
    assert response.status_code == 404 and not _shows_resources(response)


async def test_a_crisis_to_an_ended_session_is_followed_by_the_watch_as_well(world, clock) -> None:
    worker = await _ended_here(world, await world.started())
    assert _shows_resources(await world.post(worker, CRITICAL_TEXT))
    response = await world.post(worker)
    assert response.status_code == 404 and _shows_resources(response)


REMOVALS = ("ended-here", "ended-elsewhere", "ended-before-a-restart", "deleted-elsewhere")


@pytest.mark.parametrize("minutes", [29, 31])
@pytest.mark.parametrize("failure", REMOVALS)
async def test_only_the_time_ends_the_watch_of_a_removed_session(world, clock, failure, minutes) -> None:
    """Its turns cannot be counted any more, so they must not keep the watch for as long as somebody remembers it."""
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    worker = await FAILURES[failure][0](world, worker)
    clock.at(minutes)
    for _ in range(4):
        response = await world.post(worker)
        assert response.status_code == 404 and _shows_resources(response) is (minutes == 29)


@pytest.mark.parametrize("gone", ["ended", "unstored-then-lost"])
async def test_a_kept_crisis_of_a_session_that_is_gone_ends_with_its_time(world, clock, gone) -> None:
    await world.started()
    worker = world.worker()
    if gone == "ended":
        await worker.end_session(world.sid, world.uid)
        await world.turn(worker, CRITICAL_TEXT)
    else:  # the store was down, and has lost the session since: nobody has removed it
        store, worker._session_store = worker._session_store, _DownStore()
        await world.turn(worker, CRITICAL_TEXT)
        worker._session_store = store
        await store._client.delete(store._session_key(world.sid))
    assert len(worker._unstored_crises) == 1
    clock.at(29)
    for _ in range(4):
        assert _shows_resources(await world.post(worker))
    clock.at(31)
    for _ in range(2):
        response = await world.post(worker)
        assert response.status_code == 404 and not _shows_resources(response)
    assert len(worker._unstored_crises) == 0


# ---- A crisis that is not in the stored copy when the session is removed ----

async def _overtaken_by_an_end(world, worker):
    """Another worker ends the session between the read and the write of the crisis turn."""
    async def _end() -> None:
        assert (await world.worker().end_session(world.sid, world.uid)).success
    _once(worker._session_store, "save_session_cas_merge", before=_end)
    await world.turn(worker, CRITICAL_TEXT)


async def _not_written(world, worker) -> None:
    store, worker._session_store = worker._session_store, _DownStore()
    assert "session_persist_failed" in (await world.turn(worker, CRITICAL_TEXT)).degraded
    worker._session_store = store


async def _not_written_then_ended(world, worker):
    await _not_written(world, worker)
    assert (await worker.end_session(world.sid, world.uid)).success


async def _not_written_then_deleted(world, worker):
    await _not_written(world, worker)
    await worker.delete_session(world.sid)


async def _not_written_and_lost_then_ended(world, worker):
    """Redis comes back empty: the marker of the removal is made without a stored copy."""
    await _not_written(world, worker)
    await world.look._client.flushall()
    assert (await worker.end_session(world.sid, world.uid)).success


async def _not_read(world, worker, text: str = CRITICAL_TEXT, uid: UUID | None = None) -> None:
    """This worker had no copy, so the crisis waits outside of the session."""
    worker._session_manager.delete_session(world.sid)
    store, worker._session_store = worker._session_store, _DownStore()
    await worker.process_message(world.sid, uid or world.uid, text, [])
    worker._session_store = store


async def _not_read_then_ended(world, worker):
    await _not_read(world, worker)
    assert (await worker.end_session(world.sid, world.uid)).success


async def _not_read_then_ended_elsewhere(world, worker):
    """The worker that ends the session knows nothing of the crisis."""
    await _not_read(world, worker)
    await _ended_elsewhere(world, worker)


async def _not_read_then_ended_elsewhere_and_here(world, worker):
    await _not_read_then_ended_elsewhere(world, worker)
    assert (await worker.end_session(world.sid, world.uid)).success


async def _not_read_then_deleted(world, worker):
    await _not_read(world, worker)
    await worker.delete_session(world.sid)


async def _not_read_then_deleted_elsewhere(world, worker):
    await _not_read(world, worker)
    await _deleted_elsewhere(world, worker)


async def _sent_after_the_end(world, worker):
    assert (await worker.end_session(world.sid, world.uid)).success
    await world.turn(worker, CRITICAL_TEXT)


@pytest.mark.parametrize("order", [
    _overtaken_by_an_end, _not_written_then_ended, _not_written_then_deleted, _not_written_and_lost_then_ended,
    _not_read_then_ended, _not_read_then_ended_elsewhere, _not_read_then_ended_elsewhere_and_here,
    _not_read_then_deleted, _not_read_then_deleted_elsewhere, _sent_after_the_end], ids=lambda order: order.__name__.strip("_"))
async def test_a_removal_keeps_a_watch_that_was_not_stored(world, clock, order) -> None:
    worker = await world.started()
    await world.turn(worker)
    await order(world, worker)
    workers = (worker, world.worker())
    clock.at(29)
    for each in workers:
        response = await world.post(each)
        assert response.status_code == 404 and _shows_resources(response)
        assert not _shows_resources(await world.post(each, uid=uuid4()))
    if "deleted" not in order.__name__:
        assert (await world.uow.sessions.get(world.sid)).current_risk == RiskLevel.CRITICAL
    clock.at(31)
    for each in workers:
        assert not _shows_resources(await world.post(each))
    assert len(world.publisher.events) == 1


@pytest.mark.parametrize("order", [_not_read_then_ended_elsewhere_and_here, _not_read_then_deleted],
                         ids=lambda order: order.__name__.strip("_"))
async def test_a_removal_tells_the_others_of_a_kept_crisis_at_once(world, order) -> None:
    """No other message comes to the worker that keeps the crisis."""
    worker = await world.started()
    await order(world, worker)
    assert _shows_resources(await world.post(world.worker()))


@pytest.mark.parametrize("minutes", [1, 31])
@pytest.mark.parametrize("text", [ELEVATED_TEXT, CRITICAL_TEXT], ids=["elevated", "critical"])
@pytest.mark.parametrize("known", ["marker", "marker-expired", "cached-again"])
async def test_a_calm_message_brings_a_kept_risk_into_the_record(world, clock, known, text, minutes) -> None:
    """Another worker has ended the session. The risk does not go with its time, but only once the record has it."""
    worker = await world.started()
    await _not_read(world, worker, text)
    if known == "cached-again":  # by a request that is no message
        assert await worker._load_session(world.sid) is not None
    await _ended_elsewhere(world, worker)
    assert (await world.uow.sessions.get(world.sid)).current_risk == RiskLevel.NONE
    if known == "marker-expired":
        await world.look._client.delete(marker_key("removal", world.sid))
    clock.at(minutes)
    result = await world.turn(worker)
    assert result.error_code == "SESSION_NOT_FOUND" and result.degraded == []
    record = await world.uow.sessions.get(world.sid)
    assert record.current_risk == screen_text(text).level
    assert set(record.safety_flags) == screen_text(text).categories
    assert (len(worker._unstored_crises) == 1) is (minutes == 1 and text == CRITICAL_TEXT)


@pytest.mark.parametrize("known", ["marker", "marker-expired"])
async def test_a_kept_crisis_stays_until_the_record_has_it(world, clock, monkeypatch, known) -> None:
    monkeypatch.setattr(service_module, "RECORD_RETRY_PAUSES_SECONDS", (), raising=True)
    worker = await world.started()
    await _not_read_then_ended_elsewhere(world, worker)
    if known == "marker-expired":
        await world.look._client.delete(marker_key("removal", world.sid))
    clock.at(31)
    save, world.uow.sessions.save = world.uow.sessions.save, _DownStore().save
    result = await world.turn(worker)
    assert result.error_code == "SESSION_NOT_FOUND" and result.degraded == ["session_persist_failed"]
    assert len(worker._unstored_crises) == 1
    world.uow.sessions.save = save
    assert (await world.turn(worker)).degraded == []
    assert (await world.uow.sessions.get(world.sid)).current_risk == RiskLevel.CRITICAL
    assert len(worker._unstored_crises) == 0


async def test_a_risk_that_is_kept_while_an_older_one_is_recorded_stays(world, clock) -> None:
    worker = await world.started()
    await _not_read_then_ended_elsewhere(world, worker)
    clock.at(31)

    async def _another_message() -> None:
        worker._keep_crisis(world.sid, world.uid, screen_text(ELEVATED_TEXT))
    _once(worker._session_store, "raise_removed", before=_another_message)
    for waiting in (1, 0):
        await world.turn(worker)
        assert len(worker._unstored_crises) == waiting
    flags = (await world.uow.sessions.get(world.sid)).safety_flags
    assert set(flags) == screen_text(ELEVATED_TEXT).categories | screen_text(CRITICAL_TEXT).categories


@pytest.mark.parametrize("then", ["message", "end", "delete"])
async def test_the_kept_crisis_of_a_stranger_does_not_reach_a_removed_session(world, then) -> None:
    worker, stranger = await world.started(), uuid4()
    await _not_read(world, worker, uid=stranger)
    if then != "delete":
        await _ended_elsewhere(world, worker)
    if then == "message":
        await worker.process_message(world.sid, stranger, NORMAL, [])
    elif then == "end":
        assert (await worker.end_session(world.sid, world.uid)).success
    else:
        await worker.delete_session(world.sid)
    marker = json.loads(await world.look._client.get(marker_key("removal", world.sid)))
    assert marker["risk"] == "NONE" and marker["flags"] == [] and "crisis_watch_until" not in marker
    if then != "delete":
        assert (await world.uow.sessions.get(world.sid)).current_risk == RiskLevel.NONE


async def test_the_write_of_a_crisis_after_this_worker_forgot_the_session_keeps_the_watch(world) -> None:
    worker = await world.started()
    session = worker._session_manager.get_session(world.sid)
    await _ended_here(world, worker)
    worker._apply_screen(session, screen_text(CRITICAL_TEXT))
    assert await worker._persist_session(session, crisis=True) is True
    for each in (worker, world.worker()):
        assert _shows_resources(await world.post(each))


async def test_the_crisis_of_a_stranger_starts_no_watch_for_the_owner_of_a_removed_session(world) -> None:
    worker = await _ended_here(world, await world.started())
    assert _shows_resources(await world.post(worker, CRITICAL_TEXT, uid=uuid4()))
    for each in (worker, world.worker()):
        response = await world.post(each)
        assert response.status_code == 404 and not _shows_resources(response)


async def test_the_marker_of_a_removed_session_keeps_the_latest_watch(world, clock) -> None:
    await world.started()
    store, sid, uid = world.look, world.sid, world.uid
    await store.remove_session(sid)

    async def _raise(minutes) -> bool:
        until = None if minutes is None else START + timedelta(minutes=minutes)
        await store.raise_removed(sid, RiskLevel.NONE, [], [SessionState(crisis_watch_until=until), SessionState()])
        return await store.removed_watch_runs(sid, uid)
    clock.at(40)
    assert [await _raise(minutes) for minutes in (None, 30, 45, 30, None)] == [False, False, True, True, True]
    assert await store.is_owner(sid, uid) is True


@pytest.mark.parametrize("marker", ["no-answer", "old"])
async def test_a_marker_that_does_not_tell_of_the_watch(world, marker) -> None:
    """Without an answer nobody can say that no watch runs. A marker of an older release tells of none."""
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    worker = await _ended_before_a_restart(world, worker)
    # Without the record of the person, which an older release does not write and which tells of the watch as well (WS-15.F5).
    assert await world.look._client.delete(world.look._risk_key(world.uid)) == 1
    if marker == "old":
        key = marker_key("removal", world.sid)
        value = json.loads(await world.look._client.get(key))
        del value["crisis_watch_until"]
        await world.look._client.set(key, json.dumps(value))
    else:
        worker._session_store.removed_watch_runs = _DownStore().removed_watch_runs
    response = await world.post(worker)
    assert response.status_code == 404 and _shows_resources(response) is (marker == "no-answer")


@pytest.mark.parametrize("failure", ["live", "ended-elsewhere", "ended-before-a-restart"])
async def test_a_stranger_does_not_learn_of_the_watch(world, failure) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    if failure != "live":
        worker = await FAILURES[failure][0](world, worker)
    response = await world.post(worker, uid=uuid4())
    assert response.status_code in (403, 404) and set(response.json()["detail"]) == {"code", "message"}


# ---- The unexpected exception ----

def _failed_turns(level: str) -> float:
    return REGISTRY.get_sample_value("solace_therapy_failed_turns_total", {"level": level}) or 0.0


@pytest.mark.parametrize("text", [ELEVATED_TEXT, CRITICAL_TEXT], ids=["elevated", "critical"])
async def test_an_unexpected_exception_is_logged_by_type_counted_and_answered(world, text) -> None:
    worker, level = await world.started(), screen_text(text).level

    def _raise(*args, **kwargs):
        raise KeyError(SECRET)
    worker._session_manager.update_state = _raise
    before = _failed_turns(level.value)
    with capture_logs() as logs:
        result = await world.turn(worker, text, locale="fr-FR")
    assert (result.success, result.risk_level) == (True, level)
    assert _lists(result.response_text, "fr-FR") and result.degraded == ["therapy_turn_failed"] and result.next_steps
    assert result.risk_categories == sorted(screen_text(text).categories)
    assert result.safety_alerts == (result.risk_categories if text == CRITICAL_TEXT else [])
    assert (CHECK_IN in result.response_text) is (text == ELEVATED_TEXT)
    [entry] = [e for e in logs if e["event"] == "therapy_turn_failed"]
    assert (entry["log_level"], entry["error_type"]) == ("error", "KeyError")
    assert SECRET not in str(logs) and text not in str(logs)
    assert _failed_turns(level.value) == before + 1
    assert len(world.publisher.events) == (text == CRITICAL_TEXT)


async def test_a_crisis_that_fails_before_its_page_is_still_paged_once(world, monkeypatch) -> None:
    worker = await world.started()

    def _raise(*args, **kwargs):
        raise RuntimeError(SECRET)
    monkeypatch.setattr(worker, "_apply_screen", _raise)
    result = await world.turn(worker, CRITICAL_TEXT)
    assert _lists(result.response_text) and len(world.publisher.events) == 1


async def test_a_calm_turn_without_a_watch_still_raises_its_error(world) -> None:
    worker = await _domain_value_error(world, await world.started())
    before = _failed_turns("NONE")
    with pytest.raises(ValueError):
        await world.turn(worker)
    assert _failed_turns("NONE") == before


async def test_a_turn_that_is_cancelled_is_not_answered(world) -> None:
    worker, waiting = await world.started(), asyncio.Event()

    async def _hang(**kwargs):
        waiting.set()
        await asyncio.Event().wait()
    worker._llm_client.generate = _hang
    turn = asyncio.create_task(world.turn(worker, ELEVATED_TEXT))
    await waiting.wait()
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn


async def test_the_watch_ends_also_when_every_turn_fails(world, clock) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    clock.at(31)
    await _domain_value_error(world, worker)
    for _ in range(3):
        assert _shows_resources(await world.post(worker))
    assert (await world.post(worker)).status_code == 400


def _validation_error() -> ValidationError:
    with pytest.raises(ValidationError) as caught:
        TypeAdapter(int).validate_python(SECRET)
    return caught.value


@each_text
@pytest.mark.parametrize(("error", "status"), [
    (RuntimeError(SECRET), 500), (ValueError(SECRET), 400), (_validation_error(), 500),
], ids=["runtime", "value", "validation"])
async def test_the_route_shows_the_resources_when_the_domain_gives_no_answer(world, error, status, text) -> None:
    """The last line: whatever the domain raises, the error of a message at risk names its level and the resources."""
    class _Raises:
        async def process_message(self, **kwargs):
            raise error
    world.sid = uuid4()
    response = await world.post(_Raises(), text)
    level = screen_text(text).level
    assert response.status_code == status and SECRET not in response.text
    if level_rank(level) < level_rank(RiskLevel.ELEVATED):
        assert isinstance(response.json()["detail"], str)
        return
    detail = response.json()["detail"]
    assert _shows_resources(response) and detail["risk_level"] == level.value
    assert detail["risk_categories"] == sorted(screen_text(text).categories)
    french = (await world.post(_Raises(), text, locale="fr-FR")).json()["detail"]  # D-29
    assert french["resources"] == crisis_resources("fr-FR") != crisis_resources("en-US")
