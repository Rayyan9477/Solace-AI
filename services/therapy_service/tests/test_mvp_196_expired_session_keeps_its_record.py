"""MVP-196: a session that nobody ended, and whose key in Redis is gone (expired, or lost with the data of Redis), is not
an ended one. The copy of the worker is then all that is left of its risk, so an end records it, and never reports a
success without the record."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import timedelta
from uuid import uuid4

import httpx
import pytest

from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.events import EventType
from services.therapy_service.src.infrastructure.redis_session_repository import (
    marker_key,
)
from services.therapy_service.src.main import create_application
from services.therapy_service.src.schemas import HomeworkDTO, RiskLevel
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
)
from services.therapy_service.tests.test_mvp_192_removed_sessions import _once
from services.therapy_service.tests.test_mvp_198_erasure_across_workers import _World
from solace_clinical import crisis_resources, screen_text
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

AGES = pytest.mark.parametrize("hours", [2, 25], ids=["redis-lost-it", "key-expired"])


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


async def _old(world: _World, orch, text: str | None = CRITICAL_TEXT, hours: int = 25):
    """A session that was left ``hours`` ago without an end, and that Redis does not have any more."""
    sid = await world.session(orch)
    if text is not None:
        assert (await orch.process_message(sid, world.uid, text, [])).success is True
    copy = orch._session_manager.get_session(sid)
    copy.updated_at -= timedelta(hours=hours)
    copy.started_at -= timedelta(hours=hours)
    await world.look._client.flushall()
    world.pages.events.clear()
    return sid


async def _risk(world: _World, sid) -> tuple | None:
    record = await world.uow.sessions.get(sid)
    return None if record is None else (record.current_risk, record.safety_flags)


async def _broken(*args, **kwargs):
    raise ConnectionError("synthetic")


KNOWN = (RiskLevel.CRITICAL, sorted(screen_text(CRITICAL_TEXT).categories))


@AGES
async def test_mvp_196_the_end_of_a_session_whose_key_is_gone_stores_its_record(hours) -> None:
    world = _World()
    here, there = world.worker(), world.worker()
    sid = await _old(world, here, hours=hours)
    for worker in (here, here, there):  # the answer can get lost, and the end is sent again
        end = await worker.end_session(sid, world.uid)
        assert end.success is True and end.summary is not None
        assert await _risk(world, sid) == KNOWN
    record = await world.uow.sessions.get(sid)
    assert record.ended_at is not None and record.summary
    assert here._session_manager.get_session(sid) is None and await world.look.get_session(sid) is None
    assert await world.look.is_removed(sid) is True  # as after any other end
    ended = [e for e in here._event_bus.get_published_events() if e.event_type == EventType.SESSION_ENDED]
    assert [e.aggregate_id for e in ended] == [sid]


@pytest.mark.parametrize("first", ["state", "plan", "homework"])
async def test_mvp_196_a_request_that_finds_no_session_does_not_cost_the_record(first) -> None:
    world = _World()
    here = world.worker()
    sid = await _old(world, here)
    if first == "homework":
        task = HomeworkDTO(homework_id=uuid4(), technique_id=uuid4(), title="x", description="y")
        assert await here.assign_homework(sid, task, world.uid) is False
    else:
        assert await (here.get_session_state(sid) if first == "state" else here.get_treatment_plan(sid)) is None
    assert (await here.end_session(sid, world.uid)).success is True and await _risk(world, sid) == KNOWN


@AGES
@pytest.mark.parametrize("before", [None, ELEVATED_TEXT, CRITICAL_TEXT], ids=["calm", "elevated", "critical"])
@pytest.mark.parametrize("text", [NORMAL, ELEVATED_TEXT, CRITICAL_TEXT], ids=["calm", "elevated", "critical"])
async def test_mvp_196_a_turn_on_such_a_session_never_loses_a_risk(text, before, hours) -> None:
    world = _World()
    here = world.worker()
    sid = await _old(world, here, before, hours)
    result = await here.process_message(sid, world.uid, text, [])
    assert result.degraded == [] and result.risk_level == screen_text(text).level
    if text == CRITICAL_TEXT:
        assert result.success and all(r["contact"] in result.response_text for r in crisis_resources("en-US"))
        assert len(world.pages.events) == 1
    else:
        assert result.error_code == "SESSION_NOT_FOUND" and world.pages.events == []
    known = [screen_text(t) for t in (before, text) if t not in (None, NORMAL)]
    record = await _risk(world, sid)
    if not known:
        assert record is None  # nobody asked to keep it: its user may have deleted it hours ago on another worker
    else:
        assert record[0] == (RiskLevel.CRITICAL if CRITICAL_TEXT in (before, text) else RiskLevel.ELEVATED)
        assert set(record[1]) == {category for screen in known for category in screen.categories}
    assert here._session_manager.get_session(sid) is None and await world.look.get_session(sid) is None
    end = await here.end_session(sid, world.uid)
    assert end.success is bool(known)  # never a success without the record
    assert await _risk(world, sid) == record


async def test_mvp_196_the_record_of_a_turn_ends_when_the_session_was_last_used() -> None:
    world = _World()
    here = world.worker()
    sid = await _old(world, here)
    last = here._session_manager.get_session(sid).updated_at
    await here.process_message(sid, world.uid, NORMAL, [])
    assert (await world.uow.sessions.get(sid)).ended_at == last


@pytest.mark.parametrize("broken", ["get", "save"])
async def test_mvp_196_an_end_that_cannot_store_the_record_fails_and_can_be_repeated(broken) -> None:
    world = _World()
    here = world.worker()
    sid = await _old(world, here)
    _once(here._unit_of_work.sessions, broken, before=_broken)
    with pytest.raises(ConnectionError):
        await here.end_session(sid, world.uid)
    assert here._session_manager.get_session(sid) is not None and await _risk(world, sid) is None
    assert (await here.end_session(sid, world.uid)).success is True and await _risk(world, sid) == KNOWN


@pytest.mark.parametrize("text", [NORMAL, CRITICAL_TEXT], ids=["calm", "critical"])
@pytest.mark.parametrize("broken", ["get", "save", "hangs"])
async def test_mvp_196_a_turn_that_cannot_store_the_risk_says_so_and_keeps_it(broken, text, monkeypatch) -> None:
    world = _World()
    here = world.worker()
    sid = await _old(world, here)
    if broken == "hangs":
        monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.3)
    _once(here._unit_of_work.sessions, "save" if broken == "hangs" else broken,
          before=(lambda: asyncio.sleep(30)) if broken == "hangs" else _broken)
    result = await asyncio.wait_for(here.process_message(sid, world.uid, text, []), 10)
    assert result.degraded == ["session_persist_failed"] and result.success is (text == CRITICAL_TEXT)
    assert here._session_manager.get_session(sid) is not None and await _risk(world, sid) is None
    assert (await here.process_message(sid, world.uid, NORMAL, [])).degraded == []
    assert await _risk(world, sid) == KNOWN


async def test_mvp_196_a_session_that_another_worker_ended_long_ago_keeps_that_record() -> None:
    """Its marker has expired, but its record tells: it may only be raised, and its end is not sent out again."""
    world = _World()
    here, there = world.worker(), world.worker()
    sid = await world.session(here)
    assert (await there.end_session(sid, world.uid)).success is True
    before = await world.uow.sessions.get(sid)
    await world.look._client.flushall()
    copy = here._session_manager.get_session(sid)
    copy.updated_at -= timedelta(hours=2)
    copy.current_risk, copy.topics_covered = RiskLevel.HIGH, ["what the other worker did not know"]
    here._event_bus.clear_published_events()
    assert (await here.end_session(sid, world.uid)).success is True
    after = await world.uow.sessions.get(sid)
    assert after.current_risk == RiskLevel.HIGH and here._event_bus.get_published_events() == []
    assert (after.ended_at, after.topics_covered) == (before.ended_at, before.topics_covered)


@pytest.mark.parametrize("how", ["end", "message"])
async def test_mvp_196_a_session_that_its_user_has_deleted_gets_no_record(how) -> None:
    """As long as the marker says so, whatever the copy of another worker holds."""
    world = _World()
    here, there = world.worker(), world.worker()
    sid = await world.session(here)
    assert (await here.process_message(sid, world.uid, CRITICAL_TEXT, [])).success is True
    here._session_manager.get_session(sid).updated_at -= timedelta(hours=2)
    await there.delete_session(sid)
    await (here.end_session(sid, world.uid) if how == "end" else here.process_message(sid, world.uid, NORMAL, []))
    assert await _risk(world, sid) is None and here._session_manager.get_session(sid) is None


@AGES
@pytest.mark.parametrize("later", ["same-worker", "other-worker"])
@pytest.mark.parametrize("how", ["end", "calm", "critical"])
async def test_mvp_196_a_deleted_session_gets_no_record_although_its_key_was_gone(how, later, hours) -> None:
    """The route asks for the owner, because the state of such a session is not shown (``get_session_state``)."""
    world = _World()
    here, there = world.worker(), world.worker()
    sid = await _old(world, here, hours=hours)
    there._session_manager.put_session(deepcopy(here._session_manager.get_session(sid)))
    assert await here.get_session_state(sid) is None and await here.get_session_owner(sid) == world.uid
    await here.delete_session(sid)
    assert await here.get_session_owner(sid) is None and here._session_manager.get_session(sid) is None
    worker = here if later == "same-worker" else there
    if how == "end":
        await worker.end_session(sid, world.uid)
    else:
        result = await worker.process_message(sid, world.uid, CRITICAL_TEXT if how == "critical" else NORMAL, [])
        assert result.degraded == [] and result.success is (how == "critical")
        assert len(world.pages.events) == (how == "critical")  # the crisis is answered and paged all the same
    assert await _risk(world, sid) is None and await world.look.get_session(sid) is None
    assert worker._session_manager.get_session(sid) is None


async def test_mvp_196_such_a_session_can_be_ended_by_its_user_only() -> None:
    world = _World()
    here = world.worker()
    sid = await _old(world, here)
    assert (await here.end_session(sid, uuid4())).error_code == "SESSION_NOT_FOUND"
    assert (await here.process_message(sid, uuid4(), NORMAL, [])).error_code == "SESSION_NOT_FOUND"
    assert await _risk(world, sid) is None and here._session_manager.get_session(sid) is not None
    assert (await here.end_session(sid, world.uid)).success is True and await _risk(world, sid) == KNOWN


@pytest.mark.parametrize("how", ["end", "message"])
async def test_mvp_196_an_erasure_that_comes_meanwhile_leaves_no_record(how) -> None:
    world = _World()
    here = world.worker()
    sid = await _old(world, here)
    _once(here._unit_of_work.sessions, "save", before=lambda: world.erase(world.worker()))
    if how == "end":
        assert (await here.end_session(sid, world.uid)).error_code == "SESSION_NOT_FOUND"
    else:
        result = await here.process_message(sid, world.uid, NORMAL, [])
        assert (result.error_code, result.degraded) == ("SESSION_NOT_FOUND", [])
    assert await _risk(world, sid) is None and await world.left() == []
    assert here._session_manager.get_user_sessions(world.uid) == []


@pytest.mark.parametrize("how", ["end", "message"])
async def test_mvp_196_the_plan_of_the_record_is_stored_again_when_its_row_is_gone(how) -> None:
    """The record has a foreign key to it."""
    world = _World()
    here = world.worker()
    sid = await _old(world, here)
    [plan] = await world.uow.treatment_plans.get_by_user(world.uid)
    await world.uow.treatment_plans.delete(plan.plan_id)
    await (here.end_session(sid, world.uid) if how == "end" else here.process_message(sid, world.uid, NORMAL, []))
    assert (await world.uow.sessions.get(sid)).treatment_plan_id == plan.plan_id
    assert [p.plan_id for p in await world.uow.treatment_plans.get_by_user(world.uid)] == [plan.plan_id]


@pytest.mark.parametrize("how", ["end", "message"])
async def test_mvp_196_without_a_repository_such_a_session_still_ends(how) -> None:
    """Development without Postgres: there is no record to miss."""
    world = _World()
    here = world.worker()
    sid = await _old(world, here)
    here._unit_of_work = None
    if how == "end":
        assert (await here.end_session(sid, world.uid)).success is True
    else:
        assert (await here.process_message(sid, world.uid, NORMAL, [])).degraded == []
    assert await world.look._client.exists(marker_key("removal", sid)) == 1


async def _delete(orch, sid, uid) -> int:
    """The answer of the route to a DELETE by ``uid``."""
    app = create_application()
    app.state.therapy_orchestrator = orch
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uid), token_type=TokenType.ACCESS, roles=["user"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        return (await client.delete(f"/api/v1/therapy/sessions/{sid}")).status_code


@AGES
@pytest.mark.parametrize("how", ["end", "calm", "critical"])
async def test_mvp_196_the_delete_route_removes_such_a_session_for_good(how, hours) -> None:
    """A 404 would leave the copy, and a later request would make a record of what its user wanted to be deleted."""
    world = _World()
    here = world.worker()
    sid = await _old(world, here, hours=hours)
    assert await _delete(here, sid, uuid4()) == 403 and here._session_manager.get_session(sid) is not None
    assert await _delete(here, sid, world.uid) == 204
    if how == "end":
        assert (await here.end_session(sid, world.uid)).error_code == "SESSION_NOT_FOUND"
    else:
        await here.process_message(sid, world.uid, CRITICAL_TEXT if how == "critical" else NORMAL, [])
    assert await _risk(world, sid) is None and here._session_manager.get_session(sid) is None
    assert await _delete(here, sid, world.uid) == 404
