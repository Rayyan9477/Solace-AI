"""MVP-192 / MVP-196: two workers send a message, a crisis message, an end and a delete for one session, in every order
of their calls to Redis and Postgres, also when one of these calls fails, gets no answer, or loses its answer.

Whatever the order: a removed session never comes back, a session that was not removed is live, a crisis is answered,
and the risk of every message that was not reported as unstored is in Redis or in the record of the session."""
from __future__ import annotations

import asyncio
import functools
import itertools
import logging
import random
import time
from collections.abc import Iterator
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import fakeredis
import fakeredis.aioredis
import pytest
import structlog
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.service import (
    TherapyOrchestrator,
    TherapyOrchestratorSettings,
)
from services.therapy_service.src.domain.session_manager import (
    SessionManager,
    SessionManagerSettings,
)
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
    RedisSessionRepositorySettings,
    SessionPersistConflict,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import RiskLevel
from services.therapy_service.tests.runtime_fakes import AnsweringLLM
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
)
from solace_clinical import ScreenResult, crisis_resources, level_rank, screen_text

TURNS = {"turn": NORMAL, "elevated": ELEVATED_TEXT, "crisis": CRITICAL_TEXT}
# Every two operations of which at least one removes the session.
PAIRS = [pair for pair in itertools.product(["turn", "elevated", "crisis", "end", "delete"], repeat=2)
         if {"end", "delete"} & set(pair)]
each_pair = pytest.mark.parametrize("first, second", PAIRS, ids=["-".join(p) for p in PAIRS])
# The second worker sends two requests: a message comes after a removal that itself overlaps an end.
FOLLOWED = [("end", "delete+crisis"), ("end", "end+crisis"), ("end", "crisis+delete"), ("crisis", "end+delete"),
            ("end", "crisis+end"), ("delete", "crisis+end"), ("elevated", "end+crisis"), ("elevated", "crisis+end")]
# After an end that recorded no risk, these raise the same record at the same time.
ENDED = [("elevated", "crisis"), ("crisis", "elevated"), ("end", "crisis"), ("delete", "crisis")]
# Another request caches the session on the worker where the message still waits for its page.
LOOKED = list(itertools.product(TURNS, ["look+end", "look+delete"]))
SOCKET_TIMEOUT = 0.03
FAULTS = ["down", "lost", "silent"]


@pytest.fixture(scope="module")
def screens() -> dict[str, ScreenResult]:
    return {text: screen_text(text) for text in TURNS.values()}


@pytest.fixture(autouse=True)
def _only_the_order_counts(screens, monkeypatch) -> Iterator[None]:
    """Thousands of sessions: their logs, their settings and the screen of the same three texts take most of the time."""
    monkeypatch.setattr(service_module, "screen_text", screens.__getitem__)
    before = structlog.get_config()
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))
    yield
    structlog.configure(**before)


@functools.cache
def _shared() -> SimpleNamespace:
    """What holds no state of a session."""
    return SimpleNamespace(
        store=RedisSessionRepositorySettings(), manager=SessionManagerSettings(), orchestrator=TherapyOrchestratorSettings(),
        techniques=TechniqueSelector(), planner=TreatmentPlanner())


def _store(server) -> RedisSessionRepository:
    return RedisSessionRepository(
        _shared().store, client=fakeredis.aioredis.FakeRedis(server=server, decode_responses=True))


class _Calls:
    """The calls of one worker to Redis and Postgres, in their order. ``at`` runs before the call with that number."""

    def __init__(self) -> None:
        self.number, self.at, self.fault, self.shuffle = 0, {}, (None, ""), None

    async def make(self, call, *args, **kwargs):
        number = self.number
        self.number += 1
        for _ in range(self.shuffle.randrange(6) if self.shuffle else 0):
            await asyncio.sleep(0)
        if number in self.at:
            await self.at.pop(number)()
        broken, fault = self.fault
        if number != broken:
            return await call(*args, **kwargs)
        if fault == "lost":
            await call(*args, **kwargs)
        if fault == "silent":
            await asyncio.sleep(SOCKET_TIMEOUT)
            raise RedisTimeoutError("no answer")
        raise RedisConnectionError("down")


class _Worker:
    """One worker, or with ``process`` another request on that worker, which has the same sessions in memory."""

    def __init__(self, world: _World, process: _Worker | None = None) -> None:
        self.world, self.calls, self.store = world, _Calls(), _store(world.server)
        client, pipeline, make = self.store._client, self.store._client.pipeline, self.calls.make

        def _pipeline(*args, **kwargs):
            pipe = pipeline(*args, **kwargs)
            immediate, execute = pipe.immediate_execute_command, pipe.execute
            pipe.immediate_execute_command = lambda *a, **k: make(immediate, *a, **k)
            pipe.execute = lambda *a, **k: make(execute, *a, **k)
            return pipe
        for name in ("get", "mget", "exists"):
            setattr(client, name, lambda *a, _real=getattr(client, name), **k: make(_real, *a, **k))
        client.pipeline = _pipeline
        records = world.uow.sessions

        async def _save(entity):
            return await records.save(replace(entity))
        self.orch = TherapyOrchestrator(
            _shared().orchestrator, _shared().techniques, SessionManager(_shared().manager), AnsweringLLM(),
            crisis_publisher=lambda event: make(self._page), treatment_planner=_shared().planner, session_store=self.store, unit_of_work=SimpleNamespace(
                treatment_plans=world.uow.treatment_plans,
                sessions=SimpleNamespace(get=lambda *a: make(records.get, *a), save=lambda e: make(_save, e),
                                         next_session_number=records.next_session_number)))
        if process is not None:
            for name in ("_session_manager", "_removed_sessions", "_erased_users", "_treatment_plans"):
                setattr(self.orch, name, getattr(process.orch, name))

    async def _page(self):
        return uuid4()

    async def run(self, operation: str) -> None:
        """One request. It notes what the caller was told: the crisis reply, the risk that is stored, the removal."""
        world = self.world
        if "+" in operation:
            for each in operation.split("+"):
                await self.run(each)
            return
        if operation == "look":  # GET of the state on the first worker: it caches the session there
            await world.reader.orch.get_session_state(world.sid)
            return
        if operation in TURNS:
            text, began = TURNS[operation], time.monotonic()
            cached = self.orch._session_manager.get_session(world.sid) is not None
            try:
                result = await self.orch.process_message(world.sid, world.uid, text, [])
            except (RedisConnectionError, RedisTimeoutError):  # the caller knows that nothing was stored
                assert self.calls.fault[0] is not None and not cached and operation != "crisis"
                return
            assert result.error_code in (None, "SESSION_NOT_FOUND")
            if operation == "crisis":
                assert result.success and all(r["contact"] in result.response_text for r in crisis_resources("en-US"))
                assert time.monotonic() - began < 5
            unknown = not cached and "session_store_unavailable" in result.degraded  # also tells that nothing was stored
            if not unknown and "session_persist_failed" not in result.degraded:
                world.known.append(service_module.screen_text(text))
            return
        try:
            if operation == "end":
                result = await self.orch.end_session(world.sid, world.uid)
                assert result.success or result.error_code == "SESSION_NOT_FOUND"
                if not result.success:  # it was deleted before this end wrote its record
                    assert "delete" in world.operations and await world.record() is None
            else:
                await self.orch.delete_session(world.sid)
            world.removed = True
        except (RedisConnectionError, RedisTimeoutError):
            assert self.calls.fault[0] is not None, "a removal failed although nothing was broken"
        except SessionPersistConflict:  # the session stays live; two turns write four times at most, a removal tries five
            assert sum(name in TURNS for name in world.operations) > 2


class _World:
    """One session, live on two workers that share Redis and Postgres."""

    async def start(self, *operations: str, cached: tuple[bool, bool] = (True, True),
                    one_worker: bool = False) -> tuple[_Worker, _Worker]:
        """``cached``: which of the workers has the session in memory. ``one_worker``: both requests go to one."""
        self.operations, self.known, self.removed = "+".join(operations).split("+"), [], False
        self.server, self.uow, self.uid = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4()
        self.look = _store(self.server)
        first = _Worker(self)
        self.workers, self.reader = (first, _Worker(self, first if one_worker else None)), _Worker(self, first)
        self.sid = (await (first if cached[0] else _Worker(self)).orch.start_session(self.uid, uuid4(), {})).session_id
        if cached[1]:
            await self.workers[1].orch.get_session_state(self.sid)
        for worker in self.workers:
            worker.calls.number = 0
        return self.workers

    async def record(self):
        return await self.uow.sessions.get(self.sid)

    def _assert_holds_the_risk(self, holder) -> None:
        risk = max((s.level for s in self.known), key=level_rank, default=RiskLevel.NONE)
        assert level_rank(holder.current_risk) >= level_rank(risk)
        assert set(holder.safety_flags) >= set().union(*(s.categories for s in self.known))

    async def check(self) -> None:
        """All is quiet, and Redis and Postgres work again."""
        for worker in self.workers:
            worker.calls.fault = (None, "")
        stored, gone = await self.look.get_session(self.sid), await self.look.is_removed(self.sid)
        assert (stored is None) == gone  # never both, never neither
        assert gone or not self.removed
        if stored is not None:
            self._assert_holds_the_risk(stored)
            await self.workers[1].run("end")
        elif not self.removed:  # the caller of the removal does not know that it has happened, and tries again
            await self.workers[1].run("end" if "end" in self.operations else "delete")
        assert self.removed
        if await self.record() is not None:
            self._assert_holds_the_risk(await self.record())
        for worker in self.workers:
            assert (await worker.orch.process_message(self.sid, self.uid, NORMAL, [])).error_code == "SESSION_NOT_FOUND"
            await worker.run("crisis")
            assert await self.look.get_session(self.sid) is None and await self.look.is_removed(self.sid)
            if await self.record() is not None:
                self._assert_holds_the_risk(await self.record())


async def _stops_or_ends(task: asyncio.Task, stopped: asyncio.Event) -> bool:
    waiting = asyncio.create_task(stopped.wait())
    await asyncio.wait({task, waiting}, return_when=asyncio.FIRST_COMPLETED)
    waiting.cancel()
    return stopped.is_set()


async def _run(first: str, second: str, *, pause: int, resume: int | None = None, fault=(None, ""),
               before: str | None = None, **start) -> tuple[bool, bool]:
    """The first worker stops before its call ``pause``. The second one runs then: to its end, or up to its call
    ``resume``, where the first one goes on to its end. Returns whether the two stops were reached. The request
    ``before`` has ended on the second worker when both start."""
    world = _World()
    a, b = await world.start(first, second, *filter(None, [before]), **start)
    if before:
        await b.run(before)
        b.calls.number = 0
    stops = [(asyncio.Event(), asyncio.Event()) for _ in range(2)]

    def _stop(number: int):
        async def _wait() -> None:
            stopped, go_on = stops[number]
            stopped.set()
            await go_on.wait()
        return _wait
    a.calls.at[pause], a.calls.fault = _stop(0), fault
    if resume is not None:
        b.calls.at[resume] = _stop(1)
    try:
        async with asyncio.timeout(20):
            one = asyncio.create_task(a.run(first))
            reached = await _stops_or_ends(one, stops[0][0])
            two = asyncio.create_task(b.run(second))
            resumed = await _stops_or_ends(two, stops[1][0])
            stops[0][1].set()
            await one
            stops[1][1].set()
            await two
            await world.check()
    except (AssertionError, TimeoutError) as error:
        raise AssertionError(f"{first} stops at {pause}, {fault}; {second} stops at {resume}: {error!r}") from error
    return reached, resumed


@pytest.mark.parametrize("first, second", PAIRS + FOLLOWED, ids=["-".join(p) for p in PAIRS + FOLLOWED])
async def test_every_order_of_two_requests(first, second) -> None:
    for pause in itertools.count():
        for resume in itertools.count():
            reached, resumed = await _run(first, second, pause=pause, resume=resume)
            if not (reached and resumed):
                break
        if not reached:
            break
    assert pause > 2


@each_pair
async def test_every_order_of_two_requests_after_a_restart(first, second) -> None:
    """The second worker has never seen the session."""
    pause = 0
    while (await _run(first, second, pause=pause, cached=(True, False)))[0]:
        pause += 1
    assert pause > 2


@pytest.mark.parametrize("first, second", PAIRS + FOLLOWED + LOOKED, ids=["-".join(p) for p in PAIRS + FOLLOWED + LOOKED])
async def test_every_order_of_two_requests_when_the_first_worker_has_restarted(first, second) -> None:
    """The first worker has never seen the session; ``look`` is another request that caches it there meanwhile."""
    pause = 0
    while (await _run(first, second, pause=pause, cached=(False, True)))[0]:
        pause += 1
    assert pause > 2


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "restarted"])
@each_pair
async def test_every_order_of_two_requests_on_one_worker(first, second, cached) -> None:
    """Each of them can cache the session, or drop it from the cache, while the other one waits."""
    for pause in itertools.count():
        for resume in itertools.count():
            reached, resumed = await _run(
                first, second, pause=pause, resume=resume, cached=(cached, False), one_worker=True)
            if not (reached and resumed):
                break
        if not reached:
            break
    assert pause > 2


async def _with_each_broken_call(first: str, second: str, fault: str, **start) -> None:
    calls = 0
    while (await _run(first, second, pause=calls, **start))[0]:
        calls += 1
    for broken in range(calls):
        pause = 0
        while (await _run(first, second, pause=pause, fault=(broken, fault), **start))[0]:
            pause += 1
    assert calls > 2


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("first, second", PAIRS + FOLLOWED, ids=["-".join(p) for p in PAIRS + FOLLOWED])
async def test_every_order_of_two_requests_with_a_broken_call(first, second, fault) -> None:
    """One call of the first worker breaks. The second worker runs before each call of the first one, also after that."""
    await _with_each_broken_call(first, second, fault)


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("first, second", ENDED, ids=["-".join(p) for p in ENDED])
async def test_every_order_after_the_end_with_a_broken_call(first, second, fault) -> None:
    """The session has ended without a risk. Both workers still have it cached, and raise its record."""
    await _with_each_broken_call(first, second, fault, before="end")


@pytest.mark.parametrize("seed", range(150))
async def test_a_random_order_of_more_requests(seed) -> None:
    """Each worker sends up to three requests, some at the same time, and any call can break. Any worker can have
    restarted, or both can be one."""
    shuffle, world = random.Random(seed), _World()  # noqa: S311 - an order of calls, not a secret
    names = [*TURNS, "end", "delete", "look"]
    plans = [[shuffle.choice(names) for _ in range(shuffle.randint(1, 3))] for _ in range(2)]
    workers = await world.start(*plans[0], *plans[1], cached=(shuffle.random() < 0.6, shuffle.random() < 0.6),
                                one_worker=shuffle.random() < 0.3)
    for worker in workers:
        worker.calls.shuffle = shuffle
        if shuffle.random() < 0.6:
            worker.calls.fault = (shuffle.randrange(20), shuffle.choice(["down", "lost", "silent"]))

    async def _send(worker: _Worker, plan: list[str]) -> None:
        if shuffle.random() < 0.5:
            await asyncio.gather(*(worker.run(name) for name in plan))
        else:
            for name in plan:
                await worker.run(name)
    try:
        async with asyncio.timeout(20):
            await asyncio.gather(*map(_send, workers, plans))
            await world.check()
    except (AssertionError, TimeoutError) as error:
        raise AssertionError(f"{plans}, {[w.calls.fault for w in workers]}: {error!r}") from error


# ---- Named orders: one request of the first worker stops at one call, and what the caller is told ----

async def test_a_crisis_that_waits_for_its_page_while_a_look_caches_the_session_reaches_the_record() -> None:
    """The session is cached only after the screen of the message, so the copy does not have the crisis."""
    world = _World()
    a, b = await world.start("crisis", "look+end", cached=(False, True))
    a.calls.at[0] = lambda: b.run("look+end")
    result = await a.orch.process_message(world.sid, world.uid, CRITICAL_TEXT, [])
    assert result.success and result.degraded == []
    assert (await world.record()).current_risk == RiskLevel.CRITICAL
    assert set((await world.record()).safety_flags) == screen_text(CRITICAL_TEXT).categories


async def test_a_look_of_another_user_never_takes_a_crisis_into_the_record() -> None:
    world = _World()
    a, b = await world.start("crisis", "look+end", cached=(False, True))
    a.calls.at[0] = lambda: b.run("look+end")
    assert (await a.orch.process_message(world.sid, uuid4(), CRITICAL_TEXT, [])).success
    assert (await world.record()).current_risk == RiskLevel.NONE


@pytest.mark.parametrize("second", ["crisis+end", "delete+crisis"])
@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("name", ["save", "remove_session", "raise_removed", "get"])
async def test_an_end_whose_late_record_lands_and_whose_next_call_breaks_never_lowers_the_risk(
        name, fault, second) -> None:
    """The caller of the other worker has its answer already, and nobody else looks at the record again."""
    world = _World()
    a, b = await world.start("end", second)
    sessions, store = a.orch._unit_of_work.sessions, a.orch._session_store
    save, broken = sessions.save, []

    async def _late(entity):
        sessions.save = save
        await b.run(second)
        if name == "save":
            broken.append(1)
            if fault == "lost":
                await save(entity)
            raise RedisConnectionError(fault)
        await save(entity)
        assert (await world.record()).current_risk == RiskLevel.NONE
        owner = sessions if name == "get" else store
        real = getattr(owner, name)

        async def _break(*args, **kwargs):
            setattr(owner, name, real)
            broken.append(1)
            if fault == "lost":
                await real(*args, **kwargs)
            raise RedisConnectionError(fault)
        setattr(owner, name, _break)
    sessions.save = _late
    try:
        assert (await a.orch.end_session(world.sid, world.uid)).success and name not in ("save", "remove_session")
    except RedisConnectionError:
        assert name in ("save", "remove_session")  # the end reports these; the others were only a look
    assert broken
    record = await world.record()
    if record is not None:
        assert record.current_risk == RiskLevel.CRITICAL
        assert set(record.safety_flags) == screen_text(CRITICAL_TEXT).categories


async def test_the_risk_of_a_deleted_session_is_in_its_record_before_the_session_goes() -> None:
    """An end has left a record, then a crisis was stored. Postgres fails the delete, which changes nothing then."""
    world = _World()
    a, b = await world.start("end", "crisis", "delete")
    remove = a.store.remove_session

    async def _down(*args, **kwargs):
        raise RedisConnectionError("down")
    a.store.remove_session = _down
    with pytest.raises(RedisConnectionError):
        await a.orch.end_session(world.sid, world.uid)
    a.store.remove_session = remove
    await a.run("crisis")
    get, b.orch._unit_of_work.sessions.get = b.orch._unit_of_work.sessions.get, _down
    with pytest.raises(RedisConnectionError):
        await b.orch.delete_session(world.sid)
    b.orch._unit_of_work.sessions.get = get
    assert (await b.orch.get_session_state(world.sid)).current_risk == RiskLevel.CRITICAL  # DELETE asks for it first
    await b.orch.delete_session(world.sid)
    assert (await world.record()).current_risk == RiskLevel.CRITICAL
    await world.check()
