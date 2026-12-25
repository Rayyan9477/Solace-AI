"""MVP-193: a treatment plan id owned by another user never binds to the caller's session. Synthetic data only."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import timedelta
from uuid import UUID, uuid4, uuid5

import asyncpg
import fakeredis.aioredis
import httpx
import pytest
from structlog.testing import capture_logs

from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain.entities import TreatmentPlanEntity
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.events import EventBus, EventType
from services.therapy_service.src.infrastructure.redis_session_repository import RedisSessionRepository
from services.therapy_service.src.infrastructure.repository import UnitOfWork, create_unit_of_work
from services.therapy_service.src.main import create_application
from services.therapy_service.tests.runtime_fakes import AnsweringLLM, end_erasure_lock
from solace_clinical import screen_text
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_security.phi_codec import PHIDecryptError


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup, so no turn below spends its time on it."""
    screen_text("warm up")


async def _orch(uow: UnitOfWork | None = None, **kwargs) -> TherapyOrchestrator:
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               treatment_planner=TreatmentPlanner(), unit_of_work=uow, **kwargs)
    await orch.initialize()
    return orch


def _refuse_foreign_rows(uow: UnitOfWork, owners: dict[UUID, UUID], error: type[Exception]) -> None:
    """Behave like Postgres under row level security: another user's row cannot be read, nor its id be used."""
    get, save = uow.treatment_plans.get, uow.treatment_plans.save

    async def _get(plan_id):
        return None if plan_id in owners else await get(plan_id)

    async def _save(plan):
        if owners.get(plan.plan_id, plan.user_id) != plan.user_id:
            raise error("refused")
        return await save(plan)

    uow.treatment_plans.get, uow.treatment_plans.save = _get, _save


REFUSALS = [asyncpg.InsufficientPrivilegeError, asyncpg.UniqueViolationError]


async def test_mvp_193_foreign_plan_id_never_binds() -> None:
    orch, plan_id, user_a, user_b = await _orch(), uuid4(), uuid4(), uuid4()
    a_start = await orch.start_session(user_a, plan_id, {"diagnosis": "Panic disorder"})
    b_start = await orch.start_session(user_b, plan_id, {})
    b_plan = await orch.get_treatment_plan(b_start.session_id)
    assert b_start.treatment_plan_id != plan_id and b_plan.user_id == user_b
    assert b_plan.plan_id == b_start.treatment_plan_id
    assert "Panic" not in b_plan.primary_diagnosis and "Panic" not in b_start.initial_message
    a_plan = await orch.get_treatment_plan(a_start.session_id)
    assert (a_plan.plan_id, a_plan.user_id, a_plan.primary_diagnosis) == (plan_id, user_a, "Panic disorder")


async def test_mvp_193_own_plan_id_is_reused() -> None:
    orch, plan_id, user_a = await _orch(), uuid4(), uuid4()
    first = await orch.start_session(user_a, plan_id, {})
    second = await orch.start_session(user_a, plan_id, {})
    assert first.treatment_plan_id == second.treatment_plan_id == plan_id  # a free id is kept


async def _post_start(orch: TherapyOrchestrator, user_id: UUID, plan_id: UUID) -> httpx.Response:
    app = create_application()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(user_id), token_type=TokenType.SERVICE, roles=["user"])
    app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: orch
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/api/v1/therapy/sessions/start", json={
            "user_id": str(user_id), "treatment_plan_id": str(plan_id), "context": {}})


async def test_mvp_193_api_returns_the_bound_plan_id() -> None:
    orch, plan_id, user_b = await _orch(), uuid4(), uuid4()
    await orch.start_session(uuid4(), plan_id, {"diagnosis": "Panic disorder"})
    response = await _post_start(orch, user_b, plan_id)
    assert response.status_code == 201 and response.json()["treatment_plan_id"] != str(plan_id)
    bound = await orch.get_treatment_plan(UUID(response.json()["session_id"]))
    assert (str(bound.plan_id), bound.user_id) == (response.json()["treatment_plan_id"], user_b)


async def test_mvp_193_api_answers_409_when_the_user_is_erased_during_the_start() -> None:
    uow, user = create_unit_of_work("memory"), uuid4()
    orch = await _orch(uow)

    async def _erased_meanwhile(plan):
        await orch.purge_user_caches(plan.user_id)
        return plan

    uow.treatment_plans.save = _erased_meanwhile
    response = await _post_start(orch, user, uuid4())
    assert (response.status_code, response.json()["detail"]["code"]) == (409, "TREATMENT_PLAN_NOT_FOUND")


async def test_mvp_193_an_uncached_foreign_row_of_the_dev_store_is_not_overwritten() -> None:
    """The in-memory store has no row level security: the row is readable, and a save would replace it."""
    uow, plan_id, user_a, user_b = create_unit_of_work("memory"), uuid4(), uuid4(), uuid4()
    await (await _orch(uow)).start_session(user_a, plan_id, {"diagnosis": "Panic disorder"})
    start = await (await _orch(uow)).start_session(user_b, plan_id, {})
    kept = await uow.treatment_plans.get(plan_id)
    assert (kept.user_id, kept.primary_diagnosis) == (user_a, "Panic disorder")
    assert start.treatment_plan_id != plan_id
    assert (await uow.treatment_plans.get(start.treatment_plan_id)).user_id == user_b


@pytest.mark.parametrize("error", REFUSALS)
async def test_mvp_193_a_refused_insert_gives_the_session_its_own_plan(error) -> None:
    uow, plan_id, user_b = create_unit_of_work("memory"), uuid4(), uuid4()
    _refuse_foreign_rows(uow, {plan_id: uuid4()}, error)
    orch = await _orch(uow, llm_client=AnsweringLLM())
    start = await orch.start_session(user_b, plan_id, {"diagnosis": "Insomnia"})
    assert start.success and start.treatment_plan_id != plan_id and plan_id not in orch._treatment_plans
    [stored] = await uow.treatment_plans.get_by_user(user_b)
    assert (stored.plan_id, stored.primary_diagnosis) == (start.treatment_plan_id, "Insomnia")
    assert (await orch.get_session_state(start.session_id)).treatment_plan_id == start.treatment_plan_id
    turn = await orch.process_message(start.session_id, user_b, "Work was stressful this week", [])
    assert turn.success and turn.degraded == []


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "refused-insert"])
async def test_mvp_193_a_taken_id_falls_back_to_the_callers_newest_active_plan(cached) -> None:
    """The orchestrator sends the same id each time; the plan must not be a new, empty one at each start."""
    uow, plan_id, user_a, user_b = create_unit_of_work("memory"), uuid4(), uuid4(), uuid4()
    old = TreatmentPlanEntity(user_id=user_b, primary_diagnosis="Old")
    newest = replace(old, plan_id=uuid4(), primary_diagnosis="Newest", total_sessions_completed=4,
                     created_at=old.created_at + timedelta(days=2))
    ended = replace(old, plan_id=uuid4(), primary_diagnosis="Ended", is_active=False,
                    created_at=old.created_at + timedelta(days=3))
    middle = replace(old, plan_id=uuid4(), primary_diagnosis="Middle", created_at=old.created_at + timedelta(days=1))
    for plan in (old, newest, ended, middle):
        await uow.treatment_plans.save(plan)
    orch = await _orch(uow)
    if cached:
        await orch.start_session(user_a, plan_id, {})
    else:
        _refuse_foreign_rows(uow, {plan_id: user_a}, asyncpg.InsufficientPrivilegeError)
    for _ in range(2):
        start = await orch.start_session(user_b, plan_id, {"diagnosis": "Other"})
        assert start.treatment_plan_id == newest.plan_id
        plan = await orch.get_treatment_plan(start.session_id)
        assert (plan.primary_diagnosis, plan.sessions_completed) == ("Newest", 4)
    assert len(await uow.treatment_plans.get_by_user(user_b)) == 4


async def test_mvp_193_unreadable_own_plans_are_not_replaced_by_an_empty_one() -> None:
    uow, plan_id, user_b = create_unit_of_work("memory"), uuid4(), uuid4()
    orch = await _orch(uow)
    await orch.start_session(uuid4(), plan_id, {})

    async def _unreadable(user_id):
        raise PHIDecryptError("bad key")

    uow.treatment_plans.get_active_by_user = _unreadable
    with pytest.raises(PHIDecryptError):
        await orch.start_session(user_b, plan_id, {})
    assert await uow.treatment_plans.get_by_user(user_b) == []
    assert orch._session_manager.get_user_sessions(user_b) == []


async def test_mvp_193_a_store_that_refuses_every_plan_fails_the_start() -> None:
    """A missing grant or a missing RLS user is refused under the new id too: that is an outage, not a taken id."""
    uow, user_b, tried = create_unit_of_work("memory"), uuid4(), []

    async def _refuse(plan):
        tried.append(plan.plan_id)
        raise asyncpg.InsufficientPrivilegeError("refused")

    uow.treatment_plans.save = _refuse
    orch = await _orch(uow)
    with pytest.raises(asyncpg.InsufficientPrivilegeError):
        await orch.start_session(user_b, uuid4(), {})
    assert len(set(tried)) == len(tried) == 3  # the requested id, the one made from it, and a random one
    assert orch._session_manager.get_user_sessions(user_b) == [] and not orch._treatment_plans


async def test_mvp_193_the_event_and_the_log_of_a_taken_id() -> None:
    bus, plan_id, user_a, user_b = EventBus(), uuid4(), uuid4(), uuid4()
    orch = await _orch(event_bus=bus)
    with capture_logs() as logs:
        await orch.start_session(user_a, plan_id, {})
    assert "treatment_plan_id_taken" not in [entry["event"] for entry in logs]
    with capture_logs() as logs:
        start = await orch.start_session(user_b, plan_id, {})
    [entry] = [entry for entry in logs if entry["event"] == "treatment_plan_id_taken"]
    assert entry == {"event": "treatment_plan_id_taken", "log_level": "warning", "session_id": str(start.session_id)}
    [event] = [e for e in bus.get_published_events() if e.event_type == EventType.SESSION_STARTED and e.user_id == user_b]
    assert event.payload["treatment_plan_id"] == str(start.treatment_plan_id) != str(plan_id)


@pytest.mark.parametrize("case", ["own-plan-read", "unknown-id-read", "new-plan-saved", "newest-plan-cached-occupier",
                                  "newest-plan-refused-insert", "no-plan-refused-insert", "second-id-read"])
async def test_mvp_193_an_erasure_during_the_plan_step_fails_the_start(case) -> None:
    """The plan's row is gone: a session on it could answer no turn, and its record would fail its foreign key."""
    uow, bus, plan_id, user_a, user_b = create_unit_of_work("memory"), EventBus(), uuid4(), uuid4(), uuid4()
    store = RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True))
    orch = await _orch(uow, event_bus=bus, session_store=store, llm_client=AnsweringLLM())
    second_id = uuid5(plan_id, str(user_b))
    if case not in ("unknown-id-read", "new-plan-saved", "no-plan-refused-insert"):
        own_id = {"own-plan-read": plan_id, "second-id-read": second_id}.get(case, uuid4())
        await uow.treatment_plans.save(TreatmentPlanEntity(
            plan_id=own_id, user_id=user_b, primary_diagnosis="Erased", is_active=case != "second-id-read"))
    if case in ("newest-plan-cached-occupier", "second-id-read"):
        await orch.start_session(user_a, plan_id, {})
    elif case.endswith("-refused-insert"):
        _refuse_foreign_rows(uow, {plan_id: user_a}, asyncpg.InsufficientPrivilegeError)
    name = "save" if case == "new-plan-saved" else "get" if case.endswith("-read") else "get_active_by_user"
    call = getattr(uow.treatment_plans, name)

    async def _erased_meanwhile(arg):
        result = await call(arg)
        if name != "get" or arg == (second_id if case == "second-id-read" else plan_id):
            for plan in await uow.treatment_plans.get_by_user(user_b):
                await uow.treatment_plans.delete(plan.plan_id)
            await orch.purge_user_caches(user_b)
        return result

    setattr(uow.treatment_plans, name, _erased_meanwhile)
    start = await orch.start_session(user_b, plan_id, {"diagnosis": "Erased"})
    setattr(uow.treatment_plans, name, call)
    assert (start.success, start.error_code) == (False, "TREATMENT_PLAN_NOT_FOUND")
    assert orch._session_manager.get_user_sessions(user_b) == [] == await store.get_active_sessions(user_b)
    assert [e for e in bus.get_published_events() if e.user_id == user_b] == []
    assert user_b not in {plan.user_id for plan in orch._treatment_plans.values()}
    assert await uow.treatment_plans.get_by_user(user_b) == []
    # The next start is an ordinary one, on a plan without the erased data, once the user is no longer refused.
    await end_erasure_lock(user_b, orch)
    again = await orch.start_session(user_b, plan_id, {})
    [stored] = await uow.treatment_plans.get_by_user(user_b)
    assert (stored.plan_id, stored.primary_diagnosis != "Erased") == (again.treatment_plan_id, True)
    assert (await orch.process_message(again.session_id, user_b, "Work was stressful this week", [])).success
    assert (await orch.end_session(again.session_id, user_b)).success


async def test_mvp_193_an_earlier_erasure_or_one_of_another_user_does_not_fail_the_start() -> None:
    """Only an erasure of the same user, and only one that ends after the start began, fails the start."""
    uow, user, other = create_unit_of_work("memory"), uuid4(), uuid4()
    orch = await _orch(uow)
    await orch.purge_user_caches(user)
    await end_erasure_lock(user, orch)
    save = uow.treatment_plans.save

    async def _other_user_erased_meanwhile(plan):
        await orch.purge_user_caches(other)
        return await save(plan)

    uow.treatment_plans.save = _other_user_erased_meanwhile
    start = await orch.start_session(user, uuid4(), {})
    assert start.success and (await orch.end_session(start.session_id, user)).success


@pytest.mark.parametrize("failing", [1, 2], ids=["first-save", "second-save"])
async def test_mvp_193_another_store_error_fails_the_start_and_is_not_a_taken_id(failing) -> None:
    """Only the two refusals show a taken id. After an outage the user must not get an older, or an empty, plan."""
    uow, plan_id, user_b, saves = create_unit_of_work("memory"), uuid4(), uuid4(), []
    if failing == 1:
        await uow.treatment_plans.save(TreatmentPlanEntity(user_id=user_b, primary_diagnosis="Older"))
    before = await uow.treatment_plans.get_by_user(user_b)
    _refuse_foreign_rows(uow, {plan_id: uuid4()} if failing == 2 else {}, asyncpg.InsufficientPrivilegeError)
    save = uow.treatment_plans.save

    async def _fail_once(plan):
        saves.append(plan.plan_id)
        if len(saves) == failing:
            raise ConnectionError("connection lost")
        return await save(plan)

    uow.treatment_plans.save = _fail_once
    orch = await _orch(uow)
    with pytest.raises(ConnectionError):
        await orch.start_session(user_b, plan_id, {})
    assert len(saves) == failing and await uow.treatment_plans.get_by_user(user_b) == before
    assert orch._session_manager.get_user_sessions(user_b) == [] and not orch._treatment_plans


@pytest.mark.parametrize("case", ["cached", "refused-one-worker", "refused-two-workers"])
async def test_mvp_193_simultaneous_starts_with_a_taken_id_share_one_plan(case) -> None:
    """Each start finds no plan of the user before the other one stores its own."""
    uow, plan_id, user_a, user_b = create_unit_of_work("memory"), uuid4(), uuid4(), uuid4()
    orch = await _orch(uow)
    other = await _orch(uow) if case == "refused-two-workers" else orch
    if case == "cached":
        await orch.start_session(user_a, plan_id, {})
    else:
        _refuse_foreign_rows(uow, {plan_id: user_a}, asyncpg.InsufficientPrivilegeError)
    both_looked, read = asyncio.Barrier(2), uow.treatment_plans.get_active_by_user

    async def _read_together(user_id):
        plans = await read(user_id)
        await both_looked.wait()
        return plans

    uow.treatment_plans.get_active_by_user = _read_together
    first, second = await asyncio.gather(*(o.start_session(user_b, plan_id, {}) for o in (orch, other)))
    [stored] = await uow.treatment_plans.get_by_user(user_b)
    assert first.treatment_plan_id == second.treatment_plan_id == stored.plan_id != plan_id
    assert first.session_id != second.session_id


@pytest.mark.parametrize("case", ["cached", "dev-store", "refused"])
async def test_mvp_193_a_second_taken_id_still_gives_the_caller_a_plan(case) -> None:
    """Whoever knows both ids can compute the second one and occupy it too."""
    uow, plan_id, user_a, user_b = create_unit_of_work("memory"), uuid4(), uuid4(), uuid4()
    second_id = uuid5(plan_id, str(user_b))
    orch = await _orch(uow)
    if case == "refused":
        _refuse_foreign_rows(uow, {plan_id: user_a, second_id: user_a}, asyncpg.InsufficientPrivilegeError)
    else:
        for taken in (plan_id, second_id):
            await orch.start_session(user_a, taken, {"diagnosis": "Panic disorder"})
        if case == "dev-store":
            orch = await _orch(uow)
    starts = [await orch.start_session(user_b, plan_id, {}) for _ in range(2)]
    [stored] = await uow.treatment_plans.get_by_user(user_b)
    assert {start.treatment_plan_id for start in starts} == {stored.plan_id}
    assert stored.plan_id not in (plan_id, second_id)
    if case != "refused":
        for taken in (plan_id, second_id):
            kept = await uow.treatment_plans.get(taken)
            assert (kept.user_id, kept.primary_diagnosis) == (user_a, "Panic disorder")


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "refused-insert"])
async def test_mvp_193_an_ended_plan_under_the_second_id_is_not_overwritten(cached) -> None:
    """The user's own plan under an id is used in any state, as under the requested id."""
    uow, plan_id, user_a, user_b = create_unit_of_work("memory"), uuid4(), uuid4(), uuid4()
    ended = await uow.treatment_plans.save(TreatmentPlanEntity(
        plan_id=uuid5(plan_id, str(user_b)), user_id=user_b, primary_diagnosis="Ended", is_active=False))
    orch = await _orch(uow)
    if cached:
        await orch.start_session(user_a, plan_id, {})
    else:
        _refuse_foreign_rows(uow, {plan_id: user_a}, asyncpg.InsufficientPrivilegeError)
    start = await orch.start_session(user_b, plan_id, {"diagnosis": "Other"})
    [stored] = await uow.treatment_plans.get_by_user(user_b)
    assert start.treatment_plan_id == ended.plan_id
    assert (stored.primary_diagnosis, stored.is_active) == ("Ended", False)
