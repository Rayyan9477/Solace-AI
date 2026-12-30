"""WS-14.F3: user.deleted is published again 1 hour and 23 hours after the first, for data stored after an erasure."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
import structlog
from fastapi import FastAPI
from fixtures import (
    InMemoryErasureRequestRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)
from pydantic import ValidationError
from runtime_fakes import fake_runtime

import src.config as config
import src.main as main
from solace_common.request_context import get_current_user_id
from solace_events.errors import EventPublishError
from solace_events.schemas import UserErasureCompletedKafkaEvent
from src.domain import erasure as erasure_module
from src.domain.entities import User
from src.domain.erasure import EXPECTED_ERASURE_SERVICES
from src.domain.service import UserService
from src.infrastructure.repository import RepositoryError

DELAYS = (timedelta(hours=1), timedelta(hours=23))
START = datetime(2027, 3, 1, 12, 0, tzinfo=UTC)


class _Plane:
    def __init__(self) -> None:
        self.published: list[tuple] = []
        self.fail_for: set[UUID] = set()

    async def publish(self, event, *, conn=None):
        if event.user_id in self.fail_for:
            raise EventPublishError("broker down for gone@example.com")
        self.published.append((event, conn))
        return event.metadata.event_id


class _World:
    """One user-service on a clock that only the test moves."""

    def __init__(self) -> None:
        self.now, self.plane, self.requests = START, _Plane(), InMemoryErasureRequestRepository()
        self.requests.now = lambda: self.now
        self.users = InMemoryUserRepository()
        self.erased: list[tuple[UUID, UUID | str | None]] = []  # whose event rows, and as whom
        self.erase_error: Exception | None = None
        self.svc = self.worker()

    def worker(self) -> UserService:
        return UserService(user_repository=self.users, preferences_repository=InMemoryUserPreferencesRepository(),
                           erasure_request_repository=self.requests, event_plane=self.plane,
                           erase_events=self._erase_events)

    async def _erase_events(self, user_id: UUID) -> int:
        self.erased.append((user_id, get_current_user_id()))
        if self.erase_error is not None:
            raise self.erase_error
        return 0

    async def deleted_user(self, reason: str = "user_request") -> tuple[UUID, UUID]:
        """The ids of a new user whose account is deleted now, and of the erasure request."""
        user = await self.users.save(User(email=f"{uuid4().hex}@example.com", password_hash="h", display_name="G"))
        result = await self.svc.delete_user(user.user_id, reason=reason)
        assert result.success is True
        return user.user_id, result.erasure_request_id

    async def repeat_at(self, **after_the_first: float) -> int:
        self.now = START + timedelta(**after_the_first)
        return await self.svc.repeat_due_erasures(DELAYS)

    def events(self) -> list:
        return [event for event, _ in self.plane.published]


@pytest.fixture
def world() -> _World:
    return _World()


@pytest.fixture
def logs(monkeypatch: pytest.MonkeyPatch):
    with structlog.testing.capture_logs() as captured:
        monkeypatch.setattr(erasure_module, "logger", structlog.get_logger("test"))
        yield captured


def _completed(user_id: UUID, request_id: UUID, service: str, rows: int = 1) -> UserErasureCompletedKafkaEvent:
    return UserErasureCompletedKafkaEvent(user_id=user_id, service_name=service, erasure_request_id=request_id,
                                          stores={"rows": rows}, completed_at=datetime.now(UTC))


@pytest.mark.asyncio
async def test_ws14_f3_one_repeat_after_1_hour_one_after_23_hours_and_none_later(world) -> None:
    user_id, request_id = await world.deleted_user("admin_request")
    seen = []
    for hours in (0, 0.99, 1, 1.1, 12, 22.99, 23, 23.1, 24, 24 * 30):
        await world.repeat_at(hours=hours)
        seen.append(len(world.plane.published))
    assert seen == [1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    for event in world.events():
        assert (event.event_type, event.user_id, event.reason) == ("user.deleted", user_id, "admin_request")
        assert (event.metadata.correlation_id, event.metadata.source_service) == (request_id, "user-service")
    # A consumer skips an event id that it has handled.
    assert len({event.metadata.event_id for event in world.events()}) == 3


@pytest.mark.asyncio
async def test_ws14_f3_the_repeat_is_published_on_the_connection_that_counts_it(world) -> None:
    await world.deleted_user()
    first = world.requests.last_conn
    assert await world.repeat_at(hours=1) == 1
    assert world.requests.last_conn is not first and world.plane.published[-1][1] is world.requests.last_conn


@pytest.mark.asyncio
async def test_ws14_f3_after_a_long_outage_the_overdue_repeats_come_an_hour_apart(world) -> None:
    await world.deleted_user()
    assert [await world.repeat_at(hours=hours) for hours in (72, 72, 72.99, 73, 73, 99)] == [1, 0, 0, 1, 0, 0]
    assert len(world.plane.published) == 3


@pytest.mark.asyncio
async def test_ws14_f3_the_first_delay_is_also_the_least_time_between_two_events(world) -> None:
    await world.deleted_user()
    delays, counts = (timedelta(hours=3), timedelta(hours=20)), []
    for hours in (72, 74.99, 75):
        world.now = START + timedelta(hours=hours)
        counts.append(await world.svc.repeat_due_erasures(delays))
    assert counts == [1, 0, 1]


@pytest.mark.asyncio
async def test_ws14_f3_an_event_that_is_sent_after_the_request_was_read_holds_the_repeat_up(world) -> None:
    """The time between two events is checked again when the repeat is counted."""
    _, request_id = await world.deleted_user()
    due_repeats = world.requests.due_repeats

    async def _due(*args, **kwargs):
        due = await due_repeats(*args, **kwargs)
        world.requests.sent_at[request_id] = world.now
        return due

    world.requests.due_repeats = _due
    assert await world.repeat_at(hours=1) == 0
    assert len(world.plane.published) == 1


@pytest.mark.asyncio
async def test_ws14_f3_two_workers_publish_a_repeat_once(world) -> None:
    await world.deleted_user()
    other, world.now = world.worker(), START + timedelta(hours=1)
    counts = await asyncio.gather(world.svc.repeat_due_erasures(DELAYS), other.repeat_due_erasures(DELAYS))
    assert sorted(counts) == [0, 1] and len(world.plane.published) == 2


@pytest.mark.asyncio
async def test_ws14_f3_this_service_erases_again_as_the_user_before_it_publishes(world) -> None:
    user_id, _ = await world.deleted_user()
    world.erased.clear()
    publish, order = world.plane.publish, []

    async def _publish(event, *, conn=None):
        order.append(list(world.erased))
        return await publish(event, conn=conn)

    world.plane.publish = _publish
    assert await world.repeat_at(hours=1) == 1
    [[(erased, acting)]] = order
    assert (erased, UUID(str(acting))) == (user_id, user_id)
    assert get_current_user_id() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("part", ["own erasure", "publish"])
async def test_ws14_f3_an_error_is_tried_again_at_the_next_pass(world, logs, part) -> None:
    user_id, request_id = await world.deleted_user()
    other_id, _ = await world.deleted_user()
    if part == "publish":
        world.plane.fail_for = {user_id}
        assert await world.repeat_at(hours=1) == 1  # the other user's
        assert world.events()[-1].user_id == other_id
    else:
        world.erase_error = RuntimeError("row of gone@example.com")
        assert await world.repeat_at(hours=1) == 0
    failed = [entry for entry in logs if entry["event"] == "erasure_repeat_failed"]
    assert failed[0] == {"event": "erasure_repeat_failed", "log_level": "warning", "request_id": str(request_id),
                         "error_type": "EventPublishError" if part == "publish" else "ErasureIncomplete"}
    assert "gone@example.com" not in repr(logs)
    world.plane.fail_for, world.erase_error = set(), None
    await world.repeat_at(hours=1.1)
    assert sorted(str(event.user_id) for event in world.events()) == sorted([str(user_id), str(other_id)] * 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(("part", "limit", "error_type"), [
    ("own erasure", "REPEAT_ERASE_SECONDS", "ErasureIncomplete"), ("publish", "REPEAT_LIMIT_SECONDS", "TimeoutError")])
async def test_ws14_f3_a_part_that_hangs_does_not_keep_other_users_waiting(
        world, logs, monkeypatch, part, limit, error_type) -> None:
    user_id, request_id = await world.deleted_user()
    other_id, _ = await world.deleted_user()
    monkeypatch.setattr(erasure_module, limit, 2.0)
    publish, erase = world.plane.publish, world._erase_events

    async def _publish(event, *, conn=None):
        if part == "publish" and event.user_id == user_id:
            await asyncio.Event().wait()
        return await publish(event, conn=conn)

    async def _erase(erased_id: UUID) -> int:
        if part == "own erasure" and erased_id == user_id:
            await asyncio.Event().wait()
        return await erase(erased_id)

    world.plane.publish, world._erase_events = _publish, _erase
    world.svc = world.worker()
    async with asyncio.timeout(30):
        assert await world.repeat_at(hours=1) == 1
    assert world.events()[-1].user_id == other_id
    assert [(e["request_id"], e["error_type"]) for e in logs if e["event"] == "erasure_repeat_failed"] == [
        (str(request_id), error_type)]


@pytest.mark.asyncio
async def test_ws14_f3_a_database_that_hangs_ends_the_pass(world, monkeypatch) -> None:
    async def _due(*_args, **_kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(erasure_module, "REPEAT_LIMIT_SECONDS", 0.1)
    world.requests.due_repeats = _due
    async with asyncio.timeout(30) as guard:
        with pytest.raises(TimeoutError):
            await world.repeat_at(hours=1)
        assert not guard.expired()


@pytest.mark.asyncio
@pytest.mark.parametrize("part", ["own erasure", "publish"])
async def test_ws14_f3_a_cancelled_error_that_nobody_asked_for_is_an_error_of_one_user(world, logs, part) -> None:
    """A client can raise it by itself, for instance when it reconnects."""
    user_id, request_id = await world.deleted_user()
    other_id, _ = await world.deleted_user()
    publish, erase = world.plane.publish, world._erase_events

    async def _publish(event, *, conn=None):
        if part == "publish" and event.user_id == user_id:
            raise asyncio.CancelledError
        return await publish(event, conn=conn)

    async def _erase(erased_id: UUID) -> int:
        if part == "own erasure" and erased_id == user_id:
            raise asyncio.CancelledError
        return await erase(erased_id)

    world.plane.publish, world._erase_events = _publish, _erase
    world.svc = world.worker()
    assert await world.repeat_at(hours=1) == 1
    assert world.events()[-1].user_id == other_id
    assert [(e["request_id"], e["error_type"]) for e in logs if e["event"] == "erasure_repeat_failed"] == [
        (str(request_id), "CancelledError")]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["none", "another error"])
async def test_ws14_f3_a_shutdown_ends_a_pass_in_the_middle_of_a_repeat(world, logs, monkeypatch, answer) -> None:
    """Also when a client turns the cancellation into an error of its own."""
    await world.deleted_user()
    await world.deleted_user()
    started, reached, release = [], asyncio.Event(), asyncio.Event()

    async def _repeat(repeat, *_args) -> bool:
        started.append(repeat)
        reached.set()
        await release.wait()
        return True

    async def _within(part, _seconds):
        try:
            return await part
        except asyncio.CancelledError:
            raise RuntimeError("connection closed") from None

    monkeypatch.setattr(erasure_module, "_repeat_erasure", _repeat)
    world.now = START + timedelta(hours=1)
    monkeypatch.setattr(erasure_module, "FIRST_PASS_SECONDS", 0)
    if answer == "another error":
        monkeypatch.setattr(erasure_module, "run_within", _within)
    task = asyncio.create_task(erasure_module.repeat_erasures_forever(
        lambda: world.svc.repeat_due_erasures(DELAYS), interval_seconds=300))
    await asyncio.wait_for(reached.wait(), 10)
    task.cancel()
    done, _ = await asyncio.wait({task}, timeout=10)
    release.set()  # a task that goes on all the same reaches its long sleep, and ends with the loop of this test
    await asyncio.sleep(0.1)
    assert done and task.cancelled()
    assert len(started) == 1 and not [entry for entry in logs if entry["event"].startswith("erasure_repeat")]


@pytest.mark.asyncio
async def test_ws14_f3_a_finished_request_is_repeated_and_keeps_its_first_completion(world) -> None:
    user_id, request_id = await world.deleted_user()
    for service in EXPECTED_ERASURE_SERVICES:
        await world.svc.handle_erasure_completed(_completed(user_id, request_id, service))
    closed = await world.svc.get_erasure_status(request_id)
    assert closed.status == "complete"
    assert (await world.repeat_at(hours=1), await world.repeat_at(hours=23)) == (1, 1)
    for service in EXPECTED_ERASURE_SERVICES:
        await world.svc.handle_erasure_completed(_completed(user_id, request_id, service, rows=9))
    assert await world.svc.get_erasure_status(request_id) == closed


@pytest.mark.asyncio
async def test_ws14_f3_a_request_that_finished_before_the_repeats_existed_gets_none(world) -> None:
    """One that is still waiting for a service is repeated, however old it is."""
    world.now = erasure_module.REPEATS_EXIST_SINCE - timedelta(days=2)
    done_user, done = await world.deleted_user()
    open_user, _ = await world.deleted_user()
    for service in EXPECTED_ERASURE_SERVICES:
        await world.svc.handle_erasure_completed(_completed(done_user, done, service))
    world.plane.published.clear()
    assert await world.repeat_at(hours=0) == 1
    assert [event.user_id for event in world.events()] == [open_user]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["erasure_request_repository", "event_plane"])
async def test_ws14_f3_without_the_fanout_there_is_nothing_to_repeat(world, missing) -> None:
    parts = {"erasure_request_repository": world.requests, "event_plane": world.plane, missing: None}
    await world.deleted_user()
    world.now = START + timedelta(hours=1)
    svc = UserService(user_repository=world.users, preferences_repository=InMemoryUserPreferencesRepository(), **parts)
    assert await svc.repeat_due_erasures(DELAYS) == 0


# --- An erasure that nobody confirms (WS-04.F6, D-24) ---


def _open(logs) -> list[str]:
    assert all(set(e) == {"event", "log_level", "request_id"} and e["log_level"] == "error"
               for e in logs if e["event"] == "erasure_not_confirmed")
    return [e["request_id"] for e in logs if e["event"] == "erasure_not_confirmed"]


@pytest.mark.asyncio
async def test_ws04_f6_a_request_that_a_service_has_not_confirmed_after_24_hours_is_an_error_of_every_pass(world, logs) -> None:
    user_id, request_id = await world.deleted_user()
    done_user, done = await world.deleted_user()
    for service in EXPECTED_ERASURE_SERVICES:
        await world.svc.handle_erasure_completed(_completed(done_user, done, service))
    for service in EXPECTED_ERASURE_SERVICES[1:]:
        await world.svc.handle_erasure_completed(_completed(user_id, request_id, service))
    for hours in (1, 23, 23.99):
        await world.repeat_at(hours=hours)
    assert _open(logs) == []
    await world.repeat_at(hours=24.01)
    await world.repeat_at(hours=24 * 30)      # no repeat is left, and it is still open
    assert _open(logs) == [str(request_id)] * 2
    assert str(user_id) not in repr([e for e in logs if e["event"] == "erasure_not_confirmed"])
    await world.svc.handle_erasure_completed(_completed(user_id, request_id, EXPECTED_ERASURE_SERVICES[0]))
    await world.repeat_at(hours=24 * 31)
    assert len(_open(logs)) == 2


@pytest.mark.asyncio
async def test_ws04_f6_a_look_for_open_requests_that_fails_ends_the_pass_after_the_repeats(world) -> None:
    await world.deleted_user()

    async def _open_requests(_age):
        raise RepositoryError("The erasure request could not be stored or read")

    world.requests.unconfirmed = _open_requests
    with pytest.raises(RepositoryError):
        await world.repeat_at(hours=1)
    assert len(world.plane.published) == 2


# --- The background task ---


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RepositoryError("password=hunter2"), asyncio.CancelledError("password=hunter2")],
                         ids=["an error", "a cancelled error that nobody asked for"])
async def test_ws14_f3_a_pass_that_fails_is_logged_and_followed_by_the_next(logs, monkeypatch, error) -> None:
    monkeypatch.setattr(erasure_module, "FIRST_PASS_SECONDS", 0)
    passes, third = 0, asyncio.Event()

    async def _repeat_due() -> int:
        nonlocal passes
        passes += 1
        if passes == 3:
            third.set()
        raise error

    task = asyncio.create_task(erasure_module.repeat_erasures_forever(_repeat_due, interval_seconds=0.01))
    try:
        await asyncio.wait_for(third.wait(), 10)
        assert not task.done()
    finally:
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert logs[0] == {"event": "erasure_repeat_pass_failed", "log_level": "warning",
                       "error_type": type(error).__name__}


@pytest.mark.asyncio
async def test_ws14_f3_the_task_waits_between_two_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    steps: list = []

    async def _sleep(seconds: float) -> None:
        steps.append(seconds)
        if len(steps) >= 5:
            raise asyncio.CancelledError

    async def _repeat_due() -> int:
        steps.append("pass")
        return 0

    monkeypatch.setattr(erasure_module.asyncio, "sleep", _sleep)
    with pytest.raises(asyncio.CancelledError):
        await erasure_module.repeat_erasures_forever(_repeat_due, interval_seconds=300)
    assert steps == [erasure_module.FIRST_PASS_SECONDS, "pass", 300, "pass", 300]


def _lifespan_on(monkeypatch: pytest.MonkeyPatch, runtime) -> None:
    from contextlib import asynccontextmanager

    import src.infrastructure.event_bridge as event_bridge

    @asynccontextmanager
    async def _service_runtime(app, spec):
        yield runtime

    class _Bridge:
        async def stop(self) -> None:
            return None

    async def _initialize(**_kwargs):
        return _Bridge()

    monkeypatch.setattr(main, "service_runtime", _service_runtime)
    monkeypatch.setattr(event_bridge, "initialize_event_bridge", _initialize)


class _SubscribingPlane(_Plane):
    def subscribe(self, *args, **kwargs) -> None:
        return None

    def long_running_tasks(self) -> dict:
        return {}


@pytest.mark.asyncio
async def test_ws14_f3_the_service_runs_the_repeats_in_the_background(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(erasure_module, "FIRST_PASS_SECONDS", 0)
    # Three values that are not the defaults, so that one setting in the place of another is seen.
    for name, value in (("FIRST_MINUTES", "90"), ("SECOND_MINUTES", "800"), ("CHECK_SECONDS", "77")):
        monkeypatch.setenv(f"USER_ERASURE_REPEAT_{name}", value)
    runtime = fake_runtime(redis=None, event_plane=_SubscribingPlane(), environment="development")
    called, delays, intervals = asyncio.Event(), [], []
    forever = main.repeat_erasures_forever

    def _forever(repeat_due, *, interval_seconds):
        intervals.append(interval_seconds)
        return forever(repeat_due, interval_seconds=interval_seconds)

    monkeypatch.setattr(main, "repeat_erasures_forever", _forever)

    async def _repeat(self, given) -> int:
        delays.append(tuple(given))
        called.set()
        return 0

    monkeypatch.setattr(UserService, "repeat_due_erasures", _repeat)
    _lifespan_on(monkeypatch, runtime)
    async with main.lifespan(FastAPI()):
        task = runtime.background_tasks["erasure_repeats"]
        try:
            await asyncio.wait_for(called.wait(), 10)
        finally:
            task.cancel()
    assert delays == [(timedelta(minutes=90), timedelta(minutes=800))]
    assert intervals == [77]


@pytest.mark.asyncio
async def test_ws14_f3_without_an_event_plane_no_task_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = fake_runtime(redis=None, environment="development")
    _lifespan_on(monkeypatch, runtime)
    async with main.lifespan(FastAPI()):
        assert "erasure_repeats" not in runtime.background_tasks


# --- Settings ---


@pytest.mark.parametrize("environment", ["development", "test", "staging", "production"])
def test_ws14_f3_every_environment_has_the_same_delays(monkeypatch: pytest.MonkeyPatch, environment: str) -> None:
    monkeypatch.setenv("ENVIRONMENT", environment)
    monkeypatch.setenv("USER_SERVICE_ENV", environment)
    settings = config.UserServiceSettings().erasure_repeat
    assert (settings.delays, settings.check_seconds) == (DELAYS, 300)


@pytest.mark.parametrize(("name", "refused", "accepted"), [
    ("FIRST_MINUTES", ("29", "361"), ("30", "360")),
    ("SECOND_MINUTES", ("719", "1381"), ("720", "1380")),
    ("CHECK_SECONDS", ("9", "901"), ("10", "900")),
])
def test_ws14_f3_the_delays_have_bounds(monkeypatch: pytest.MonkeyPatch, name, refused, accepted) -> None:
    variable = f"USER_ERASURE_REPEAT_{name}"
    for value in refused:
        monkeypatch.setenv(variable, value)
        with pytest.raises(ValidationError):
            config.ErasureRepeatConfig()
    for value in accepted:
        monkeypatch.setenv(variable, value)
        assert getattr(config.ErasureRepeatConfig(), name.lower()) == int(value)
