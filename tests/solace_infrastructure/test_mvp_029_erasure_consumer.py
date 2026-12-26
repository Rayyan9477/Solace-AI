"""MVP-029 / IF-16: a PHI service erases a deleted user as that user, audits it and reports completion."""
from __future__ import annotations

import asyncio
import inspect
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from solace_common.request_context import get_current_user_id
from solace_events.consumer import EventConsumer
from solace_events.errors import (
    EventPlaneNotStartedError,
    EventPublishError,
    NonRetryableEventError,
    RetryableEventError,
)
from solace_events.schemas import (
    ConsentChangedKafkaEvent,
    EventMetadata,
    UserDeletedKafkaEvent,
    UserErasureCompletedKafkaEvent,
)
from solace_events.service_plane import (
    ServiceEventPlane,
    shutdown_service_event_plane,
    start_service_event_plane,
)
from solace_infrastructure.gdpr import consumer as consumer_module
from solace_infrastructure.gdpr.consumer import (
    erasure_group_id,
    handle_user_deleted,
    register_user_erasure_consumer,
    watch_late_consumer,
)
from solace_infrastructure.gdpr.erasure import UserDataErasure
from solace_infrastructure.runtime import ServiceRuntimeSpec
from solace_infrastructure.runtime.bootstrap import ServiceRuntime, stop_service_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.audit_runtime import sanitize_details


class _Plane:
    def __init__(self, fail_publish: bool = False) -> None:
        self.subs: list[dict] = []
        self.published: list = []
        self.fail_publish = fail_publish

    def subscribe(self, topic, event_types, handler, *, group_id, max_attempts=5) -> None:
        self.subs.append({"topic": topic, "event_types": tuple(event_types), "handler": handler, "group_id": group_id,
                          "max_attempts": max_attempts})

    async def publish(self, event, *, conn=None):
        if self.fail_publish:
            raise EventPublishError("broker down")
        self.published.append(event)
        return event.metadata.event_id


@pytest.fixture
def audits(monkeypatch):
    calls: list = []

    async def _audit(event_type, **kwargs) -> None:
        calls.append((event_type, kwargs))

    async def _erase_events(user_id) -> int:
        return 2

    monkeypatch.setattr("solace_security.audit_runtime.audit", _audit)
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.erase_user_events", _erase_events)
    return calls


def _stopped_half_way(audits) -> bool:
    """One row, which says that the attempt did not finish (WS-13.F6): never one of success."""
    [(_, kw)] = audits
    return kw["outcome"] is AuditOutcome.PARTIAL and kw["details"]["reason_code"] == "erasure_incomplete"


def _deleted(uid, req):
    return UserDeletedKafkaEvent(user_id=uid, reason="user_request",
                                 metadata=EventMetadata(correlation_id=req, source_service="user-service"))


async def test_mvp_029_consumer_erases_as_the_user_audits_and_reports(audits) -> None:
    plane, seen, purged = _Plane(), [], []
    erasure = UserDataErasure()

    async def _rows(uid: str) -> int:
        seen.append(get_current_user_id())
        return 3

    async def _purge(uid) -> None:
        purged.append(uid)

    erasure.register("memory_records", _rows)
    register_user_erasure_consumer(plane, service_name="memory-service", erasure=erasure, purge_caches=_purge)
    [sub] = plane.subs
    assert (sub["topic"], sub["event_types"], sub["group_id"]) == (
        "solace.users", ("user.deleted",), "solace-group-erasure-memory-service")
    assert sub["max_attempts"] == 5
    uid, req = uuid4(), uuid4()
    await sub["handler"](_deleted(uid, req))
    assert seen == [str(uid)] and get_current_user_id() is None and purged == [uid]
    [done] = plane.published
    assert isinstance(done, UserErasureCompletedKafkaEvent)
    assert (done.user_id, done.service_name, done.erasure_request_id) == (uid, "memory-service", req)
    assert done.stores == {"memory_records": 3, "event_tables": 2} and done.metadata.correlation_id == req
    [(event_type, kw)] = audits
    assert event_type == AuditEventType.ACCOUNT_ERASED_IN_SERVICE and kw["actor_type"] == "service"
    assert kw["subject_user_id"] == str(uid) and kw["details"]["erasure_request_id"] == str(req)


async def test_mvp_029_incomplete_erasure_is_retryable_and_reports_nothing(audits) -> None:
    plane, erasure = _Plane(), UserDataErasure()

    async def _down(uid: str) -> int:
        raise RuntimeError("store down for alice@example.test")

    erasure.register("therapy_sessions", _down)
    register_user_erasure_consumer(plane, service_name="therapy-service", erasure=erasure)
    uid = uuid4()
    with pytest.raises(RetryableEventError) as exc:
        await plane.subs[0]["handler"](_deleted(uid, uuid4()))
    assert "therapy_sessions" in str(exc.value)
    assert str(uid) not in str(exc.value) and "alice" not in str(exc.value)
    assert plane.published == [] and _stopped_half_way(audits)


async def test_mvp_029_a_service_with_no_stores_dead_letters(audits) -> None:
    plane = _Plane()
    register_user_erasure_consumer(plane, service_name="safety-service", erasure=UserDataErasure())
    with pytest.raises(NonRetryableEventError):
        await plane.subs[0]["handler"](_deleted(uuid4(), uuid4()))


async def test_mvp_029_completion_publish_failure_is_retryable(audits) -> None:
    plane, erasure = _Plane(fail_publish=True), UserDataErasure()

    async def _zero(uid: str) -> int:
        return 0

    erasure.register("personality_profiles", _zero)
    register_user_erasure_consumer(plane, service_name="personality-service", erasure=erasure)
    with pytest.raises(RetryableEventError):
        await plane.subs[0]["handler"](_deleted(uuid4(), uuid4()))


async def test_mvp_029_other_user_events_are_ignored(audits) -> None:
    plane, erasure = _Plane(), UserDataErasure()

    async def _zero(uid: str) -> int:
        return 0

    erasure.register("x", _zero)
    register_user_erasure_consumer(plane, service_name="diagnosis-service", erasure=erasure)
    await plane.subs[0]["handler"](ConsentChangedKafkaEvent(user_id=uuid4(), consent_type="privacy_policy",
                                                            action="revoked"))
    assert plane.published == [] and audits == []


# --- beyond the brief's cases ---------------------------------------------------------------------------------------

SECRET = "alice@example.test"
AUDIT_SECONDS = 5  # audit() returns within it (see its docstring)


def _counts(value: int):
    async def _delete(uid: str) -> int:
        return value

    return _delete


async def _fails(*_args) -> int:
    raise RuntimeError(f"store down for {SECRET}")


def _erasure(**stores) -> UserDataErasure:
    erasure = UserDataErasure()
    for name, deleter in stores.items():
        erasure.register(name, deleter)
    return erasure


async def test_mvp_029_completion_names_its_cause_and_its_source(audits) -> None:
    plane, event = _Plane(), _deleted(uuid4(), uuid4())
    done = await handle_user_deleted(event, plane=plane, service_name="memory-service", erasure=_erasure(rows=_counts(1)))
    assert plane.published == [done]
    assert done.metadata.causation_id == event.metadata.event_id
    assert done.metadata.event_id != event.metadata.event_id
    assert done.metadata.source_service == "memory-service"
    assert done.completed_at >= event.metadata.timestamp


async def test_mvp_029_audit_row_is_a_success_by_the_service_and_is_storable(audits) -> None:
    await handle_user_deleted(_deleted(uuid4(), uuid4()), plane=_Plane(), service_name="memory-service",
                              erasure=_erasure(memory_weaviate=_counts(4), memory_postgres=_counts(3)))
    [(_, kw)] = audits
    assert (kw["actor_id"], kw["outcome"]) == ("memory-service", AuditOutcome.SUCCESS)
    details = kw["details"]
    assert details["service"] == "memory-service" and details["count"] == 9
    assert details["stores"] == "event_tables,memory_postgres,memory_weaviate"
    assert sanitize_details(details) == details


async def test_mvp_029_a_long_list_of_stores_is_cut_not_redacted(audits) -> None:
    stores = {f"personality_store_{i:02}": _counts(1) for i in range(20)}
    done = await handle_user_deleted(_deleted(uuid4(), uuid4()), plane=_Plane(), service_name="personality-service",
                                     erasure=_erasure(**stores))
    [(_, kw)] = audits
    assert sanitize_details(kw["details"]) == kw["details"]
    assert kw["details"]["stores"].startswith("event_tables,personality_store_00,")
    assert kw["details"]["stores"].endswith(",...") and kw["details"]["count"] == 22
    assert set(done.stores) == {*stores, "event_tables"}


async def test_mvp_029_erases_as_the_user_then_audits_then_reports_as_no_user(audits, monkeypatch) -> None:
    order: list = []

    class _Marking(_Plane):
        async def publish(self, event, *, conn=None):
            order.append(("publish", get_current_user_id()))
            return await super().publish(event, conn=conn)

    async def _audit(event_type, **kwargs) -> None:
        order.append(("audit", get_current_user_id()))

    async def _rows(uid: str) -> int:
        order.append(("rows", get_current_user_id()))
        return 1

    async def _events(uid) -> int:
        order.append(("events", get_current_user_id()))
        return 0

    async def _purge(uid) -> None:
        order.append(("caches", get_current_user_id()))

    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.erase_user_events", _events)
    monkeypatch.setattr("solace_security.audit_runtime.audit", _audit)
    uid = uuid4()
    await handle_user_deleted(_deleted(uid, uuid4()), plane=_Marking(), service_name="memory-service",
                              erasure=_erasure(rows=_rows), purge_caches=_purge)
    assert order == [("rows", str(uid)), ("events", str(uid)), ("caches", str(uid)), ("audit", None), ("publish", None)]


@pytest.mark.parametrize(("failing", "named"), [("events", "event_tables"), ("caches", "caches")])
async def test_mvp_029_failing_event_rows_or_caches_are_retryable_and_report_nothing(
        audits, monkeypatch, failing, named) -> None:
    if failing == "events":
        monkeypatch.setattr("solace_infrastructure.gdpr.consumer.erase_user_events", _fails)
    plane, uid = _Plane(), uuid4()
    with capture_logs() as logs, pytest.raises(RetryableEventError) as exc:
        await handle_user_deleted(_deleted(uid, uuid4()), plane=plane, service_name="memory-service",
                                  erasure=_erasure(rows=_counts(1)), purge_caches=_fails if failing == "caches" else None)
    assert named in str(exc.value) and "rows" not in str(exc.value)
    assert SECRET not in str(exc.value) and str(uid) not in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__context__ is None
    assert SECRET not in repr(logs)
    assert plane.published == [] and _stopped_half_way(audits) and get_current_user_id() is None


async def test_mvp_029_one_store_that_is_down_does_not_keep_the_event_rows_and_caches(audits, monkeypatch) -> None:
    erased: list = []

    async def _events(uid) -> int:
        erased.append("events")
        return 0

    async def _purge(uid) -> None:
        erased.append("caches")

    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.erase_user_events", _events)
    with pytest.raises(RetryableEventError) as exc:
        await handle_user_deleted(_deleted(uuid4(), uuid4()), plane=_Plane(), service_name="memory-service",
                                  erasure=_erasure(memory_weaviate=_fails, memory_postgres=_counts(1)),
                                  purge_caches=_purge)
    assert erased == ["events", "caches"]
    assert "memory_weaviate" in str(exc.value) and "memory_postgres" not in str(exc.value)


async def test_mvp_029_a_redelivery_that_finds_no_rows_still_reports(audits, monkeypatch) -> None:
    async def _no_events(uid) -> int:
        return 0

    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.erase_user_events", _no_events)
    plane, event = _Plane(), _deleted(uuid4(), uuid4())
    for _ in range(2):
        await handle_user_deleted(event, plane=plane, service_name="memory-service", erasure=_erasure(rows=_counts(0)))
    assert [done.stores for done in plane.published] == [{"rows": 0, "event_tables": 0}] * 2
    assert len(audits) == 2


async def test_mvp_029_an_event_plane_that_is_not_started_is_retryable(audits) -> None:
    class _Stopped(_Plane):
        async def publish(self, event, *, conn=None):
            raise EventPlaneNotStartedError("not started")

    with pytest.raises(RetryableEventError):
        await handle_user_deleted(_deleted(uuid4(), uuid4()), plane=_Stopped(), service_name="memory-service",
                                  erasure=_erasure(rows=_counts(1)))


async def test_mvp_029_logs_hold_no_user_and_no_error_text_of_the_handler(audits) -> None:
    uid, req = uuid4(), uuid4()
    with capture_logs() as logs:
        await handle_user_deleted(_deleted(uid, req), plane=_Plane(), service_name="memory-service",
                                  erasure=_erasure(rows=_counts(1)))
    [line] = [entry for entry in logs if entry["event"] == "user_erasure_completed"]
    assert line["service"] == "memory-service" and line["erasure_request_id"] == str(req)
    assert line["stores"] == ["event_tables", "rows"] and str(uid) not in repr(line)


# --- a part that hangs -----------------------------------------------------------------------------------------------


async def _hangs(*_args) -> int:
    await asyncio.Event().wait()
    raise AssertionError("unreachable")


async def _hangs_when_cancelled_too(*_args) -> int:
    """As asyncpg does with a server that stopped answering: the ROLLBACK after the cancelled query waits as well.

    It ends by itself. ``asyncio.timeout`` cancels once and this part takes that, so the next one would hang forever.
    """
    try:
        await asyncio.sleep(5)
    finally:
        await asyncio.wait_for(asyncio.Event().wait(), 5)
    raise AssertionError("unreachable")


@pytest.fixture
def short_budget(monkeypatch):
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.ERASE_BUDGET_SECONDS", 0.4)
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.REPORT_BUDGET_SECONDS", 0.2)


def _records(erased: list, name: str, returns=0):
    async def _run(*_args):
        erased.append((name, get_current_user_id()))
        return returns

    return _run


@pytest.mark.parametrize("hang", [_hangs, _hangs_when_cancelled_too])
@pytest.mark.parametrize("hanging", [{"weaviate"}, {"events"}, {"caches"}, {"weaviate", "events", "caches"}])
async def test_mvp_029_a_part_that_hangs_is_named_and_does_not_keep_the_others(
        audits, monkeypatch, short_budget, hang, hanging) -> None:
    erased, plane, uid = [], _Plane(), uuid4()
    parts = {name: hang if name in hanging else _records(erased, name)
             for name in ("weaviate", "redis", "events", "caches")}
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.erase_user_events", parts["events"])
    with capture_logs() as logs, pytest.raises(RetryableEventError) as exc:
        async with asyncio.timeout(2) as attempt:  # the consumer's own limit
            await handle_user_deleted(_deleted(uid, uuid4()), plane=plane, service_name="memory-service",
                                      erasure=_erasure(weaviate=parts["weaviate"], redis=parts["redis"]),
                                      purge_caches=parts["caches"])
    assert not attempt.expired()  # a part that takes the cancellation hides it
    assert erased == [(name, str(uid)) for name in parts if name not in hanging]
    reported = {"events": "event_tables"}
    named = [reported.get(name, name) for name in parts if name in hanging]
    assert str(exc.value) == f"erasure incomplete in memory-service: {', '.join(named)}"
    lines = [entry for entry in logs if entry["event"] == "erasure_store_failed"]
    assert [(line["store"], line["error_type"]) for line in lines] == [(name, "TimeoutError") for name in named]
    assert plane.published == [] and _stopped_half_way(audits) and get_current_user_id() is None


@pytest.fixture
def hanging_clock(monkeypatch):
    """Every limited part hangs, on a clock that only the limits move: the limits in the order they were used."""
    now, limits = 0.0, []

    async def _run_within(part, seconds):
        nonlocal now
        part.close()
        limits.append(seconds)
        now += seconds
        raise TimeoutError

    monkeypatch.setattr("solace_infrastructure.gdpr.erasure.time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr("solace_infrastructure.gdpr.erasure.run_within", _run_within)
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.run_within", _run_within)
    return limits


@pytest.mark.parametrize(("purge", "parts"), [(_hangs, 4), (None, 3)])
async def test_mvp_029_parts_that_all_hang_use_the_budget_and_no_more(audits, hanging_clock, purge, parts) -> None:
    with pytest.raises(RetryableEventError):
        async with asyncio.timeout(2):  # a part without a limit really hangs
            await handle_user_deleted(_deleted(uuid4(), uuid4()), plane=_Plane(), service_name="memory-service",
                                      erasure=_erasure(weaviate=_hangs, redis=_hangs), purge_caches=purge)
    assert len(hanging_clock) == parts
    assert sum(hanging_clock) == pytest.approx(consumer_module.ERASE_BUDGET_SECONDS)


async def test_mvp_029_the_report_has_its_own_limit(audits, monkeypatch, hanging_clock) -> None:
    async def _done(self, part):
        return await part

    monkeypatch.setattr("solace_infrastructure.gdpr.erasure.ErasureBudget.run", _done)
    with pytest.raises(RetryableEventError, match="could not report its erasure"):
        await handle_user_deleted(_deleted(uuid4(), uuid4()), plane=_Plane(), service_name="memory-service",
                                  erasure=_erasure(rows=_counts(1)))
    assert hanging_clock == [consumer_module.REPORT_BUDGET_SECONDS]


async def test_mvp_029_a_report_that_hangs_is_retryable_and_counted(audits, monkeypatch, short_budget) -> None:
    class _Hanging(_Plane):
        async def publish(self, event, *, conn=None):
            return await _hangs()

    lost: list = []
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.record_publish_failure", lost.append)
    with pytest.raises(RetryableEventError, match="could not report its erasure"):
        async with asyncio.timeout(2):
            await handle_user_deleted(_deleted(uuid4(), uuid4()), plane=_Hanging(), service_name="memory-service",
                                      erasure=_erasure(rows=_counts(1)))
    assert lost == ["memory-service"]


def test_mvp_029_the_limits_fit_in_one_attempt_of_the_consumer() -> None:
    attempt = inspect.signature(EventConsumer.__init__).parameters["handler_timeout_seconds"].default
    assert (consumer_module.ERASE_BUDGET_SECONDS + AUDIT_SECONDS + consumer_module.REPORT_BUDGET_SECONDS) < attempt


# --- on a real event plane (in memory) ------------------------------------------------------------------------------

SERVICE = "svc-029"


@pytest.fixture
async def real_plane(monkeypatch):
    monkeypatch.setenv("EVENTS_ENABLED", "true")
    plane = await start_service_event_plane(SERVICE, pool=None, strict=False, use_mock=True)
    yield plane
    await shutdown_service_event_plane()


async def _deliver(plane: ServiceEventPlane, event) -> None:
    consumer = plane._groups[erasure_group_id(SERVICE)].consumer
    await consumer._process_message("solace.users", 0, 0, json.dumps(event.to_dict()).encode())


async def test_mvp_029_late_subscription_erases_and_reports_through_the_plane(real_plane, monkeypatch) -> None:
    async def _audit(event_type, **kwargs) -> None:
        return None

    monkeypatch.setattr("solace_security.audit_runtime.audit", _audit)
    register_user_erasure_consumer(real_plane, service_name=SERVICE, erasure=_erasure(rows=_counts(2)))
    uid, req = uuid4(), uuid4()
    await _deliver(real_plane, _deleted(uid, req))
    [row] = [r for r in real_plane._outbox_store._records.values() if r.event_type == "user.erasure.completed"]
    assert row.event_payload["erasure_request_id"] == str(req) and row.event_payload["stores"] == {"rows": 2, "event_tables": 0}


async def test_mvp_029_the_dead_letter_names_the_store_and_quotes_nothing(real_plane) -> None:
    register_user_erasure_consumer(real_plane, service_name=SERVICE, erasure=_erasure(rows=_fails))
    await _deliver(real_plane, _deleted(uuid4(), uuid4()))
    [record] = real_plane._dlq_store._records.values()
    assert record.consumer_group == erasure_group_id(SERVICE)
    assert record.is_retriable and "rows" in record.error_message
    assert SECRET not in repr(record)


async def test_mvp_029_the_dead_letter_names_the_store_that_hangs(real_plane, short_budget) -> None:
    erased: list = []
    register_user_erasure_consumer(real_plane, service_name=SERVICE,
                                   erasure=_erasure(store_a=_hangs, store_b=_records(erased, "b")),
                                   purge_caches=_records(erased, "caches"))
    real_plane._groups[erasure_group_id(SERVICE)].consumer._handler_timeout_seconds = 2
    await _deliver(real_plane, _deleted(uuid4(), uuid4()))
    [record] = real_plane._dlq_store._records.values()
    assert record.is_retriable and record.error_message.endswith("erasure incomplete in svc-029: store_a")
    assert [name for name, _ in erased] == ["b", "caches"] * 5
    assert real_plane._outbox_store._records == {}


def _runtime(plane: ServiceEventPlane | None) -> ServiceRuntime:
    runtime = ServiceRuntime(ServiceRuntimeSpec(service_name=SERVICE, environment="test"))
    runtime.event_plane = plane
    return runtime


async def test_mvp_029_live_sees_a_dead_erasure_consumer(real_plane) -> None:
    runtime, group = _runtime(real_plane), erasure_group_id(SERVICE)
    register_user_erasure_consumer(real_plane, service_name=SERVICE, erasure=_erasure(rows=_counts(0)))
    watch_late_consumer(runtime, group)
    assert runtime.dead_background_task() is None
    task = real_plane.long_running_tasks()[f"consumer:{group}"]
    task.cancel()
    await asyncio.wait({task})
    assert runtime.dead_background_task() == f"consumer:{group}"


async def test_mvp_029_shutdown_drains_the_plane_before_the_task_is_cancelled(real_plane, monkeypatch) -> None:
    runtime, group, seen = _runtime(real_plane), erasure_group_id(SERVICE), []
    register_user_erasure_consumer(real_plane, service_name=SERVICE, erasure=_erasure(rows=_counts(0)))
    task, stop = real_plane.long_running_tasks()[f"consumer:{group}"], real_plane.stop

    async def _stop() -> None:
        seen.append(task.done())
        await stop()

    monkeypatch.setattr(real_plane, "stop", _stop)
    watch_late_consumer(runtime, group)
    await stop_service_runtime(runtime)
    assert seen == [False] and task.done()


async def test_mvp_029_watching_without_a_plane_or_a_task_does_nothing(real_plane) -> None:
    for runtime in (_runtime(None), _runtime(real_plane)):
        watch_late_consumer(runtime, erasure_group_id(SERVICE))
        assert runtime._background_tasks == {} and runtime._shutdown_closers == []
