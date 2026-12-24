"""MVP-345 / MVP-346: the legacy audit model hashes every field, recomputes on verify and shares one tip."""
from __future__ import annotations

import threading
import time

import pytest
from structlog.testing import capture_logs

from solace_security.audit import (
    AsyncAuditLogger,
    AsyncAuditStore,
    AuditActor,
    AuditEvent,
    AuditEventType,
    AuditLogger,
    AuditOutcome,
    AuditResource,
    AuditSettings,
    AuditStore,
    InMemoryAuditStore,
    PostgresAuditStore,
)

KEY = "k" * 32
IF14 = {
    "AUTH_LOGIN_SUCCEEDED": "auth_login_succeeded", "AUTH_LOGIN_FAILED": "auth_login_failed",
    "AUTH_LOCKOUT": "auth_lockout", "AUTH_LOGOUT": "auth_logout", "AUTH_TOKEN_REFRESHED": "auth_token_refreshed",
    "AUTH_TOKEN_REVOKED": "auth_token_revoked", "AUTH_PASSWORD_CHANGED": "auth_password_changed",
    "AUTH_PASSWORD_RESET": "auth_password_reset", "AUTH_MFA_ENROLLED": "auth_mfa_enrolled",
    "AUTH_MFA_FAILED": "auth_mfa_failed", "AUTH_OAUTH_LOGIN": "auth_oauth_login",
    "ACCOUNT_DELETED": "account_deleted", "ACCOUNT_ERASED_IN_SERVICE": "account_erased_in_service",
    "PHI_READ": "phi_read", "PHI_WRITE": "phi_write", "PHI_DELETE": "phi_delete",
    "CRISIS_ALERT_SENT": "crisis_alert_sent", "CRISIS_ALERT_FAILED": "crisis_alert_failed",
    "CRISIS_ALERT_ACKNOWLEDGED": "crisis_alert_acknowledged",
    "ADMIN_CLINICIAN_PROVISIONED": "admin_clinician_provisioned", "ADMIN_ONCALL_CHANGED": "admin_oncall_changed",
    "ADMIN_ASSIGNMENT_CHANGED": "admin_assignment_changed", "CONSENT_CHANGED": "consent_changed",
}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "test")


def _settings():
    return AuditSettings(hmac_key=KEY, _env_file=None)


def _log(logger, action):
    return logger.log(
        AuditEventType.DATA_ACCESS, action, AuditOutcome.SUCCESS,
        AuditActor(actor_id="clin-1", roles=["clinician"], ip_address="10.0.0.1"),
        AuditResource(resource_type="diagnosis", resource_id="d-1", owner_id="patient-1", contains_phi=True),
        details={"route": "/x"},
    )


def test_mvp_345_content_tamper_is_detected():
    store = InMemoryAuditStore()
    logger = AuditLogger(store, _settings())
    first, second = _log(logger, "read:1"), _log(logger, "read:2")
    store._events[0] = first.model_copy(update={"actor": first.actor.model_copy(update={"actor_id": "other"}), "action": "read:x"})
    assert logger.verify_integrity(first.event_id, second.event_id) is False


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e: e.model_copy(update={"resource": e.resource.model_copy(update={"owner_id": "patient-2"})}),
        lambda e: e.model_copy(update={"resource": e.resource.model_copy(update={"contains_phi": False})}),
        lambda e: e.model_copy(update={"details": {"route": "/other"}}),
        lambda e: e.model_copy(update={"actor": e.actor.model_copy(update={"ip_address": "10.9.9.9"})}),
        lambda e: e.model_copy(update={"actor": e.actor.model_copy(update={"roles": ["admin"]})}),
    ],
)
def test_mvp_345_every_stored_field_is_hashed(mutate):
    logger = AuditLogger(InMemoryAuditStore(), _settings())
    event = _log(logger, "read:1")
    assert mutate(event).compute_hash("sha256", KEY) != event.event_hash


def test_mvp_345_deleted_middle_event_with_relinked_successor_is_detected():
    store = InMemoryAuditStore()
    logger = AuditLogger(store, _settings())
    a, _b, c = _log(logger, "a"), _log(logger, "b"), _log(logger, "c")
    store._events = [a, c.model_copy(update={"previous_hash": a.event_hash})]
    store._index = {a.event_id: 0, c.event_id: 1}
    assert logger.verify_integrity(a.event_id, c.event_id) is False


def test_mvp_346_two_loggers_on_one_store_keep_one_chain():
    store = InMemoryAuditStore()
    service_a, service_b = AuditLogger(store, _settings()), AuditLogger(store, _settings())
    a1 = _log(service_a, "a1")
    b1 = _log(service_b, "b1")
    a2 = _log(service_a, "a2")
    assert b1.previous_hash == a1.event_hash
    assert a2.previous_hash == b1.event_hash
    assert store.verify_chain(a1.event_id, a2.event_id) is True
    assert service_a.verify_integrity(a1.event_id, a2.event_id) is True


def test_mvp_091_if14_event_types_exist():
    for name, value in IF14.items():
        assert AuditEventType[name].value == value


async def test_mvp_345_postgres_audit_store_is_retired():
    with pytest.raises(RuntimeError, match="audit_runtime"):
        await PostgresAuditStore("postgresql://u:p@127.0.0.1:1/x").initialize()


# --- cases from the W3 readiness review ---


class _SlowTipStore(InMemoryAuditStore):
    """Leaves time between reading the tip and appending, so an unshared lock always forks the chain."""

    def get_latest_hash(self):
        tip = super().get_latest_hash()
        time.sleep(0.002)
        return tip


class _ListStore(AuditStore):
    """A store written against the old interface: no tip, no range read."""

    def __init__(self):
        self.events = []

    def store(self, event):
        self.events.append(event)

    def query(self, filters, limit=100, offset=0):
        return self.events[offset:offset + limit]

    def get_by_id(self, event_id):
        return next((e for e in self.events if e.event_id == event_id), None)

    def verify_chain(self, start_id, end_id):
        return True


class _AsyncListStore(AsyncAuditStore):
    """As _ListStore, async: verify_chain claims success, nothing can be recomputed."""

    def __init__(self):
        self.events = []

    async def initialize(self):
        return None

    async def store(self, event):
        self.events.append(event)

    async def query(self, filters, limit=100, offset=0):
        return self.events[offset:offset + limit]

    async def get_by_id(self, event_id):
        return next((e for e in self.events if e.event_id == event_id), None)

    async def verify_chain(self, start_id, end_id):
        return True

    async def close(self):
        return None


class _AsyncRangeStore(_AsyncListStore):
    async def iter_range(self, start_id, end_id):
        ids = [e.event_id for e in self.events]
        return self.events[ids.index(start_id):ids.index(end_id) + 1]


def _chain(length=3):
    store = InMemoryAuditStore()
    logger = AuditLogger(store, _settings())
    return store, logger, [_log(logger, f"read:{i}") for i in range(length)]


@pytest.mark.parametrize("field", sorted(set(AuditEvent.model_fields) - {"event_hash"}))
def test_mvp_345_hash_depends_on_each_event_field(field):
    """Walks the model itself, so a field added later cannot be left out of the hash."""
    event = AuditEvent(
        event_type=AuditEventType.DATA_ACCESS, action="read", outcome=AuditOutcome.SUCCESS,
        actor=AuditActor(actor_id="clin-1"), previous_hash="p" * 64,
    )
    other = AuditEvent(
        event_type=AuditEventType.PHI_ACCESS, action="write", outcome=AuditOutcome.DENIED,
        severity="critical", actor=AuditActor(actor_id="clin-2"),
        resource=AuditResource(resource_type="diagnosis", resource_id="d-1"), details={"route": "/x"},
        request_id="r-1", correlation_id="c-1", duration_ms=1.5, error_message="E_TIMEOUT", previous_hash="q" * 64,
    )
    changed = event.model_copy(update={field: getattr(other, field)})
    assert changed.compute_hash("sha256", KEY) != event.compute_hash("sha256", KEY)


def test_mvp_345_hash_ignores_role_order():
    logger = AuditLogger(InMemoryAuditStore(), _settings())
    event = _log(logger, "read:1")
    hashes = {
        event.model_copy(update={"actor": event.actor.model_copy(update={"roles": roles})}).compute_hash("sha256", KEY)
        for roles in (["admin", "clinician"], ["clinician", "admin"])
    }
    assert len(hashes) == 1


def test_mvp_345_single_event_with_wrong_hash_is_detected():
    store, logger, events = _chain(1)
    assert logger.verify_integrity(events[0].event_id, events[0].event_id) is True
    store._events[0] = events[0].model_copy(update={"action": "read:x"})
    assert logger.verify_integrity(events[0].event_id, events[0].event_id) is False


def test_mvp_345_event_without_hash_is_not_verified():
    store, logger, events = _chain(1)
    store._events[0] = events[0].model_copy(update={"event_hash": None})
    assert logger.verify_integrity(events[0].event_id, events[0].event_id) is False


def test_mvp_345_rewrite_without_the_key_is_detected():
    store, logger, events = _chain(1)
    forged = events[0].model_copy(update={"action": "read:x"})
    store._events[0] = forged.model_copy(update={"event_hash": forged.compute_hash("sha256", "")})
    assert logger.verify_integrity(events[0].event_id, events[0].event_id) is False


@pytest.mark.parametrize("position", [0, 1, 2], ids=["first", "middle", "last"])
def test_mvp_345_deleted_event_is_detected(position):
    store, logger, events = _chain(3)
    del store._events[position]
    assert logger.verify_integrity(events[0].event_id, events[-1].event_id) is False


def test_mvp_345_deleted_middle_event_is_detected_when_the_index_agrees():
    store, logger, events = _chain(3)
    store._events = [events[0], events[2]]
    store._index = {events[0].event_id: 0, events[2].event_id: 1}
    assert logger.verify_integrity(events[0].event_id, events[2].event_id) is False


def test_mvp_345_event_that_cannot_be_hashed_is_not_verified():
    store, logger, events = _chain(2)
    store._events[0] = events[0].model_copy(update={"details": {"route": object()}})
    assert logger.verify_integrity(events[0].event_id, events[1].event_id) is False


def test_mvp_345_unknown_ids_and_reversed_range_are_not_verified():
    store, logger, events = _chain(2)
    first, last = events[0].event_id, events[1].event_id
    assert logger.verify_integrity(first, last) is True
    assert logger.verify_integrity("unknown", last) is False
    assert logger.verify_integrity(first, "unknown") is False
    assert logger.verify_integrity(last, first) is False
    assert [e.event_id for e in store.iter_range(first, last)] == [first, last]
    assert store.iter_range(last, first) == []


def test_mvp_345_store_without_range_read_is_not_verified():
    logger = AuditLogger(_ListStore(), _settings())
    event = _log(logger, "read:1")
    assert logger.verify_integrity(event.event_id, event.event_id) is False


def test_mvp_345_later_changes_by_the_caller_do_not_reach_the_stored_event():
    store = InMemoryAuditStore()
    logger = AuditLogger(store, _settings())
    actor, details = AuditActor(actor_id="clin-1"), {"codes": ["a"]}
    event = logger.log(AuditEventType.DATA_ACCESS, "read", AuditOutcome.SUCCESS, actor, details=details)
    actor.ip_address = "10.0.0.9"
    details["codes"].append("b")
    assert store.get_all()[0].details == {"codes": ["a"]}
    assert logger.verify_integrity(event.event_id, event.event_id) is True


@pytest.mark.parametrize(
    "extra",
    [{"details": {"v": object()}}, {"details": {"v": b"\xff"}}, {"duration_ms": float("nan")}],
    ids=["object", "bytes", "nan-duration"],
)
def test_mvp_345_event_that_cannot_be_hashed_never_enters_the_chain(extra):
    store = InMemoryAuditStore()
    logger = AuditLogger(store, _settings())
    first = _log(logger, "read:1")
    with pytest.raises(ValueError):
        logger.log(AuditEventType.DATA_ACCESS, "read:2", AuditOutcome.SUCCESS, AuditActor(actor_id="clin-1"), **extra)
    assert store.get_all() == [first]
    assert _log(logger, "read:3").previous_hash == first.event_hash


def test_mvp_345_details_are_stored_in_the_form_that_was_hashed():
    """A value JSON changes (NaN to null, int key to text) is changed before the hash, not after it."""
    store = InMemoryAuditStore()
    logger = AuditLogger(store, _settings())
    event = logger.log(AuditEventType.DATA_ACCESS, "read", AuditOutcome.SUCCESS, AuditActor(actor_id="clin-1"),
                       details={"score": float("nan"), "codes": {1: ("a", "b")}})
    assert store.get_all()[0].details == {"score": None, "codes": {"1": ["a", "b"]}}
    reread = AuditEvent.model_validate_json(event.model_dump_json())
    assert reread.compute_hash("sha256", KEY) == event.event_hash


def test_mvp_346_two_loggers_in_two_threads_keep_one_chain():
    store = _SlowTipStore()
    loggers = [AuditLogger(store, _settings()) for _ in range(2)]
    barrier = threading.Barrier(2)

    def _work(logger, name):
        barrier.wait()
        for i in range(20):
            _log(logger, f"{name}:{i}")

    threads = [threading.Thread(target=_work, args=(lg, n)) for lg, n in zip(loggers, "ab", strict=True)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    events = store.get_all()
    assert len(events) == 40
    assert len({e.previous_hash for e in events}) == 40
    assert loggers[0].verify_integrity(events[0].event_id, events[-1].event_id) is True


def test_mvp_346_unreadable_tip_falls_back_to_the_last_known_hash():
    store = InMemoryAuditStore()
    logger = AuditLogger(store, _settings())
    first = _log(logger, "read:1")

    def _fail():
        raise ConnectionError("db-host.internal refused")

    store.get_latest_hash = _fail
    with capture_logs() as logs:
        second = _log(logger, "read:2")
    assert second.previous_hash == first.event_hash
    entry = next(e for e in logs if e["event"] == "audit_chain_continuity_at_risk")
    assert entry["log_level"] == "error"
    assert entry["error_type"] == "ConnectionError"
    assert "db-host" not in str(logs)


def test_mvp_346_store_without_a_tip_keeps_the_chain_of_its_logger():
    logger = AuditLogger(_ListStore(), _settings())
    first, second = _log(logger, "read:1"), _log(logger, "read:2")
    assert second.previous_hash == first.event_hash


def test_mvp_346_event_after_a_wiped_store_still_points_at_the_lost_event():
    store, logger, events = _chain(1)
    store.clear()
    assert _log(logger, "read:2").previous_hash == events[0].event_hash


async def test_mvp_345_async_logger_does_not_trust_a_link_only_store():
    logger = AsyncAuditLogger(_AsyncListStore(), _settings())
    event = await logger.log(AuditEventType.DATA_ACCESS, "read", AuditOutcome.SUCCESS, AuditActor(actor_id="clin-1"))
    assert await logger.verify_integrity(event.event_id, event.event_id) is False


async def test_mvp_345_async_logger_recomputes_when_the_store_reads_a_range():
    store = _AsyncRangeStore()
    logger = AsyncAuditLogger(store, _settings())
    actor = AuditActor(actor_id="clin-1")
    a = await logger.log(AuditEventType.DATA_ACCESS, "a", AuditOutcome.SUCCESS, actor)
    b = await logger.log(AuditEventType.DATA_ACCESS, "b", AuditOutcome.SUCCESS, actor)
    assert await logger.verify_integrity(a.event_id, b.event_id) is True
    store.events[0] = a.model_copy(update={"action": "x"})
    assert await logger.verify_integrity(a.event_id, b.event_id) is False


async def test_mvp_346_async_rehydrate_error_logs_only_the_error_type():
    class _Unreadable(_AsyncListStore):
        async def get_latest_hash(self):
            raise ConnectionError("db-host.internal refused")

    with capture_logs() as logs:
        await AsyncAuditLogger(_Unreadable(), _settings()).initialize()
    entry = next(e for e in logs if e["event"] == "audit_chain_continuity_at_risk")
    assert entry["error_type"] == "ConnectionError"
    assert "db-host" not in str(logs)


def test_mvp_345_postgres_audit_store_carries_no_schema_of_its_own():
    """Slot 011 owns audit_events; the retired store must not describe another one."""
    for name in ("CREATE_TABLE_SQL", "CREATE_INDEXES_SQL", "IMMUTABILITY_RULES_SQL"):
        assert not hasattr(PostgresAuditStore, name)


# --- fix round 1: no caller holds a reference into a stored event ---


def _change(event):
    """Changes every mutable part of an event: details (outer and nested), actor, roles and resource."""
    event.details["route"] = "/changed"
    event.details["codes"].append("b")
    event.actor.actor_id = "other"
    event.actor.roles.append("admin")
    event.resource.owner_id = "patient-2"


def _mutable_event_args():
    return {
        "event_type": AuditEventType.DATA_ACCESS, "action": "read", "outcome": AuditOutcome.SUCCESS,
        "actor": AuditActor(actor_id="clin-1", roles=["clinician"]),
        "resource": AuditResource(resource_type="diagnosis", resource_id="d-1", owner_id="patient-1"),
        "details": {"route": "/x", "codes": ["a"]},
    }


@pytest.mark.parametrize("make_store", [InMemoryAuditStore, _ListStore])
def test_mvp_345_changes_to_the_returned_event_do_not_reach_the_stored_event(make_store):
    store = make_store()
    event = AuditLogger(store, _settings()).log(**_mutable_event_args())
    original = event.model_dump_json()
    _change(event)
    assert store.get_by_id(event.event_id).model_dump_json() == original


async def test_mvp_345_async_changes_to_the_returned_event_do_not_reach_the_stored_event():
    store = _AsyncRangeStore()
    logger = AsyncAuditLogger(store, _settings())
    event = await logger.log(**_mutable_event_args())
    original = event.model_dump_json()
    _change(event)
    assert store.events[0].model_dump_json() == original
    assert await logger.verify_integrity(event.event_id, event.event_id) is True


@pytest.mark.parametrize(
    "read",
    [
        lambda store, event_id: store.get_all()[0],
        lambda store, event_id: store.query({})[0],
        lambda store, event_id: store.query({"actor_id": "clin-1"})[0],
        lambda store, event_id: store.get_by_id(event_id),
        lambda store, event_id: store.iter_range(event_id, event_id)[0],
    ],
    ids=["get_all", "query", "query-filtered", "get_by_id", "iter_range"],
)
def test_mvp_345_changes_to_an_event_read_back_do_not_reach_the_stored_event(read):
    store = InMemoryAuditStore()
    logger = AuditLogger(store, _settings())
    event = logger.log(**_mutable_event_args())
    original = event.model_dump_json()
    _change(read(store, event.event_id))
    assert store._events[0].model_dump_json() == original
    assert logger.verify_integrity(event.event_id, event.event_id) is True


def test_mvp_345_changes_after_a_direct_store_do_not_reach_the_stored_event():
    store = InMemoryAuditStore()
    event = AuditEvent(**_mutable_event_args())
    original = event.model_dump_json()
    store.store(event)
    _change(event)
    assert store._events[0].model_dump_json() == original
