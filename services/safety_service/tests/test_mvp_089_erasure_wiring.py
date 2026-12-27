"""MVP-089 (WS-12.12): what an erasure does with the data of this service, and how the lifespan wires it (IF-16).

Crisis records are kept under a pseudonym (D-24), the other stores lose their rows, and ``reason`` is encrypted (IF-13).
"""
from __future__ import annotations

import ast
import asyncio
import contextlib
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from services.safety_service.src.domain.crisis_detector import CrisisDetector, DetectionResult
from services.safety_service.src.domain.escalation import (
    REASON_UNAVAILABLE,
    EscalationManager,
    EscalationNotRecordedError,
    EscalationPriority,
    EscalationRecord,
    InMemoryEscalationRepository,
    PostgresEscalationRepository,
)
from services.safety_service.src.domain.factory import build_escalation_repository
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from services.safety_service.src.infrastructure.gdpr import (
    SafetyClinicalTablesEraser,
    build_user_data_erasure,
)
from services.safety_service.tests.test_mvp_088_strict_escalation_repository import (  # noqa: F401 - a fixture
    adopted_dev_app,
)
from services.safety_service.tests.test_postgres_escalation_repo import FakeAsyncpgPool
from solace_common.enums import CrisisLevel as L
from solace_common.request_context import acting_as_user, get_current_user_id
from solace_events.errors import RetryableEventError
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_infrastructure.gdpr import ErasureIncomplete, UserDataErasure, consumer
from solace_infrastructure.gdpr.consumer import erasure_group_id
from solace_security.phi_codec import (
    PHIConfigError,
    PHIDecryptError,
    crisis_pseudonym,
    get_phi_codec,
    reset_phi_codec,
)
from solace_testing.contracts import load_event_contracts, verify_event_producer

U, V = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"), UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
FIELD = "escalations.reason"
EVENTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events"
STORES = ("safety_in_memory_state", "safety_user_risk_state", "safety_assessments", "safety_plans", "safety_events",
          "contraindication_checks", "escalations")


@pytest.fixture(autouse=True)
def _codec(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k1")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "synthetic-search-salt-for-tests")
    monkeypatch.delenv("ENCRYPTION_RETIRED_KEYS_JSON", raising=False)
    reset_phi_codec()
    yield
    reset_phi_codec()


@pytest.fixture
def no_codec(monkeypatch, _codec):
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "")
    reset_phi_codec()


# ---------------------------------------------------------------------------------------------- the registered stores


class _Tables:
    async def _none(self, user_id):
        return 0

    delete_risk_state = delete_assessments = delete_plans = delete_events = delete_contraindication_checks = _none


def _erasure(repo, purge):
    return build_user_data_erasure(escalation_repo=repo, clinical_tables=_Tables(), purge_in_memory=purge)


def test_mvp_089_only_stores_that_exist_are_registered():
    async def _purge(user_id):
        return 1

    erasure = _erasure(InMemoryEscalationRepository(), _purge)
    # The open crisis records first, the escalations last: a record stored after the pseudonymization keeps the real id.
    assert erasure.store_names == STORES


class _Plane:
    def __init__(self) -> None:
        self.published: list = []

    def subscribe(self, topic, event_types, handler, **kwargs) -> None:
        assert (topic, list(event_types)) == ("solace.users", ["user.deleted"])
        self.handler = handler

    async def publish(self, event, **kwargs) -> None:
        self.published.append(event)


async def test_mvp_357_the_report_of_an_erasure_is_what_user_service_is_promised(monkeypatch):
    async def _one(*args, **kwargs):
        return 1

    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.erase_user_events", _one)
    monkeypatch.setattr("solace_security.audit_runtime.audit", _one)
    plane = _Plane()
    consumer.register_user_erasure_consumer(
        plane, service_name="safety-service", erasure=_erasure(InMemoryEscalationRepository(), _one))
    await plane.handler(UserDeletedKafkaEvent(user_id=U, metadata=EventMetadata(source_service="user-service")))
    [report] = plane.published
    [contract] = load_event_contracts(EVENTS / "safety__user")
    assert verify_event_producer(contract, report) == []
    assert set(report.stores) == set(contract.example["stores"]) and report.user_id == U


class _Connection:
    def __init__(self, seen):
        self._seen = seen

    async def execute(self, sql, *args):
        self._seen.append((sql, args, get_current_user_id()))
        return "DELETE 3"


@pytest.mark.parametrize("method, table", [
    ("delete_risk_state", "safety_user_risk_state"), ("delete_assessments", "safety_assessments"), ("delete_plans", "safety_plans"), ("delete_events", "safety_events"),
    ("delete_contraindication_checks", "contraindication_checks")])
async def test_mvp_089_a_clinical_table_is_erased_as_the_user(method, table):
    """The tables are under FORCE RLS, where a DELETE in another context finds nothing and looks fine."""
    seen, acquired_as = [], []

    @contextlib.asynccontextmanager
    async def acquire():
        acquired_as.append(get_current_user_id())
        yield _Connection(seen)

    delete = getattr(SafetyClinicalTablesEraser(acquire=acquire), method)
    with acting_as_user(V):
        assert await delete(str(U)) == 3
        assert get_current_user_id() == str(V)
    assert acquired_as == [str(U)]
    assert seen == [(f"DELETE FROM {table} WHERE user_id = $1", (U,), str(U))]
    for bad in ("", "not-a-uuid", None):
        with pytest.raises(ValueError):
            await delete(bad)
    assert len(acquired_as) == 1


# ---------------------------------------------------------------------------------------------- the state in memory


class _Detector(CrisisDetector):
    async def detect(self, content, **kwargs):
        return DetectionResult(crisis_detected=True, crisis_level=L.CRITICAL, risk_score=Decimal("0.85"),
                               categories=["suicidal_ideation"], trigger_indicators=["suicidal_ideation"],
                               detection_layers_triggered=[1])


class _Publisher:
    def __init__(self):
        self.events = []

    async def publish(self, event, *, conn=None):
        self.events.append(event)

    def pages(self):
        return [e.user_id for e in self.events if e.event_type.value == "safety.escalation.triggered"]


class _Reports:
    """The event plane of the consumer, for what it reports."""

    def __init__(self):
        self.events = []

    async def publish(self, event, *, conn=None):
        self.events.append(event)


class _DownRepo(InMemoryEscalationRepository):
    """The database is down for the users in ``down``."""

    down: frozenset[UUID] = frozenset()

    async def insert_decision(self, record, *, conn=None):
        if record.user_id in self.down:
            raise ConnectionError("synthetic")
        return await super().insert_decision(record, conn=conn)


@pytest.fixture(scope="module")
def detector():
    return _Detector()


@pytest.fixture
def repo():
    return _DownRepo()


@pytest.fixture
def publisher():
    return _Publisher()


@pytest.fixture
def service(repo, publisher, detector, monkeypatch):
    # Protective factors need the lexicon, which takes many seconds of processor time to load, and play no part here.
    monkeypatch.setattr("services.safety_service.src.domain.service._evidenced_factors", lambda text: set())
    return SafetyService(SafetyServiceSettings(), detector, EscalationManager(repository=repo), publisher)


def _users_in_memory(service):
    return {
        "risk": set(service._user_risk_history), "cache": set(service._assessment_cache),
        "turns": set(service._recent_turns),
        "readings": {user for _, user, _ in service._turn_readings},
    }


async def test_mvp_089_in_memory_state_is_purged(service, repo):
    for user in (U, V):
        await service.check_safety(user, uuid4(), "synthetic", "pre_check", turn_id=uuid4())
    assert all(users == {U, V} for users in _users_in_memory(service).values())
    assert await service.purge_user_count(str(U)) == 4
    assert all(users == {V} for users in _users_in_memory(service).values()), _users_in_memory(service)
    assert await service.purge_user_count(str(U)) == 0
    await repo.pseudonymize_user(V)  # the caches come after the escalations
    assert await service.purge_user(V) is None
    assert not any(_users_in_memory(service).values())


async def test_mvp_089_an_open_crisis_record_blocks_the_erasure_until_it_is_stored(service, repo, publisher):
    """Without it the page would be lost, or the record would come after the erasure with the real id."""
    repo.down = frozenset({U})
    await service.check_safety(U, uuid4(), "synthetic", "pre_check", turn_id=uuid4())
    assert service.pending_record_retries() == 1 and publisher.pages() == []
    erasure = _erasure(repo, service.purge_user_count)
    with pytest.raises(ErasureIncomplete) as failure:
        await erasure.erase(str(U))
    assert set(failure.value.failed) == {"safety_in_memory_state"}
    with pytest.raises(EscalationNotRecordedError):
        await service.purge_user(U)
    # The record waits, and the rest of the state is gone already.
    assert service.pending_record_retries() == 1 and not any(_users_in_memory(service).values())

    repo.down = frozenset()  # the record is in its backoff now, and the erasure does not wait for that
    assert (await erasure.erase(str(U))).complete is True
    assert service.pending_record_retries() == 0 and publisher.pages() == [U]
    [record] = repo._records.values()
    assert (record.user_id, record.crisis_level) == (crisis_pseudonym(U), "CRITICAL")


async def test_mvp_089_an_attempt_that_runs_already_blocks_the_erasure_too(service, repo, publisher, monkeypatch):
    """The retry loop started it. It would commit after the pseudonymization, so both steps of the erasure refuse."""
    repo.down = frozenset({U})
    await service.check_safety(U, uuid4(), "synthetic", "pre_check", turn_id=uuid4())
    repo.down = frozenset()
    started, database_answers = asyncio.Event(), asyncio.Event()
    insert, calls = repo.insert_decision, []

    async def slow(record, *, conn=None):
        calls.append(record)
        started.set()
        await database_answers.wait()
        return await insert(record, conn=conn)

    monkeypatch.setattr(repo, "insert_decision", slow)
    [attempt] = service.start_due_records()
    await started.wait()
    for purge in (service.purge_user_count, service.purge_user):
        with pytest.raises(EscalationNotRecordedError):
            await purge(U)
    assert len(calls) == 1 and not attempt.done()  # the erasure neither doubled the attempt nor ended it

    database_answers.set()
    assert await attempt is True
    assert service.pending_record_retries() == 0 and publisher.pages() == [U]
    assert (await _erasure(repo, service.purge_user_count).erase(str(U))).complete is True
    assert [record.user_id for record in repo._records.values()] == [crisis_pseudonym(U)]


@pytest.mark.parametrize("late", ["queued", "committed"])
async def test_mvp_089_a_record_that_comes_during_the_erasure_is_not_reported_as_erased(
        service, repo, publisher, monkeypatch, late):
    """A check that still runs stores its record with the real id after the escalations were done. The next delivery of
    the event gives it the pseudonym, and deletes its events."""
    async def none(user_id):
        return 0

    async def no_audit(*args, **kwargs):
        return None

    monkeypatch.setattr(consumer, "erase_user_events", none)
    monkeypatch.setattr(consumer.audit_runtime, "audit", no_audit)
    pseudonymize, late_checks = repo.pseudonymize_user, [uuid4()]

    async def pseudonymize_then_check(user_id):
        changed = await pseudonymize(user_id)
        if late_checks:
            repo.down = frozenset({U}) if late == "queued" else frozenset()
            await service.check_safety(U, uuid4(), "synthetic", "pre_check", turn_id=late_checks.pop())
            assert service.pending_record_retries() == (late == "queued")
            repo.down = frozenset()  # the database is back when the caches are purged
        return changed

    erasure = UserDataErasure()
    erasure.register("safety_in_memory_state", service.purge_user_count)
    erasure.register("escalations", pseudonymize_then_check)
    reports = _Reports()

    async def deliver():
        return await consumer.handle_user_deleted(
            UserDeletedKafkaEvent(user_id=U, metadata=EventMetadata(source_service="user-service")), plane=reports,
            service_name="safety-service", erasure=erasure, purge_caches=service.purge_user)

    with capture_logs() as logs, pytest.raises(RetryableEventError, match="caches$"):
        await deliver()
    assert reports.events == [] and publisher.pages() == [U]
    assert {"event": "safety_erasure_found_late_records", "log_level": "warning", "records": 1} in logs

    report = await deliver()
    assert reports.events == [report] and publisher.pages() == [U]
    assert [record.user_id for record in repo._records.values()] == [crisis_pseudonym(U)]


async def test_mvp_089_the_open_record_of_somebody_else_does_not_block(service, repo):
    repo.down = frozenset({V})
    await service.check_safety(V, uuid4(), "synthetic", "pre_check", turn_id=uuid4())
    assert await service.purge_user_count(str(U)) == 0
    assert service.pending_record_retries() == 1


async def test_mvp_089_a_hanging_database_leaves_no_history_behind(service, repo, monkeypatch):
    """The erasure cuts a store off after about 2.5 s, so what needs no database goes first."""
    repo.down = frozenset({U})
    await service.check_safety(U, uuid4(), "synthetic", "pre_check", turn_id=uuid4())

    async def hang(*args, **kwargs):
        await asyncio.sleep(60)

    monkeypatch.setattr(repo, "insert_decision", hang)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(service.purge_user_count(str(U)), 0.05)
    assert not any(_users_in_memory(service).values())


# ---------------------------------------------------------------------------------------------- the pseudonym


def test_mvp_089_the_pseudonym_is_the_one_of_notification_service():
    """13.14 uses the same function, so an escalation and its alert carry one id."""
    assert crisis_pseudonym(str(U).upper()) == UUID(
        hex=get_phi_codec().search_hash(str(U), purpose="crisis_pseudonym")[:32])


def _record(user, level="CRITICAL", **fields):
    return EscalationRecord(user_id=user, session_id=uuid4(), crisis_level=level,
                            priority=EscalationPriority.from_crisis_level(level), reason=f"auto:{level}:self_harm",
                            categories=["self_harm"], correlation_id=uuid4(), **fields)


async def test_mvp_089_in_memory_records_get_the_pseudonym_too():
    repo = InMemoryEscalationRepository()
    mine, other = [_record(U, context={"turn": 1}), _record(U)], _record(V)
    for record in (*mine, other):
        await repo.insert_decision(record)
    assert await repo.pseudonymize_user(str(U)) == 2
    for record in mine:
        kept = await repo.get_escalation(record.escalation_id)
        assert (kept.user_id, kept.session_id, kept.context) == (crisis_pseudonym(U), None, {})
        assert (kept.reason, kept.categories, kept.correlation_id) == (
            record.reason, record.categories, record.correlation_id)
    assert await repo.get_escalation(other.escalation_id) == other
    assert await repo.pseudonymize_user(U) == 0


async def test_mvp_089_a_late_attempt_of_an_erased_turn_stays_that_turn():
    """An attempt can commit and seem to fail; its retry must not page again, nor store the real id again."""
    repo = InMemoryEscalationRepository()
    first = _record(U, "HIGH")
    await repo.insert_decision(first)
    await repo.pseudonymize_user(U)
    again = _record(U, "HIGH")
    again.correlation_id = first.correlation_id
    stored, changed = await repo.insert_decision(again)
    assert (stored.escalation_id, changed) == (first.escalation_id, False)
    higher = _record(U, "CRITICAL")
    higher.correlation_id = first.correlation_id
    raised, changed = await repo.insert_decision(higher)
    assert (raised.escalation_id, raised.user_id, changed) == (first.escalation_id, crisis_pseudonym(U), True)
    assert len(repo._records) == 1


async def test_mvp_089_the_events_of_a_raised_erased_turn_do_not_name_the_user_or_the_session(service, repo, publisher):
    """The pseudonym beside the real session would undo the pseudonym, and no later erasure would find that event."""
    first = _record(U, "HIGH")
    await repo.insert_decision(first)
    await repo.pseudonymize_user(U)
    await service.check_safety(U, first.session_id, "synthetic", "pre_check", turn_id=first.correlation_id)
    assert len(publisher.events) == 3 and publisher.pages() == [crisis_pseudonym(U)]
    for event in publisher.events:
        assert (event.user_id, event.session_id) == (crisis_pseudonym(U), None)
        assert not any(str(real) in event.model_dump_json() for real in (U, first.session_id))


async def test_mvp_089_the_events_of_a_live_turn_keep_their_session(service, publisher):
    session = uuid4()
    await service.check_safety(U, session, "synthetic", "pre_check", turn_id=uuid4())
    assert [(event.user_id, event.session_id) for event in publisher.events] == [(U, session)] * 3


async def test_mvp_089_without_a_pseudonym_a_reused_turn_id_still_pages(monkeypatch):
    def broken(*args, **kwargs):
        raise PHIConfigError("synthetic")

    monkeypatch.setattr("services.safety_service.src.domain.escalation.crisis_pseudonym", broken)
    repo = InMemoryEscalationRepository()
    first, second = _record(U), _record(V)
    second.correlation_id = first.correlation_id
    await repo.insert_decision(first)
    _, changed = await repo.insert_decision(second)
    assert changed is True and len(repo._records) == 2


# ---------------------------------------------------------------------------------------------- reason (IF-13)


async def test_mvp_089_reason_is_stored_encrypted_with_its_key_id():
    pool = FakeAsyncpgPool()
    record = _record(U)
    await PostgresEscalationRepository(pool).save_escalation(record)
    row = pool._rows[record.escalation_id]
    assert row["reason"].startswith("enc:v1:test-k1:") and row["encryption_key_id"] == "test-k1"
    assert get_phi_codec().decrypt(row["reason"], field=FIELD, owner_id=U) == record.reason


async def test_mvp_089_an_encryption_failure_never_loses_the_record(no_codec):
    """Record and page are one transaction, and the codes of ``reason`` are stored in clear beside it."""
    pool, record = FakeAsyncpgPool(), _record(U)
    repo = PostgresEscalationRepository(pool)
    with capture_logs() as logs:
        await repo.save_escalation(record)
    row = pool._rows[record.escalation_id]
    assert (row["reason"], row["encryption_key_id"], row["crisis_level"]) == (REASON_UNAVAILABLE, None, "CRITICAL")
    [line] = [entry for entry in logs if entry["log_level"] == "critical"]
    assert line["event"] == "escalation_reason_not_encrypted" and record.reason not in str(logs)
    assert (await repo.get_escalation(record.escalation_id)).reason == REASON_UNAVAILABLE


async def test_mvp_089_a_reason_that_cannot_be_read_is_an_error():
    pool, record = FakeAsyncpgPool(), _record(U)
    repo = PostgresEscalationRepository(pool)
    await repo.save_escalation(record)
    pool._rows[record.escalation_id]["user_id"] = V  # the text belongs to its row
    with pytest.raises(PHIDecryptError):
        await repo.get_escalation(record.escalation_id)
    with pytest.raises(PHIDecryptError):
        await repo.get_active_escalations(V)


async def test_mvp_089_a_strict_service_refuses_a_clear_reason(monkeypatch):
    """Strict by its own environment, whatever the bare ENVIRONMENT says."""
    pool, record = FakeAsyncpgPool(), _record(U)
    repo = build_escalation_repository(pool, environment="production")
    await repo.save_escalation(record)
    pool._rows[record.escalation_id]["reason"] = record.reason
    with pytest.raises(PHIDecryptError):
        await repo.get_escalation(record.escalation_id)


async def test_mvp_089_context_is_never_stored():
    """IF-13 lists it as PHI, and nothing reads it."""
    pool = FakeAsyncpgPool()
    record = _record(U, context={"note": "synthetic free text"})
    with capture_logs() as logs:
        await PostgresEscalationRepository(pool).save_escalation(record)
    assert pool._rows[record.escalation_id]["context"] == {}
    [line] = [entry for entry in logs if entry["event"] == "escalation_context_dropped"]
    assert line["keys"] == 1 and "synthetic" not in str(logs) and "note" not in str(logs)


# ---------------------------------------------------------------------------------------------- the lifespan


def test_mvp_089_safety_does_not_use_the_retired_phi_listeners():
    """The runtime loads the codec (``handles_phi``, WS-04.8), which stops a strict start without a key."""
    legacy = {"configure_phi_encryption", "get_phi_encryptor", "FieldEncryptor", "create_field_encryptor", "Encryptor"}
    used = {}
    for path in (Path(__file__).resolve().parents[1] / "src").rglob("*.py"):
        nodes = list(ast.walk(ast.parse(path.read_text(encoding="utf-8"))))
        names = {alias.name for node in nodes if isinstance(node, ast.ImportFrom) for alias in node.names}
        names |= {node.attr for node in nodes if isinstance(node, ast.Attribute)}
        if found := names & legacy:
            used[path.name] = found
    assert used == {}


def test_mvp_089_the_service_erases_a_deleted_user(adopted_dev_app):  # noqa: F811 - the fixture
    """The real app on a mock broker. It has no Postgres, so the five tables fail and the erasure is not reported."""
    main = adopted_dev_app
    group = erasure_group_id("safety-service")
    with TestClient(main.app) as client:
        runtime = main.app.state.runtime
        plane = runtime.event_plane
        assert group in plane.consumer_groups()
        assert f"consumer:{group}" in runtime._background_tasks and client.get("/live").status_code == 200
        closers = [name for name, _ in runtime._shutdown_closers]
        # In reverse order: the service writes its open crisis records before anything stops the plane.
        assert closers.index("safety_service") > closers.index("event_plane_drain")

        service = main.app.state.safety_service
        for user in (U, V):  # without a check, which loads the lexicon
            service._recent_words(user, "synthetic", uuid4())
        event = UserDeletedKafkaEvent(user_id=U, metadata=EventMetadata(source_service="user-service"))
        [handler] = plane._groups[group].handlers["user.deleted"]
        with pytest.raises(RetryableEventError) as failure:
            client.portal.call(handler, event)
        text = str(failure.value)
        assert all(name in text for name in STORES[1:6]), text
        assert not any(name in text for name in ("escalations", "in_memory", "caches", "event_tables")), text
        assert set(service._recent_turns) == {V}


def test_mvp_089_the_caches_are_purged_by_the_service(adopted_dev_app, monkeypatch):  # noqa: F811 - the fixture
    registered = []
    monkeypatch.setattr(consumer, "register_user_erasure_consumer",
                        lambda plane, **parts: registered.append((plane, parts)))
    with TestClient(adopted_dev_app.app):
        state = adopted_dev_app.app.state
        [(plane, parts)] = registered
        assert plane is state.runtime.event_plane and parts["service_name"] == "safety-service"
        assert parts["purge_caches"] == state.safety_service.purge_user
        assert parts["erasure"].store_names == STORES

