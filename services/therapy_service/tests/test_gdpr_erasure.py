"""REV-17 GDPR right-to-erasure for the therapy service.

Proves the therapy service can erase ALL of one user's PHI across every store it
owns: the three Postgres tables (treatment_plans, therapy_sessions,
outcome_measures) and the Redis durable session store. Each repository grows a
``delete_user_data(user_id) -> int`` that deletes ALL of a user's rows (not just
one record) and nothing belonging to another user; a factory wires all four into
the shared :class:`UserDataErasure` orchestrator, and the orchestrator's
``erase_user_data`` domain method drives them under the fail-loud contract.

RED-first: these assertions fail until ``delete_user_data`` exists on each repo,
``build_user_data_erasure`` exists, and ``TherapyOrchestrator.erase_user_data``
is wired.
"""
from __future__ import annotations

from uuid import uuid4

import fakeredis.aioredis
import pytest

from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.infrastructure import postgres_repository as pr
from services.therapy_service.src.infrastructure.postgres_repository import (
    PostgresOutcomeMeasureRepository,
    PostgresTherapySessionRepository,
    PostgresTreatmentPlanRepository,
)
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
)
from services.therapy_service.src.infrastructure.gdpr import build_user_data_erasure
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.main import create_application

from solace_infrastructure.gdpr.erasure import (
    ErasureIncomplete,
    ErasureReport,
    UserDataErasure,
)
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_security.phi_codec import PHICodec


# ---------------------------------------------------------------------------
# Fake asyncpg connection: a per-table list of rows filtered by user_id, so a
# real WHERE user_id = $1 DELETE genuinely removes ALL of one user's rows and
# leaves another user's rows intact.
# ---------------------------------------------------------------------------

class _FakeConn:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.executed: list[tuple] = []
        self.locks: list[tuple] = []

    async def execute(self, query: str, *args):
        if "advisory_xact_lock" in query:
            self.locks.append((query, args))
            return "SELECT 1"
        self.executed.append((query, args))
        if "DELETE FROM" in query and "user_id = $1" in query:
            uid = args[0]
            before = len(self.rows)
            self.rows[:] = [r for r in self.rows if r.get("user_id") != uid]
            return f"DELETE {before - len(self.rows)}"
        return "DELETE 0"


class _FakeAcquire:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeConn:
        return self._conn

    async def __aexit__(self, *a) -> bool:
        return False


@pytest.fixture
def default_pool(monkeypatch):
    """Serve the given fake connection as the service's default pool."""
    def _serve(conn: _FakeConn) -> None:
        def _acquire(pool_name: str) -> _FakeAcquire:
            assert pool_name == "default"
            return _FakeAcquire(conn)
        monkeypatch.setattr(pr.ConnectionPoolManager, "acquire", _acquire)
        monkeypatch.setattr(pr.ConnectionPoolManager, "transaction", _acquire)
    return _serve


def _codec() -> PHICodec:
    return PHICodec(active_key_id="test-k1", keys={"test-k1": b"\x01" * 32}, search_salt=b"cd" * 16,
                    allow_plaintext=False)


def _seed(user_a, user_b, n_a: int, n_b: int) -> _FakeConn:
    rows = [{"user_id": user_a} for _ in range(n_a)] + [
        {"user_id": user_b} for _ in range(n_b)
    ]
    return _FakeConn(rows)


# ---------------------------------------------------------------------------
# Postgres delete_user_data: delete ALL of a user's rows, none of another's.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_treatment_plan_delete_user_data_removes_all_for_user(default_pool) -> None:
    user_a, user_b = uuid4(), uuid4()
    conn = _seed(user_a, user_b, 3, 2)
    default_pool(conn)
    repo = PostgresTreatmentPlanRepository(_codec())

    removed = await repo.delete_user_data(user_a)

    assert removed == 3
    assert len(conn.rows) == 2
    assert all(r["user_id"] == user_b for r in conn.rows)
    query = conn.executed[0][0]
    assert "DELETE FROM" in query and "treatment_plans" in query
    assert "WHERE user_id = $1" in query


@pytest.mark.asyncio
async def test_therapy_session_delete_user_data_removes_all_for_user(default_pool) -> None:
    user_a, user_b = uuid4(), uuid4()
    conn = _seed(user_a, user_b, 4, 1)
    default_pool(conn)
    repo = PostgresTherapySessionRepository(_codec())

    removed = await repo.delete_user_data(user_a)

    assert removed == 4
    assert len(conn.rows) == 1
    assert all(r["user_id"] == user_b for r in conn.rows)
    query = conn.executed[0][0]
    assert "DELETE FROM" in query and "therapy_sessions" in query
    assert "WHERE user_id = $1" in query


@pytest.mark.asyncio
async def test_outcome_measure_delete_user_data_removes_all_for_user(default_pool) -> None:
    user_a, user_b = uuid4(), uuid4()
    conn = _seed(user_a, user_b, 5, 3)
    default_pool(conn)
    repo = PostgresOutcomeMeasureRepository(_codec())

    removed = await repo.delete_user_data(user_a)

    assert removed == 5
    assert len(conn.rows) == 3
    assert all(r["user_id"] == user_b for r in conn.rows)
    query = conn.executed[0][0]
    assert "DELETE FROM" in query and "outcome_measures" in query
    assert "WHERE user_id = $1" in query


@pytest.mark.asyncio
async def test_treatment_plan_delete_user_data_returns_zero_when_none(default_pool) -> None:
    user_a, user_b = uuid4(), uuid4()
    conn = _seed(user_a, user_b, 0, 2)
    default_pool(conn)
    repo = PostgresTreatmentPlanRepository(_codec())

    removed = await repo.delete_user_data(user_a)

    assert removed == 0
    assert len(conn.rows) == 2


# ---------------------------------------------------------------------------
# Redis per-user purge: delete every session in the user index + the index key
# + the per-user counter; leave another user's sessions intact.
# ---------------------------------------------------------------------------

def _redis_repo(server: fakeredis.FakeServer) -> RedisSessionRepository:
    client = fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)
    return RedisSessionRepository(client=client)


@pytest.mark.asyncio
async def test_redis_delete_user_data_purges_all_user_sessions() -> None:
    server = fakeredis.FakeServer()
    repo = _redis_repo(server)

    user_a, user_b = uuid4(), uuid4()
    a1, a2, a3 = SessionState(user_id=user_a), SessionState(user_id=user_a), SessionState(user_id=user_a)
    b1, b2 = SessionState(user_id=user_b), SessionState(user_id=user_b)
    for s in (a1, a2, a3, b1, b2):
        await repo.save_session(s)

    removed = await repo.delete_user_data(user_a)

    assert removed == 3
    # A fresh instance (a different worker) sees user_a fully purged...
    fresh = _redis_repo(server)
    assert await fresh.get_active_sessions(user_a) == []
    assert await fresh.get_session_count(user_a) == 0
    assert await fresh.get_session(a1.session_id) is None
    # ...and user_b entirely intact.
    remaining = await fresh.get_active_sessions(user_b)
    assert {s.session_id for s in remaining} == {b1.session_id, b2.session_id}
    assert await fresh.get_session_count(user_b) == 2


# ---------------------------------------------------------------------------
# Factory + orchestrator: registry has all stores; erase() fans out + fail-loud.
# ---------------------------------------------------------------------------

class _FakeUserRepo:
    """A repo whose delete_user_data returns a fixed count and records the arg."""

    def __init__(self, count: int, *, raises: bool = False) -> None:
        self._count = count
        self._raises = raises
        self.called_with = None

    async def delete_user_data(self, user_id) -> int:
        self.called_with = user_id
        if self._raises:
            raise RuntimeError("store offline")
        return self._count


def _build(**overrides) -> tuple[UserDataErasure, dict[str, _FakeUserRepo]]:
    repos = {
        "treatment_plan_repo": _FakeUserRepo(overrides.get("plans", 2)),
        "session_repo": _FakeUserRepo(overrides.get("sessions", 3)),
        "outcome_repo": _FakeUserRepo(overrides.get("outcomes", 1)),
        "redis_session_repo": _FakeUserRepo(overrides.get("redis", 4),
                                            raises=overrides.get("redis_raises", False)),
    }
    erasure = build_user_data_erasure(**repos)
    return erasure, repos


def test_factory_registers_all_four_stores() -> None:
    erasure, _ = _build()
    assert set(erasure.store_names) == {
        "treatment_plans", "therapy_sessions", "outcome_measures", "therapy_redis",
    }


def test_factory_registers_redis_first_and_the_sessions_before_their_plans() -> None:
    """Redis sets the marker of the erasure, and a deleted plan takes its sessions along uncounted (MVP-097)."""
    erasure, _ = _build()
    assert erasure.store_names == ("therapy_redis", "therapy_sessions", "treatment_plans", "outcome_measures")


@pytest.mark.asyncio
async def test_factory_erase_fans_out_to_all_stores() -> None:
    erasure, repos = _build()
    user_id = uuid4()

    report = await erasure.erase(str(user_id))

    assert report.complete is True
    assert report.deleted == {
        "treatment_plans": 2,
        "therapy_sessions": 3,
        "outcome_measures": 1,
        "therapy_redis": 4,
    }
    assert report.total_deleted == 10
    # Every store actually received the user id (as a UUID).
    for repo in repos.values():
        assert repo.called_with == user_id


@pytest.mark.asyncio
async def test_factory_erase_is_fail_loud_and_attempts_all() -> None:
    erasure, repos = _build(redis_raises=True)
    user_id = uuid4()

    with pytest.raises(ErasureIncomplete) as exc:
        await erasure.erase(str(user_id))

    report = exc.value.report
    assert report.complete is False
    assert "therapy_redis" in report.failed
    # The three healthy stores were still attempted despite the redis failure.
    assert report.deleted == {
        "treatment_plans": 2, "therapy_sessions": 3, "outcome_measures": 1,
    }
    for repo in repos.values():
        assert repo.called_with == user_id


@pytest.mark.asyncio
async def test_orchestrator_erase_user_data_routes_through_erasure() -> None:
    erasure, repos = _build()
    orchestrator = TherapyOrchestrator(user_data_erasure=erasure)
    user_id = uuid4()

    report = await orchestrator.erase_user_data(user_id)

    assert report.complete is True
    assert report.total_deleted == 10
    for repo in repos.values():
        assert repo.called_with == user_id


@pytest.mark.asyncio
async def test_orchestrator_erase_user_data_requires_configuration() -> None:
    orchestrator = TherapyOrchestrator()
    with pytest.raises(RuntimeError):
        await orchestrator.erase_user_data(uuid4())


# ---------------------------------------------------------------------------
# DELETE /users/{user_id} endpoint: self-or-admin gated, 409 on partial erasure.
# ---------------------------------------------------------------------------

from fastapi.testclient import TestClient  # noqa: E402


class _FakeOrchestrator:
    def __init__(self, *, report=None, exc=None) -> None:
        self._report = report
        self._exc = exc
        self.called_with = None

    async def erase_user_data(self, user_id, *, audit_emit=None):
        self.called_with = user_id
        if self._exc is not None:
            raise self._exc
        return self._report


def _user(user_id, roles=(), mfa=False) -> AuthenticatedUser:
    return AuthenticatedUser(user_id=str(user_id), token_type=TokenType.ACCESS, roles=list(roles), mfa=mfa)


def _client(orchestrator, user) -> TestClient:
    app = create_application()
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: orchestrator
    return TestClient(app, raise_server_exceptions=False)


def test_endpoint_owner_can_erase_own_data() -> None:
    user_id = uuid4()
    report = ErasureReport(
        user_id=str(user_id),
        deleted={"treatment_plans": 2, "therapy_sessions": 3,
                 "outcome_measures": 1, "therapy_redis": 4},
        complete=True,
    )
    orch = _FakeOrchestrator(report=report)
    client = _client(orch, _user(user_id))

    resp = client.delete(f"/api/v1/therapy/users/{user_id}")

    assert resp.status_code == 200
    body = resp.json()
    assert body["complete"] is True
    assert body["total_deleted"] == 10
    assert orch.called_with == user_id


def test_endpoint_rejects_non_owner_non_admin() -> None:
    user_id = uuid4()
    orch = _FakeOrchestrator(report=ErasureReport(user_id=str(user_id), complete=True))
    client = _client(orch, _user(uuid4()))  # a different, non-admin user

    resp = client.delete(f"/api/v1/therapy/users/{user_id}")

    assert resp.status_code == 403
    # The erasure must NOT run for an unauthorized caller.
    assert orch.called_with is None


def test_endpoint_admin_can_erase_other_user() -> None:
    user_id = uuid4()
    report = ErasureReport(user_id=str(user_id), deleted={"therapy_redis": 1}, complete=True)
    orch = _FakeOrchestrator(report=report)
    client = _client(orch, _user(uuid4(), roles=["admin"], mfa=True))

    resp = client.delete(f"/api/v1/therapy/users/{user_id}")

    assert resp.status_code == 200
    assert orch.called_with == user_id


@pytest.mark.parametrize("role", ["admin", "superadmin"])
def test_mvp_344_an_admin_without_mfa_erases_nobody_else(role) -> None:
    user_id, admin = uuid4(), uuid4()
    orch = _FakeOrchestrator(report=ErasureReport(user_id=str(user_id), complete=True))
    client = _client(orch, _user(admin, roles=[role], mfa=False))

    resp = client.delete(f"/api/v1/therapy/users/{user_id}")

    assert resp.status_code == 403
    assert orch.called_with is None
    # Their own data needs no second factor.
    assert client.delete(f"/api/v1/therapy/users/{admin}").status_code == 200
    assert orch.called_with == admin


def test_endpoint_reports_partial_erasure_as_conflict() -> None:
    user_id = uuid4()
    partial = ErasureReport(
        user_id=str(user_id),
        deleted={"treatment_plans": 2},
        failed={"therapy_redis": "store offline"},
        complete=False,
    )
    orch = _FakeOrchestrator(exc=ErasureIncomplete(partial))
    client = _client(orch, _user(user_id))

    resp = client.delete(f"/api/v1/therapy/users/{user_id}")

    # A partial erasure is never reported as success.
    assert resp.status_code == 409
