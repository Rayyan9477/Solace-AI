"""MVP-091/345/346/351: one unforked chain under three writers; tamper and key-rotation verification.

The tests tamper with the trail, so they use a private database: the chain in the session's shared one stays intact.
"""
from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from urllib.parse import urlsplit

import asyncpg
import pytest
import pytest_asyncio
from prometheus_client import REGISTRY

from solace_security import audit_runtime as ar
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.audit_runtime import AuditKeyring, AuditWriter, verify_chain_on

pytestmark = [pytest.mark.realinfra, pytest.mark.asyncio(loop_scope="session")]
KEY_A = "audit-key-A-" + "a" * 32
KEY_B = "audit-key-B-" + "b" * 32
SUBJECT = "11111111-2222-4333-8444-555555555555"
_RULES = ("CREATE RULE audit_events_no_update AS ON UPDATE TO audit_events DO INSTEAD NOTHING;"
          " CREATE RULE audit_events_no_delete AS ON DELETE TO audit_events DO INSTEAD NOTHING")
_CHAIN_LOCKS = ("FROM pg_locks WHERE locktype = 'advisory'"
                " AND database = (SELECT oid FROM pg_database WHERE datname = current_database())")
_BLOCKED = f"{_CHAIN_LOCKS} AND NOT granted"
_LOCK = "SELECT pg_advisory_xact_lock(hashtext('solace_audit_chain'))"


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def db(pg_migrated):
    return await pg_migrated.create_database(f"audit346_{uuid.uuid4().hex[:8]}")


@pytest_asyncio.fixture(loop_scope="session")
async def su(db):
    conn = await asyncpg.connect(db.dsn_superuser, timeout=30)
    try:
        await conn.execute("ALTER TABLE audit_events DISABLE TRIGGER audit_events_no_truncate;"
                           " TRUNCATE audit_events RESTART IDENTITY;"
                           " ALTER TABLE audit_events ENABLE TRIGGER audit_events_no_truncate")
        yield conn
    finally:
        await conn.close()


@pytest_asyncio.fixture(loop_scope="session")
async def configured(db, su, monkeypatch):
    """audit() of 'user-service' on the private database, with the strict policy."""
    monkeypatch.setenv("AUDIT_HMAC_KEY", KEY_A)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "")
    ar.reset_audit_runtime()
    await ar.configure_service_audit("user-service", db.app_pool, strict=True)
    yield
    ar.reset_audit_runtime()


async def _tamper(su, statement, *args):
    await su.execute("DROP RULE audit_events_no_update ON audit_events; DROP RULE audit_events_no_delete ON audit_events")
    try:
        await su.execute(statement, *args)
    finally:
        await su.execute(_RULES)


async def _write(writer, n, actor):
    for i in range(n):
        await writer.write(AuditEventType.PHI_READ, actor_id=f"{actor}-{i}", actor_type="user",
                           action="GET /api/v1/memory/context", outcome=AuditOutcome.SUCCESS,
                           resource_type="memory_context",
                           details={"route": "/api/v1/memory/context", "status_code": 200})


async def _audit(**overrides):
    kwargs = {"actor_id": "u-1", "actor_type": "user", "action": "GET /x", "outcome": AuditOutcome.SUCCESS,
              "resource_type": "t", **overrides}
    await ar.audit(AuditEventType.PHI_READ, **kwargs)


def _failures(service="user-service"):
    return REGISTRY.get_sample_value("solace_audit_write_failures_total", {"service": service}) or 0.0


async def _wait_for_rows(su, count, seconds=10):
    async with asyncio.timeout(seconds):
        while await su.fetchval("SELECT count(*) FROM audit_events") < count:
            await asyncio.sleep(0.05)


async def _wait_for_two_blocked(su):
    async with asyncio.timeout(5):
        while await su.fetchval(f"SELECT count(*) {_BLOCKED}") < 2:
            await asyncio.sleep(0.02)


# --- one chain -----------------------------------------------------------------------------------------------------


async def test_mvp_346_three_writers_produce_one_unforked_chain(db, su):
    keyring = AuditKeyring.from_keys(KEY_A)
    pools = [await asyncpg.create_pool(db.dsn_app, min_size=1, max_size=3) for _ in range(3)]
    try:
        writers = [AuditWriter(f"svc-{i}", pool, keyring) for i, pool in enumerate(pools)]
        await asyncio.gather(*(_write(w, 50, w.service_name) for w in writers))
        result = await verify_chain_on(pools[0], keyring)
        assert (result.ok, result.checked, result.reason) == (True, 150, "ok")
        counts = dict(await su.fetch("SELECT writer_service, count(*) FROM audit_events GROUP BY writer_service"))
        assert counts == {"svc-0": 50, "svc-1": 50, "svc-2": 50}
        assert await su.fetchval("SELECT count(*) FROM audit_events WHERE previous_hash IS NULL") == 1
    finally:
        for pool in pools:
            await pool.close()


async def test_mvp_346_the_chain_does_not_fork_under_a_repeatable_read_default(db, su):
    """With a snapshot older than the lock, two writers would read the same tip."""
    keyring = AuditKeyring.from_keys(KEY_A)
    pool = await asyncpg.create_pool(db.dsn_app, min_size=4, max_size=4,
                                     server_settings={"default_transaction_isolation": "repeatable read"})
    try:
        await asyncio.gather(*(_write(AuditWriter(f"svc-{i}", pool, keyring), 10, "a") for i in range(4)))
        result = await verify_chain_on(pool, keyring, batch_size=7)
        assert (result.ok, result.checked, result.reason) == (True, 40, "ok")
    finally:
        await pool.close()


async def test_mvp_346_a_failed_write_leaves_a_gap_and_the_chain_holds(db, su):
    keyring = AuditKeyring.from_keys(KEY_A)
    writer = AuditWriter("svc-0", db.app_pool, keyring)
    await _write(writer, 2, "a")
    await su.fetchval("SELECT nextval('audit_events_chain_seq_seq')")
    sequence = await writer.write(AuditEventType.PHI_READ, actor_id="u", actor_type="user", action="GET /x",
                                  outcome=AuditOutcome.SUCCESS, resource_type="t")
    assert sequence == 4
    result = await verify_chain_on(db.app_pool, keyring)
    assert (result.ok, result.checked, result.tip_seq) == (True, 3, 4)
    assert result.tip_hash == await su.fetchval("SELECT event_hash FROM audit_events WHERE chain_seq = 4")


async def test_mvp_346_a_sequence_behind_the_tip_is_refused_not_forked(db, su):
    """After a careless restore the next number can be lower than the tip; such a row would break the chain."""
    keyring = AuditKeyring.from_keys(KEY_A)
    writer = AuditWriter("svc-0", db.app_pool, keyring)
    await _write(writer, 1, "a")
    await su.execute("SELECT setval('audit_events_chain_seq_seq', 50)")
    await _write(writer, 1, "a")  # 51
    await su.execute("SELECT setval('audit_events_chain_seq_seq', 20)")
    with pytest.raises(ar.AuditChainError):
        await _write(writer, 1, "a")
    assert (await verify_chain_on(db.app_pool, keyring)).ok is True


# --- tampering -----------------------------------------------------------------------------------------------------


async def test_mvp_345_edited_row_is_detected(db, su):
    keyring = AuditKeyring.from_keys(KEY_A)
    await _write(AuditWriter("svc-0", db.app_pool, keyring), 20, "actor")
    await _tamper(su, "UPDATE audit_events SET actor_id = 'someone-else' WHERE chain_seq = 10")
    result = await verify_chain_on(db.app_pool, keyring)
    assert (result.ok, result.first_bad_seq, result.reason) == (False, 10, "hash_mismatch")
    assert (result.checked, result.tip_seq) == (10, 20)


async def test_mvp_345_deleted_row_with_relinked_successor_is_detected(db, su):
    keyring = AuditKeyring.from_keys(KEY_A)
    await _write(AuditWriter("svc-0", db.app_pool, keyring), 20, "actor")
    previous = await su.fetchval("SELECT event_hash FROM audit_events WHERE chain_seq = 9")
    await _tamper(su, "DELETE FROM audit_events WHERE chain_seq = 10")
    await _tamper(su, "UPDATE audit_events SET previous_hash = $1 WHERE chain_seq = 11", previous)
    result = await verify_chain_on(db.app_pool, keyring)
    assert (result.ok, result.first_bad_seq, result.reason) == (False, 11, "hash_mismatch")


async def test_mvp_345_details_edit_is_detected(db, su):
    keyring = AuditKeyring.from_keys(KEY_A)
    await _write(AuditWriter("svc-0", db.app_pool, keyring), 10, "actor")
    await _tamper(su, "UPDATE audit_events SET details = '{\"route\": \"/other\"}'::jsonb WHERE chain_seq = 5")
    result = await verify_chain_on(db.app_pool, keyring)
    assert (result.ok, result.first_bad_seq, result.reason) == (False, 5, "details_mismatch")


@pytest.mark.parametrize("batch_size", [1, 4, 5, 1000])
@pytest.mark.parametrize("deleted", [1, 5])  # the first row, and a row at a batch edge
async def test_mvp_345_deleted_row_is_detected_by_the_link(db, su, deleted, batch_size):
    keyring = AuditKeyring.from_keys(KEY_A)
    await _write(AuditWriter("svc-0", db.app_pool, keyring), 10, "actor")
    await _tamper(su, "DELETE FROM audit_events WHERE chain_seq = $1", deleted)
    result = await verify_chain_on(db.app_pool, keyring, batch_size=batch_size)
    assert (result.ok, result.first_bad_seq, result.reason) == (False, deleted + 1, "link_mismatch")


@pytest.mark.parametrize(("change", "reason"), [
    ("occurred_at = occurred_at + interval '1 microsecond'", "hash_mismatch"),
    ("occurred_at = 'infinity'", "hash_mismatch"),  # asyncpg cannot decode a year above 9999
    ("occurred_at = '20000-01-01'", "hash_mismatch"),
    ("details = ('{\"count\": ' || repeat('9', 5000) || '}')::jsonb", "details_mismatch"),
    ("details = '{\"route\": \"/api/v1/memory/context\", \"status_code\": 200.0}'::jsonb", "details_mismatch"),
    ("details = '[]'::jsonb", "details_mismatch"),
    ("details_sha256 = repeat('0', 64)", "details_mismatch"),
    ("event_hash = repeat('\u00e9', 64)", "hash_mismatch"),
    ("hmac_key_id = 'other'", "unknown_key"),
    ("subject_user_id = gen_random_uuid()", "hash_mismatch"),
    ("event_id = gen_random_uuid()", "hash_mismatch"),
    ("writer_service = 'svc-9'", "hash_mismatch"),
    ("previous_hash = NULL", "hash_mismatch"),
])
async def test_mvp_345_an_edit_is_reported_whatever_the_value(db, su, change, reason):
    """verify answers for any stored value; an error would read as "unknown", not as "broken"."""
    keyring = AuditKeyring.from_keys(KEY_A)
    await _write(AuditWriter("svc-0", db.app_pool, keyring), 4, "actor")
    await _tamper(su, f"UPDATE audit_events SET {change} WHERE chain_seq = 3")  # noqa: S608 - fixed texts
    result = await verify_chain_on(db.app_pool, keyring)
    assert (result.ok, result.first_bad_seq, result.reason) == (False, 3, reason)


async def test_mvp_345_a_part_of_the_chain_can_be_verified(db, su):
    keyring = AuditKeyring.from_keys(KEY_A)
    await _write(AuditWriter("svc-0", db.app_pool, keyring), 10, "actor")
    await _tamper(su, "UPDATE audit_events SET actor_id = 'x' WHERE chain_seq = 5")

    async def verify(**kwargs):
        result = await verify_chain_on(db.app_pool, keyring, **kwargs)
        return result.ok, result.checked, result.first_bad_seq

    assert await verify(start_seq=6) == (True, 5, None)
    assert await verify(end_seq=4) == (True, 4, None)
    assert await verify(start_seq=2, end_seq=8, batch_size=2) == (False, 4, 5)
    assert await verify(start_seq=11) == (True, 0, None)
    with pytest.raises(ValueError, match="batch_size"):
        await verify(batch_size=0)
    # The predecessor of the first row is read as well.
    await _tamper(su, "DELETE FROM audit_events WHERE chain_seq = 6")
    result = await verify_chain_on(db.app_pool, keyring, start_seq=7)
    assert (result.ok, result.first_bad_seq, result.reason) == (False, 7, "link_mismatch")


async def test_mvp_345_an_empty_trail_and_a_deleted_last_row_verify(db, su):
    """A known limit: the table alone cannot show that its last rows are gone. WS-09.12 remembers the tip."""
    keyring = AuditKeyring.from_keys(KEY_A)
    empty = await verify_chain_on(db.app_pool, keyring)
    assert (empty.ok, empty.checked, empty.tip_seq, empty.tip_hash) == (True, 0, None, None)
    await _write(AuditWriter("svc-0", db.app_pool, keyring), 5, "actor")
    await _tamper(su, "DELETE FROM audit_events WHERE chain_seq = 5")
    result = await verify_chain_on(db.app_pool, keyring)
    assert (result.ok, result.checked, result.tip_seq) == (True, 4, 4)


async def test_mvp_351_rotated_hmac_key_still_verifies_old_rows(db, su):
    pool = db.app_pool
    await _write(AuditWriter("svc-0", pool, AuditKeyring.from_keys(KEY_A)), 5, "a")
    rotated = AuditKeyring.from_keys(KEY_B, retired=[KEY_A])
    await _write(AuditWriter("svc-0", pool, rotated), 5, "b")
    assert (await verify_chain_on(pool, rotated)).ok is True
    assert await su.fetchval("SELECT count(DISTINCT hmac_key_id) FROM audit_events") == 2
    without_old = await verify_chain_on(pool, AuditKeyring.from_keys(KEY_B))
    assert (without_old.ok, without_old.first_bad_seq, without_old.reason) == (False, 1, "unknown_key")


async def test_mvp_345_rows_already_stored_still_verify(db, su):
    """Two rows with literal hashes, computed outside this module: a change of the stored format fails here."""
    digest = "afcf42a8b26a217650edbed32c1bc0df2bc39c9efae846972cf8786925871a81"
    first = "60677f074d1b7011abdc7944efe32f066b5644bb40fd59786ea82ec85af33a37"
    second = "cd4e99b692923e3d69924b194da48f2309f516497c6705176ebf9521e58f0e3a"
    insert = (
        "INSERT INTO audit_events (chain_seq, event_id, occurred_at, writer_service, event_type, actor_id, actor_type,"
        " action, outcome, resource_type, subject_user_id, request_id, details, details_sha256, hmac_key_id,"
        " previous_hash, event_hash) VALUES ($1, $2::text::uuid, '2026-10-18 09:08:07.0006+00', 'svc-0', 'phi_read',"
        " 'u-1', 'user', 'GET /api/v1/x/{id}', 'success', 'memory_context', $3::text::uuid, $4,"
        " '{\"status_code\": 200, \"route\": \"/api/v1/x/{id}\", \"mfa\": true}', $5, 'aa6e9dbf9175', $6, $7)"
    )
    await su.execute(insert, 1, "00000000-0000-4000-8000-000000000001", None, None, digest, None, first)
    await su.execute(insert, 2, "00000000-0000-4000-8000-000000000002", SUBJECT, "r-\u00e9", digest, first, second)
    result = await verify_chain_on(db.app_pool, AuditKeyring.from_keys(KEY_A))
    assert (result.ok, result.checked, result.reason, result.tip_hash) == (True, 2, "ok", second)


# --- audit() -------------------------------------------------------------------------------------------------------


async def test_mvp_091_configured_audit_writes_and_verifies(db, su, monkeypatch):
    monkeypatch.setenv("AUDIT_HMAC_KEY", KEY_A)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    from solace_security.audit_runtime import (
        audit,
        configure_service_audit,
        reset_audit_runtime,
        verify_chain,
    )

    reset_audit_runtime()
    await configure_service_audit("user-service", db.app_pool)
    await audit(AuditEventType.AUTH_LOGIN_SUCCEEDED, actor_id="u-1", actor_type="user", action="login",
                outcome=AuditOutcome.SUCCESS, resource_type="session",
                subject_user_id="11111111-2222-4333-8444-555555555555", details={"amr": "pwd"})
    row = await su.fetchrow("SELECT writer_service, event_type, subject_user_id FROM audit_events")
    assert (row["writer_service"], row["event_type"]) == ("user-service", "auth_login_succeeded")
    assert str(row["subject_user_id"]) == "11111111-2222-4333-8444-555555555555"
    assert (await verify_chain()).ok is True
    reset_audit_runtime()


async def test_mvp_345_the_configured_check_covers_the_range_it_is_given(su, configured):
    for number in range(1, 7):
        await _audit(actor_id=f"u-{number}")
    await _tamper(su, "UPDATE audit_events SET actor_id = 'x' WHERE chain_seq = 3")

    async def verify(**kwargs):
        result = await ar.verify_chain(**kwargs)
        return result.ok, result.checked, result.first_bad_seq, result.tip_seq

    assert await verify() == (False, 3, 3, 6)
    assert await verify(end_seq=2) == (True, 2, None, 2)
    assert await verify(start_seq=4) == (True, 3, None, 6)
    assert await verify(start_seq=5, end_seq=5) == (True, 1, None, 5)
    assert await verify(start_seq=2, end_seq=4) == (False, 2, 3, 4)


async def test_mvp_351_a_key_retired_through_the_environment_still_verifies(db, su, configured, monkeypatch):
    await _audit()
    monkeypatch.setenv("AUDIT_HMAC_KEY", KEY_B)
    await ar.configure_service_audit("user-service", db.app_pool)
    assert (await ar.verify_chain()).reason == "unknown_key"
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", f'["{KEY_A}"]')
    await ar.configure_service_audit("user-service", db.app_pool)
    await _audit()
    assert (await ar.verify_chain()).ok is True


async def test_mvp_091_no_input_loses_its_row(su, configured):
    await _audit(action="a" * 200, actor_id="p\x00q\ud800" + "r" * 200, resource_id="x" * 500,
                 subject_user_id="not-a-uuid", details={"route": "/x", "count": 10**5000})
    row = await su.fetchrow("SELECT action, actor_id, resource_id, subject_user_id, details::text AS d FROM audit_events")
    assert row["action"] == "a" * 128
    assert row["actor_id"] == "p\ufffdq\ufffd" + "r" * 124
    assert (len(row["resource_id"]), row["subject_user_id"]) == (128, None)
    assert "subject_not_a_uuid" in row["d"]
    assert (await ar.verify_chain()).ok is True


async def test_mvp_091_a_request_id_of_128_characters_is_stored(su, configured):
    from structlog.contextvars import bound_contextvars

    with bound_contextvars(request_id="r" * 128, correlation_id="c" * 128):
        await _audit()
    row = await su.fetchrow("SELECT request_id, correlation_id FROM audit_events")
    assert tuple(row) == ("r" * 128, "c" * 128)
    assert (await ar.verify_chain()).ok is True


async def test_mvp_346_a_held_chain_lock_does_not_hold_the_caller(su, configured):
    """One stuck writer must not stop every service."""
    before = _failures()
    async with su.transaction():
        await su.execute(_LOCK)
        started = time.monotonic()
        await _audit(actor_id="blocked")
        assert time.monotonic() - started < 5.0
        assert _failures() == before + 1
    await _audit(actor_id="after")
    assert _failures() == before + 1
    assert [r[0] for r in await su.fetch("SELECT actor_id FROM audit_events")] == ["after"]
    assert (await ar.verify_chain()).ok is True


async def test_mvp_346_waiting_writers_leave_the_pool_to_the_service(db, su, configured):
    """Each waiting write holds a connection; without a limit, a held lock would stop the service's own queries."""
    async with su.transaction():
        await su.execute(_LOCK)
        waiting = [asyncio.create_task(_audit(actor_id=f"w-{i}")) for i in range(8)]  # the pool has 4 connections
        await asyncio.sleep(0.3)
        async with db.app_pool.acquire(timeout=1), db.app_pool.acquire(timeout=1) as conn:
            assert await conn.fetchval("SELECT 1") == 1
    await asyncio.gather(*waiting)
    assert await su.fetchval("SELECT count(*) FROM audit_events") == 8
    assert (await ar.verify_chain()).ok is True


async def test_mvp_091_a_caller_that_hangs_up_does_not_lose_the_row(su, configured):
    async with su.transaction():
        await su.execute(_LOCK)
        caller = asyncio.create_task(_audit(actor_id="gone"))
        await asyncio.sleep(0.3)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
    await _wait_for_rows(su, 1)
    assert await su.fetchval("SELECT actor_id FROM audit_events") == "gone"


class _ProxyPool:
    """The real pool, with one method of the connection or the transaction changed for the first acquire."""

    def __init__(self, pool, wrap):
        self._pool, self._wrap, self.calls = pool, wrap, 0

    @contextlib.asynccontextmanager
    async def acquire(self, **kwargs):
        self.calls += 1
        first = self.calls == 1
        async with self._pool.acquire(**kwargs) as conn:
            yield self._wrap(conn) if first else conn
        if first and self._wrap is _same:
            raise ConnectionError("the answer to COMMIT was lost")


def _same(conn):
    return conn


class _HangsAfterTheLock:
    def __init__(self, conn):
        self._conn = conn

    def __getattr__(self, name):
        return getattr(self._conn, name)

    async def fetchval(self, query, *args, **kwargs):
        if "nextval" in query:
            await asyncio.Event().wait()
        return await self._conn.fetchval(query, *args, **kwargs)


async def test_mvp_091_a_lost_commit_answer_does_not_write_the_row_twice(db, su, configured):
    pool = _ProxyPool(db.app_pool, _same)
    await ar.configure_service_audit("user-service", pool, strict=True)
    before = _failures()
    await _audit()
    assert pool.calls == 2
    assert _failures() == before
    assert await su.fetchval("SELECT count(*) FROM audit_events") == 1


async def test_mvp_346_the_server_frees_the_lock_of_a_stuck_writer(db, su):
    """The writer takes the lock and then its process stops answering; no client-side limit helps there."""
    stuck = AuditWriter("svc-stuck", _ProxyPool(db.app_pool, _HangsAfterTheLock), AuditKeyring.from_keys(KEY_A))
    task = asyncio.create_task(_write(stuck, 1, "a"))
    try:
        await asyncio.sleep(0.5)
        assert await su.fetchval("SELECT pg_try_advisory_lock(hashtext('solace_audit_chain'))") is False
        async with asyncio.timeout(8):
            while not await su.fetchval("SELECT pg_try_advisory_lock(hashtext('solace_audit_chain'))"):
                await asyncio.sleep(0.2)
        await su.fetchval("SELECT pg_advisory_unlock(hashtext('solace_audit_chain'))")
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("strict", [True, False])
async def test_mvp_346_a_writer_that_freezes_with_the_lock_costs_no_other_row(db, su, configured, strict):
    """The server frees the lock before the writers behind it give up, also when they try only once."""
    await ar.configure_service_audit("user-service", db.app_pool, strict=strict)
    before = _failures()
    frozen = AuditWriter("svc-frozen", _ProxyPool(db.app_pool, _HangsAfterTheLock), AuditKeyring.from_keys(KEY_A))
    task = asyncio.create_task(_write(frozen, 1, "a"))
    try:
        async with asyncio.timeout(10):
            while not await su.fetchval(f"SELECT EXISTS (SELECT 1 {_CHAIN_LOCKS} AND granted)"):
                await asyncio.sleep(0.01)
        await asyncio.gather(_audit(actor_id="b-1"), _audit(actor_id="b-2"))
        assert {r[0] for r in await su.fetch("SELECT actor_id FROM audit_events")} == {"b-1", "b-2"}
        assert _failures() == before
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


# --- connections that go silent ------------------------------------------------------------------------------------


class _SilentNetwork:
    """A TCP proxy to the server. A silenced connection stays open and carries nothing more, as after a failover."""

    def __init__(self, dsn):
        self._target = urlsplit(dsn)
        self._links = []
        self._pumps = set()
        self._statement, self._left = b"", 0

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        for pump in self._pumps:
            pump.cancel()
        await asyncio.gather(*self._pumps, return_exceptions=True)
        for link in self._links:
            for writer in link["writers"]:
                writer.close()

    def silence(self):
        """Every connection of now goes silent; later ones work."""
        for link in self._links:
            link["silent"] = True

    def silence_at(self, statement, connections):
        """The next ``connections`` connections that send ``statement`` go silent with it."""
        self._statement, self._left = statement, connections

    async def _serve(self, client_reader, client_writer):
        reader, writer = await asyncio.open_connection(self._target.hostname, self._target.port)
        link = {"silent": False, "writers": (client_writer, writer)}
        self._links.append(link)
        for source, sink, from_client in ((client_reader, writer, True), (reader, client_writer, False)):
            pump = asyncio.create_task(self._pump(link, source, sink, from_client))
            self._pumps.add(pump)

    async def _pump(self, link, source, sink, from_client):
        with contextlib.suppress(OSError):
            while data := await source.read(65536):
                if from_client and self._left and self._statement in data:
                    self._left -= 1
                    link["silent"] = True
                if not link["silent"]:
                    sink.write(data)
                    await sink.drain()
        if not link["silent"]:
            sink.close()


@contextlib.asynccontextmanager
async def _pool_through(network, dsn, **options):
    pool = await asyncpg.create_pool(dsn, host="127.0.0.1", port=network.port, ssl=False,
                                     **{"min_size": 2, "max_size": 4, "command_timeout": 60, **options})
    try:
        yield pool
    finally:
        pool.terminate()


async def _two_more_audits_land(su):
    """Both write slots of the process work again, without a wait for the old connections."""
    before = _failures()
    started = time.monotonic()
    await asyncio.gather(_audit(actor_id="after-1"), _audit(actor_id="after-2"))
    assert time.monotonic() - started < 4.0
    assert _failures() == before
    rows = await su.fetch("SELECT actor_id FROM audit_events WHERE actor_id LIKE 'after-%'")
    assert {row[0] for row in rows} == {"after-1", "after-2"}
    assert (await ar.verify_chain()).ok is True


async def test_mvp_346_connections_lost_while_waiting_for_the_lock_do_not_stop_the_trail(db, su, configured):
    """A failover without a reset: the old connections never answer again, new ones work."""
    async with _SilentNetwork(db.dsn_app) as network, _pool_through(network, db.dsn_app) as pool:
        await ar.configure_service_audit("user-service", pool, strict=True)
        async with su.transaction():
            await su.execute(_LOCK)
            lost = [asyncio.create_task(_audit(actor_id=f"lost-{i}")) for i in range(2)]
            await _wait_for_two_blocked(su)
            network.silence()
        started = time.monotonic()
        await asyncio.gather(*lost)
        assert time.monotonic() - started < 5.0
        await _two_more_audits_land(su)


@pytest.mark.parametrize("statement", [b"BEGIN", b"SET LOCAL", b"pg_advisory_xact_lock", b"nextval",
                                       b"ORDER BY chain_seq DESC", b"INSERT INTO audit_events", b"COMMIT"])
async def test_mvp_346_a_connection_lost_at_any_step_gives_its_slot_back(db, su, configured, statement):
    async with _SilentNetwork(db.dsn_app) as network, _pool_through(network, db.dsn_app) as pool:
        await ar.configure_service_audit("user-service", pool, strict=True)
        before = _failures()
        network.silence_at(statement, connections=2)
        await asyncio.gather(_audit(actor_id="lost-1"), _audit(actor_id="lost-2"))
        assert _failures() == before + 2
        await _two_more_audits_land(su)


async def test_mvp_346_a_write_that_the_pool_times_out_ends_too(db, su):
    """AuditWriter.write has no deadline of its own: the pool's command_timeout ends it, and nothing may wait after."""
    async with (_SilentNetwork(db.dsn_app) as network,
                _pool_through(network, db.dsn_app, command_timeout=1) as pool):
        writer = AuditWriter("svc-0", pool, AuditKeyring.from_keys(KEY_A))
        network.silence_at(b"nextval", connections=1)
        write = asyncio.create_task(_write(writer, 1, "a"))
        done, _ = await asyncio.wait({write}, timeout=8)
        write.cancel()
        assert done == {write}
        with pytest.raises(TimeoutError):
            await write
        await _write(writer, 1, "after")
    assert await su.fetchval("SELECT actor_id FROM audit_events") == "after-0"


async def test_mvp_346_a_connection_the_server_ends_shows_its_own_error(db, su, configured):
    """The clean-up of a connection that is gone must not put its error in the place of the real one."""
    end_waiting = f"SELECT count(pg_terminate_backend(pid)) {_BLOCKED}"
    before = _failures()
    async with su.transaction():
        await su.execute(_LOCK)
        write = asyncio.create_task(_write(AuditWriter("svc-0", db.app_pool, AuditKeyring.from_keys(KEY_A)), 1, "a"))
        retried = asyncio.create_task(_audit(actor_id="retried"))
        await _wait_for_two_blocked(su)
        assert await su.fetchval(end_waiting) == 2
    with pytest.raises(asyncpg.PostgresError) as error:
        await write
    assert isinstance(error.value, asyncpg.AdminShutdownError | asyncpg.ConnectionDoesNotExistError)
    await retried
    assert _failures() == before
    assert [r[0] for r in await su.fetch("SELECT actor_id FROM audit_events")] == ["retried"]


class _ReadsTheLimits:
    """Notes the limits in force at the moment the writer holds the lock."""

    def __init__(self, conn, seen):
        self._conn, self._seen = conn, seen

    def __getattr__(self, name):
        return getattr(self._conn, name)

    async def fetchval(self, query, *args, **kwargs):
        for name in ("lock_timeout", "statement_timeout", "idle_in_transaction_session_timeout"):
            self._seen[name] = await self._conn.fetchval(f"SHOW {name}")
        return await self._conn.fetchval(query, *args, **kwargs)


async def test_mvp_346_every_write_has_server_side_limits(db, su):
    seen = {}
    pool = _ProxyPool(db.app_pool, lambda conn: _ReadsTheLimits(conn, seen))
    writer = AuditWriter("svc-0", pool, AuditKeyring.from_keys(KEY_A))
    await _write(writer, 1, "a")
    assert seen == {"lock_timeout": "2s", "statement_timeout": "3s", "idle_in_transaction_session_timeout": "1s"}
    async with su.transaction():
        await su.execute(_LOCK)
        with pytest.raises(asyncpg.LockNotAvailableError):
            await _write(writer, 1, "a")
