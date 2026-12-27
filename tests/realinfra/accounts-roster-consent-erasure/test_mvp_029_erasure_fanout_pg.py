"""MVP-029: the anonymised users row, the erasure request and the user.deleted outbox row commit together."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
import pytest_asyncio
from structlog.testing import capture_logs

from solace_common.request_context import acting_as_user
from solace_events.schemas import (
    ConsentChangedKafkaEvent,
    EventMetadata,
    UserErasureCompletedKafkaEvent,
)
from solace_events.service_plane import (
    erase_user_events,
    shutdown_service_event_plane,
    start_service_event_plane,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


async def _svc(us, plane, **kwargs):
    repo, svc_mod = us.mod("infrastructure.postgres_repository"), us.mod("domain.service")
    return svc_mod.UserService(user_repository=repo.PostgresUserRepository(),
                               preferences_repository=repo.PostgresUserPreferencesRepository(),
                               erasure_request_repository=repo.PostgresErasureRequestRepository(), event_plane=plane,
                               integration_settings=svc_mod.ServiceIntegrationSettings(notification_service_url="http://127.0.0.1:9"),
                               **kwargs)


async def test_mvp_029_request_and_outbox_row_commit_with_the_soft_delete(us, cpm_default, superuser_conn) -> None:
    plane = await start_service_event_plane("user-service", pool=cpm_default, strict=False, use_mock=True)
    try:
        svc = await _svc(us, plane)
        uid = (await svc.create_user(email=f"f-{uuid4().hex[:8]}@test.invalid", password_hash="x",
                                     display_name="F")).user.user_id
        result = await svc.delete_user(uid, reason="user_request")
        assert result.success is True
        req = await superuser_conn.fetchrow("SELECT user_id, status, expected_services FROM erasure_requests WHERE id = $1",
                                            result.erasure_request_id)
        assert (req["user_id"], req["status"], len(req["expected_services"])) == (uid, "fanout", 7)
        assert await superuser_conn.fetchval("SELECT count(*) FROM event_outbox WHERE event_type = 'user.deleted' "
                                             "AND aggregate_id = $1 AND source_service = 'user-service'", uid) == 1
        expected = us.mod("domain.erasure").EXPECTED_ERASURE_SERVICES
        for service in expected:
            await svc.handle_erasure_completed(UserErasureCompletedKafkaEvent(
                user_id=uid, service_name=service, erasure_request_id=result.erasure_request_id,
                stores={"rows": 0}, completed_at=datetime.now(UTC)))
        assert await superuser_conn.fetchval("SELECT status FROM erasure_requests WHERE id = $1",
                                             result.erasure_request_id) == "complete"
    finally:
        await shutdown_service_event_plane("user-service")


async def test_mvp_029_publish_failure_leaves_no_partial_commit(us, cpm_default, superuser_conn, monkeypatch) -> None:
    plane = await start_service_event_plane("user-service", pool=cpm_default, strict=False, use_mock=True)
    try:
        svc = await _svc(us, plane)
        uid = (await svc.create_user(email=f"g-{uuid4().hex[:8]}@test.invalid", password_hash="x",
                                     display_name="G")).user.user_id

        async def _boom(event, *, conn=None):
            await conn.execute("SELECT 1")
            raise RuntimeError("crash after the domain write")

        monkeypatch.setattr(plane, "publish", _boom)
        assert (await svc.delete_user(uid, reason="user_request")).success is False
        assert await superuser_conn.fetchval("SELECT deleted_at FROM users WHERE id = $1", uid) is None
        assert await superuser_conn.fetchval("SELECT count(*) FROM erasure_requests WHERE user_id = $1", uid) == 0
    finally:
        await shutdown_service_event_plane("user-service")


# --- Beyond the brief's block: the W3 readiness section and the WS-14.11 and WS-14.15 hand-offs ---

ROW_COUNTS = {
    "user_preferences": "SELECT count(*) FROM user_preferences WHERE user_id = $1",
    "account_tokens": "SELECT count(*) FROM account_tokens WHERE user_id = $1",
    "clinician_patient_assignments":
        "SELECT count(*) FROM clinician_patient_assignments WHERE patient_id = $1 OR clinician_id = $1",
    "consent_records": "SELECT count(*) FROM consent_records WHERE user_id = $1",
}
GONE = dict.fromkeys(ROW_COUNTS, 0)


async def _rows(conn, uid) -> dict[str, int]:
    return {table: await conn.fetchval(query, uid) for table, query in ROW_COUNTS.items()}


@pytest_asyncio.fixture(loop_scope="session")
async def plane(cpm_default):
    yield await start_service_event_plane("user-service", pool=cpm_default, strict=False, use_mock=True)
    await shutdown_service_event_plane("user-service")


@pytest_asyncio.fixture(loop_scope="session")
async def svc(us, plane):
    repo = us.mod("infrastructure.postgres_repository")
    return await _svc(us, plane, account_token_repository=repo.PostgresAccountTokenRepository(),
                      consent_repository=repo.PostgresConsentRepository(), erase_events=erase_user_events)


async def _account(svc):
    created = await svc.create_user(email=f"h-{uuid4().hex[:8]}@test.invalid", password_hash="x", display_name="H")
    return created.user.user_id


def _writers(us, svc, uid, clinician) -> dict:
    """Every insert of a row of ``uid`` that a request can make after it read the live account."""
    entities, types = us.mod("domain.entities"), us.mod("domain.value_objects")
    consent = types.ConsentRecord(consent_id=uuid4(), user_id=uid, consent_type=types.ConsentType.TERMS_OF_SERVICE,
                                  granted=True, version="1.0")
    return {
        "preferences": lambda: svc._prefs_repo.save(entities.UserPreferences(user_id=uid)),
        "token": lambda: svc._account_tokens.issue(uid, "email_verification", timedelta(hours=1)),
        "consent": lambda: svc._consent_repo.save(consent),
        "assignment": lambda: svc._user_repo.assign_patient_to_clinician(clinician, uid),
        "assignment as the clinician": lambda: svc._user_repo.assign_patient_to_clinician(uid, clinician),
    }


async def test_mvp_029_the_request_keeps_the_local_counts_and_the_reason_code(svc, superuser_conn) -> None:
    uid = await _account(svc)
    result = await svc.delete_user(uid, reason="free text that must not be stored")
    row = await superuser_conn.fetchrow("SELECT * FROM erasure_requests WHERE id = $1", result.erasure_request_id)
    assert (row["reason"], row["completed_at"], row["repeat_count"]) == ("user_request", None, 0)
    assert row["local_stores"] == {
        "user_preferences": 1, "clinician_assignments": 0, "account_tokens": 1, "event_tables": 0}


async def test_mvp_029_only_user_deleted_stays_of_this_services_events(svc, plane, superuser_conn) -> None:
    uid = await _account(svc)
    await plane.publish(ConsentChangedKafkaEvent(user_id=uid, consent_type="research", action="granted",
                                                 metadata=EventMetadata(source_service="user-service")))
    result = await svc.delete_user(uid)
    rows = await superuser_conn.fetch("SELECT event_type, event_payload FROM event_outbox WHERE aggregate_id = $1", uid)
    assert [row["event_type"] for row in rows] == ["user.deleted"]
    assert rows[0]["event_payload"]["metadata"]["correlation_id"] == str(result.erasure_request_id)
    assert rows[0]["event_payload"]["reason"] == "user_request"


async def test_mvp_029_rows_written_between_the_store_erase_and_finalize_are_erased(
        us, svc, superuser_conn, seed_user, monkeypatch) -> None:
    uid, clinician = await _account(svc), await seed_user(role="clinician", status="active")
    finalize = svc._erasure_requests.finalize

    async def _late(*args, **kwargs):
        with acting_as_user(uid):
            for name, write in _writers(us, svc, uid, clinician).items():
                if name != "consent":  # the consent history is kept (D-24)
                    await write()
        assert sum((await _rows(superuser_conn, uid)).values()) == 4
        return await finalize(*args, **kwargs)

    monkeypatch.setattr(svc._erasure_requests, "finalize", _late)
    result = await svc.delete_user(uid)
    assert result.success is True and await _rows(superuser_conn, uid) == GONE
    stored = await superuser_conn.fetchval("SELECT local_stores FROM erasure_requests WHERE id = $1",
                                           result.erasure_request_id)
    assert stored == {"user_preferences": 2, "clinician_assignments": 2, "account_tokens": 2, "event_tables": 0}


async def test_mvp_029_finalize_waits_for_a_write_in_flight_and_erases_its_row(svc, superuser_conn) -> None:
    uid = await _account(svc)
    async with superuser_conn.transaction():
        await superuser_conn.execute("SELECT 1 FROM users WHERE id = $1 FOR SHARE", uid)
        await superuser_conn.execute("INSERT INTO account_tokens (token_hash, user_id, purpose, created_at, expires_at) "
                                     "VALUES ($1, $2, 'email_verification', now(), now() + interval '1 hour')",
                                     uuid4().hex * 2, uid)
        deletion = asyncio.create_task(svc.delete_user(uid))
        done, _ = await asyncio.wait({deletion}, timeout=1.0)
        assert not done
    assert (await asyncio.wait_for(deletion, 10)).success is True
    assert await _rows(superuser_conn, uid) == GONE


@pytest.mark.parametrize("name", ["preferences", "token", "consent", "assignment", "assignment as the clinician"])
async def test_mvp_029_a_write_during_finalize_waits_and_then_writes_nothing(
        us, svc, plane, superuser_conn, seed_user, monkeypatch, name) -> None:
    uid, clinician = await _account(svc), await seed_user(role="clinician", status="active")
    publish, late = plane.publish, []

    async def _publish(event, *, conn=None):  # the users row is anonymised here, and not committed
        with acting_as_user(uid):
            late.append(asyncio.create_task(_writers(us, svc, uid, clinician)[name]()))
        done, _ = await asyncio.wait(late, timeout=1.0)
        assert not done
        return await publish(event, conn=conn)

    monkeypatch.setattr(plane, "publish", _publish)
    assert (await svc.delete_user(uid)).success is True
    (outcome,) = await asyncio.wait_for(asyncio.gather(*late, return_exceptions=True), 10)
    not_found = us.mod("infrastructure.repository").EntityNotFoundError
    assert outcome is False if name.startswith("assignment") else isinstance(outcome, not_found)
    assert await _rows(superuser_conn, uid) == GONE


async def test_mvp_029_assigning_the_same_pair_again_still_succeeds(svc, superuser_conn, seed_user) -> None:
    uid, clinician = await _account(svc), await seed_user(role="clinician", status="active")
    assert await svc._user_repo.assign_patient_to_clinician(clinician, uid) is True
    assert await svc._user_repo.assign_patient_to_clinician(clinician, uid) is True
    assert (await _rows(superuser_conn, uid))["clinician_patient_assignments"] == 1


async def test_mvp_029_of_two_parallel_deletions_one_makes_the_request(svc, superuser_conn) -> None:
    uid = await _account(svc)
    results = await asyncio.gather(svc.delete_user(uid), svc.delete_user(uid))
    assert sorted(str(r.error_code) for r in results) == ["None", "USER_NOT_FOUND"]
    assert await superuser_conn.fetchval("SELECT count(*) FROM erasure_requests WHERE user_id = $1", uid) == 1
    assert await superuser_conn.fetchval("SELECT count(*) FROM event_outbox WHERE event_type = 'user.deleted' "
                                         "AND aggregate_id = $1", uid) == 1


async def test_mvp_029_seven_parallel_completions_close_the_request_once(us, svc, superuser_conn) -> None:
    uid = await _account(svc)
    request_id = (await svc.delete_user(uid)).erasure_request_id
    services = us.mod("domain.erasure").EXPECTED_ERASURE_SERVICES
    at = datetime.now(UTC)
    statuses = await asyncio.gather(*(
        svc._erasure_requests.record_completion(request_id, name, {"rows": 1}, at) for name in services))
    assert sorted(s.status for s in statuses) == ["complete"] + ["fanout"] * 6
    status = await svc.get_erasure_status(request_id)
    assert (status.request_id, status.user_id, status.status) == (request_id, uid, "complete")
    assert status.completed_at >= status.requested_at
    completion = us.mod("domain.erasure").ServiceCompletion
    assert status.services == {name: completion(name, at, {"rows": 1}) for name in services}
    assert await superuser_conn.fetchval("SELECT completed_at FROM erasure_requests WHERE id = $1",
                                         request_id) == status.completed_at


async def test_mvp_029_the_last_completion_waits_for_one_in_flight_and_then_closes_the_request(
        us, svc, superuser_conn) -> None:
    """Without the lock, two last reports do not see each other's row and the request stays in fanout for good."""
    request_id = (await svc.delete_user(await _account(svc))).erasure_request_id
    *others, last = us.mod("domain.erasure").EXPECTED_ERASURE_SERVICES
    at = datetime.now(UTC)
    async with superuser_conn.transaction():
        # FOR SHARE: a lock that two reports could hold at once, or the insert's foreign key lock, does not wait here.
        await superuser_conn.execute("SELECT 1 FROM erasure_requests WHERE id = $1 FOR SHARE", request_id)
        await superuser_conn.executemany("INSERT INTO erasure_service_completions "
                                         "(request_id, service_name, stores, completed_at) VALUES ($1, $2, $3, $4)",
                                         [(request_id, name, {"rows": 1}, at) for name in others])
        report = asyncio.create_task(svc._erasure_requests.record_completion(request_id, last, {"rows": 1}, at))
        done, _ = await asyncio.wait({report}, timeout=1.0)
        assert not done
    status = await asyncio.wait_for(report, 10)
    assert status.status == "complete" and None not in status.services.values()


async def test_mvp_029_a_report_after_the_close_changes_nothing(us, svc, superuser_conn) -> None:
    """Delivery is at least once, and an erasure is repeated later: the finish time must stay the first one."""
    uid = await _account(svc)
    request_id = (await svc.delete_user(uid)).erasure_request_id
    services = us.mod("domain.erasure").EXPECTED_ERASURE_SERVICES

    async def _report(name: str, rows: int) -> None:
        await svc.handle_erasure_completed(UserErasureCompletedKafkaEvent(
            user_id=uid, service_name=name, erasure_request_id=request_id, stores={"rows": rows},
            completed_at=datetime.now(UTC)))

    for name in services:
        await _report(name, 1)
    closed = await svc.get_erasure_status(request_id)
    row = dict(await superuser_conn.fetchrow("SELECT * FROM erasure_requests WHERE id = $1", request_id))
    assert (row["status"], row["completed_at"]) == ("complete", closed.completed_at) and row["completed_at"] is not None
    for name in (*services, "analytics-service"):
        await _report(name, 0)
    assert dict(await superuser_conn.fetchrow("SELECT * FROM erasure_requests WHERE id = $1", request_id)) == row
    assert await svc.get_erasure_status(request_id) == closed


async def test_mvp_029_the_first_completion_stays_and_an_unexpected_service_is_not_stored(svc, superuser_conn) -> None:
    request_id = (await svc.delete_user(await _account(svc))).erasure_request_id
    requests, at = svc._erasure_requests, datetime.now(UTC)
    await requests.record_completion(request_id, "memory-service", {"rows": 3}, at)
    await requests.record_completion(request_id, "memory-service", {"rows": 0}, at + timedelta(hours=1))
    await requests.record_completion(request_id, "analytics-service", {"rows": 9}, at)
    rows = await superuser_conn.fetch("SELECT service_name, stores, completed_at FROM erasure_service_completions "
                                      "WHERE request_id = $1", request_id)
    assert [tuple(row) for row in rows] == [("memory-service", {"rows": 3}, at)]
    assert (await requests.get_status(request_id)).status == "fanout"


async def test_mvp_029_an_unknown_request_is_none_and_stores_nothing(svc, superuser_conn) -> None:
    unknown = uuid4()
    assert await svc._erasure_requests.record_completion(
        unknown, "memory-service", {}, datetime.now(UTC)) is None
    assert await svc.get_erasure_status(unknown) is None
    assert await superuser_conn.fetchval("SELECT count(*) FROM erasure_service_completions WHERE request_id = $1",
                                         unknown) == 0


async def _finalize(svc, uid, **overrides) -> bool:
    async def _nothing(conn) -> None:
        return None

    return await svc._erasure_requests.finalize(uid, **{
        "request_id": uuid4(), "reason": "user_request", "local_stores": {}, "expected_services": ("memory-service",),
        "publish": _nothing, "user_repository": svc._user_repo, **overrides})


async def test_mvp_029_a_request_that_expects_nobody_is_complete_when_it_is_stored(svc) -> None:
    uid, request_id = await _account(svc), uuid4()
    assert await _finalize(svc, uid, request_id=request_id, expected_services=()) is True
    status = await svc.get_erasure_status(request_id)
    assert (status.status, status.services) == ("complete", {}) and status.completed_at is not None


async def test_mvp_029_finalize_refuses_an_unknown_or_deleted_account(svc, superuser_conn) -> None:
    uid = await _account(svc)
    assert await _finalize(svc, uid) is True
    for user_id in (uid, uuid4()):
        request_id = uuid4()
        assert await _finalize(svc, user_id, request_id=request_id) is False
        assert await svc.get_erasure_status(request_id) is None


async def test_mvp_029_a_database_error_rolls_back_and_quotes_nothing(us, svc, superuser_conn) -> None:
    uid = await _account(svc)
    before = dict(await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", uid))
    with pytest.raises(us.mod("infrastructure.repository").RepositoryError) as failed:
        await _finalize(svc, uid, reason="a reason that is longer than its thirty-two characters")
    assert "reason" not in str(failed.value) and failed.value.__cause__ is None
    assert dict(await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", uid)) == before
    assert (await _rows(superuser_conn, uid))["user_preferences"] == 1


# --- The second factor (R-10, WS-08.17) ---


async def _factor_rows(conn, uid) -> tuple[int, int]:
    return (await conn.fetchval("SELECT count(*) FROM user_mfa_factors WHERE user_id = $1", uid),
            await conn.fetchval("SELECT count(*) FROM mfa_recovery_codes WHERE user_id = $1", uid))


@pytest_asyncio.fixture(loop_scope="session", params=["fanout", "local"])
async def mfa_svc(request, us, plane):
    """With a request that tells the other services, and as development without an event plane erases."""
    return await _svc(us, plane if request.param == "fanout" else None,
                      mfa_repository=us.mod("infrastructure.mfa_repository").PostgresMFARepository())


async def _enrolled_account(svc, *, codes: int = 10):
    uid = await _account(svc)
    assert await svc._mfa_factors.upsert_pending_factor(uid, "enc:v1:test-k1:synthetic", "test-k1")
    assert await svc._mfa_factors.confirm_factor(
        uid, 1, [uuid4().hex * 2 for _ in range(codes)], secret_ciphertext="enc:v1:test-k1:synthetic")
    return uid


async def test_mvp_344_an_erasure_removes_and_counts_the_factor_of_this_user_only(mfa_svc, superuser_conn) -> None:
    uid, other, admin = await _enrolled_account(mfa_svc), await _enrolled_account(mfa_svc), await _account(mfa_svc)
    with capture_logs() as logs, acting_as_user(admin):  # row level security must not hide the rows from an admin's request
        result = await mfa_svc.delete_user(uid, reason="admin_request")
    assert result.success is True
    assert await _factor_rows(superuser_conn, uid) == (0, 0) and await _factor_rows(superuser_conn, other) == (1, 10)
    assert [e["stores"]["identity_mfa"] for e in logs if e["event"] == "gdpr_erasure_audit"] == [1]
    if result.erasure_request_id is not None:
        stored = await superuser_conn.fetchval("SELECT local_stores FROM erasure_requests WHERE id = $1", result.erasure_request_id)
        assert stored["identity_mfa"] == 1


async def test_mvp_344_an_erasure_that_fails_leaves_the_factor(mfa_svc, superuser_conn) -> None:
    """A clinician whose account lives on without its factor could be enrolled again by whoever has the password."""
    uid = await _enrolled_account(mfa_svc)
    await superuser_conn.execute("REVOKE DELETE ON mfa_recovery_codes FROM solace_app")
    try:
        assert (await mfa_svc.delete_user(uid)).success is False
    finally:
        await superuser_conn.execute("GRANT DELETE ON mfa_recovery_codes TO solace_app")
    assert await _factor_rows(superuser_conn, uid) == (1, 10)
    assert await superuser_conn.fetchval("SELECT deleted_at FROM users WHERE id = $1", uid) is None
    assert (await mfa_svc.delete_user(uid)).success is True and await _factor_rows(superuser_conn, uid) == (0, 0)


# --- The password reset links (R-10, WS-08.18) ---


@pytest_asyncio.fixture(loop_scope="session", params=["fanout", "local"])
async def reset_svc(request, us, plane):
    return await _svc(us, plane if request.param == "fanout" else None,
                      password_reset_store=us.mod("password_reset").PostgresPasswordResetTokenStore())


async def _reset_rows(conn, uid) -> int:
    return await conn.fetchval("SELECT count(*) FROM password_reset_tokens WHERE user_id = $1", uid)


async def _issue_reset_link(svc, uid) -> None:
    await svc._password_resets.issue(uid, uuid4().hex * 2, datetime.now(UTC) + timedelta(minutes=30))


async def test_mvp_099_an_erasure_removes_and_counts_the_reset_links_of_this_user_only(reset_svc, superuser_conn) -> None:
    uid, other = await _account(reset_svc), await _account(reset_svc)
    for user_id in (uid, uid, other):
        await _issue_reset_link(reset_svc, user_id)
    with capture_logs() as logs:
        result = await reset_svc.delete_user(uid)
    assert result.success is True
    assert (await _reset_rows(superuser_conn, uid), await _reset_rows(superuser_conn, other)) == (0, 1)
    assert [e["stores"]["identity_reset_tokens"] for e in logs if e["event"] == "gdpr_erasure_audit"] == [2]


async def test_mvp_099_a_link_asked_for_during_the_erasure_goes_with_it(us, plane, superuser_conn, monkeypatch) -> None:
    svc = await _svc(us, plane, password_reset_store=us.mod("password_reset").PostgresPasswordResetTokenStore())
    uid = await _account(svc)
    await _issue_reset_link(svc, uid)
    finalize = svc._erasure_requests.finalize

    async def _late(*args, **kwargs):
        await _issue_reset_link(svc, uid)
        assert await _reset_rows(superuser_conn, uid) == 1
        return await finalize(*args, **kwargs)

    monkeypatch.setattr(svc._erasure_requests, "finalize", _late)
    result = await svc.delete_user(uid)
    assert result.success is True and await _reset_rows(superuser_conn, uid) == 0
    stored = await superuser_conn.fetchval("SELECT local_stores FROM erasure_requests WHERE id = $1", result.erasure_request_id)
    assert stored["identity_reset_tokens"] == 2
