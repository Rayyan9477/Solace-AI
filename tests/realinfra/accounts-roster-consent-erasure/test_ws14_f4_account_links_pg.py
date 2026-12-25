"""WS-14.F4 on Postgres as solace_app: the links to external accounts begin and end in the transaction of their account."""
from __future__ import annotations

import asyncio
from collections import Counter
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from structlog.testing import capture_logs

from solace_common.request_context import acting_as_user, get_current_user_id
from solace_events.service_plane import (
    erase_user_events,
    shutdown_service_event_plane,
    start_service_event_plane,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


@pytest_asyncio.fixture(loop_scope="session")
async def plane(cpm_default):
    yield await start_service_event_plane("user-service", pool=cpm_default, strict=False, use_mock=True)
    await shutdown_service_event_plane("user-service")


def _build(us, path: str, plane):
    """The service as ``main`` wires it; ``local`` has no event plane, which only development allows."""
    repo, svc_mod = us.mod("infrastructure.postgres_repository"), us.mod("domain.service")
    events: list = []

    async def publish_user_created(user) -> None:
        events.append(user.user_id)

    svc = svc_mod.UserService(
        user_repository=repo.PostgresUserRepository(), preferences_repository=repo.PostgresUserPreferencesRepository(),
        account_token_repository=repo.PostgresAccountTokenRepository(),
        erasure_request_repository=repo.PostgresErasureRequestRepository(),
        event_plane=plane if path == "fanout" else None, erase_events=erase_user_events,
        event_publisher=SimpleNamespace(publish_user_created=publish_user_created),
        oauth_account_repository=us.mod("infrastructure.oauth_account_repository").PostgresOAuthAccountRepository(),
        integration_settings=svc_mod.ServiceIntegrationSettings(notification_service_url="http://127.0.0.1:9"))
    return svc, events


@pytest.fixture(params=["fanout", "local"])
def path(request) -> str:
    return request.param


@pytest.fixture
def svc(us, path, plane):
    return _build(us, path, plane)[0]


async def _account(svc, *subjects: str):
    created = await svc.create_user(email=f"f4-{uuid4().hex[:8]}@test.invalid", password_hash="argon2-synthetic",
                                    display_name="F4", send_verification_email=False)
    for subject in subjects:
        await svc._oauth_accounts.link(created.user.user_id, "google", subject)
    return created.user.user_id


def _subject() -> str:
    return f"g-{uuid4()}"


async def _links(conn, uid) -> int:
    return await conn.fetchval("SELECT count(*) FROM oauth_accounts WHERE user_id = $1", uid)


async def _is_waiting(task: asyncio.Task) -> bool:
    done, _ = await asyncio.wait({task}, timeout=1.0)
    return not done


# --- The end of an account ---


async def test_ws14_f4_a_deletion_erases_and_counts_the_links_of_this_user_only(cpm_default, svc, path, superuser_conn) -> None:
    role = await cpm_default.fetchrow("SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
    assert tuple(role) == ("solace_app", False, False)
    uid, other = await _account(svc, _subject(), _subject()), await _account(svc, _subject())
    assert get_current_user_id() is None
    with capture_logs() as logs:
        result = await svc.delete_user(uid)
    assert [e["stores"]["oauth_accounts"] for e in logs if e["event"] == "gdpr_erasure_audit"] == [2]
    assert result.success is True and (result.erasure_request_id is not None) is (path == "fanout")
    assert (await _links(superuser_conn, uid), await _links(superuser_conn, other)) == (0, 1)
    if path == "fanout":
        assert await superuser_conn.fetchval("SELECT local_stores FROM erasure_requests WHERE id = $1",
                                             result.erasure_request_id) == {
            "user_preferences": 1, "clinician_assignments": 0, "account_tokens": 0, "event_tables": 0, "oauth_accounts": 2}


async def test_ws14_f4_an_account_without_a_link_is_reported_with_none(svc, path, superuser_conn) -> None:
    result = await svc.delete_user(await _account(svc))
    assert result.success is True
    if path == "fanout":
        assert await superuser_conn.fetchval("SELECT local_stores -> 'oauth_accounts' FROM erasure_requests WHERE id = $1",
                                             result.erasure_request_id) == 0


async def test_ws14_f4_a_caller_with_another_users_context_erases_the_links_too(svc, superuser_conn) -> None:
    """An admin deletes the account: row level security must not hide a row from a delete, which then reports success."""
    uid, admin = await _account(svc, _subject()), await _account(svc)
    with acting_as_user(admin):
        assert (await svc.delete_user(uid, reason="admin_request")).success is True
    assert await _links(superuser_conn, uid) == 0
    assert await superuser_conn.fetchval("SELECT count(*) FROM user_preferences WHERE user_id = $1", uid) == 0


async def test_ws14_f4_the_deletion_waits_for_a_link_in_flight_and_erases_it(svc, superuser_conn) -> None:
    uid = await _account(svc)
    async with superuser_conn.transaction():
        await superuser_conn.execute("SELECT 1 FROM users WHERE id = $1 FOR SHARE", uid)
        await superuser_conn.execute("INSERT INTO oauth_accounts (id, user_id, provider, provider_user_id) "
                                     "VALUES ($1, $2, 'google', $3)", uuid4(), uid, _subject())
        deletion = asyncio.create_task(svc.delete_user(uid))
        assert await _is_waiting(deletion)
    assert (await asyncio.wait_for(deletion, 10)).success is True
    assert await _links(superuser_conn, uid) == 0


async def test_ws14_f4_a_link_during_the_deletion_waits_and_then_writes_nothing(
        us, svc, path, plane, superuser_conn, monkeypatch) -> None:
    uid, late = await _account(svc, _subject()), []

    async def _start_a_late_link() -> None:  # the account is anonymised here, and not committed
        late.append(asyncio.create_task(svc._oauth_accounts.link(uid, "google", _subject())))
        assert await _is_waiting(late[0])

    if path == "fanout":
        publish = plane.publish

        async def _publish(event, *, conn=None):
            await _start_a_late_link()
            return await publish(event, conn=conn)

        monkeypatch.setattr(plane, "publish", _publish)
    else:
        delete = svc._oauth_accounts.delete_for_user

        async def _delete(user_id, *, conn=None) -> int:
            deleted = await delete(user_id, conn=conn)
            await _start_a_late_link()
            return deleted

        monkeypatch.setattr(svc._oauth_accounts, "delete_for_user", _delete)
    assert (await svc.delete_user(uid)).success is True
    with pytest.raises(us.mod("infrastructure.repository").EntityNotFoundError):
        await asyncio.wait_for(late[0], 10)
    assert await _links(superuser_conn, uid) == 0


async def test_ws14_f4_a_failing_link_delete_rolls_everything_back(svc, superuser_conn) -> None:
    uid = await _account(svc, _subject())
    before = dict(await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", uid))
    await superuser_conn.execute("REVOKE DELETE ON oauth_accounts FROM solace_app")
    try:
        failed = await svc.delete_user(uid)
    finally:
        await superuser_conn.execute("GRANT DELETE ON oauth_accounts TO solace_app")
    assert (failed.success, failed.error_code, failed.erasure_request_id) == (False, "DELETE_FAILED", None)
    assert dict(await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", uid)) == before
    assert await _links(superuser_conn, uid) == 1
    assert await superuser_conn.fetchval("SELECT count(*) FROM erasure_requests WHERE user_id = $1", uid) == 0
    assert await superuser_conn.fetchval("SELECT count(*) FROM event_outbox WHERE aggregate_id = $1", uid) == 0
    assert (await svc.delete_user(uid)).success is True and await _links(superuser_conn, uid) == 0


async def test_ws14_f4_a_failure_after_the_link_delete_brings_account_and_link_back(
        svc, path, plane, superuser_conn, monkeypatch) -> None:
    uid, delete = await _account(svc, _subject()), svc._oauth_accounts.delete_for_user

    async def _broken(*args, **kwargs):
        if path == "local":
            assert await delete(*args, **kwargs) == 1
        raise ConnectionError("synthetic")

    owner, name = (plane, "publish") if path == "fanout" else (svc._oauth_accounts, "delete_for_user")
    with monkeypatch.context() as outage:
        outage.setattr(owner, name, _broken)
        assert (await svc.delete_user(uid)).error_code == "DELETE_FAILED"
    assert await _links(superuser_conn, uid) == 1
    assert await superuser_conn.fetchval("SELECT deleted_at FROM users WHERE id = $1", uid) is None


# --- The start of an account ---


async def _sign_up(us, svc, subject: str, *, email: str | None = None):
    external = us.mod("infrastructure.repository").ExternalIdentity("google", subject)
    return await svc.create_user(email=email or f"f4-{uuid4().hex[:8]}@test.invalid", password_hash="argon2-synthetic",
                                 display_name="F4", send_verification_email=False, external_identity=external)


async def _counts(conn) -> list[int]:
    return [await conn.fetchval(f"SELECT count(*) FROM {table}")  # noqa: S608
            for table in ("users", "user_preferences", "oauth_accounts")]


async def test_ws14_f4_a_sign_up_stores_all_three_rows_and_the_identity_can_come_back(us, svc, superuser_conn) -> None:
    subject, email = _subject(), f"f4-{uuid4().hex[:8]}@test.invalid"
    before = await _counts(superuser_conn)
    first = (await _sign_up(us, svc, subject, email=email)).user.user_id
    assert await _counts(superuser_conn) == [n + 1 for n in before]
    row = await superuser_conn.fetchrow("SELECT user_id, provider, email FROM oauth_accounts WHERE provider_user_id = $1", subject)
    assert tuple(row) == (first, "google", None)
    assert (await svc.delete_user(first)).success is True
    second = (await _sign_up(us, svc, subject, email=email)).user.user_id
    assert second != first and await svc._oauth_accounts.get_user_id("google", subject) == second


async def test_ws14_f4_a_failing_link_insert_leaves_no_row_and_no_event(us, plane, superuser_conn) -> None:
    (svc, events), subject, email = _build(us, "fanout", plane), _subject(), f"f4-{uuid4().hex[:8]}@test.invalid"
    before = await _counts(superuser_conn)
    await superuser_conn.execute("REVOKE INSERT ON oauth_accounts FROM solace_app")
    try:
        failed = await _sign_up(us, svc, subject, email=email)
    finally:
        await superuser_conn.execute("GRANT INSERT ON oauth_accounts TO solace_app")
    assert (failed.success, failed.error_code, events) == (False, "CREATE_FAILED", [])
    assert await _counts(superuser_conn) == before
    done = await _sign_up(us, svc, subject, email=email)
    assert done.success is True and events == [done.user.user_id]


@pytest.mark.parametrize(("same", "error"), [("subject", "IDENTITY_LINKED"), ("subject and address", "EMAIL_EXISTS")])
async def test_ws14_f4_of_several_sign_ups_with_one_identity_one_gets_an_account(us, plane, superuser_conn, same, error) -> None:
    (svc, events), subject = _build(us, "fanout", plane), _subject()
    email = f"f4-{uuid4().hex[:8]}@test.invalid" if same == "subject and address" else None
    before = await _counts(superuser_conn)
    results = await asyncio.gather(*(_sign_up(us, svc, subject, email=email) for _ in range(4)))
    assert Counter(r.error_code for r in results) == {None: 1, error: 3}
    assert await _counts(superuser_conn) == [n + 1 for n in before] and len(events) == 1
    assert await svc._oauth_accounts.get_user_id("google", subject) == events[0]
