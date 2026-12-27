"""tests/realinfra/identity-auth-mfa/test_mvp_344_mfa_repository_real_pg.py
MVP-344 on the migrated schema as solace_app: secrets are ciphertext at rest, rows are per-user under RLS,
context-less lookups still work and step advancement is atomic."""
from __future__ import annotations

import asyncio
import time
from uuid import uuid4

import asyncpg
import pyotp
import pytest
import pytest_asyncio
import redis.asyncio as aioredis
from identity_testkit import (
    PASSWORD,
    SECRET,
    MFAAlreadyEnrolled,
    MFAService,
    PostgresErasureRequestRepository,
    PostgresMFARepository,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
    RedisFailureCounter,
    RedisRefreshRotationStore,
    TOTPVerifier,
    UserRole,
    bearer,
    build_identity_app,
    claims,
    client_for,
    hash_recovery_code,
    login,
    redis_sessions,
    seed_user,
)

from solace_common.request_context import acting_as_user, get_current_user_id
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_security.auth import AuthSettings, JWTManager
from solace_security.middleware import build_token_blacklist
from solace_security.phi_codec import get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


@pytest.fixture(autouse=True)
def codec(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "synthetic-salt-for-tests-only-32b")
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "k1")
    reset_phi_codec()
    yield get_phi_codec()
    reset_phi_codec()


@pytest_asyncio.fixture(loop_scope="session")
async def su(pg_migrated):
    conn = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        yield conn
    finally:
        await conn.close()


async def _enrolled(user_id, *, at: float | None = None) -> tuple[MFAService, str, list[str]]:
    """A confirmed factor; the code of ``at`` (now) is used up."""
    service = MFAService(PostgresMFARepository())
    _uri, secret = await service.begin_enrollment(user_id, "user@example.com")
    codes = await service.confirm_enrollment(user_id, pyotp.TOTP(secret).at(time.time() if at is None else at))
    assert codes is not None
    return service, secret, codes


async def _rows(su, user_id) -> tuple[int, int]:
    """Factors and recovery codes, as the superuser sees them."""
    return tuple([await su.fetchval(f"SELECT count(*) FROM {table} WHERE user_id = $1", user_id)  # noqa: S608
                  for table in ("user_mfa_factors", "mfa_recovery_codes")])


async def _is_waiting(task: asyncio.Task) -> bool:
    done, _ = await asyncio.wait({task}, timeout=1.0)
    return not done


async def _finalize(user_id, local_stores: dict, publish=None) -> bool:
    async def _nothing(conn) -> None:
        return None

    return await PostgresErasureRequestRepository().finalize(
        user_id, request_id=uuid4(), reason="user_request", local_stores=local_stores,
        expected_services=("memory-service",), publish=publish or _nothing, user_repository=PostgresUserRepository(),
        mfa_repository=PostgresMFARepository())


async def test_mvp_344_secret_is_ciphertext_at_rest_and_found_without_request_context(
        pg_migrated, su, insert_minimal_user):
    role = await pg_migrated.app_pool.fetchrow(
        "SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
    assert tuple(role) == ("solace_app", False, False) and get_current_user_id() is None
    user_id = await insert_minimal_user(su)
    service, secret, codes = await _enrolled(user_id)
    raw = await su.fetchrow("SELECT * FROM user_mfa_factors WHERE user_id = $1", user_id)
    assert raw["secret_ciphertext"].startswith("enc:v1:") and secret not in repr(dict(raw))
    assert raw["encryption_key_id"] == "k1" and raw["confirmed_at"] is not None and raw["last_used_step"] is not None
    stored = {row["code_hash"] for row in await su.fetch("SELECT code_hash FROM mfa_recovery_codes WHERE user_id = $1", user_id)}
    assert stored == {hash_recovery_code(code) for code in codes} and len(stored) == 10
    assert await service.has_confirmed_factor(user_id) is True
    factor = await PostgresMFARepository().get_factor(user_id)
    assert (factor.user_id, factor.last_used_step) == (user_id, raw["last_used_step"])


async def test_mvp_344_another_users_context_sees_no_factor_and_the_guc_does_not_leak(su, insert_minimal_user):
    owner, other = await insert_minimal_user(su), await insert_minimal_user(su)
    service, _secret, _codes = await _enrolled(owner)
    with acting_as_user(other):
        async with ConnectionPoolManager.acquire() as conn:
            assert await conn.fetchval("SELECT count(*) FROM user_mfa_factors") == 0
        assert await service.has_confirmed_factor(owner) is True  # an admin, or the last request on this worker
        assert get_current_user_id() == str(other)
    async with ConnectionPoolManager.acquire() as conn:
        assert await conn.fetchval("SELECT count(*) FROM user_mfa_factors") == 0
    assert await service.has_confirmed_factor(owner) is True
    assert await service.has_confirmed_factor(other) is False


async def test_mvp_344_concurrent_use_of_one_code_succeeds_once(su, insert_minimal_user):
    user_id = await insert_minimal_user(su)
    service, secret, _codes = await _enrolled(user_id, at=time.time() - 30)
    code = pyotp.TOTP(secret).now()
    results = await asyncio.gather(*(service.verify_code(user_id, code) for _ in range(5)))
    assert results.count(True) == 1


async def test_mvp_344_steps_only_move_forward(su, insert_minimal_user):
    user_id, repo = await insert_minimal_user(su), PostgresMFARepository()
    assert not await repo.advance_last_used_step(user_id, 5)
    assert await repo.upsert_pending_factor(user_id, "enc:v1:k1:one", "k1")
    assert not await repo.advance_last_used_step(user_id, 5)  # not confirmed
    assert await repo.confirm_factor(user_id, 5, [], secret_ciphertext="enc:v1:k1:one")
    assert [await repo.advance_last_used_step(user_id, step) for step in (5, 4, 6, 6)] == [False, False, True, False]


async def test_mvp_344_a_recovery_code_works_once_also_in_parallel(su, insert_minimal_user):
    user_id, other = await insert_minimal_user(su), await insert_minimal_user(su)
    service, _secret, codes = await _enrolled(user_id)
    assert not await service.consume_recovery_code(other, codes[0])
    results = await asyncio.gather(*(service.consume_recovery_code(user_id, codes[0]) for _ in range(5)))
    assert results.count(True) == 1 and await service.consume_recovery_code(user_id, codes[1])
    used = await su.fetchval("SELECT count(*) FROM mfa_recovery_codes WHERE user_id = $1 AND used_at IS NOT NULL", user_id)
    assert used == 2 and await _rows(su, user_id) == (1, 10)


async def test_mvp_344_a_confirmed_factor_is_never_replaced(su, insert_minimal_user):
    user_id, repo = await insert_minimal_user(su), PostgresMFARepository()
    assert await repo.upsert_pending_factor(user_id, "enc:v1:k1:one", "k1")
    assert await repo.upsert_pending_factor(user_id, "enc:v1:k1:two", "k1")
    assert not await repo.confirm_factor(user_id, 1, ["a" * 64], secret_ciphertext="enc:v1:k1:one")  # a newer one was stored
    assert await _rows(su, user_id) == (1, 0)
    assert await repo.confirm_factor(user_id, 1, ["a" * 64], secret_ciphertext="enc:v1:k1:two")
    assert not await repo.confirm_factor(user_id, 2, ["b" * 64], secret_ciphertext="enc:v1:k1:two")
    assert not await repo.upsert_pending_factor(user_id, "enc:v1:k1:three", "k1")
    assert (await repo.get_factor(user_id)).secret_ciphertext == "enc:v1:k1:two" and await _rows(su, user_id) == (1, 1)
    with pytest.raises(MFAAlreadyEnrolled):
        await MFAService(repo).begin_enrollment(user_id, "a")


async def test_mvp_344_a_factor_never_becomes_active_without_its_recovery_codes(su, insert_minimal_user):
    user_id, service = await insert_minimal_user(su), MFAService(PostgresMFARepository())
    _uri, secret = await service.begin_enrollment(user_id, "a")
    await su.execute("REVOKE INSERT ON mfa_recovery_codes FROM solace_app")
    try:
        with pytest.raises(Exception, match="mfa_factor_confirm"):
            await service.confirm_enrollment(user_id, pyotp.TOTP(secret).now())
    finally:
        await su.execute("GRANT INSERT ON mfa_recovery_codes TO solace_app")
    assert not await service.has_confirmed_factor(user_id) and await _rows(su, user_id) == (1, 0)
    assert len(await service.confirm_enrollment(user_id, pyotp.TOTP(secret).now())) == 10


# --- The end of the account (R-10) ---


async def test_mvp_344_the_deletion_erases_the_factor_and_the_codes_and_counts_the_factor(su, insert_minimal_user):
    user_id, other, plain = [await insert_minimal_user(su) for _ in range(3)]
    await _enrolled(user_id)
    await _enrolled(other)
    stores, none = {}, {}
    assert await _finalize(user_id, stores) and await _finalize(plain, none)
    assert (stores["identity_mfa"], none["identity_mfa"]) == (1, 0)
    assert await _rows(su, user_id) == (0, 0) and await _rows(su, other) == (1, 10)
    assert await su.fetchval("SELECT local_stores ->> 'identity_mfa' FROM erasure_requests WHERE user_id = $1", user_id) == "1"
    assert await PostgresMFARepository().delete_for_user(other) == 1 and await _rows(su, other) == (0, 0)


async def test_mvp_344_an_ended_account_gets_no_factor(su, insert_minimal_user):
    user_id, repo = await insert_minimal_user(su), PostgresMFARepository()
    assert await _finalize(user_id, {})
    for gone in (user_id, uuid4()):
        assert not await repo.upsert_pending_factor(gone, "enc:v1:k1:x", "k1")
    assert await _rows(su, user_id) == (0, 0)


@pytest.mark.parametrize("write", ["start", "confirm"])
async def test_mvp_344_an_enrollment_during_the_deletion_waits_and_then_writes_nothing(su, insert_minimal_user, write):
    user_id, service, late = await insert_minimal_user(su), MFAService(PostgresMFARepository()), []
    _uri, secret = await service.begin_enrollment(user_id, "a")

    async def _publish(conn) -> None:  # the account is anonymised here, and not committed
        call = (service.begin_enrollment(user_id, "a") if write == "start"
                else service.confirm_enrollment(user_id, pyotp.TOTP(secret).now()))
        late.append(asyncio.create_task(call))
        assert await _is_waiting(late[0])

    assert await _finalize(user_id, {}, _publish)
    if write == "start":
        with pytest.raises(LookupError):
            await asyncio.wait_for(late[0], 10)
    else:
        assert await asyncio.wait_for(late[0], 10) is None
    assert await _rows(su, user_id) == (0, 0)


async def test_mvp_344_the_deletion_waits_for_a_confirm_in_flight_and_erases_its_codes(su, insert_minimal_user):
    """The codes are stored after the factor: a delete that did not wait for them would not see them, and they would stay."""
    user_id, repo = await insert_minimal_user(su), PostgresMFARepository()
    assert await repo.upsert_pending_factor(user_id, "enc:v1:k1:x", "k1")
    blocker = su.transaction()
    await blocker.start()  # the same code, not committed: the confirm stops there, with its factor already changed
    await su.execute("INSERT INTO mfa_recovery_codes (id, user_id, code_hash) VALUES ($1, $2, repeat('a', 64))", uuid4(), user_id)
    confirm = asyncio.create_task(repo.confirm_factor(user_id, 1, ["a" * 64, "b" * 64], secret_ciphertext="enc:v1:k1:x"))
    assert await _is_waiting(confirm)
    deletion = asyncio.create_task(_finalize(user_id, {}))
    assert await _is_waiting(deletion)
    await blocker.rollback()
    assert await asyncio.wait_for(confirm, 10) and await asyncio.wait_for(deletion, 10)
    assert await _rows(su, user_id) == (0, 0)


# --- A whole sign-in ---


def _app_on_postgres(**stores):
    factors = PostgresMFARepository()
    app, state = build_identity_app(
        user_repository=PostgresUserRepository(), preferences_repository=PostgresUserPreferencesRepository(),
        mfa_repository=factors, mfa_service=MFAService(factors), **stores)
    state.user_service._user_repo = state.user_repository
    return app, state


async def test_mvp_344_a_clinician_enrolls_and_signs_in_again_with_a_code(su):
    """The routes on the Postgres stores: at login nobody is in the request context, and RLS then shows no factor."""
    app, state = _app_on_postgres()
    email = f"doc-{uuid4().hex[:8]}@example.com"
    user = await seed_user(state, email=email, role=UserRole.CLINICIAN)
    base, me = "/api/v1/auth", {"email": email, "password": PASSWORD}
    async with client_for(app) as c:
        enroll = {"Authorization": "Bearer " + (await c.post(f"{base}/login", json=me)).json()["enrollment_token"]}
        secret = (await c.post(f"{base}/mfa/enroll/start", headers=enroll)).json()["secret"]
        done = await c.post(f"{base}/mfa/enroll/confirm", headers=enroll, json={"code": pyotp.TOTP(secret).now()})
        assert done.status_code == 200, done.text
        challenge = (await c.post(f"{base}/login", json=me)).json()
        assert challenge["mfa_required"] is True
        signed_in = await c.post(f"{base}/mfa/verify", json={
            "mfa_token": challenge["mfa_token"], "code": pyotp.TOTP(secret).at(time.time() + 30)})
    for answer in (done, signed_in):
        access = claims(answer.json()["access_token"])
        assert (access["roles"], access["mfa"], access["sub"]) == (["clinician"], True, str(user.user_id))


@pytest.mark.parametrize("decode_responses", [True, False], ids=["text", "bytes"])
async def test_mvp_344_an_enrollment_ends_the_other_sessions_in_every_service(su, redis_url, decode_responses):
    """On the stores of production. Afterwards no count names the user or the session: it would outlive the account."""
    client = aioredis.from_url(redis_url, decode_responses=decode_responses)
    try:
        app, state = _app_on_postgres(
            token_blacklist=build_token_blacklist(client), session_manager=redis_sessions(client),
            failure_counter=RedisFailureCounter(client), rotation_store=RedisRefreshRotationStore(client))
        email, base = f"pat-{uuid4().hex[:8]}@example.com", "/api/v1/auth"
        user = await seed_user(state, email=email)
        service = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=build_token_blacklist(client))
        async with client_for(app) as c:
            others, own = [await login(c, email=email) for _ in range(2)], await login(c, email=email)
            auth = bearer(own["access_token"])
            secret = (await c.post(f"{base}/mfa/enroll/start", headers=auth)).json()["secret"]
            wrong = "000000" if TOTPVerifier().matching_step(secret, "000000") is None else "111111"
            assert (await c.post(f"{base}/mfa/enroll/confirm", headers=auth, json={"code": wrong})).status_code == 401
            done = await c.post(f"{base}/mfa/enroll/confirm", headers=auth, json={"code": pyotp.TOTP(secret).now()})
            assert done.status_code == 200 and set(done.json()) == {"recovery_codes"}
            for tokens, works in ((others[0], False), (others[1], False), (own, True)):
                assert (await service.validate_access_token_async(tokens["access_token"])).success is works
                refreshed = await c.post(f"{base}/refresh", json={"refresh_token": tokens["refresh_token"]})
                assert refreshed.status_code == (200 if works else 401), refreshed.text
        sid = claims(own["access_token"])["sid"]
        assert [s.session_id.hex for s in await state.session_manager.get_user_sessions(user.user_id)] == [sid.replace("-", "")]
        keys = [key if decode_responses else key.decode() for key in await client.keys("*")]
        named = {key.partition(":")[0] for key in keys if sid in key or str(user.user_id) in key}
        assert named == {"session", "user_sessions", "ended_sessions"}
    finally:
        await client.aclose()


@pytest.mark.parametrize("answer_lost", [False, True], ids=["answered", "answer-lost"])
@pytest.mark.parametrize("decode_responses", [True, False], ids=["text", "bytes"])
async def test_mvp_344_an_enrollment_reaches_sessions_that_ended_half_way(su, redis_url, monkeypatch, decode_responses, answer_lost):
    """One session goes on, and of another only the access token does: its logout could not write the revocation. Both
    stop, also when the factor is committed and nobody hears of it."""
    client = aioredis.from_url(redis_url, decode_responses=decode_responses)

    async def down(*args, **kwargs):
        raise ConnectionError

    try:
        app, state = _app_on_postgres(
            token_blacklist=build_token_blacklist(client), session_manager=redis_sessions(client),
            failure_counter=RedisFailureCounter(client), rotation_store=RedisRefreshRotationStore(client))
        email, base = f"pat-{uuid4().hex[:8]}@example.com", "/api/v1/auth"
        user = await seed_user(state, email=email)
        service = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=build_token_blacklist(client))
        async with client_for(app) as c:
            live, half, own = [await login(c, email=email) for _ in range(3)]
            with monkeypatch.context() as outage:
                outage.setattr(state.token_blacklist, "revoke_session", down)
                assert (await c.post(f"{base}/logout", headers=bearer(half["access_token"]))).status_code == 503
            assert (await service.validate_access_token_async(half["access_token"])).success is True
            auth = bearer(own["access_token"])
            secret = (await c.post(f"{base}/mfa/enroll/start", headers=auth)).json()["secret"]
            if answer_lost:
                confirm = state.mfa_repository.confirm_factor

                async def commit_only(*args, **kwargs):
                    assert await confirm(*args, **kwargs)
                    raise ConnectionError

                monkeypatch.setattr(state.mfa_repository, "confirm_factor", commit_only)
            done = await c.post(f"{base}/mfa/enroll/confirm", headers=auth, json={"code": pyotp.TOTP(secret).now()})
            assert done.status_code == (503 if answer_lost else 200), done.text
            assert await _rows(su, user.user_id) == (1, 10)
            for tokens, works in ((live, False), (half, False), (own, True)):
                assert (await service.validate_access_token_async(tokens["access_token"])).success is works
                refreshed = await c.post(f"{base}/refresh", json={"refresh_token": tokens["refresh_token"]})
                assert refreshed.status_code == (200 if works else 401), refreshed.text
    finally:
        await client.aclose()
