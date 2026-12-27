"""tests/realinfra/identity-auth-mfa/test_mvp_344_lost_factor_real_pg.py
WS-08.F1 on the migrated schema as solace_app and on real Redis: new recovery codes replace the old ones all or none, and
the operator's command, run as in the user-service image, takes a factor off and ends every session."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import asyncpg
import pyotp
import pytest
import pytest_asyncio
import redis.asyncio as aioredis
from identity_testkit import (
    PASSWORD,
    SECRET,
    CodeProof,
    MFAService,
    PostgresAccountTokenRepository,
    PostgresErasureRequestRepository,
    PostgresMFARepository,
    PostgresPasswordResetTokenStore,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
    RedisFailureCounter,
    RedisRefreshRotationStore,
    UserRole,
    bearer,
    build_identity_app,
    client_for,
    hash_recovery_code,
    redis_sessions,
    seed_user,
)

from solace_common.request_context import acting_as_user, get_current_user_id
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_security.audit_runtime import AuditKeyring, verify_chain_on
from solace_security.auth import AuthSettings, JWTManager
from solace_security.middleware import build_token_blacklist
from solace_security.phi_codec import get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
REPO = Path(__file__).resolve().parents[3]
SERVICE = REPO / "services" / "user-service"  # from the repository root ``src`` would be the shared package
BASE = "/api/v1/auth"
AUDIT_KEY = "synthetic-audit-key-" * 2
A, B, C = "a" * 64, "b" * 64, "c" * 64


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


async def _enrolled(user_id) -> tuple[MFAService, str, list[str]]:
    """A confirmed factor whose last used code is that of a minute ago."""
    service = MFAService(PostgresMFARepository())
    _uri, secret = await service.begin_enrollment(user_id, "user@example.com")
    codes = await service.confirm_enrollment(user_id, pyotp.TOTP(secret).at(time.time() - 30))
    assert codes is not None
    return service, secret, codes


async def _stored(su, user_id) -> set[str]:
    return {row["code_hash"] for row in await su.fetch("SELECT code_hash FROM mfa_recovery_codes WHERE user_id = $1", user_id)}


async def _rows(su, user_id) -> tuple[int, int]:
    return await su.fetchval("SELECT count(*) FROM user_mfa_factors WHERE user_id = $1", user_id), len(await _stored(su, user_id))


async def _is_waiting(task: asyncio.Task) -> bool:
    done, _ = await asyncio.wait({task}, timeout=1.0)
    return not done


async def _finalize(user_id, publish=None) -> bool:
    async def _nothing(conn) -> None:
        return None

    return await PostgresErasureRequestRepository().finalize(
        user_id, request_id=uuid4(), reason="user_request", local_stores={}, expected_services=("memory-service",),
        publish=publish or _nothing, user_repository=PostgresUserRepository(), mfa_repository=PostgresMFARepository())


# --- New recovery codes ---


@pytest.mark.parametrize("with_app", [True, False])
async def test_mvp_344_new_codes_replace_the_old_ones_of_this_user_only(su, insert_minimal_user, with_app):
    user_id, other = await insert_minimal_user(su), await insert_minimal_user(su)
    service, secret, old = await _enrolled(user_id)
    _service, _secret, others = await _enrolled(other)
    code = pyotp.TOTP(secret).now() if with_app else old[2]
    with acting_as_user(other):  # whoever is in the request context
        codes = await service.renew_recovery_codes(user_id, code)
    assert get_current_user_id() is None and len(codes) == 10
    assert await _stored(su, user_id) == {hash_recovery_code(one) for one in codes}
    assert await _stored(su, other) == {hash_recovery_code(one) for one in others}
    assert await service.renew_recovery_codes(user_id, code) is None
    assert not await service.consume_recovery_code(user_id, old[3]) and await service.consume_recovery_code(user_id, codes[0])
    assert [await service.are_recovery_codes_current(user_id, these) for these in (codes, old)] == [True, False]


async def test_mvp_344_a_proof_that_is_not_good_replaces_nothing(su, insert_minimal_user):
    user_id, pending, repo = await insert_minimal_user(su), await insert_minimal_user(su), PostgresMFARepository()
    for one in (user_id, pending):
        assert await repo.upsert_pending_factor(one, "enc:v1:k1:one", "k1")
    assert await repo.confirm_factor(user_id, 5, [A], secret_ciphertext="enc:v1:k1:one")
    for proof in (CodeProof(), CodeProof(recovery_hash=B), CodeProof(step=5, secret_ciphertext="enc:v1:k1:one"),
                  CodeProof(step=6, secret_ciphertext="enc:v1:k1:other"), CodeProof(step=6)):
        assert not await repo.replace_recovery_codes(user_id, [C], proof)
    for nobody in (pending, uuid4()):
        assert not await repo.replace_recovery_codes(nobody, [C], CodeProof(step=6, secret_ciphertext="enc:v1:k1:one"))
    assert await _stored(su, user_id) == {A} and await _stored(su, pending) == set()
    assert (await repo.get_factor(user_id)).last_used_step == 5
    assert await repo.replace_recovery_codes(user_id, [C], CodeProof(step=6, secret_ciphertext="enc:v1:k1:one"))


async def test_mvp_344_a_replacement_that_fails_keeps_the_old_codes_and_the_one_that_was_typed(su, insert_minimal_user):
    """It can be the last recovery code of a user without a phone."""
    user_id = await insert_minimal_user(su)
    service, _secret, old = await _enrolled(user_id)
    await su.execute("REVOKE INSERT ON mfa_recovery_codes FROM solace_app")
    try:
        with pytest.raises(Exception, match="mfa_recovery_codes_replace"):
            await service.renew_recovery_codes(user_id, old[0])
    finally:
        await su.execute("GRANT INSERT ON mfa_recovery_codes TO solace_app")
    assert await _stored(su, user_id) == {hash_recovery_code(one) for one in old}
    assert len(await service.renew_recovery_codes(user_id, old[0])) == 10


async def test_mvp_344_parallel_replacements_leave_one_whole_set(su, insert_minimal_user):
    user_id = await insert_minimal_user(su)
    service, secret, old = await _enrolled(user_id)
    results = await asyncio.gather(*(service.renew_recovery_codes(user_id, code) for code in old[:5]))
    [codes] = [one for one in results if one is not None]  # the first one ended the codes of the others
    assert await _stored(su, user_id) == {hash_recovery_code(one) for one in codes}
    two_codes = [pyotp.TOTP(secret).now(), pyotp.TOTP(secret).at(time.time() + 30)]
    sets = [one for one in await asyncio.gather(*(service.renew_recovery_codes(user_id, code) for code in two_codes)) if one]
    current = [one for one in sets if await service.are_recovery_codes_current(user_id, one)]
    assert len(current) == 1 and await _stored(su, user_id) == {hash_recovery_code(one) for one in current[0]}


async def _held_up_replacement(su, repo, user_id) -> tuple[asyncio.Task, object]:
    """A replacement that stops at its first new code, with the old codes gone and the proof used."""
    blocker = su.transaction()
    await blocker.start()
    await su.execute("INSERT INTO mfa_recovery_codes (id, user_id, code_hash) VALUES ($1, $2, $3)", uuid4(), user_id, B)
    replace = asyncio.create_task(repo.replace_recovery_codes(user_id, [B, C], CodeProof(recovery_hash=A)))
    assert await _is_waiting(replace)
    return replace, blocker


async def test_mvp_344_a_code_of_the_app_waits_for_a_recovery_code_and_leaves_its_own_set_only(su, insert_minimal_user):
    """The two proofs share no row. Without a lock on the factor neither call would see the codes of the other: two sets."""
    user_id, repo = await insert_minimal_user(su), PostgresMFARepository()
    assert await repo.upsert_pending_factor(user_id, "enc:v1:k1:x", "k1")
    assert await repo.confirm_factor(user_id, 1, [A], secret_ciphertext="enc:v1:k1:x")
    first, blocker = await _held_up_replacement(su, repo, user_id)
    second = asyncio.create_task(repo.replace_recovery_codes(
        user_id, ["d" * 64], CodeProof(step=2, secret_ciphertext="enc:v1:k1:x")))
    assert await _is_waiting(second)
    await blocker.rollback()
    assert await asyncio.wait_for(first, 10) and await asyncio.wait_for(second, 10)
    assert await _stored(su, user_id) == {"d" * 64}


@pytest.mark.parametrize("end", ["reset", "account deletion"])
async def test_mvp_344_the_end_of_the_factor_waits_for_new_codes_on_their_way_and_takes_them_along(su, insert_minimal_user, end):
    """A deletion that did not wait would not see the new codes. They would stay, and each still opens a sign-in under way."""
    user_id, repo = await insert_minimal_user(su), PostgresMFARepository()
    assert await repo.upsert_pending_factor(user_id, "enc:v1:k1:x", "k1")
    assert await repo.confirm_factor(user_id, 1, [A], secret_ciphertext="enc:v1:k1:x")
    replace, blocker = await _held_up_replacement(su, repo, user_id)
    deletion = asyncio.create_task(repo.delete_for_user(user_id) if end == "reset" else _finalize(user_id))
    assert await _is_waiting(deletion)
    await blocker.rollback()
    assert await asyncio.wait_for(replace, 10) and await asyncio.wait_for(deletion, 10)
    assert await _rows(su, user_id) == (0, 0)


async def test_mvp_344_new_codes_during_the_account_deletion_wait_and_then_are_not_stored(su, insert_minimal_user):
    user_id, repo, late = await insert_minimal_user(su), PostgresMFARepository(), []
    assert await repo.upsert_pending_factor(user_id, "enc:v1:k1:x", "k1")
    assert await repo.confirm_factor(user_id, 1, [A], secret_ciphertext="enc:v1:k1:x")

    async def _publish(conn) -> None:  # the account is anonymised here, and not committed
        late.append(asyncio.create_task(repo.replace_recovery_codes(user_id, [B], CodeProof(recovery_hash=A))))
        assert await _is_waiting(late[0])

    assert await _finalize(user_id, _publish)
    assert await asyncio.wait_for(late[0], 10) is False and await _rows(su, user_id) == (0, 0)


# --- The operator's command ---


@pytest_asyncio.fixture(loop_scope="session")
async def stack(redis_url):
    """The identity routes on the stores of production, and another service that checks tokens."""
    client = aioredis.from_url(redis_url, decode_responses=True)
    factors, blacklist = PostgresMFARepository(), build_token_blacklist(client)
    app, state = build_identity_app(
        user_repository=PostgresUserRepository(), preferences_repository=PostgresUserPreferencesRepository(),
        mfa_repository=factors, mfa_service=MFAService(factors), token_blacklist=blacklist,
        session_manager=redis_sessions(client), failure_counter=RedisFailureCounter(client),
        rotation_store=RedisRefreshRotationStore(client), reset_store=PostgresPasswordResetTokenStore())
    state.user_service._user_repo = state.user_repository
    state.other_service = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=build_token_blacklist(client))
    try:
        yield app, state
    finally:
        await client.aclose()


def _env(pg_migrated, redis_url: str) -> dict[str, str]:
    parts = urlsplit(pg_migrated.dsn_app)
    env = {name: os.environ[name] for name in (
        "PATH", "ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT", "ENCRYPTION_KEY_ID", "USER_SERVICE_JWT_SECRET_KEY",
        "SECURITY_JWT_SECRET") if name in os.environ}
    env.update(PYTHONPATH=os.pathsep.join([str(SERVICE), str(REPO), str(REPO / "src")]), ENVIRONMENT="test",
               POSTGRES_HOST=parts.hostname, POSTGRES_PORT=str(parts.port), POSTGRES_USER=unquote(parts.username),
               POSTGRES_PASSWORD=unquote(parts.password), POSTGRES_DATABASE=parts.path.lstrip("/"),
               POSTGRES_SSL_MODE="disable", REDIS_URL=redis_url, AUDIT_HMAC_KEY=AUDIT_KEY, AUDIT_HMAC_RETIRED_KEYS_JSON="[]")
    return env


async def _command(pg_migrated, redis_url, *argv: str, **env: str) -> tuple[int, dict[str, str], str]:
    """Exit code, the facts on stdout, and stderr."""
    run = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-m", "scripts.reset_mfa", *argv, "--operator", "ops.jane"], cwd=SERVICE,
        env=_env(pg_migrated, redis_url) | env, capture_output=True, text=True, timeout=120)
    text = run.stdout + run.stderr
    assert "Traceback" not in text and AUDIT_KEY not in text and "@example.com" not in run.stdout, text[-800:]
    *logs, _last = run.stderr.splitlines()
    assert all(isinstance(json.loads(line), dict) for line in logs)  # the service's JSON chain
    return run.returncode, dict(line.split("=", 1) for line in run.stdout.splitlines()), run.stderr


async def _somebody(app, state, role) -> tuple[dict, dict, str]:
    """Somebody with a factor, in a session of now: the credentials, the tokens and the hash of an open reset link."""
    me = {"email": f"lost-{uuid4().hex[:8]}@example.com", "password": PASSWORD}
    user = await seed_user(state, email=me["email"], role=role)
    _service, secret, _codes = await _enrolled(user.user_id)
    async with client_for(app) as c:
        token = (await c.post(f"{BASE}/login", json=me)).json()["mfa_token"]
        signed_in = await c.post(f"{BASE}/mfa/verify", json={"mfa_token": token, "code": pyotp.TOTP(secret).now()})
    assert signed_in.status_code == 200, signed_in.text
    link = hashlib.sha256(uuid4().bytes).hexdigest()
    await state.password_reset_store.issue(user.user_id, link, datetime.now(UTC) + timedelta(minutes=30))
    return {**me, "user_id": user.user_id}, signed_in.json(), link


async def _goes_on(app, state, tokens) -> tuple[bool, bool]:
    """Whether another service still takes the access token, and this one the refresh token."""
    access = (await state.other_service.validate_access_token_async(tokens["access_token"])).success
    async with client_for(app) as c:
        refresh = await c.post(f"{BASE}/refresh", json={"refresh_token": tokens["refresh_token"]})
    if refresh.status_code == 200:
        tokens.update(refresh.json())
    return access, refresh.status_code == 200


@pytest.mark.parametrize("role", [UserRole.CLINICIAN, UserRole.USER])
async def test_mvp_344_the_command_takes_the_factor_off_and_ends_every_session(pg_migrated, redis_url, su, stack, role):
    app, state = stack
    me, tokens, link = await _somebody(app, state, role)
    uid = str(me["user_id"])
    before = await su.fetchval("SELECT coalesce(max(chain_seq), 0) FROM audit_events")
    code, facts, err = await _command(pg_migrated, redis_url, "--email", me["email"], "--reason", "lost_device")
    assert (code, facts["result"], facts["user_id"], facts["open_sessions"]) == (0, "dry_run", uid, "1"), err[-500:]
    assert await _rows(su, me["user_id"]) == (1, 10) and await _goes_on(app, state, tokens) == (True, True)
    assert await su.fetchval("SELECT count(*) FROM audit_events WHERE chain_seq > $1 AND action = 'reset_mfa'", before) == 0

    code, facts, err = await _command(pg_migrated, redis_url, "--user-id", uid, "--reason", "lost_device", "--confirm")
    assert (code, facts["result"], facts["second_factor"]) == (0, "reset", "yes"), err[-500:]
    assert me["email"] not in err
    assert await _rows(su, me["user_id"]) == (0, 0) and await _goes_on(app, state, tokens) == (False, False)
    assert await state.password_reset_store.redeem(link) is None

    async with client_for(app) as c:
        answer = (await c.post(f"{BASE}/login", json={"email": me["email"], "password": PASSWORD})).json()
        if role is UserRole.USER:
            assert set(answer) == {"access_token", "refresh_token", "token_type", "expires_in"}
        else:
            assert answer["mfa_enrollment_required"] is True
            enroll = bearer(answer["enrollment_token"])
            secret = (await c.post(f"{BASE}/mfa/enroll/start", headers=enroll)).json()["secret"]
            done = await c.post(f"{BASE}/mfa/enroll/confirm", headers=enroll, json={"code": pyotp.TOTP(secret).now()})
            assert done.status_code == 200 and len(done.json()["recovery_codes"]) == 10

    rows = [{**row, "details": json.loads(row["details"])} for row in await su.fetch(
        "SELECT chain_seq, event_type, writer_service, actor_type, actor_id, outcome, resource_id, subject_user_id::text"
        " AS subject, details::text AS details FROM audit_events WHERE chain_seq > $1 AND action = 'reset_mfa'"
        " ORDER BY chain_seq", before)]
    first, last = rows[0]["chain_seq"], rows[-1]["chain_seq"]
    who = {"event_type": "admin_action", "writer_service": "user-service", "actor_type": "system", "actor_id": "ops.jane",
           "resource_id": uid, "subject": uid}
    why = {"reason_code": "lost_device", "role": role.value}
    assert [{name: value for name, value in row.items() if name != "chain_seq"} for row in rows] == [
        {**who, "outcome": "partial", "details": why}, {**who, "outcome": "success", "details": {**why, "count": 1}}]
    checked = await verify_chain_on(
        ConnectionPoolManager._pools["default"], AuditKeyring.from_keys(AUDIT_KEY), start_seq=first, end_seq=last)
    assert (checked.ok, checked.checked) == (True, 2)


async def test_mvp_344_the_command_ends_the_sign_ins_and_the_set_password_link_from_before_it(pg_migrated, redis_url, su, stack):
    """Two logins of a new clinician gave two enrollment tokens, and one enrolled. Neither puts a factor on after the reset."""
    app, state = stack
    me = {"email": f"lost-{uuid4().hex[:8]}@example.com", "password": PASSWORD}
    user, links = await seed_user(state, email=me["email"], role=UserRole.CLINICIAN), PostgresAccountTokenRepository()
    link = await links.issue(user.user_id, "account_setup", timedelta(hours=72))
    async with client_for(app) as c:
        used, unused = [bearer((await c.post(f"{BASE}/login", json=me)).json()["enrollment_token"]) for _ in range(2)]
        secret = (await c.post(f"{BASE}/mfa/enroll/start", headers=used)).json()["secret"]
        done = await c.post(f"{BASE}/mfa/enroll/confirm", headers=used, json={"code": pyotp.TOTP(secret).now()})
        assert "access_token" in done.json(), done.text
        challenge = (await c.post(f"{BASE}/login", json=me)).json()["mfa_token"]

        code, facts, err = await _command(
            pg_migrated, redis_url, "--user-id", str(user.user_id), "--reason", "compromised", "--confirm")
        assert (code, facts["result"]) == (0, "reset"), err[-500:]
        for headers in (used, unused):
            r = await c.post(f"{BASE}/mfa/enroll/start", headers=headers)
            assert (r.status_code, r.json()["error"]["code"]) == (401, "MFA_TOKEN_INVALID")
        assert await links.complete_account_setup(
            link, "a" * 60, roles=[UserRole.CLINICIAN], user_repository=state.user_repository) is None

        # The command made the password unusable (WS-03.F7), so it is set again, as by a new mailed link.
        assert await state.user_repository.reset_password(user.user_id, state.password_service.hash_password(PASSWORD))
        fresh = bearer((await c.post(f"{BASE}/login", json=me)).json()["enrollment_token"])  # at once
        secret = (await c.post(f"{BASE}/mfa/enroll/start", headers=fresh)).json()["secret"]
        done = await c.post(f"{BASE}/mfa/enroll/confirm", headers=fresh, json={"code": pyotp.TOTP(secret).now()})
        assert "access_token" in done.json(), done.text
        r = await c.post(f"{BASE}/mfa/verify", json={"mfa_token": challenge, "recovery_code": done.json()["recovery_codes"][0]})
        assert (r.status_code, r.json()["error"]["code"]) == (401, "MFA_TOKEN_INVALID")

    client = aioredis.from_url(redis_url, decode_responses=True)
    try:
        ttls = [await client.ttl(key) async for key in client.scan_iter(f"*mfa_step_up:{user.user_id}:*", count=1000)]
    finally:
        await client.aclose()
    # None outlives the tokens that it refuses: -1 would be a key without an end, and -2 is one that ended just now.
    assert len(ttls) > 500 and -1 not in ttls and max(ttls) <= 601


@pytest.mark.parametrize("missing", ["audit table", "audit key", "redis"])
async def test_mvp_344_without_the_audit_row_or_the_session_store_the_factor_stays(pg_migrated, redis_url, su, stack, missing):
    app, state = stack
    me, tokens, link = await _somebody(app, state, UserRole.CLINICIAN)
    env = {"audit key": {"AUDIT_HMAC_KEY": ""}, "redis": {"REDIS_URL": "redis://:x@127.0.0.1:1/0"}}.get(missing, {})
    if missing == "audit table":
        await su.execute("REVOKE INSERT ON audit_events FROM solace_app")
    try:
        code, _facts, err = await _command(
            pg_migrated, redis_url, "--user-id", str(me["user_id"]), "--reason", "compromised", "--confirm", **env)
    finally:
        await su.execute("GRANT INSERT ON audit_events TO solace_app")
    assert code == 1 and err.splitlines()[-1].startswith("reset_mfa: ")
    assert await _rows(su, me["user_id"]) == (1, 10) and await _goes_on(app, state, tokens) == (True, True)
    assert await state.password_reset_store.redeem(link) == me["user_id"]


async def test_mvp_344_a_deletion_that_the_database_refuses_can_be_repeated(pg_migrated, redis_url, su, stack):
    app, state = stack
    me, tokens, _link = await _somebody(app, state, UserRole.CLINICIAN)
    argv = ("--user-id", str(me["user_id"]), "--reason", "lost_codes", "--confirm")
    await su.execute("REVOKE DELETE ON user_mfa_factors FROM solace_app")
    try:
        code, facts, err = await _command(pg_migrated, redis_url, *argv)
    finally:
        await su.execute("GRANT DELETE ON user_mfa_factors TO solace_app")
    assert (code, facts["result"]) == (1, "failed") and "could not be deleted" in err.splitlines()[-1]
    assert await _rows(su, me["user_id"]) == (1, 10) and await _goes_on(app, state, tokens) == (False, False)
    code, facts, _err = await _command(pg_migrated, redis_url, *argv)
    assert (code, facts["result"]) == (0, "reset") and await _rows(su, me["user_id"]) == (0, 0)
