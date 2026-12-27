"""tests/realinfra/identity-auth-mfa/test_ws08_f4_external_links_real_pg.py
WS-08.F4 on the migrated schema as solace_app: the operator's commands, run as in the user-service image, remove the links to Google
accounts in one transaction with the password and the second factor."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import pytest
from identity_testkit import (
    PASSWORD,
    EntityNotFoundError,
    GoogleIdentity,
    PostgresMFARepository,
    PostgresOAuthAccountRepository,
    PostgresUserRepository,
    RepositoryError,
    UserRole,
    client_for,
    enable_google_oauth,
    google_round_trip,
)
from test_mvp_344_lost_factor_real_pg import (  # noqa: F401 - the fixtures
    SERVICE,
    _command,
    _enrolled,
    _env,
    _is_waiting,
    _rows,
    _somebody,
    codec,
    stack,
    su,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
OAUTH = "/api/v1/auth/oauth/google"
UNUSABLE = "synthetic-unusable-hash"


async def _links(su, user_id) -> int:  # noqa: F811
    return await su.fetchval("SELECT count(*) FROM oauth_accounts WHERE user_id = $1", user_id)


async def _password(su, user_id) -> str:  # noqa: F811
    return await su.fetchval("SELECT password_hash FROM users WHERE id = $1", user_id)


async def _close(user_id, unusable: str | None = UNUSABLE):
    return await PostgresUserRepository().close_credentials(
        user_id, unusable, mfa_repository=PostgresMFARepository(), oauth_account_repository=PostgresOAuthAccountRepository())


async def _linked(su, insert_minimal_user, *subjects: str):  # noqa: F811
    user_id = await insert_minimal_user(su)
    for subject in subjects:
        await PostgresOAuthAccountRepository().link(user_id, "google", subject)
    return user_id


@pytest.mark.parametrize("unusable", [UNUSABLE, None])
async def test_ws08_f4_the_password_the_factor_and_the_links_of_this_account_end_together(su, insert_minimal_user, unusable):  # noqa: F811
    links = PostgresOAuthAccountRepository()
    user_id = await _linked(su, insert_minimal_user, f"g-{uuid4()}", f"g-{uuid4()}")
    other = await _linked(su, insert_minimal_user, f"g-{uuid4()}")
    await _enrolled(user_id)
    before = await _password(su, user_id)
    assert (await links.count_for_user(user_id), await links.count_for_user(other), await links.count_for_user(uuid4())) == (2, 1, 0)
    assert await _close(user_id, unusable) == {"identity_mfa": 1, "oauth_accounts": 2}
    assert await _password(su, user_id) == (unusable or before) and await _rows(su, user_id) == (0, 0)
    assert (await _links(su, user_id), await _links(su, other)) == (0, 1)
    assert await _close(user_id, unusable) == {"identity_mfa": 0, "oauth_accounts": 0} and await _close(uuid4(), unusable) is None


@pytest.mark.parametrize("table", ["user_mfa_factors", "oauth_accounts"])
async def test_ws08_f4_a_deletion_that_the_database_refuses_undoes_the_others(su, insert_minimal_user, table):  # noqa: F811
    user_id = await _linked(su, insert_minimal_user, f"g-{uuid4()}")
    await _enrolled(user_id)
    before = await _password(su, user_id)
    await su.execute(f"REVOKE DELETE ON {table} FROM solace_app")
    try:
        with pytest.raises(RepositoryError):
            await _close(user_id)
    finally:
        await su.execute(f"GRANT DELETE ON {table} TO solace_app")
    assert (await _password(su, user_id), await _rows(su, user_id), await _links(su, user_id)) == (before, (1, 10), 1)


@pytest.mark.parametrize("unusable", [UNUSABLE, None])
async def test_ws08_f4_a_link_on_its_way_is_waited_for_and_goes_too(su, insert_minimal_user, unusable):  # noqa: F811
    user_id = await insert_minimal_user(su)
    async with su.transaction():
        await su.execute("SELECT 1 FROM users WHERE id = $1 FOR SHARE", user_id)
        await su.execute("INSERT INTO oauth_accounts (id, user_id, provider, provider_user_id) VALUES ($1, $2, 'google', $3)",
                         uuid4(), user_id, f"g-{uuid4()}")
        close = asyncio.create_task(_close(user_id, unusable))
        assert await _is_waiting(close)
    assert (await asyncio.wait_for(close, 10))["oauth_accounts"] == 1 and await _links(su, user_id) == 0


async def test_ws08_f4_a_link_that_the_old_password_proved_comes_too_late(su, insert_minimal_user):  # noqa: F811
    user_id = await insert_minimal_user(su)
    before = await _password(su, user_id)
    assert await _close(user_id) is not None
    with pytest.raises(EntityNotFoundError):
        await PostgresOAuthAccountRepository().link(user_id, "google", f"g-{uuid4()}", password_hash=before)
    assert await _links(su, user_id) == 0


# --- The commands ---


async def _callback(c) -> dict[str, str]:
    return {name: value for name, [value] in parse_qs(urlsplit((await google_round_trip(c)).headers["location"]).query).items()}


async def _exchange(c, code: str):
    return await c.post(f"{OAUTH}/exchange", json={"code": code})


@pytest.mark.parametrize("role", [UserRole.CLINICIAN, UserRole.USER])
@pytest.mark.parametrize("command, reason", [
    ("reset_mfa", "lost_device"), ("reset_mfa", "compromised"), ("end_credentials", "restored")])
async def test_ws08_f4_after_the_command_the_google_account_of_somebody_else_opens_nothing(
    pg_migrated, redis_url, su, stack, role, command, reason,  # noqa: F811
):
    app, state = stack
    state.oauth_account_repository = links = PostgresOAuthAccountRepository()
    me, _tokens, _link = await _somebody(app, state, role)
    user_id, subject = me["user_id"], f"g-{uuid4()}"
    await links.link(user_id, "google", subject)
    enable_google_oauth(state, identity=GoogleIdentity(subject, me["email"], True))
    before = await su.fetchval("SELECT coalesce(max(chain_seq), 0) FROM audit_events")
    argv = ("--user-id", str(user_id), *(("--reason", reason) if command == "reset_mfa" else ()))
    run = (_command if command == "reset_mfa" else _batch)
    async with client_for(app) as c:
        held = (await _callback(c))["code"]
        assert "mfa_token" in (await _exchange(c, (await _callback(c))["code"])).json()

        code, _facts, err = await run(pg_migrated, redis_url, *argv)
        assert code == 0 and await _links(su, user_id) == 1, err[-500:]
        held_too = (await _callback(c))["code"]
        code, _facts, err = await run(pg_migrated, redis_url, *argv, "--confirm")
        assert code == 0 and subject not in err and me["email"] not in err, err[-500:]
        assert await _links(su, user_id) == 0 and await _rows(su, user_id) == (0, 0)

        for one in (held, held_too):  # the first code can have run out by now; neither opens anything
            assert (await _exchange(c, one)).status_code in (400, 401)
        answer = await _callback(c)
        assert answer["error"] == "account_link_required"
        if reason != "lost_device":  # the old password proves nothing any more
            r = await c.post(f"{OAUTH}/link", json={"link_code": answer["link_code"], "password": PASSWORD})
            assert r.status_code == 401 and await _links(su, user_id) == 0

    rows = [json.loads(row["details"]) for row in await su.fetch(
        "SELECT details::text AS details FROM audit_events WHERE chain_seq > $1 AND action = 'reset_mfa' ORDER BY chain_seq", before)]
    assert [row.get("stores") for row in rows] == ["oauth_accounts=1", "oauth_accounts=1"] and {row["reason_code"] for row in rows} == {reason}
    named = await su.fetchval("SELECT count(*) FROM audit_events WHERE chain_seq > $1 AND audit_events::text LIKE '%' || $2 || '%'",
                              before, subject)
    assert named == 0


async def _batch(pg_migrated, redis_url, *argv: str) -> tuple[int, dict[str, str], str]:
    """``end_credentials`` in the environment of ``_command``."""
    done = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-m", "scripts.end_credentials", *argv, "--operator", "ops.jane"], cwd=SERVICE,
        env=_env(pg_migrated, redis_url), capture_output=True, text=True, timeout=120)
    facts = dict(part.split("=", 1) for part in done.stdout.split())
    assert facts["google_links"] == "1", done.stderr[-800:]
    return done.returncode, facts, done.stderr
