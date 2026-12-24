"""MVP-217: on Postgres the insert alone decides whether an address is known, so a fault of the store tells nothing."""
from __future__ import annotations

from uuid import uuid4

import pytest

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


def _service(us):
    repo, svc_mod = us.mod("infrastructure.postgres_repository"), us.mod("domain.service")
    return svc_mod.UserService(user_repository=repo.PostgresUserRepository(),
                               preferences_repository=repo.PostgresUserPreferencesRepository())


async def _register(svc, email: str) -> str:
    result = await svc.create_user(email=email, password_hash="argon2-synthetic", display_name="Pat",
                                   send_verification_email=False)
    return result.error_code or "ok"


async def test_mvp_217_a_database_that_refuses_writes_answers_alike_for_every_address(
        us, cpm_default, superuser_conn, seed_user) -> None:
    svc, known, new = _service(us), f"known-{uuid4().hex[:8]}@test.invalid", f"new-{uuid4().hex[:8]}@test.invalid"
    await seed_user(email=known, role="user", status="active", locale="en-US")
    await superuser_conn.execute("REVOKE INSERT ON users FROM solace_app")
    try:
        assert [await _register(svc, email) for email in (known, new)] == ["CREATE_FAILED"] * 2
    finally:
        await superuser_conn.execute("GRANT INSERT ON users TO solace_app")
    assert [await _register(svc, email) for email in (known, new)] == ["EMAIL_EXISTS", "ok"]


async def test_mvp_217_a_known_row_that_cannot_be_decrypted_is_still_a_known_address(
        us, cpm_default, superuser_conn, seed_user) -> None:
    svc, email = _service(us), f"unreadable-{uuid4().hex[:8]}@test.invalid"
    uid = await seed_user(email=email, role="user", status="active", locale="en-US")
    await superuser_conn.execute("UPDATE users SET email = 'enc:v1:gone-key:AAAA' WHERE id = $1", uid)
    assert await _register(svc, email) == "EMAIL_EXISTS"
