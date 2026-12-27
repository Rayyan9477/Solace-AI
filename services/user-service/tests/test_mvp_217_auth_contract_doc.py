"""IF-17 contract document: every auth route the app serves is documented (starting with the 202 registration contract)."""
from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

import jwt
import pytest
from fastapi.routing import APIRoute
from identity_testkit import build_identity_app

from solace_security.rate_limit import AUTH_ROUTE_LIMITS, _ignores_bearer, classify_route
from src.infrastructure.jwt_service import JWTConfig, JWTService

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "docs" / "api" / "auth.md"
SRC = ROOT / "services" / "user-service" / "src"


def _routes() -> list[APIRoute]:
    app, _state = build_identity_app()
    return [r for r in app.routes if isinstance(r, APIRoute)
            and r.path.startswith(("/api/v1/auth", "/api/v1/users/me", "/.well-known"))]


def _section(method: str, path: str) -> str:
    """The text under the route's own heading, up to the next heading."""
    match = re.search(rf"^### `{method} {re.escape(path)}`$(.*?)(?=^#|\Z)", DOC.read_text(encoding="utf-8"), re.M | re.S)
    assert match, f"{method} {path} has no section"
    return match.group(1)


def test_every_auth_route_is_documented():
    paths = sorted({r.path for r in _routes()})
    text = DOC.read_text(encoding="utf-8")
    assert [p for p in paths if p not in text] == []
    assert "202" in text and '"status": "accepted"' in text


def test_every_auth_route_has_a_section_that_names_its_success_status():
    status = {"/api/v1/auth/oauth/google/start": 302}  # the route returns its redirect itself
    for route in _routes():
        [method] = route.methods
        assert f"`{status.get(route.path) or route.status_code or 200}`" in _section(method, route.path), route.path


@pytest.mark.parametrize("module", ["api_auth.py", "api_deps.py", "mfa.py", "password_reset.py"])
def test_every_error_code_of_the_identity_routes_is_documented(module):
    codes = set(re.findall(r'"code": "([A-Z_]+)"', (SRC / module).read_text(encoding="utf-8")))
    assert codes
    text = DOC.read_text(encoding="utf-8")
    assert sorted(code for code in codes if f"`{code}`" not in text) == []


@pytest.mark.parametrize("path, codes", [
    ("/api/v1/auth/register", ["VALIDATION_ERROR", "REGISTRATION_UNAVAILABLE"]),
    ("/api/v1/auth/login", ["INVALID_CREDENTIALS", "IDENTITY_BACKEND_UNAVAILABLE", "resend-verification"]),
    ("/api/v1/auth/refresh", ["SESSION_EXPIRED", "INVALID_TOKEN", "INVALID_TOKEN_TYPE", "ACCOUNT_UNAVAILABLE",
                              "REFRESH_REUSED", "IDENTITY_BACKEND_UNAVAILABLE", "30 seconds", "30 days"]),
    ("/api/v1/auth/login", ["Second factor"]),
    ("/api/v1/auth/mfa/verify", ["MFA_INVALID", "MFA_TOKEN_INVALID", "MFA_LOCKED", "IDENTITY_BACKEND_UNAVAILABLE"]),
    ("/api/v1/auth/mfa/enroll/start", ["MFA_ALREADY_ENROLLED", "REAUTH_REQUIRED", "MFA_TOKEN_INVALID", "300 seconds"]),
    ("/api/v1/auth/mfa/enroll/confirm", ["MFA_INVALID", "MFA_ALREADY_ENROLLED", "MFA_LOCKED", "shown this once",
                                           "other_sessions_ended"]),
    ("/api/v1/auth/mfa/recovery-codes", ["MFA_INVALID", "MFA_NOT_ENROLLED", "MFA_LOCKED", "RECOVERY_CODES_REPLACED",
                                         "ACCOUNT_UNAVAILABLE", "INVALID_TOKEN", "IDENTITY_BACKEND_UNAVAILABLE",
                                         "SESSION_REVOKED", "shown this once", "old ones"]),
    ("/api/v1/auth/reauth", ["MFA_CODE_REQUIRED", "MFA_INVALID", "MFA_NOT_ENROLLED"]),
    ("/api/v1/auth/password/forgot", ["3 an hour", "30 minutes", "/reset-password?token="]),
    ("/api/v1/auth/password/reset", ["INVALID_RESET_TOKEN", "VALIDATION_ERROR", "IDENTITY_BACKEND_UNAVAILABLE",
                                      "every device", "second factor"]),
    ("/api/v1/auth/verify-email", ["INVALID_VERIFICATION_TOKEN", "VERIFICATION_UNAVAILABLE"]),
    ("/api/v1/users/me/password", ["every device", "IDENTITY_BACKEND_UNAVAILABLE"]),
    ("/api/v1/users/me/password", ["INVALID_PASSWORD", "SESSION_REVOKED", "CHANGE_FAILED", "INVALID_TOKEN", "15 minutes",
                                   "reset link"]),
])
def test_the_codes_a_client_must_handle_are_in_the_section_of_their_route(path, codes):
    section = _section("POST", path)
    assert [code for code in codes if code not in section] == []


def test_the_page_says_what_an_enrollment_without_an_answer_leaves_behind():
    section = _section("POST", "/api/v1/auth/mfa/enroll/confirm")
    [outage] = [line for line in section.splitlines() if "`IDENTITY_BACKEND_UNAVAILABLE`" in line]
    assert [text for text in ("may be on", "`409`", "other session", "password change", "recovery codes") if text not in outage] == []


def test_the_page_names_the_way_out_of_an_enrollment_whose_codes_nobody_saw():
    section = _section("POST", "/api/v1/auth/mfa/enroll/confirm")
    [outage] = [line for line in section.splitlines() if "`IDENTITY_BACKEND_UNAVAILABLE`" in line]
    assert "/mfa/recovery-codes" in outage and "needs support" not in outage


RUNBOOK = ROOT / "docs" / "runbooks" / "clinician-onboarding.md"


def _runbook_section(heading: str) -> str:
    match = re.search(rf"^#+ {re.escape(heading)}$(.*?)(?=^#|\Z)", RUNBOOK.read_text(encoding="utf-8"), re.M | re.S)
    assert match, heading
    return " ".join(match.group(1).split())


@pytest.mark.parametrize("heading, texts", [
    ("A lost or expired link", ["/api/v1/auth/password/forgot"]),
    ("A lost second factor", ["python -m scripts.reset_mfa", "/app/docker/entrypoint.sh", "--confirm", "lost_device", "lost_codes",
                              "compromised", "already on file", "second person", "never", "on call",
                              "/api/v1/auth/mfa/recovery-codes"]),
])
def test_the_runbook_says_what_the_operator_does(heading, texts):
    section = _runbook_section(heading)
    assert [text for text in texts if text not in section] == []


def test_the_runbook_names_every_exit_code_and_result_of_the_reset():
    from scripts import reset_mfa

    source, section = Path(reset_mfa.__file__).read_text(encoding="utf-8"), _runbook_section("A lost second factor")
    results = {"dry_run", "reset", "sessions_ended", "nothing_to_do", "failed"}
    assert all(f'"{result}"' in source and f"`{result}`" in section for result in results)
    assert [code for code in "0123" if f"| {code} |" not in section] == []


def test_every_limited_route_names_its_limit():
    for route in _routes():
        name, _is_auth = classify_route(route.path)
        if name is not None:
            [method] = route.methods
            assert f"Limit: {AUTH_ROUTE_LIMITS[name]} a minute" in _section(method, route.path).replace("\n", " "), route.path


def test_the_mfa_routes_say_what_their_limit_counts_by():
    """One name of a limit is not one count: some routes are counted for each user, the others for each address."""
    seen = {}
    for route in _routes():
        if classify_route(route.path)[0] != "auth-mfa":
            continue
        limit = " ".join(_section("POST", route.path).replace("\n", " ").split("Limit: ")[1].split())
        seen[route.path.rsplit("/mfa/")[1]] = _ignores_bearer(route.path)
        assert "for each client address" in limit, route.path
        assert ("for each user" in limit) is not _ignores_bearer(route.path), route.path
        for other in ("verify", "recovery-codes"):
            assert other in limit or route.path.endswith(other), route.path
    assert seen == {"verify": True, "recovery-codes": True, "enroll/start": False, "enroll/confirm": False}


def test_the_page_says_that_the_fifth_wrong_code_ends_the_session():
    section = " ".join(_section("POST", "/api/v1/auth/mfa/recovery-codes").split())
    assert "the fifth within 15 minutes ends this session" in section


def test_the_runbook_does_not_let_the_operator_hang_up_after_a_reset_that_missed_its_last_row():
    section = _runbook_section("A lost second factor")
    row = section[section.index("| 1 |"):section.index("| 2 |")]
    assert [text for text in ("`reset`", "`sessions_ended`", "What the clinician does next") if text not in row] == []


def test_the_runbook_says_that_a_reset_ends_sign_ins_and_set_password_links():
    section = _runbook_section("A lost second factor")
    assert [text for text in ("set-password link", "sign-in that has begun") if text not in section] == []


def test_the_register_section_shows_the_answer_and_no_user_id():
    section = _section("POST", "/api/v1/auth/register")
    assert '"status": "accepted"' in section and "409" not in section and "201" not in section


def test_every_documented_error_code_of_register_and_login_can_occur():
    """A code that the service no longer sends must leave the page too."""
    sources = [SRC / "api_auth.py", SRC / "api_deps.py", ROOT / "src" / "solace_infrastructure" / "runtime" / "http.py"]
    text = "".join(path.read_text(encoding="utf-8") for path in sources)
    for path in ("/api/v1/auth/register", "/api/v1/auth/login"):
        documented = re.findall(r"^\| \d{3} \| `([A-Z_]+)` \|", _section("POST", path), re.M)
        assert documented and [code for code in documented if f'"{code}"' not in text] == [], path


def test_the_page_promises_no_more_than_the_service_does():
    register = _section("POST", "/api/v1/auth/register")
    assert "does not wait for any email" in register and "equally fast" not in register
    assert "not delivered" not in register and "xn--" not in register  # notification-service sends to such a domain
    callback = _section("GET", "/api/v1/auth/oauth/google/callback")
    [failed] = [line for line in callback.splitlines() if "`oauth_failed`" in line]
    assert "Start again" in failed and "do not retry" in failed


def test_the_claims_table_is_that_of_a_real_access_token():
    pair = JWTService(JWTConfig(secret_key="synthetic-" * 4)).generate_token_pair(
        user_id=uuid4(), email="a@example.com", role="user", session_id=uuid4(),
        cns={"ok": True, "version": "1.0"}, loc="en-US")  # as at every sign-in and refresh
    claims = jwt.decode(pair.access_token, options={"verify_signature": False})
    text = DOC.read_text(encoding="utf-8")
    table = text[text.index("## Token claims"):]
    documented = set(re.findall(r"^\| `([a-z_]+)` \|", table[: table.index("\n## ", 5)], re.M))
    assert documented == set(claims)
