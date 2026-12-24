"""IF-17 contract document: every auth route the app serves is documented (starting with the 202 registration contract)."""
from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

import jwt
import pytest
from fastapi.routing import APIRoute
from identity_testkit import build_identity_app

from solace_security.rate_limit import AUTH_ROUTE_LIMITS, classify_route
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


@pytest.mark.parametrize("module", ["api_auth.py", "api_deps.py"])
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
    ("/api/v1/auth/verify-email", ["INVALID_VERIFICATION_TOKEN", "VERIFICATION_UNAVAILABLE"]),
    ("/api/v1/users/me/password", ["every device", "IDENTITY_BACKEND_UNAVAILABLE"]),
])
def test_the_codes_a_client_must_handle_are_in_the_section_of_their_route(path, codes):
    section = _section("POST", path)
    assert [code for code in codes if code not in section] == []


def test_every_limited_route_names_its_limit():
    for route in _routes():
        name, _is_auth = classify_route(route.path)
        if name is not None:
            [method] = route.methods
            assert f"Limit: {AUTH_ROUTE_LIMITS[name]} a minute" in _section(method, route.path).replace("\n", " "), route.path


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
    assert "not delivered yet" in register  # international domains, until notification-service keeps the ASCII form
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
