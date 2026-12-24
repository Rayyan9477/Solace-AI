"""MVP-039: the stub OIDC provider that stands in for Google on test stacks (infrastructure/test/stub-oidc)."""
import base64
import hashlib
import importlib.util
import json
import secrets
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import jwt
import pytest
from fastapi.testclient import TestClient

from solace_testing import e2e

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "infrastructure" / "test" / "stub-oidc" / "app.py"
ISSUER = "http://stub"
CLIENT = "e2e-client"
SECRET = secrets.token_urlsafe(16)   # made per run
CALLBACK = "http://cb/x"
IDENTITY = {"sub": "g-123", "email": "user-a@test.invalid", "email_verified": True}


def _load():
    spec = importlib.util.spec_from_file_location("stub_oidc_app", APP)   # the directory has a hyphen
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load()


@pytest.fixture
def client(mod):
    client = TestClient(mod.create_app(issuer=ISSUER, client_id=CLIENT, client_secret=SECRET))
    assert client.post("/__control/identity", json=IDENTITY).status_code == 200
    return client


def _authorize(client, **extra):
    params = {"client_id": CLIENT, "redirect_uri": CALLBACK, "state": "st", "nonce": "n1",
              "response_type": "code", "scope": "openid email", **extra}
    return client.get("/authorize", params={k: v for k, v in params.items() if v is not None}, follow_redirects=False)


def _code(client, **extra):
    response = _authorize(client, **extra)
    assert response.status_code == 302, response.text
    return parse_qs(urlsplit(response.headers["location"]).query)["code"][0]


def _exchange(client, code, **extra):
    form = {"grant_type": "authorization_code", "code": code, "client_id": CLIENT, "client_secret": SECRET,
            "redirect_uri": CALLBACK, **extra}
    return client.post("/token", data={k: v for k, v in form.items() if v is not None})


def _verify(token, jwks, *, audience, issuer):
    kid = jwt.get_unverified_header(token)["kid"]
    key = next(k for k in jwt.PyJWKSet.from_dict(jwks).keys if k.key_id == kid)
    return jwt.decode(token, key.key, algorithms=["RS256"], audience=audience, issuer=issuer,
                      options={"require": ["exp", "iat", "sub", "aud", "iss"]})


def _challenge(verifier):
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()


def test_mvp_039_id_token_verifies_against_jwks(client):
    location = _authorize(client).headers["location"]
    assert location.startswith(CALLBACK + "?") and parse_qs(urlsplit(location).query)["state"] == ["st"]
    response = _exchange(client, parse_qs(urlsplit(location).query)["code"][0])
    tok = response.json()
    assert (tok["token_type"], tok["expires_in"]) == ("Bearer", 3600) and tok["access_token"]
    assert response.headers["cache-control"] == "no-store"
    claims = _verify(tok["id_token"], client.get("/jwks").json(), audience=CLIENT, issuer=ISSUER)
    assert (claims["sub"], claims["email"], claims["email_verified"], claims["nonce"]) == (
        "g-123", "user-a@test.invalid", True, "n1")
    assert claims["exp"] - claims["iat"] == 3600


def test_mvp_039_kid_is_the_key_thumbprint_and_keys_are_per_start(mod, client):
    (jwk,) = client.get("/jwks").json()["keys"]
    canonical = json.dumps({"e": jwk["e"], "kty": "RSA", "n": jwk["n"]}, separators=(",", ":"), sort_keys=True)
    assert jwk["kid"] == base64.urlsafe_b64encode(hashlib.sha256(canonical.encode()).digest()).rstrip(b"=").decode()
    assert (jwk["kty"], jwk["alg"], jwk["use"]) == ("RSA", "RS256", "sig") and "d" not in jwk
    other = TestClient(mod.create_app(issuer=ISSUER, client_id=CLIENT, client_secret=SECRET))
    assert other.get("/jwks").json()["keys"][0]["kid"] != jwk["kid"]


def test_mvp_039_codes_are_single_use_and_secrets_checked(client):
    code = _code(client)
    wrong = _exchange(client, code, client_secret="not-" + SECRET)
    assert (wrong.status_code, wrong.json()) == (401, {"error": "invalid_client"})
    assert _exchange(client, code, client_secret=None).status_code == 401
    assert _exchange(client, code, client_id="someone-else").status_code == 401
    assert _exchange(client, code).status_code == 200          # a refused client does not use the code up
    again = _exchange(client, code)
    assert (again.status_code, again.json()) == (400, {"error": "invalid_grant"})
    assert _exchange(client, "never-issued").status_code == 400
    assert _exchange(client, _code(client), grant_type="refresh_token").status_code == 400


def test_mvp_039_a_code_expires_after_a_minute(mod, client, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: now[0])
    fresh, stale = _code(client), _code(client)
    now[0] += 59
    assert _exchange(client, fresh).status_code == 200
    now[0] += 2
    assert _exchange(client, stale).status_code == 400


def test_mvp_039_redirect_uri_must_match_the_authorize_call(client):
    assert _exchange(client, _code(client), redirect_uri="http://cb/other").status_code == 400
    assert _exchange(client, _code(client), redirect_uri=None).status_code == 400


def test_mvp_039_pkce_is_checked_when_the_client_sends_it(client):
    verifier = secrets.token_urlsafe(32)
    pkce = {"code_challenge": _challenge(verifier), "code_challenge_method": "S256"}
    assert _exchange(client, _code(client, **pkce), code_verifier=verifier).status_code == 200
    assert _exchange(client, _code(client, **pkce)).status_code == 400
    assert _exchange(client, _code(client, **pkce), code_verifier=verifier + "x").status_code == 400
    # the challenge itself is not a verifier (no 'plain' fallback), and plain is refused at /authorize
    assert _exchange(client, _code(client, **pkce), code_verifier=pkce["code_challenge"]).status_code == 400
    assert _authorize(client, code_challenge=verifier, code_challenge_method="plain").status_code == 400
    assert _authorize(client, code_challenge=verifier).status_code == 400
    assert _authorize(client, code_challenge_method="S256").status_code == 400
    # without PKCE the flow still works; a verifier for a code issued without a challenge is refused (downgrade)
    assert _exchange(client, _code(client)).status_code == 200
    assert _exchange(client, _code(client), code_verifier=verifier).status_code == 400


@pytest.mark.parametrize("change", [{"client_id": "someone-else"}, {"response_type": "token"},
                                    {"redirect_uri": None}, {"redirect_uri": "not-a-url"}])
def test_mvp_039_authorize_refuses_a_bad_request_without_redirecting(client, change):
    response = _authorize(client, **change)
    assert response.status_code == 400 and "location" not in response.headers


@pytest.mark.parametrize(("scope", "error"), [
    (None, "invalid_request"), ("", "invalid_request"), ("profile", "invalid_request"),
    ("email profile", "invalid_request"), ("openidemail", "invalid_scope"), ("openid,email", "invalid_scope"),
    ("openid emial", "invalid_scope"), ("openid email nonsense", "invalid_scope")])
def test_mvp_039_authorize_refuses_a_scope_that_cannot_sign_anyone_in(client, scope, error):
    response = _authorize(client, scope=scope)
    assert (response.status_code, response.json()) == (400, {"error": error}) and "location" not in response.headers


@pytest.mark.parametrize(("scope", "has_email"), [("openid", False), ("openid profile", False),
                                                  ("openid email", True), ("openid email profile", True)])
def test_mvp_039_the_email_claims_need_the_email_scope(client, scope, has_email):
    tok = _exchange(client, _code(client, scope=scope)).json()
    claims = _verify(tok["id_token"], client.get("/jwks").json(), audience=CLIENT, issuer=ISSUER)
    assert claims["sub"] == "g-123"
    assert ("email" in claims, "email_verified" in claims) == (has_email, has_email)


@pytest.mark.parametrize("uri", ["http://evil.invalid/steal", "https://cb/x", "http://cb:81/x", "http://cb/x/",
                                 "http://cb/X", "http://cb/x?a=1", "http://a@cb/x", "http://cb", "http://[", None])
def test_mvp_039_only_a_registered_redirect_uri_gets_a_code(mod, uri):
    client = TestClient(mod.create_app(issuer=ISSUER, client_id=CLIENT, client_secret=SECRET,
                                       redirect_uris=frozenset({CALLBACK, "http://cb/second"})))
    client.post("/__control/identity", json=IDENTITY)
    response = _authorize(client, redirect_uri=uri)
    assert (response.status_code, response.json()) == (400, {"error": "redirect_uri_mismatch"})
    assert "location" not in response.headers
    for registered in (CALLBACK, "http://cb/second"):
        assert _exchange(client, _code(client, redirect_uri=registered), redirect_uri=registered).status_code == 200


def test_mvp_039_authorize_keeps_the_redirect_query_and_nonce_is_optional(client):
    location = _authorize(client, redirect_uri="http://cb/x?keep=1", nonce=None).headers["location"]
    query = parse_qs(urlsplit(location).query)
    assert query["keep"] == ["1"] and query["state"] == ["st"]
    tok = _exchange(client, query["code"][0], redirect_uri="http://cb/x?keep=1").json()
    assert "nonce" not in _verify(tok["id_token"], client.get("/jwks").json(), audience=CLIENT, issuer=ISSUER)


def test_mvp_039_identity_is_fixed_when_the_code_is_issued_and_can_be_unverified(mod):
    client = TestClient(mod.create_app(issuer=ISSUER, client_id=CLIENT, client_secret=SECRET))
    assert _authorize(client).status_code == 400   # nobody is signed in at the provider yet
    # a string is not a boolean: "false" must never turn into a verified address
    assert client.post("/__control/identity", json={**IDENTITY, "email_verified": "false"}).status_code == 422
    client.post("/__control/identity", json={**IDENTITY, "email_verified": False})
    code = _code(client)
    client.post("/__control/identity", json={"sub": "g-9", "email": "user-b@test.invalid", "email_verified": True})
    claims = _verify(_exchange(client, code).json()["id_token"], client.get("/jwks").json(),
                     audience=CLIENT, issuer=ISSUER)
    assert (claims["sub"], claims["email_verified"]) == ("g-123", False)


def test_mvp_039_discovery_document_points_at_the_stub(client):
    doc = client.get("/.well-known/openid-configuration").json()
    assert (doc["issuer"], doc["authorization_endpoint"], doc["token_endpoint"], doc["jwks_uri"]) == (
        ISSUER, f"{ISSUER}/authorize", f"{ISSUER}/token", f"{ISSUER}/jwks")
    assert doc["id_token_signing_alg_values_supported"] == ["RS256"]
    assert doc["code_challenge_methods_supported"] == ["S256"]


STUB_ENV = {"STUB_OIDC_ISSUER": "http://stub-oidc:8090", "GOOGLE_OAUTH_CLIENT_ID": CLIENT,
            "GOOGLE_OAUTH_CLIENT_SECRET": SECRET, "STUB_OIDC_REDIRECT_URIS": CALLBACK + " http://cb/second"}


@pytest.mark.parametrize("missing", sorted(STUB_ENV))
def test_mvp_039_the_container_refuses_to_start_without_its_settings(mod, monkeypatch, missing):
    for name, value in STUB_ENV.items():
        monkeypatch.setenv(name, value)
    assert mod.create_app_from_env().title == "stub-oidc (TEST ONLY)"
    monkeypatch.setenv(missing, " ")
    with pytest.raises(RuntimeError, match=missing):
        mod.create_app_from_env()


def test_mvp_039_the_container_registers_the_redirect_uris_it_is_given(mod, monkeypatch):
    for name, value in STUB_ENV.items():
        monkeypatch.setenv(name, value)
    client = TestClient(mod.create_app_from_env())
    client.post("/__control/identity", json=IDENTITY)
    assert [_authorize(client, redirect_uri=uri).status_code
            for uri in (CALLBACK, "http://cb/second", "http://cb/other", STUB_ENV["STUB_OIDC_REDIRECT_URIS"])] == [
        302, 302, 400, 400]


# --------------------------------------------------------------------------------------------- the overlay

def _overlay():
    return e2e.load_compose_yaml((REPO / "docker-compose.test.yml").read_text(encoding="utf-8"))


def test_mvp_039_overlay_runs_the_stub_inside_the_stack_only():
    stub = _overlay()["services"]["stub-oidc"]
    assert stub["build"] == {"context": ".", "dockerfile": "infrastructure/test/stub-oidc/Dockerfile"}
    assert "ports" not in stub and stub["networks"] == ["backend"]
    # the client secret arrives as a file, from the same source user-service reads (IF-22)
    assert stub["configs"] == [{"source": "GOOGLE_OAUTH_CLIENT_SECRET",
                                "target": "/run/secrets/GOOGLE_OAUTH_CLIENT_SECRET"}]
    assert stub["environment"] == {
        "STUB_OIDC_ISSUER": "http://stub-oidc:8090", "GOOGLE_OAUTH_CLIENT_ID": CLIENT,
        "STUB_OIDC_REDIRECT_URIS": "http://auth.e2e.invalid/api/v1/auth/oauth/google/callback",
        "GOOGLE_OAUTH_CLIENT_SECRET_FILE": "/run/secrets/GOOGLE_OAUTH_CLIENT_SECRET"}


def test_mvp_039_overlay_points_user_service_at_the_stub():
    env = _overlay()["services"]["user-service"]["environment"]
    assert {k: v for k, v in env.items() if k.startswith(("GOOGLE_", "OAUTH_"))} == {
        "GOOGLE_OAUTH_ISSUER": "http://stub-oidc:8090",
        "GOOGLE_OAUTH_AUTHORIZE_URL": "http://stub-oidc:8090/authorize",
        "GOOGLE_OAUTH_TOKEN_URL": "http://stub-oidc:8090/token",
        "GOOGLE_OAUTH_JWKS_URL": "http://stub-oidc:8090/jwks",
        "GOOGLE_OAUTH_CLIENT_ID": CLIENT,
        "GOOGLE_OAUTH_REDIRECT_URI": "http://auth.e2e.invalid/api/v1/auth/oauth/google/callback",
        "OAUTH_ALLOWED_REDIRECT_ORIGINS": "http://app.e2e.invalid",
    }


def test_mvp_039_image_pins_the_same_bases_as_the_service_images():
    service = (REPO / "services" / "user-service" / "Dockerfile").read_text(encoding="utf-8")
    stub = APP.with_name("Dockerfile").read_text(encoding="utf-8")
    pins = [line for line in service.splitlines() if "@sha256:" in line]
    assert pins and set(pins) <= set(stub.splitlines())
    assert "uv pip sync --python /opt/venv/bin/python --require-hashes requirements.lock" in stub
    assert "USER appuser" in stub and '"--no-access-log"' in stub
    assert 'ENTRYPOINT ["/app/docker/entrypoint.sh"]' in stub
