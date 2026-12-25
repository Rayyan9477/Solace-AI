"""D-29: access tokens carry the user's profile locale as `loc` (default en-US), re-read at every issuance."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from identity_testkit import (
    PASSWORD,
    SECRET,
    RotationClock,
    bearer,
    build_identity_app,
    build_identity_state,
    claims,
    client_for,
    enable_google_oauth,
    google_round_trip,
    login,
    seed_user,
)
from structlog.testing import capture_logs

from solace_clinical import canonical_locale
from solace_security import auth as shared_auth
from solace_security import middleware
from src.api import router as api_router
from src.auth import InMemoryRefreshRotationStore, locale_claim_for
from src.domain.entities import normalize_locale
from src.infrastructure.oauth_google import GoogleIdentity

REFRESH = "/api/v1/auth/refresh"
DOC = Path(__file__).resolve().parents[3] / "docs" / "api" / "auth.md"


async def _set_locale(state, user, locale: str) -> None:
    stored = await state.user_repository.get_by_id(user.user_id)
    stored.update_profile(locale=locale)  # canonicalized by the entity (WS-08.7)
    await state.user_repository.overwrite(stored)


# --- Where the claim is ---


async def test_d29_loc_claim_is_the_profile_locale_at_login_and_refresh():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        assert claims(tokens["access_token"])["loc"] == "en-US"           # the profile default
        await _set_locale(state, user, "fr_fr")
        refreshed = (await c.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})).json()
        assert claims((await login(c))["access_token"])["loc"] == "fr-FR"
    assert claims(refreshed["access_token"])["loc"] == "fr-FR"
    assert "loc" not in claims(tokens["refresh_token"]) and "loc" not in claims(refreshed["refresh_token"])


async def test_d29_a_profile_change_through_the_route_shows_at_the_next_refresh(monkeypatch):
    # The audit row of the route reads the same token through the shared check (WS-13.F5).
    manager = shared_auth.JWTManager(
        shared_auth.AuthSettings(secret_key=SECRET), token_blacklist=shared_auth.InMemoryTokenBlacklist())
    monkeypatch.setattr(middleware, "_get_jwt_manager", lambda: manager)
    app, state = build_identity_app()
    app.include_router(api_router, prefix="/api/v1")
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        changed = await c.put("/api/v1/users/me", json={"locale": "pt_br"}, headers=bearer(tokens["access_token"]))
        assert changed.status_code == 200, changed.text
        refreshed = (await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})).json()
    assert claims(refreshed["access_token"])["loc"] == "pt-BR"


async def test_d29_loc_claim_is_read_again_when_a_refresh_is_repeated():
    clock = RotationClock()
    app, state = build_identity_app(rotation_store=InMemoryRefreshRotationStore(clock=clock))
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens, seen = await login(c), []
        for locale in ("en-GB", "de-DE"):
            await _set_locale(state, user, locale)
            answer = (await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})).json()
            seen.append(claims(answer["access_token"])["loc"])
            clock.now += 5  # within the grace
    assert seen == ["en-GB", "de-DE"]


async def test_d29_loc_claim_is_minted_on_google_sign_in():
    app, state = build_identity_app()
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id="g-l", email="l@example.com", email_verified=True))
    async with client_for(app) as c:
        code = parse_qs(urlsplit((await google_round_trip(c)).headers["location"]).query)["code"][0]
        tokens = (await c.post("/api/v1/auth/oauth/google/exchange", json={"code": code})).json()
    assert claims(tokens["access_token"])["loc"] == "en-US" and "loc" not in claims(tokens["refresh_token"])


async def test_d29_loc_claim_is_minted_when_a_google_account_is_linked():
    app, state = build_identity_app()
    await seed_user(state, locale="es-MX")
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id="g-l", email="alice@example.com", email_verified=True))
    async with client_for(app) as c:
        query = parse_qs(urlsplit((await google_round_trip(c)).headers["location"]).query)
        tokens = (await c.post("/api/v1/auth/oauth/google/link",
                               json={"link_code": query["link_code"][0], "password": PASSWORD})).json()
    assert claims(tokens["access_token"])["loc"] == "es-MX" and "loc" not in claims(tokens["refresh_token"])


async def test_d29_loc_claim_is_on_no_reauth_token():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        reauth = await c.post("/api/v1/auth/reauth", json={"password": PASSWORD}, headers=bearer(tokens["access_token"]))
    assert "loc" not in claims(reauth.json()["reauth_token"])


async def test_d29_loc_claim_is_read_by_the_validator_of_the_other_services():
    app, state = build_identity_app()
    await seed_user(state, locale="fil-PH")
    async with client_for(app) as c:
        tokens = await login(c)
    manager = shared_auth.JWTManager(shared_auth.AuthSettings(secret_key=SECRET), token_blacklist=state.token_blacklist)
    seen = manager.decode_token(tokens["access_token"], shared_auth.TokenType.ACCESS)
    assert seen.success and seen.payload.loc == "fil-PH"


async def test_d29_a_token_minted_without_a_locale_has_no_claim():
    """Consumers read a missing claim as en-US; an empty one would be something else."""
    state = build_identity_state()
    user = await seed_user(state)
    pair = state.jwt_service.generate_token_pair(user.user_id, user.email, user.role.value)
    assert "loc" not in claims(pair.access_token)


# --- Its value ---


class _Profile:
    user_id = "synthetic-id"

    def __init__(self, locale):
        self.locale = locale


@pytest.mark.parametrize("stored,claim", [("en-US", "en-US"), ("pt-BR", "pt-BR"), (None, "en-US"), ("", "en-US"),
                                          ("english", "und"), ("  ", "en-US"), ("en_gb", "en-GB"), ("en", "en"),
                                          ("en-US\n", "und"), (7, "und")])
def test_d29_locale_claim_for_never_fails_and_never_guesses_a_country(stored, claim):
    with capture_logs() as logs:
        assert locale_claim_for(_Profile(stored)) == claim
    assert all("english" not in str(entry) for entry in logs)
    assert [(e["event"], e["log_level"]) for e in logs] == (
        [("token_locale_claim_invalid", "warning")] if claim == "und" else [])


async def test_d29_a_profile_without_a_usable_locale_still_signs_in(monkeypatch):
    """The account's own rule refuses such a value today, so it is put in behind it."""
    app, state = build_identity_app()
    user = await seed_user(state)
    monkeypatch.setitem(state.user_repository._users[user.user_id].__dict__, "locale", "synthetic-marker")
    with capture_logs() as logs:
        async with client_for(app) as c:
            tokens = await login(c)
    assert claims(tokens["access_token"])["loc"] == "und"
    assert [e["log_level"] for e in logs if e["event"] == "token_locale_claim_invalid"] == ["warning"]
    assert "synthetic-marker" not in repr(logs)


# The four letters are not ASCII, but a case-insensitive [a-z] takes them for i, k and s (Ruling WS-12.2).
@pytest.mark.parametrize("raw", ["en-US", "en_us", "EN-us", "pt-BR", "en", "fil-PH", "english", "en-USA", "e1-US",
                                 "en--US", "", "en-US\n", "\u0130t", "\u0131t", "\u212aa", "en-\u017fa", "und"], ids=ascii)
def test_d29_profile_grammar_matches_the_clinical_resolver(raw):
    expected = canonical_locale(raw)
    if expected is None:
        with pytest.raises(ValueError):
            normalize_locale(raw)
    else:
        assert normalize_locale(raw) == expected


# --- The contract page ---


def test_d29_the_contract_page_documents_the_claim_and_asks_for_a_region():
    text = DOC.read_text(encoding="utf-8")
    [row] = [line for line in text.splitlines() if line.startswith("| `loc` |")]
    assert "access token only" in row.lower() and "`en-US`" in row and "`und`" in row and "crisis" in row
    assert "Always send a region" in text
