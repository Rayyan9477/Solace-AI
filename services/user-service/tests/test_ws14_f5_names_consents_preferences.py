"""WS-14.F5: names of accounts, consents of any browser, and preferences that change at the same moment.

``tests/realinfra/accounts-roster-consent-erasure/test_ws14_f5_consent_order_and_preferences_pg.py`` holds the order of
the consents and the overlapping writes on Postgres.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fixtures import InMemoryUserPreferencesRepository, InMemoryUserRepository
from identity_testkit import (
    PASSWORD,
    SECRET,
    bearer,
    build_identity_app,
    client_for,
    enable_google_oauth,
    google_round_trip,
    install_audit_spy,
    login,
    seed_user,
)
from pydantic import ValidationError

import src.api_auth as api_auth
import src.domain.service as service_module
from solace_security import middleware
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from src.api import UpdateProfileRequest
from src.api import router as api_router
from src.api_auth import RegisterRequest
from src.domain.entities import User, UserPreferences
from src.domain.service import UserService
from src.domain.value_objects import AccountStatus, DisplayName
from src.infrastructure.oauth_google import GoogleIdentity

REGISTER, PROFILE, CONSENT = "/api/v1/auth/register", "/api/v1/users/me", "/api/v1/users/me/consent"
TEMPLATES = Path(__file__).resolve().parents[2] / "notification-service" / "src" / "domain" / "templates.py"
PHISHING = "there,\n\nYour account was suspended. Restore it: https://evil.example/login\n\nPS"


@pytest.fixture(autouse=True)
def _fresh_throttle():
    """The throttle counts for the whole process."""
    api_auth._reset_resend_throttle()
    yield
    api_auth._reset_resend_throttle()


@pytest.fixture(scope="module")
def templates() -> ModuleType:
    """The real templates of notification-service; that file imports nothing of its service."""
    spec = importlib.util.spec_from_file_location("ws14_f5_notification_templates", TEMPLATES)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


@pytest.fixture
def outbox(monkeypatch) -> list[dict]:
    """The bodies of the requests to notification-service."""
    real_client, sent = httpx.AsyncClient, []

    def _respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(202, json={})

    async def _headers(target: str, *, on_behalf_of=None) -> dict[str, str]:
        return {"Authorization": "Bearer svc-token"}

    monkeypatch.setattr(service_module.httpx, "AsyncClient",
                        lambda **kw: real_client(**{"transport": httpx.MockTransport(_respond), **kw}))
    monkeypatch.setattr(service_module, "service_auth_headers", _headers)
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    return sent


@pytest.fixture
def world(monkeypatch) -> SimpleNamespace:
    """The identity and the profile routes of the service."""
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(middleware, "_get_jwt_manager", lambda: manager)
    install_audit_spy(monkeypatch)
    app, state = build_identity_app()
    app.include_router(api_router, prefix="/api/v1")
    return SimpleNamespace(app=app, state=state)


def _mail(templates: ModuleType, body: dict) -> str:
    """Everything the reader of this mail sees."""
    mail = templates.TemplateRegistry().render_template(templates.TemplateType(body["template_type"]), body["variables"])
    return "\n".join((mail.subject, mail.body, mail.html_body or ""))


def _registration(email: str, name: str) -> dict:
    return {"email": email, "password": PASSWORD, "display_name": name}


# ------------------------------------------------------------------------------------------------ identity-1: the rule

REFUSED = {
    "phishing": PHISHING, "newline": "Ana\nBo", "return": "Ana\rBo", "tab": "Ana\tBo", "nul": "Ana\x00", "escape": "\x1b[31mAna",
    "next line": "Ana\x85Bo", "line separator": "Ana\u2028Bo", "paragraph separator": "Ana\u2029Bo",
    "right-to-left override": "Ana\u202eoB", "isolate": "Ana\u2066Bo",
    "scheme": "see https://evil.example", "other scheme": "app://open", "www": "www.evil.example", "WWW": "go WWW.Evil.Example",
    "host with a path": "Pay at evil.example/login", "tag": "<b>Ana", "bracket": "Ana>",
    "wide scheme": "https\uff1a\uff0f\uff0fevil", "wide bracket": "\uff1cb", "wide www": "\uff57\uff57\uff57.evil",
    "hidden in the scheme": "https:\u200b//evil", "hidden in www": "w\u00adww.evil", "joiner in www": "ww\u200dw.evil",
    "port": "evil.example:443", "port and path": "Account suspended, restore it at solace-help.example:443/login",
    "query": "evil.example?x", "fragment": "evil.example#x", "backslash": "evil.example\\login", "full stop at the end": "evil.example./x",
    "address with a path": "192.0.2.7/x", "ideographic full stop": "evil\u3002example/x", "backslash scheme": "https:\\\\evil",
    "host of another script": "evil.\u0440\u0444/x", "host with vowel signs": "\u092a\u0930\u0940\u0915\u094d\u0937\u093e.\u092d\u093e\u0930\u0924/x",
    "variation selector in the scheme": "https:\ufe0f//evil", "variation selector in the path": "evil.example\ufe0f/login",
    "supplementary selector": "evil.example\U000e0100/login", "grapheme joiner in www": "w\u034fww.evil",
    "struck bracket": "<\u0338b",
    "accent in www": "w\u0323ww.evil", "filler in www": "w\u3164ww.evil", "halfwidth filler": "evil.example\uffa0/x",
    "jamo filler": "evil.example\u115f/x", "jungseong filler": "evil.example\u1160/x", "unassigned invisible": "evil.example\U000e0fff/x",
    "blank": "   ", "invisible": "\u200b\u200d", "blank filler": "\u3164", "blank fillers": "\u115f\u1160 \uffa0",
    "blank braille": "\u2800", "only selectors": "\ufe0f\U000e0100", "only a grapheme joiner": "\u034f", "blank note": "\U0001d159",
}
ACCEPTED = [
    "Ana", "O'Brien", "O\u2019Brien", "Anne-Marie", "J. R. R. Tolkien", "J.R.Smith", "Dr. St.John", "john.smith", "Jos\u00e9 Mu\u00f1oz",
    "\u738b\u5c0f\u660e", "\u5c71\u7530 \u592a\u90ce", "\uae40\ubbfc\uc900", "\u0418\u0432\u0430\u043d \u041f\u0435\u0442\u0440\u043e\u0432", "\u0641\u0627\u0637\u0645\u0629",
    "\u0639\u0644\u06cc\u200c\u0631\u0636\u0627",  # Persian: the zero-width non-joiner is part of the spelling
    "\u0dc1\u0dca\u200d\u0dbb\u0dd3",  # Sinhala: so is the zero-width joiner
    "\u05d3\u05d5\u05d3\u200f", "\u0928\u0940\u0930\u091c", "\u0e2a\u0e21\u0e0a\u0e32\u0e22", "Zoe \U0001f469\u200d\U0001f4bb", "Ana / Bo", "x" * 100,
    "\u845b\U000e0100\u57ce", "Zoe \u2764\ufe0f",  # a variation selector picks the form of a Japanese character or an emoji
    "Jose\u0301", "\u2801\u281d\u2801\u2800\u2803\u2815", "Ana: Bo?", "Dr. Ana #1", "Ana 1:2",
]


@pytest.mark.parametrize("name", REFUSED.values(), ids=REFUSED.keys())
def test_ws14_f5_every_door_refuses_a_name_that_is_not_a_name(name) -> None:
    for build in (lambda: RegisterRequest(**_registration("a@example.com", name)),
                  lambda: UpdateProfileRequest(display_name=name), lambda: DisplayName(value=name)):
        with pytest.raises(ValidationError) as refused:
            build()
        [error] = refused.value.errors()
        assert name not in error["msg"] and "evil" not in error["msg"].lower()


@pytest.mark.parametrize("name", ACCEPTED)
def test_ws14_f5_names_of_every_script_are_accepted_as_they_are_written(name) -> None:
    assert RegisterRequest(**_registration("a@example.com", f" {name[:98]} ")).display_name == name[:98]
    assert UpdateProfileRequest(display_name=name).display_name == name
    assert DisplayName(value=name).value == name


async def test_ws14_f5_the_routes_refuse_such_a_name_and_store_and_send_nothing(world, outbox) -> None:
    await seed_user(world.state)
    async with client_for(world.app) as c:
        register = await c.post(REGISTER, json=_registration("stranger@example.com", PHISHING))
        headers = bearer((await login(c))["access_token"])
        profile = await c.put(PROFILE, json={"display_name": PHISHING}, headers=headers)
    assert (register.status_code, profile.status_code) == (422, 422)
    assert "evil.example" not in register.text + profile.text
    assert await world.state.user_repository.get_by_email("stranger@example.com") is None
    assert (await world.state.user_repository.get_by_email("alice@example.com")).display_name == "Test User"
    assert outbox == []


async def test_ws14_f5_an_account_with_such_a_name_can_still_sign_in_and_change_it(world) -> None:
    user = await seed_user(world.state)
    world.state.user_repository._users[user.user_id].display_name = PHISHING
    async with client_for(world.app) as c:
        headers = bearer((await login(c))["access_token"])
        assert (await c.put(PROFILE, json={"timezone": "Asia/Tokyo"}, headers=headers)).status_code == 200
        changed = await c.put(PROFILE, json={"display_name": " Alice "}, headers=headers)
    assert (changed.status_code, changed.json()["display_name"]) == (200, "Alice")


# ----------------------------------------------------------------------------------------------- identity-1: the mails


async def test_ws14_f5_a_mail_to_an_address_that_is_not_verified_holds_nothing_the_caller_typed(
        world, outbox, templates) -> None:
    """Also of a name that the rule accepts: whoever typed it need not own the mailbox."""
    typed = "Call 555 0100 now"
    async with client_for(world.app) as c:
        assert (await c.post(REGISTER, json=_registration("stranger@example.com", typed))).status_code == 202
        assert (await c.post("/api/v1/auth/resend-verification", json={"email": "stranger@example.com"})).status_code == 204
        assert (await c.post(REGISTER, json=_registration("stranger@example.com", typed))).status_code == 202
    assert [body["template_type"] for body in outbox] == ["email_verification", "email_verification", "account_exists"]
    for body in outbox:
        assert typed not in json.dumps(body)
        assert "555" not in _mail(templates, body) and "Hi there," in _mail(templates, body)


async def test_ws14_f5_a_stored_name_from_before_the_rule_is_never_a_greeting(world, outbox, templates) -> None:
    verified = await seed_user(world.state, email="old@example.com")
    pending = await seed_user(world.state, email="pending@example.com", status=AccountStatus.PENDING_VERIFICATION,
                              verified=False)
    for user in (verified, pending):
        world.state.user_repository._users[user.user_id].display_name = PHISHING
        stored = await world.state.user_repository.get_by_id(user.user_id)
        assert await world.state.user_service.send_account_exists_email(stored) is True
    await world.state.user_service.resend_verification_email(pending.user_id)
    assert len(outbox) == 3
    for body in outbox:
        assert "evil.example" not in json.dumps(body)
        assert "suspended" not in _mail(templates, body) and "Hi there," in _mail(templates, body)


@pytest.mark.parametrize("typed", ["Call 555 0100 now", "restore it at evil.example"], ids=["text", "bare host"])
async def test_ws14_f5_a_verified_address_does_not_make_the_name_its_owners(world, outbox, templates, typed) -> None:
    """One click on our own link proves who reads the mailbox, not who typed the name at registration."""
    async with client_for(world.app) as c:
        assert (await c.post(REGISTER, json=_registration("stranger@example.com", typed))).status_code == 202
        link = parse_qs(urlsplit(outbox[0]["variables"]["verification_link"]).query)
        verified = await c.post("/api/v1/auth/verify-email", json={"token": link["token"][0]})
        assert verified.status_code == 204
        assert (await world.state.user_repository.get_by_email("stranger@example.com")).email_verified is True
        assert (await c.post(REGISTER, json=_registration("stranger@example.com", typed))).status_code == 202
    assert [body["template_type"] for body in outbox] == ["email_verification", "account_exists"]
    for body in outbox:
        assert typed not in json.dumps(body)
        assert typed not in _mail(templates, body) and "Hi there," in _mail(templates, body)


async def test_ws14_f5_the_notice_to_a_verified_owner_carries_no_stored_name(world, outbox, templates) -> None:
    """Anyone can cause it, so it needs no name, whoever typed the stored one."""
    user = await seed_user(world.state)
    assert await world.state.user_service.send_account_exists_email(user) is True
    [body] = outbox
    assert body["template_type"] == "account_exists" and "Test User" not in json.dumps(body)
    assert "Hi there," in _mail(templates, body) and "Test User" not in _mail(templates, body)


# --------------------------------------------------------------------------------------- identity-5: the name from Google


@pytest.mark.parametrize(("name", "stored"), [
    ("Ok Name", "Ok Name"), ("  Ok Name ", "Ok Name"), ("x" * 100, "x" * 100), ("x" * 101, "x" * 100),
    ("x" * 99 + " yz", "x" * 99), (" ", "pat.doe"), ("", "pat.doe"), (None, "pat.doe"), ("\u200b", "pat.doe"),
    (PHISHING, "pat.doe"), ("www.evil.example", "pat.doe"),
], ids=["plain", "spaces around", "100", "101", "cut at a space", "one space", "empty", "none", "invisible", "phishing", "link"])
async def test_ws14_f5_any_google_name_makes_an_account(world, name, stored) -> None:
    enable_google_oauth(world.state, identity=GoogleIdentity(
        provider_user_id="synthetic-sub", email="Pat.Doe@example.com", email_verified=True, name=name))
    async with client_for(world.app) as c:
        callback = await google_round_trip(c)
    query = parse_qs(urlsplit(callback.headers["location"]).query)
    assert callback.status_code == 302 and "error" not in query and query["code"]
    assert (await world.state.user_repository.get_by_email("pat.doe@example.com")).display_name == stored


async def test_ws14_f5_a_google_address_whose_local_part_is_no_name_either_makes_an_account(world) -> None:
    enable_google_oauth(world.state, identity=GoogleIdentity(
        provider_user_id="synthetic-sub", email="www.pat@example.com", email_verified=True, name=None))
    async with client_for(world.app) as c:
        callback = await google_round_trip(c)
    assert "error" not in callback.headers["location"]
    assert (await world.state.user_repository.get_by_email("www.pat@example.com")).display_name == "Solace user"


# ------------------------------------------------------------------------------------------- identity-2: any user agent


@pytest.mark.parametrize("length", [500, 501, 8000])
async def test_ws14_f5_a_long_user_agent_refuses_neither_a_consent_nor_its_withdrawal(world, length) -> None:
    user, agent = await seed_user(world.state), ("Mozilla/5.0 (Synthetic) " + "SDK/1.0 " * 1000)[:length]
    async with client_for(world.app) as c:
        for granted in (True, False):
            headers = bearer((await login(c))["access_token"]) | {"User-Agent": agent}
            answer = await c.post(CONSENT, headers=headers, json={"consent_type": "terms_of_service", "granted": granted})
            assert (answer.status_code, answer.json().get("granted")) == (201, granted), answer.text
    records = await world.state.consent_repository.get_by_user_id(user.user_id)
    assert [(r.granted, r.user_agent) for r in records] == [(True, agent[:500]), (False, agent[:500])]


# ------------------------------------------------------------------------------- identity-4: overlapping preferences


class _BothReadFirst(InMemoryUserPreferencesRepository):
    """Every reader gets a row of its own, as from a database, and none goes on before the second has read."""

    def __init__(self) -> None:
        super().__init__()
        self._readers = asyncio.Barrier(2)

    async def get_by_user_id(self, user_id):
        stored = await super().get_by_user_id(user_id)
        stored = None if stored is None else stored.model_copy(deep=True)
        await self._readers.wait()
        return stored


@pytest.mark.parametrize("has_row", [True, False], ids=["stored", "first use"])
async def test_ws14_f5_two_changes_at_once_are_both_kept(has_row) -> None:
    users, prefs = InMemoryUserRepository(), _BothReadFirst()
    uid = (await users.save(User(email="p@example.com", password_hash="h", display_name="P"))).user_id
    if has_row:
        await prefs.save(UserPreferences(user_id=uid, data_sharing_research=True))
    svc = UserService(user_repository=users, preferences_repository=prefs)
    results = await asyncio.wait_for(asyncio.gather(
        svc.update_preferences(uid, data_sharing_improvement=False, data_sharing_research=False),
        svc.update_preferences(uid, theme="dark")), 5)
    assert [result.success for result in results] == [True, True]
    stored = prefs._preferences[uid]
    assert (stored.data_sharing_improvement, stored.data_sharing_research, stored.theme) == (False, False, "dark")
