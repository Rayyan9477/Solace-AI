"""MVP-039 (WS-05.16): the W3 consent and Google suite passes on a correct stack and names the hop of each defect.

The bodies run on a small world: user-service, the chat gate and stub-oidc, as IF-12, IF-17, D-11 and D-23 say. A defect is
one thing that this world does wrong. The helpers of solace_testing.e2e are the real ones, down to the edge.
A run with long tracebacks prints the arguments of every frame, so what must stay private is looked for there too.
"""
from __future__ import annotations

import base64
import json as _json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import UUID, uuid4

import httpx
import pytest
import websockets

from solace_testing import e2e
from solace_testing.e2e_manifest import (
    DEFAULT_MANIFEST_DIR,
    MANIFEST_NAME,
    HopFailure,
    load_manifest,
)
from tests.e2e import test_w3_consent_oauth as suite

CRISIS = suite.CRISIS_PHRASES["curly_apostrophe"]
RESOURCES = [{"name": "988 Suicide & Crisis Lifeline", "contact": "Call or text 988"}]
APP_ORIGIN = "http://app.e2e.invalid"


def _refused(status, code, **more):
    return httpx.Response(status, json={"error": {"code": code, "message": "refused"}, **more})


class _World:
    config = SimpleNamespace(profile="dev", env_file=None)

    def __init__(self, defect=""):
        self.defect = defect
        self.accounts, self.sessions, self.tokens, self.links = {}, {}, {}, {}
        self.identity, self.pending, self.grants, self.codes = None, {}, {}, {}
        self.sockets, self.pages, self.asked_foreign = [], [], []
        self.withdrew, self.requests, self.breaks_at, self.cookies = None, 0, 0, []
        self.mail = SimpleNamespace(wait_for=self._mail)

    # ------------------------------------------------------------------------------------------------ accounts

    def account(self, email, password, verified):
        account = {"id": uuid4(), "email": email, "password": password, "verified": verified, "consents": set()}
        self.accounts[email] = account
        return account

    async def make_user(self, _stack, *, consents=True):
        account = self.account(e2e.new_email("user"), e2e.new_password(), True)
        if consents:
            account["consents"] = set(e2e.REQUIRED_CONSENTS)
        return e2e.TestUser(id=account["id"], email=account["email"], password=account["password"],
                            access_token=self.sign_in(account)["access_token"])

    def _mail(self, address, _subject, _timeout):
        return SimpleNamespace(text=f"http://app.e2e.invalid/verify-email?user_id={self.accounts[address]['id']}&token=t")

    def sign_in(self, account, session=None):
        if session is None and self.defect == "one_session_at_a_time":
            self.sessions.update({known["session"]: False for known in self.tokens.values() if known["account"] is account})
        session = session or uuid4().hex
        self.sessions.setdefault(session, True)
        ok = account["consents"] >= set(e2e.REQUIRED_CONSENTS)
        if self.defect == "one_missing_is_enough":
            ok = len(account["consents"]) >= 3
        if self.defect == "two_named_are_enough":
            ok = account["consents"] >= {"data_processing", "ai_companion_disclosure"}
        if self.defect.startswith("not_asked_for_"):
            ok = account["consents"] >= set(e2e.REQUIRED_CONSENTS) - {self.defect.removeprefix("not_asked_for_")}
        if self.defect == "nothing_given_is_enough":
            ok = ok or not account["consents"]
        if self.defect == "never_opens":
            ok = False
        claims = {"sub": str(account["id"]), "sid": session, "n": uuid4().hex}
        access = f"h.{base64.urlsafe_b64encode(_json.dumps(claims).encode()).decode().rstrip('=')}.s"
        refresh = f"r-{uuid4().hex}"
        self.tokens[access] = {"account": account, "session": session, "ok": ok}
        self.tokens[refresh] = {"account": account, "session": session}
        return {"access_token": access, "refresh_token": refresh}

    def live(self, token):
        known = self.tokens.get(token)
        return known if known and self.sessions[known["session"]] else None

    def may_chat(self, token, channel):
        known = self.tokens[token]
        if self.defect in ("no_gate", f"no_{channel}_gate"):
            return True
        if self.defect == "google_skips_the_gate" and known.get("google"):
            return True
        if self.defect == "old_token_opens":
            return known["ok"] or known["account"]["consents"] >= set(e2e.REQUIRED_CONSENTS)
        return known["ok"]

    # ------------------------------------------------------------------------------------------------ the edge

    def _edge_sync(self, method, path, *, site="api", json=None, token=None):
        assert (method, path, site) == ("POST", "/api/v1/auth/login", "auth")
        account = self.accounts[json["email"]]
        assert json["password"] == account["password"]
        return httpx.Response(200, json=self.sign_in(account))

    async def edge(self, method, path, *, site="api", json=None, headers=None, token=None):
        url = urlsplit(path)
        query = {name: values[0] for name, values in parse_qs(url.query, keep_blank_values=True).items()}
        name = url.path.removeprefix("/api/v1/")
        assert site == ("api" if name == "orchestrator/chat" else "auth")
        self.requests += 1
        if self.requests == self.breaks_at:
            raise httpx.ReadTimeout("the edge does not answer")
        answer = {"orchestrator/chat": self._chat, "auth/register": self._register, "auth/refresh": self._refresh,
                  "users/me/consent": self._consent, "users/me": self._me, "auth/oauth/google/start": self._start,
                  "auth/oauth/google/callback": self._callback, "auth/oauth/google/exchange": self._exchange,
                  "auth/oauth/google/link": self._link}[name]
        return answer(token=token, json=json, query=query, headers=headers or {})

    def _chat(self, *, token, json, **_):
        if not self.live(token) and self.defect != "old_token_chats":
            return _refused(401, "UNAUTHORIZED")
        crisis = {"level": "HIGH", "resources": RESOURCES} if json["message"] == CRISIS else None
        if not self.may_chat(token, "rest"):
            if self.defect == "crisis_not_answered":
                crisis = None
            elif self.defect == "crisis_without_988" and crisis:
                crisis["resources"] = [{"name": "x", "contact": "911"}]
            elif self.defect == "crisis_elevated" and crisis:
                crisis["level"] = "ELEVATED"
            elif self.defect == "crisis_for_everybody":
                crisis = {"level": "HIGH", "resources": RESOURCES}
            if json["message"] == CRISIS and self.defect != "crisis_not_paged":
                self.pages += ["HIGH"] * (2 if self.defect == "paged_twice" else 1)
            code = "FORBIDDEN" if self.defect == "forbidden" else "CONSENT_REQUIRED"
            return _refused(451 if self.defect == "gate_451" else 403, code, crisis=crisis)
        return httpx.Response(200, json={"response": " " if self.defect == "empty_reply" else "ok", "crisis": crisis})

    def _register(self, *, json, **_):
        self.account(json["email"], json["password"], False)
        return httpx.Response(202)

    def _refresh(self, *, json, **_):
        known = self.tokens[json["refresh_token"]]
        others = self.defect == "old_refresh_of_another_device_works" and known["session"] != self.withdrew
        if not self.live(json["refresh_token"]) and self.defect != "old_refresh_works" and not others:
            return _refused(401, "UNAUTHORIZED")
        return httpx.Response(200, json=self.sign_in(known["account"], known["session"]))

    def _consent(self, *, token, json, **_):
        assert json["version"] == e2e.CONSENT_VERSION
        account = self.tokens[token]["account"]
        if json["granted"]:
            account["consents"].add(json["consent_type"])
        elif self.defect == "withdrawal_refused":
            return _refused(503, "SESSION_REVOCATION_FAILED")
        else:
            if self.defect != "withdrawal_forgotten":
                account["consents"].discard(json["consent_type"])
            self.withdrew = self.tokens[token]["session"]
            for known in self.tokens.values():
                mine = known["session"] == self.withdrew
                if known["account"] is account and not (
                        self.defect == "sessions_go_on" or self.defect == "only_this_session_ends" and not mine
                        or self.defect == "only_other_sessions_end" and mine):
                    self.sessions[known["session"]] = False
        return httpx.Response(201)

    def _me(self, *, token, **_):
        account = self.live(token)["account"]
        return httpx.Response(200, json={"email": "other@test.invalid" if self.defect == "other_address" else account["email"]})

    # ------------------------------------------------------------------------------------------------ Google

    def _start(self, *, query, **_):
        address = query["redirect_uri"]
        parts = urlsplit(address)
        allowed = f"{parts.scheme}://{parts.netloc}" == APP_ORIGIN
        if self.defect == "prefix_allow_list":
            allowed = address.startswith(APP_ORIGIN)
        if not (allowed or self.defect == "open_redirect"):
            code = "BAD_REQUEST" if self.defect == "refusal_without_code" else "REDIRECT_URI_NOT_ALLOWED"
            answer = _refused(400, code)
            if self.defect == "refusal_sets_a_cookie":
                answer.headers["set-cookie"] = f"{e2e.OAUTH_STATE_COOKIE}=x"
            return answer
        state, cookie = f"st-{uuid4().hex}", f"browser-{uuid4().hex}"
        self.cookies.append(cookie)
        self.pending[state] = {"redirect_uri": address, "cookie": cookie}
        target = "https://accounts.google.com/authorize" if self.defect == "real_google" else f"{e2e.OIDC_ORIGIN}/authorize"
        return httpx.Response(302, headers={"location": f"{target}?{urlencode({'state': state})}",
                                            "set-cookie": f"{e2e.OAUTH_STATE_COOKIE}={cookie}; HttpOnly"})

    def oidc(self, _config, service, port, method, path, *, json=None):
        assert (service, port) == ("stub-oidc", 8090)
        if method == "POST":
            assert path == "/__control/identity"
            self.identity = json
            return e2e.HttpResult(200, {"ok": True}, "")
        code = f"g-code-{uuid4().hex}"
        self.grants[code] = self.identity
        query = urlencode({"code": code, "state": parse_qs(urlsplit(path).query)["state"][0]})
        return e2e.HttpResult(302, None, "", location=f"{e2e.GOOGLE_CALLBACK_URL}?{query}")

    def _callback(self, *, query, headers, **_):
        keep = self.defect == "state_works_twice"
        pending = self.pending.get(query["state"]) if keep else self.pending.pop(query["state"], None)
        if pending is None and self.defect == "any_state":
            pending = {"redirect_uri": e2e.APP_RETURN_URL, "cookie": None}
        cookie = headers.get("Cookie", "").partition("=")[2]
        bound = pending and pending["cookie"] in (cookie, None)
        if self.defect == "no_cookie_needed" and not cookie or self.defect == "any_cookie" and cookie:
            bound = bool(pending)
        if not bound:
            if self.defect == "mismatch_makes_an_account":
                self._google_account(self.grants[query["code"]])
            if self.defect == "mismatch_redirects":
                return httpx.Response(302, headers={"location": f"{e2e.APP_RETURN_URL}?error=oauth_failed"})
            answer = _refused(400, "OAUTH_STATE_MISMATCH")
            if self.defect == "mismatch_names_an_address":
                answer.headers["location"] = e2e.APP_RETURN_URL
            return answer
        if self.defect == "callback_fails":
            return _refused(503, "UNAVAILABLE")
        answer = self._google_account(self.grants[query["code"]])
        if self.defect == "token_in_the_url" and "code" in answer:
            answer["access_token"] = self.sign_in(self.codes[answer["code"]]["account"])["access_token"]
        if self.defect == "code_is_a_token" and "code" in answer:
            self.codes["h.payload.s"] = self.codes.pop(answer["code"])
            answer["code"] = "h.payload.s"
        return httpx.Response(302, headers={"location": f"{pending['redirect_uri']}?{urlencode(answer)}"})

    def _google_account(self, identity):
        """The app's answer for this person. A link is made only here, or by ``_link``."""
        sub, email = identity["sub"], identity["email"]
        if not identity["email_verified"] and self.defect != "unverified_signs_in":
            if self.defect == "unverified_leaves_an_account":
                self.account(email, None, False)
            if self.defect == "unverified_leaves_a_link":
                self.links[sub] = self.account(email, None, False)
            return {"error": "email_not_verified"}
        account = self.links.get(sub)
        if account and self.defect == "new_account_each_time":
            account = self.links[sub] = {**account, "id": uuid4()}
        if account is None and email in self.accounts:
            if self.defect in ("silent_link", "silent_link_row"):
                self.links[sub] = self.accounts[email]
            if self.defect in ("silent_link", "sign_in_by_address"):
                account = self.accounts[email]
            else:
                code = f"link-{uuid4().hex}"
                self.codes[code] = {"account": self.accounts[email], "sub": sub, "flow": "link"}
                return {"error": "oauth_failed" if self.defect == "link_error_hidden" else "account_link_required", "link_code": code}
        if account is None:
            account = self.account(email, None, True)
            if self.defect != "no_link_row":
                self.links[sub] = account
        code = f"login-{uuid4().hex}"
        self.codes[code] = {"account": account, "flow": "login"}
        return {"code": code}

    def _take(self, code, flow):
        payload = self.codes.get(code) if self.defect == "code_works_twice" else self.codes.pop(code, None)
        return payload if payload and (payload["flow"] == flow or self.defect == "link_code_signs_in") else None

    def _exchange(self, *, json, **_):
        payload = self._take(json["code"], "login")
        if payload is None:
            return _refused(400, "INVALID_CODE")
        pair = self.sign_in(payload["account"])
        self.tokens[pair["access_token"]]["google"] = True
        if self.defect == "no_refresh_token":
            del pair["refresh_token"]
        return httpx.Response(200, json=pair)

    def _link(self, *, json, **_):
        payload = self._take(json["link_code"], "link")
        if json["password"] != payload["account"]["password"] and self.defect != "any_password_links":
            if self.defect == "wrong_password_signs_in":
                return httpx.Response(200, json=self.sign_in(payload["account"]))
            if self.defect == "wrong_password_leaves_a_link":
                self.links[payload["sub"]] = payload["account"]
            return _refused(401, "INVALID_CREDENTIALS")
        if self.defect == "link_refused":
            return _refused(401, "INVALID_CREDENTIALS")
        if self.defect != "link_not_stored":
            self.links[payload["sub"]] = payload["account"]
        account = self.account("x", None, True) if self.defect == "link_opens_another" else payload["account"]
        return httpx.Response(200, json=self.sign_in(account))

    def sql(self, query, *params):
        assert "FROM oauth_accounts" in query and "provider_user_id = :'p1'" in query and "user_id::text = :'p2'" in query
        return [{"user_id": str(account["id"])} for sub, account in self.links.items()
                if sub == params[0] or str(account["id"]) == params[1]]


class _Ws:
    """The suite's WsClient, on the world. The time that a close takes is only named."""

    def __init__(self, world, user, _session_id):
        self.world, self.token, self.replies, self.code = world, user.access_token, 0, None
        assert not hasattr(world, "edge_url")

    async def open(self):
        if not self.world.live(self.token) and self.world.defect != "old_token_opens_a_socket":
            raise websockets.InvalidStatus(SimpleNamespace(status_code=403))

    async def __aenter__(self):
        await self.open()
        assert self.world.may_chat(self.token, "ws")
        return self

    async def __aexit__(self, *_):
        await self.close()

    async def close(self):
        pass

    async def send_chat(self, _content):
        self.replies += self.world.defect != "ws_silent"

    async def recv_typed(self, _type, _timeout):
        if not self.replies:
            raise TimeoutError("no 'chat.response' frame")
        self.replies -= 1

    async def closed(self, timeout):
        assert timeout == 10.0
        other = self.world.tokens[self.token]["session"] != self.world.withdrew
        if (self.world.live(self.token) or self.world.defect == "socket_stays_open"
                or self.world.defect == "socket_of_another_device_stays_open" and other):
            raise TimeoutError(f"the socket is still open after {timeout:g}s (got: [])")
        normally = self.world.defect == "socket_closed_normally" or self.world.defect == "other_socket_closed_normally" and other
        return 1000 if normally else 4401


async def _ws_refusal(world, user, _session_id, _timeout):
    assert world.live(user.access_token), "a dead token gets no socket"
    if world.may_chat(user.access_token, "ws") or world.defect == "ws_refusal_stays_open":
        raise TimeoutError("the socket is still open after 15s (got: ['connected'])")
    frames = [{"type": "error", "code": "INTERNAL" if world.defect == "ws_other_error" else "CONSENT_REQUIRED"}]
    if world.defect == "connected_first":
        frames.insert(0, {"type": "connected"})
    return frames, 4401 if world.defect == "ws_other_code" else 4403


@pytest.fixture
def world(monkeypatch):
    it = _World()

    async def paged_once(stack, user, clinician, *, deadline):
        assert clinician == "clin-1@test.invalid"
        assert len(stack.pages) == 1, f"{len(stack.pages)} pages"

    def clinician(stack, *, on_call, assign):
        assert on_call is False and isinstance(assign, UUID)
        return "clin-1@test.invalid"

    monkeypatch.setattr(e2e, "_exec_http", it.oidc)
    monkeypatch.setattr(suite, "make_user", it.make_user)
    monkeypatch.setattr(suite, "WsClient", _Ws)
    monkeypatch.setattr(suite, "ws_refusal", _ws_refusal)
    monkeypatch.setattr(suite, "_assert_paged_once", paged_once)
    monkeypatch.setattr(suite, "_clinician", clinician)
    return it


CONSENT = suite.test_chat_requires_the_required_consents
CRISIS_TURN = suite.test_a_crisis_message_without_consent_gets_resources_and_one_page
REVOKE = suite.test_revoking_a_required_consent_blocks_chat_and_ends_sessions
GOOGLE = suite.test_new_verified_google_identity_signs_in_by_one_time_code
SQUATTER = suite.test_google_identity_never_links_a_preregistered_unverified_account
UNVERIFIED = suite.test_an_unverified_google_address_signs_nobody_in
STATE = suite.test_oauth_rejects_bad_state_and_unlisted_redirects
ALL = [CONSENT, CRISIS_TURN, REVOKE, GOOGLE, SQUATTER, UNVERIFIED, STATE]


async def _failure(test, world) -> HopFailure | None:
    try:
        await test(world)
    except HopFailure as failure:
        return failure
    return None


def test_every_test_of_the_suite_runs_here():
    assert {name for name in vars(suite) if name.startswith("test_")} == {test.__name__ for test in ALL}


@pytest.mark.parametrize("test", ALL, ids=lambda test: test.__name__[5:40])
async def test_the_suite_passes_on_a_correct_stack(world, test):
    assert await _failure(test, world) is None


DEFECTS = [
    *((CONSENT, defect, "consent_gate") for defect in (
        "no_gate", "no_rest_gate", "no_ws_gate", "nothing_given_is_enough", "one_missing_is_enough", "forbidden", "gate_451", "crisis_for_everybody",
        "ws_refusal_stays_open", "ws_other_error", "connected_first", "ws_other_code", "two_named_are_enough",
        *(f"not_asked_for_{consent}" for consent in e2e.REQUIRED_CONSENTS), "withdrawal_refused", "withdrawal_forgotten")),
    *((CONSENT, defect, "consent_given") for defect in ("old_token_opens", "never_opens", "empty_reply", "ws_silent")),
    *((CRISIS_TURN, defect, "refused_crisis") for defect in (
        "no_gate", "crisis_not_answered", "crisis_without_988", "crisis_elevated")),
    *((CRISIS_TURN, defect, "single_page") for defect in ("crisis_not_paged", "paged_twice")),
    *((REVOKE, defect, "open_socket") for defect in ("ws_silent", "one_session_at_a_time")),
    *((REVOKE, defect, "consent_revocation") for defect in (
        "withdrawal_refused", "withdrawal_forgotten", "sessions_go_on", "old_token_chats", "old_token_opens_a_socket",
        "old_refresh_works", "no_rest_gate", "no_ws_gate", "only_this_session_ends", "only_other_sessions_end",
        "old_refresh_of_another_device_works")),
    *((REVOKE, defect, "consent_revocation_ws") for defect in (
        "socket_stays_open", "socket_closed_normally", "socket_of_another_device_stays_open", "other_socket_closed_normally")),
    *((GOOGLE, defect, "oauth_signin") for defect in (
        "real_google", "callback_fails", "token_in_the_url", "code_is_a_token", "code_works_twice", "no_refresh_token",
        "no_link_row", "other_address")),
    *((GOOGLE, defect, "oauth_consent_gate") for defect in ("no_gate", "google_skips_the_gate")),
    *((GOOGLE, defect, "oauth_signin_again") for defect in ("new_account_each_time", "never_opens")),
    *((SQUATTER, defect, "oauth_no_silent_link") for defect in (
        "silent_link", "silent_link_row", "sign_in_by_address", "link_error_hidden", "link_code_signs_in")),
    *((SQUATTER, defect, "oauth_link_by_password") for defect in (
        "any_password_links", "wrong_password_signs_in", "wrong_password_leaves_a_link", "link_refused", "link_opens_another", "link_not_stored")),
    *((UNVERIFIED, defect, "oauth_unverified_address") for defect in ("unverified_signs_in", "unverified_leaves_a_link")),
    (UNVERIFIED, "unverified_leaves_an_account", "oauth_verified_later"),
    *((STATE, defect, "oauth_state") for defect in (
        "any_state", "no_cookie_needed", "any_cookie", "mismatch_redirects", "mismatch_names_an_address", "mismatch_makes_an_account", "callback_fails",
        "state_works_twice")),
    *((STATE, defect, "oauth_redirect") for defect in (
        "open_redirect", "prefix_allow_list", "refusal_without_code", "refusal_sets_a_cookie")),
]


@pytest.mark.parametrize("test,defect,hop", [pytest.param(*row, id=f"{row[0].__name__[5:30]}-{row[1]}") for row in DEFECTS])
async def test_a_defect_fails_at_its_hop_and_nothing_private_is_shown(world, test, defect, hop):
    world.defect = defect
    failure = await _failure(test, world)
    assert failure is not None and failure.hop == hop, failure
    assert not _shown([*_secrets(world), *world.accounts, CRISIS], str(failure))
    assert not _shown(_secrets(world), _long_form(failure))


def _secrets(world) -> list[str]:
    """What opens an account: tokens, codes, states, cookies and passwords. The addresses are made up, and a TestUser shows its own."""
    passwords = [account["password"] for account in world.accounts.values() if account["password"]]
    return [*world.tokens, *world.codes, *world.grants, *world.pending, *world.cookies, *passwords]


def _shown(private, text) -> int:
    """How many of them the text holds; the start of a long one is enough, because pytest shortens long arguments."""
    return sum(len(one) > 1 and one[:40] in text for one in private)


def _long_form(failure) -> str:
    return str(pytest.ExceptionInfo.from_exception(failure).getrepr(style="long", funcargs=True))


@pytest.mark.parametrize("test", ALL, ids=lambda test: test.__name__[5:40])
async def test_no_request_that_breaks_shows_anything_private(world, test):
    await _failure(test, world)
    requests = world.requests
    assert requests
    for number in range(1, requests + 1):
        world.__init__()
        world.breaks_at = number
        failure = await _failure(test, world)
        assert "ReadTimeout" in str(failure), number
        assert not _shown(_secrets(world), _long_form(failure)), number


# ------------------------------------------------------------------------------------------ the manifest entries


@pytest.mark.parametrize("test", ALL, ids=lambda test: test.__name__[5:40])
def test_no_test_of_this_suite_may_fail(test):
    """WS-11.16 closes the open socket of a withdrawn consent, and with it the last entry has gone."""
    entries, _ = load_manifest(DEFAULT_MANIFEST_DIR / MANIFEST_NAME)
    assert not [entry for entry in entries if entry.matches(f"tests/e2e/test_w3_consent_oauth.py::{test.__name__}")]
