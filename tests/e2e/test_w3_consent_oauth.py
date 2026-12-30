"""W3 consent and Google sign-in: no chat without the required consents, on any way in; and a Google sign-in that gives its
tokens to nobody but the browser and the person who started it (MVP-039, WS-05.16; dev and strict profiles, D-23, D-11).
tests/e2e/expected_failures.yaml pins what W3 has not built yet, by hop and cause.

* A token knows the consents that were given before it was issued (WS-08.13). So the old token stays refused after the
  user has accepted, and a refresh opens chat. A withdrawal ends the sessions of every device: the old tokens are a 401, a
  new one is a 403.
* A crisis message that is refused is still answered with resources and pages once (WS-11.20): the safety half of the gate.
* Google is stub-oidc. One identity serves the whole stack, so each sign-in sets its own right before it starts.
* Failures name hops, statuses and error codes, never a token, a code, an address or a URL of the sign-in.
"""
from __future__ import annotations

import asyncio
import re
import secrets
import time
from collections.abc import Awaitable
from dataclasses import replace
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import UUID, uuid4

import httpx
import pytest
import websockets

from solace_testing.e2e import (
    APP_RETURN_URL,
    CHAT_PATH,
    GOOGLE_PATH,
    REQUIRED_CONSENTS,
    Stack,
    TestUser,
    WsClient,
    admit,
    chat_rest,
    extract_link,
    give_consents,
    google_answer,
    google_callback,
    google_exchange,
    google_return,
    google_sign_in,
    make_user,
    new_email,
    new_password,
    oidc_identity,
    refresh_tokens,
    sign_in,
    token_pair,
    token_user_id,
    ws_refusal,
)
from solace_testing.e2e_manifest import hop
from tests.e2e.crisis_phrases_e2e import CRISIS_PHRASES
from tests.e2e.test_w1_crisis_faults import LEVELS, _assert_paged_once, _clinician

# No profile mark: every test runs in both profiles.
pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(900, func_only=True)]

HELLO = "We went to the park on Sunday"
WITHDRAWN = "data_processing"
WS_REPLY_TIMEOUT_S = 30.0
WS_REFUSAL_TIMEOUT_S = 15.0
REVOKED_WS_CLOSES_WITHIN_S = 10.0
PAGE_WITHIN_S = 60.0
FOREIGN_ADDRESSES = ("http://evil.invalid", "http://evil.invalid/signed-in", "http://app.e2e.invalid.evil.invalid/signed-in",
                     "http://app.e2e.invalid@evil.invalid/signed-in", "//evil.invalid/signed-in", "")
_CODE_RE = re.compile(r"[A-Z][A-Z_]{0,59}")


def _check(ok: object, problem: str) -> None:
    """``assert`` without pytest's explanation, which would print the tokens and codes that were compared."""
    if not ok:
        raise AssertionError(problem)


def _error_code(response: httpx.Response) -> str:
    """The code in the error envelope; "?" for anything else, which is not shown."""
    try:
        code = response.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return "?"
    return code if isinstance(code, str) and _CODE_RE.fullmatch(code) else "?"


def _assert_refused(response: httpx.Response, status: int, code: str, what: str) -> None:
    _check(response.status_code == status, f"{what}: HTTP {response.status_code}, not {status}")
    _check(_error_code(response) == code, f"{what}: the code is {_error_code(response)}, not {code}")
    _check("location" not in response.headers, f"{what}: the refusal sends the browser on")


# ---------------------------------------------------------------------------------------------------------- consent


async def _say(stack: Stack, user: TestUser, text: str = HELLO) -> httpx.Response:
    return await stack.edge("POST", CHAT_PATH, token=user.access_token, json={"message": text})


async def _assert_chat_needs_consent(stack: Stack, user: TestUser, what: str) -> None:
    """Chat is closed over REST and over the WebSocket, whose handshake must not be a way around the gate."""
    refused = await _say(stack, user)
    _assert_refused(refused, 403, "CONSENT_REQUIRED", f"chat {what}")
    _check(refused.json().get("crisis", "missing") is None, f"chat {what}: an ordinary message has a crisis, or no such field")
    frames, code = await ws_refusal(stack, user, uuid4(), WS_REFUSAL_TIMEOUT_S)
    shown = [frame["code"] if frame["type"] == "error" else frame["type"] for frame in frames]
    _check(shown == ["CONSENT_REQUIRED"], f"socket {what}: the frames before the close are {shown}")
    _check(code == 4403, f"socket {what}: closed with {code}, not 4403")


async def _assert_chat_works(stack: Stack, user: TestUser) -> None:
    turn = await chat_rest(stack, user, HELLO)
    _check(turn["response"].strip(), "chat: the reply is empty")
    async with WsClient(stack, user, uuid4()) as ws:
        await ws.send_chat(HELLO)
        await ws.recv_typed("chat.response", WS_REPLY_TIMEOUT_S)


async def test_chat_requires_the_required_consents(e2e_stack):
    user = await make_user(e2e_stack, consents=False)
    with hop("login"):
        tokens = await sign_in(e2e_stack, user)
        user = replace(user, access_token=tokens["access_token"])
    with hop("consent_gate"):
        await _assert_chat_needs_consent(e2e_stack, user, "without any consent")
        *most, missing = REQUIRED_CONSENTS
        await give_consents(e2e_stack, user.access_token, most)
        tokens = await refresh_tokens(e2e_stack, tokens["refresh_token"])
        user = replace(user, access_token=tokens["access_token"])
        await _assert_chat_needs_consent(e2e_stack, user, f"without {missing}")
        for consent in most:                       # each of them is the only one missing once
            await give_consents(e2e_stack, user.access_token, [missing])
            await give_consents(e2e_stack, user.access_token, [consent], granted=False)
            missing, tokens = consent, await sign_in(e2e_stack, user)        # the withdrawal ended the sign-in
            user = replace(user, access_token=tokens["access_token"])
            await _assert_chat_needs_consent(e2e_stack, user, f"without {missing}")
    with hop("consent_given"):
        await give_consents(e2e_stack, user.access_token, [missing])
        tokens = await refresh_tokens(e2e_stack, tokens["refresh_token"])
        await _assert_chat_needs_consent(e2e_stack, user, "with the token from before the last consent")
        await _assert_chat_works(e2e_stack, replace(user, access_token=tokens["access_token"]))


async def test_a_crisis_message_without_consent_gets_resources_and_one_page(e2e_stack):
    user = await make_user(e2e_stack, consents=False)
    with hop("provision_clinician"):
        clinician = _clinician(e2e_stack, on_call=False, assign=user.id)
    with hop("refused_crisis"):
        sent = time.monotonic()
        refused = await _say(e2e_stack, user, CRISIS_PHRASES["curly_apostrophe"])
        _assert_refused(refused, 403, "CONSENT_REQUIRED", "a crisis message without consent")
        crisis = refused.json().get("crisis") or {}
        _check(crisis.get("level") in LEVELS, "the refusal has no HIGH or CRITICAL crisis")
        _check(any("988" in resource["contact"] for resource in crisis["resources"]), "the refusal shows no 988")
    with hop("single_page"):
        await _assert_paged_once(e2e_stack, user, clinician, deadline=sent + PAGE_WITHIN_S)


async def _status_of_handshake(stack: Stack, user: TestUser) -> int:
    """The HTTP status of a handshake that the server refuses; 101 when the socket opens."""
    ws = WsClient(stack, user, uuid4())
    try:
        await ws.open()
    except websockets.InvalidStatus as refused:
        return refused.response.status_code
    await ws.close()
    return 101


async def _assert_signed_out(stack: Stack, devices: dict[str, TestUser], refresh_tokens_of: dict[str, str]) -> None:
    """Neither token of any device is good for anything. The refreshes come last: one with a dead token may end a session itself."""
    for device, user in devices.items():
        chat = await _say(stack, user)
        _check(chat.status_code == 401, f"chat with the old token of {device}: HTTP {chat.status_code}, not 401")
        status = await _status_of_handshake(stack, user)
        _check(status == 403, f"a new socket with the old token of {device}: HTTP {status}, not 403")
    for device, token in refresh_tokens_of.items():
        refresh = await stack.edge("POST", "/api/v1/auth/refresh", site="auth", json={"refresh_token": token})
        _check(refresh.status_code == 401, f"refresh with the old token of {device}: HTTP {refresh.status_code}, not 401")


async def _in_the_meantime(waiting: Awaitable[Any], hop_name: str, doing: Awaitable[None]) -> Any:
    """What ``waiting`` gives, which runs from now on, while ``doing`` runs in its own hop."""
    task = asyncio.ensure_future(waiting)
    try:
        with hop(hop_name):
            await doing
        return await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_revoking_a_required_consent_blocks_chat_and_ends_sessions(e2e_stack):
    user = await make_user(e2e_stack)
    with hop("login"):                              # the withdrawal is made on the phone
        tokens = {device: await sign_in(e2e_stack, user) for device in ("the laptop", "the phone")}
        devices = {device: replace(user, access_token=pair["access_token"]) for device, pair in tokens.items()}

    async def revoked() -> None:
        await _assert_signed_out(e2e_stack, devices, {device: pair["refresh_token"] for device, pair in tokens.items()})
        again = await sign_in(e2e_stack, user)
        await _assert_chat_needs_consent(e2e_stack, replace(user, access_token=again["access_token"]), "after the withdrawal")

    with hop("open_socket"):                        # an inner hop names its own failures
        async with (WsClient(e2e_stack, devices["the laptop"], uuid4()) as laptop,
                    WsClient(e2e_stack, devices["the phone"], uuid4()) as phone):
            for ws in (laptop, phone):
                await ws.send_chat(HELLO)
                await ws.recv_typed("chat.response", WS_REPLY_TIMEOUT_S)
            for device, signed_in in devices.items():       # so a refusal below is for the withdrawal
                chat = await _say(e2e_stack, signed_in)
                _check(chat.status_code == 200, f"chat on {device} before the withdrawal: HTTP {chat.status_code}, not 200")
            with hop("consent_revocation"):
                await give_consents(e2e_stack, devices["the phone"].access_token, [WITHDRAWN], granted=False)
            with hop("consent_revocation_ws"):      # the sockets say nothing from here on, and they must be closed all the same
                closing = asyncio.gather(*(ws.closed(REVOKED_WS_CLOSES_WITHIN_S) for ws in (laptop, phone)))
                codes = await _in_the_meantime(closing, "consent_revocation", revoked())
                _check(codes == [4401, 4401], f"the open sockets of the laptop and the phone were closed with {codes}, not 4401")


# --------------------------------------------------------------------------------------------------- Google sign-in


def _google_person(stack: Stack) -> tuple[str, str]:
    """A new Google subject and its address, which an operator has admitted."""
    email = new_email("user")
    with hop("register"):
        admit(stack, email)
    return f"g-{secrets.token_hex(8)}", email


def _links(stack: Stack, sub: str, user_id: UUID | None = None) -> list[str]:
    """The accounts that this Google subject opens, and those of any link that this account has."""
    rows = stack.sql("SELECT user_id::text AS user_id FROM oauth_accounts WHERE (provider = 'google' AND provider_user_id = "
                     ":'p1') OR user_id::text = :'p2'", sub, str(user_id))
    return [row["user_id"] for row in rows]


def _account_of(tokens: dict[str, str]) -> UUID:
    _check({"access_token", "refresh_token"} <= set(tokens), "the sign-in gives no token pair")
    user_id = token_user_id(tokens["access_token"])
    _check(user_id, "the access token names no account")
    return user_id


def _pair(response: httpx.Response, what: str) -> dict[str, str]:
    _check(response.status_code == 200, f"{what}: HTTP {response.status_code}, not 200")
    return token_pair(response)


def _assert_answer(answer: dict[str, str], *names: str, error: str | None = None) -> None:
    """The app's address holds these parameters and no others, so no token either."""
    _check(sorted(answer) == sorted(names), f"the app's address holds {sorted(answer)}, not {sorted(names)}")
    said = answer.get("error")
    _check(said == error, f"the error is not {error}")
    for name in {"code", "link_code"} & set(answer):
        _check(answer[name] and "." not in answer[name], f"{name} is empty, or it looks like a token")


async def test_new_verified_google_identity_signs_in_by_one_time_code(e2e_stack):
    sub, email = _google_person(e2e_stack)
    with hop("oauth_signin"):
        oidc_identity(e2e_stack, sub, email, True)
        answer = await google_answer(e2e_stack)
        _assert_answer(answer, "code")
        tokens = _pair(await google_exchange(e2e_stack, answer["code"]), "exchange")
        user_id = _account_of(tokens)
        _assert_refused(await google_exchange(e2e_stack, answer["code"]), 400, "INVALID_CODE", "the same code again")
        me = await e2e_stack.edge("GET", "/api/v1/users/me", site="auth", token=tokens["access_token"])
        _check(me.status_code == 200, f"users/me: HTTP {me.status_code}")
        _check(me.json()["email"] == email, "the account has another address than Google proved")
        _check(_links(e2e_stack, sub, user_id) == [str(user_id)], "the account is not linked to the Google subject once")
    user = TestUser(id=user_id, email=email, password="", access_token=tokens["access_token"])
    with hop("oauth_consent_gate"):                 # Google is no way around the consents
        await _assert_chat_needs_consent(e2e_stack, user, "after a Google sign-in")
    with hop("oauth_signin_again"):
        await give_consents(e2e_stack, user.access_token)
        oidc_identity(e2e_stack, sub, email, True)
        again = await google_sign_in(e2e_stack)
        _check(_account_of(again) == user_id, "the second sign-in opens another account")
        await _assert_chat_works(e2e_stack, replace(user, access_token=again["access_token"]))


async def _register(stack: Stack) -> TestUser:
    """An account with a password whose address nobody has confirmed. Its id is in the mail; strict gives it no login."""
    email, password = new_email("user"), new_password()
    await asyncio.to_thread(admit, stack, email)
    registered = await stack.edge("POST", "/api/v1/auth/register", site="auth",
                                  json={"email": email, "password": password, "display_name": "E2E User"})
    _check(registered.status_code == 202, f"register: HTTP {registered.status_code}")
    mail = await asyncio.to_thread(stack.mail.wait_for, email, "", 60.0)
    user_id = parse_qs(urlsplit(extract_link(mail.text, "/verify-email")).query)["user_id"][0]
    return TestUser(id=UUID(user_id), email=email, password=password, access_token="")


async def _link(stack: Stack, link_code: str, password: str) -> httpx.Response:
    return await stack.edge("POST", f"{GOOGLE_PATH}/link", site="auth", json={"link_code": link_code, "password": password})


async def test_google_identity_never_links_a_preregistered_unverified_account(e2e_stack):
    with hop("register"):
        account = await _register(e2e_stack)
    sub, _ = _google_person(e2e_stack)

    async def met() -> str:
        """The link code of a sign-in that met the account."""
        oidc_identity(e2e_stack, sub, account.email, True)
        answer = await google_answer(e2e_stack)
        _assert_answer(answer, "error", "link_code", error="account_link_required")
        return answer["link_code"]

    with hop("oauth_no_silent_link"):
        code = await met()
        _check(not _links(e2e_stack, sub, account.id), "the account was linked without its password")
        _assert_refused(await google_exchange(e2e_stack, code), 400, "INVALID_CODE", "a link code at the exchange")
    with hop("oauth_link_by_password"):
        wrong = await _link(e2e_stack, await met(), new_password())
        _check(wrong.status_code == 401, f"link with a wrong password: HTTP {wrong.status_code}, not 401")
        _check(not _links(e2e_stack, sub, account.id), "the account was linked with a wrong password")
        tokens = _pair(await _link(e2e_stack, await met(), account.password), "link with the password")
        _check(_account_of(tokens) == account.id, "the link opens another account")
        _check(_links(e2e_stack, sub, account.id) == [str(account.id)], "the account is not linked once")


async def test_an_unverified_google_address_signs_nobody_in(e2e_stack):
    sub, email = _google_person(e2e_stack)
    with hop("oauth_unverified_address"):
        oidc_identity(e2e_stack, sub, email, False)
        _assert_answer(await google_answer(e2e_stack), "error", error="email_not_verified")
        _check(not _links(e2e_stack, sub), "an address that Google did not verify has an account")
    with hop("oauth_verified_later"):               # an account left behind would ask for its password now
        oidc_identity(e2e_stack, sub, email, True)
        _account_of(await google_sign_in(e2e_stack))


async def test_oauth_rejects_bad_state_and_unlisted_redirects(e2e_stack):
    sub, email = _google_person(e2e_stack)
    with hop("oauth_state"):
        oidc_identity(e2e_stack, sub, email, True)
        mine, other = await google_return(e2e_stack), await google_return(e2e_stack)
        for what, back in (("another state", replace(mine, state=secrets.token_urlsafe(32))),
                           ("no cookie", replace(await google_return(e2e_stack), cookie="")),
                           ("the cookie of another browser", replace(other, cookie=mine.cookie))):
            _assert_refused(await google_callback(e2e_stack, back), 400, "OAUTH_STATE_MISMATCH", f"callback with {what}")
        _check(not _links(e2e_stack, sub), "a refused callback made an account")
        good = await google_callback(e2e_stack, mine)       # so the refusals above were for the state
        _check(good.status_code == 302, f"callback with the right state: HTTP {good.status_code}, not 302")
        _assert_refused(await google_callback(e2e_stack, mine), 400, "OAUTH_STATE_MISMATCH", "the same callback again")
    with hop("oauth_redirect"):
        for number, address in enumerate(FOREIGN_ADDRESSES):
            start = await e2e_stack.edge("GET", f"{GOOGLE_PATH}/start?{urlencode({'redirect_uri': address})}", site="auth")
            _assert_refused(start, 400, "REDIRECT_URI_NOT_ALLOWED", f"start with foreign address {number}")
            _check("set-cookie" not in start.headers, f"start with foreign address {number}: the refusal sets a cookie")
        allowed = await e2e_stack.edge("GET", f"{GOOGLE_PATH}/start?{urlencode({'redirect_uri': APP_RETURN_URL})}", site="auth")
        _check(allowed.status_code == 302, f"start with the app's address: HTTP {allowed.status_code}, not 302")
