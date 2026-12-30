"""MVP-217 / MVP-221: no email-exists oracle; the request model and the entity accept and reject the same input."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient
from identity_testkit import PASSWORD, build_identity_app, client_for, login, seed_user
from pydantic import ValidationError
from structlog.testing import capture_logs

import src.domain.service as service_module
from solace_clinical.resources import canonical_locale
from solace_testing import e2e
from src import api_auth
from src.domain import entities
from src.domain.entities import User
from src.domain.service import CreateUserResult
from src.domain.value_objects import AccountStatus

REGISTER, LOGIN = "/api/v1/auth/register", "/api/v1/auth/login"
ACCEPTED = {"status": "accepted"}


def _body(email: str, **extra) -> dict:
    return {"email": email, "password": PASSWORD, "display_name": "Synthetic", **extra}


@pytest.fixture(autouse=True)
def _fresh_throttle():
    """The throttle counts for the whole process."""
    api_auth._reset_resend_throttle()
    yield
    api_auth._reset_resend_throttle()


@pytest.fixture
def outbox(monkeypatch):
    """The requests to notification-service; ``answer`` is the status it gives, or the exception it raises."""
    real_client = httpx.AsyncClient
    box = SimpleNamespace(sent=[], answer=202)

    def _respond(request: httpx.Request) -> httpx.Response:
        box.sent.append(request)
        if isinstance(box.answer, Exception):
            raise box.answer
        return httpx.Response(box.answer, json={})

    async def _headers(target: str, *, on_behalf_of=None) -> dict[str, str]:
        assert target == "notification-service" and on_behalf_of is None
        return {"Authorization": "Bearer svc-token"}

    # ``client_for`` brings a transport of its own, to the app.
    monkeypatch.setattr(service_module.httpx, "AsyncClient",
                        lambda **kw: real_client(**{"transport": httpx.MockTransport(_respond), **kw}))
    monkeypatch.setattr(service_module, "service_auth_headers", _headers)
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test/")
    return box


def _mails(outbox) -> list[tuple[str, str]]:
    bodies = [json.loads(request.content) for request in outbox.sent]
    return [(body["template_type"], body["to_email"]) for body in bodies]


# ----------------------------------------------------------------------------------- one answer for every address


async def test_mvp_217_register_gives_the_same_202_for_new_and_existing_addresses():
    app, state = build_identity_app()
    notified: list[str] = []

    async def send_account_exists_email(user):
        notified.append(user.email)
        return True

    state.user_service.send_account_exists_email = send_account_exists_email
    async with client_for(app) as c:
        first = await c.post(REGISTER, json=_body("alice@example.com"))
        second = await c.post(REGISTER, json=_body("alice@example.com", display_name="Someone Else"))
    assert (first.status_code, second.status_code) == (202, 202)
    assert first.json() == second.json() == ACCEPTED
    assert notified == ["alice@example.com"]
    assert await state.user_repository.count() == 1


async def test_mvp_217_only_a_real_registration_is_counted(outbox):
    app, state = build_identity_app()
    async with client_for(app) as c:
        for _ in range(2):
            assert (await c.post(REGISTER, json=_body("alice@example.com"))).status_code == 202
    assert state.stats == {"registrations": 1}


async def test_mvp_217_two_signups_at_once_make_one_account_and_give_one_answer(outbox):
    app, state = build_identity_app()
    async with client_for(app) as c:
        answers = await asyncio.gather(*(c.post(REGISTER, json=_body("race@example.com")) for _ in range(2)))
    assert [(r.status_code, r.json()) for r in answers] == [(202, ACCEPTED)] * 2
    assert await state.user_repository.count() == 1
    assert sorted(kind for kind, _ in _mails(outbox)) == ["account_exists", "email_verification"]


@pytest.mark.parametrize("extra", [
    {"email": "a@example.c"}, {"email": "a@example.1a"}, {"email": "jos\u00e9@example.com"},
    {"display_name": "   "}, {"display_name": "\ud800"},
    {"timezone": ""}, {"timezone": "x" * 51}, {"timezone": "UTC\x00"}, {"timezone": "\ud800"},
    {"locale": "english"}, {"locale": ""}, {"locale": "en-US\n"}, {"locale": "\ud800"},
], ids=ascii)
async def test_mvp_217_input_that_cannot_be_stored_is_refused_before_the_account_is_looked_up(extra):
    """Refused only while the row is written, it would answer 202 for a known address and an error for a new one."""
    app, state = build_identity_app()
    if "email" not in extra:
        await seed_user(state, email="known@example.com")
    emails = [extra["email"]] if "email" in extra else ["known@example.com", "new@example.com"]
    async with client_for(app) as c:
        for email in emails:
            r = await c.post(REGISTER, content=json.dumps({**_body(email), **extra}),
                             headers={"content-type": "application/json"})
            assert (r.status_code, r.json()["error"]["code"]) == (422, "VALIDATION_ERROR"), (email, r.text)


async def test_mvp_217_the_service_too_refuses_a_bad_value_whether_or_not_the_address_is_known():
    _app, state = build_identity_app()
    await seed_user(state, email="known@example.com")
    codes = [(await state.user_service.create_user(email=email, password_hash="h", display_name="S", timezone="x" * 51)
              ).error_code for email in ("known@example.com", "new@example.com")]
    assert codes == ["CREATE_FAILED", "CREATE_FAILED"]


@pytest.mark.parametrize("failure", [
    CreateUserResult(error="Registration failed: secret-detail", error_code="CREATE_FAILED"), CreateUserResult(success=True),
], ids=["create-failed", "no-user"])
async def test_mvp_217_a_failed_creation_is_a_503_that_shows_and_logs_the_code_only(outbox, failure):
    app, state = build_identity_app()

    async def create_user(**_kwargs):
        return failure

    state.user_service.create_user = create_user
    with capture_logs() as logs:
        async with client_for(app) as c:
            r = await c.post(REGISTER, json=_body("carol@example.com"))
    assert (r.status_code, r.json()["error"]["code"]) == (503, "REGISTRATION_UNAVAILABLE")
    assert "secret-detail" not in r.text
    [line] = [entry for entry in logs if entry["event"] == "registration_unavailable"]
    assert line["error_code"] == (failure.error_code or "UNKNOWN_ERROR") and line["log_level"] == "error"
    assert "carol" not in repr(logs) and "secret-detail" not in repr(logs)
    assert outbox.sent == [] and state.stats == {}


@pytest.mark.parametrize("known", [False, True], ids=["new", "existing"])
async def test_mvp_217_a_store_that_cannot_write_answers_alike_for_every_address(outbox, known):
    """A read-only replica or a full disk: the reads still work, and must not decide the answer."""
    app, state = build_identity_app()
    if known:
        await seed_user(state, email="alice@example.com")

    async def read_only(*_args, **_kwargs):
        raise RuntimeError("cannot execute INSERT in a read-only transaction")

    state.user_repository.save_with_preferences = read_only
    async with client_for(app) as c:
        r = await c.post(REGISTER, json=_body("alice@example.com"))
    assert (r.status_code, r.json()["error"]["code"]) == (503, "REGISTRATION_UNAVAILABLE")
    assert outbox.sent == [] and state.stats == {}


@pytest.mark.parametrize("known", [False, True], ids=["new", "existing"])
async def test_mvp_217_an_account_that_cannot_be_read_answers_alike_for_every_address(outbox, known):
    """The row of a known address can fail to decrypt; the row of a new one cannot."""
    app, state = build_identity_app()
    if known:
        await seed_user(state, email="alice@example.com")

    async def unreadable(_email):
        raise RuntimeError("no key for alice@example.com")

    state.user_repository.get_by_email = unreadable
    with capture_logs() as logs:
        async with client_for(app) as c:
            r = await c.post(REGISTER, json=_body("alice@example.com"))
    assert (r.status_code, r.json()) == (202, ACCEPTED)
    assert "alice@example.com" not in repr(logs)


# ---------------------------------------------------------------------- a login after it does not tell either


@pytest.fixture(params=[("staging", None), ("production", None), ("development", "production")],
                ids=["staging", "production", "own-production"])
def strict(request, monkeypatch):
    bare, own = request.param
    monkeypatch.setenv("ENVIRONMENT", bare)
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://app.example.test")
    if own is None:
        monkeypatch.delenv("USER_SERVICE_ENV", raising=False)
    else:
        monkeypatch.setenv("USER_SERVICE_ENV", own)


def _seen(response: httpx.Response) -> tuple:
    """All of an answer that a caller can compare, without the ids that every request gets anew."""
    body = response.json()
    if "error" in body:
        body["error"].pop("request_id")
    headers = {name: value if name not in ("x-request-id", "x-correlation-id", "x-turn-id") else "an id"
               for name, value in response.headers.items()}
    return response.status_code, body, headers


async def test_mvp_217_register_and_then_login_with_the_same_password_does_not_tell_the_addresses_apart(strict, outbox):
    """Register stores the caller's password for a new address only, so a login would tell which case it was."""
    app, state = build_identity_app()
    theirs = "Someone-Elses-7"
    await seed_user(state, email="known@example.com", password=theirs)
    await seed_user(state, email="pending@example.com", password=theirs, status=AccountStatus.PENDING_VERIFICATION,
                    verified=False)
    answers = []
    async with client_for(app) as c:
        for email in ("new@example.com", "known@example.com", "pending@example.com"):
            registered = await c.post(REGISTER, json=_body(email))
            answers.append((_seen(registered), _seen(await c.post(LOGIN, json={"email": email, "password": PASSWORD}))))
        nobody = _seen(await c.post(LOGIN, json={"email": "nobody@example.com", "password": PASSWORD}))
    assert answers == [answers[0]] * 3
    (registered, _, _), refused = answers[0][0], answers[0][1]
    assert registered == 202 and refused == nobody
    assert (refused[0], refused[1]["error"]["code"]) == (401, "INVALID_CREDENTIALS")


async def test_mvp_217_only_the_right_password_of_an_unverified_account_sends_a_new_link(strict, outbox):
    """The answer no longer says what to do, so the mailbox does."""
    app, state = build_identity_app()
    pending = await seed_user(state, email="pending@example.com", status=AccountStatus.PENDING_VERIFICATION, verified=False)
    await seed_user(state, email="done@example.com")
    async with client_for(app) as c:
        for email, password in (("pending@example.com", "Wrong-Horse-1"), ("done@example.com", "Wrong-Horse-1"),
                                ("nobody@example.com", PASSWORD)):
            assert (await c.post(LOGIN, json={"email": email, "password": password})).status_code == 401
        assert outbox.sent == []
        assert (await c.post(LOGIN, json={"email": "Pending@example.com", "password": PASSWORD})).status_code == 401
        assert _mails(outbox) == [("email_verification", "pending@example.com")]
        link = parse_qs(urlsplit(json.loads(outbox.sent[0].content)["variables"]["verification_link"]).query)
        assert link["user_id"] == [str(pending.user_id)]
        assert (await c.post("/api/v1/auth/verify-email", json={"token": link["token"][0]})).status_code == 204
        assert (await login(c, email="pending@example.com"))["access_token"]


async def test_mvp_217_repeated_logins_and_resends_share_one_budget_of_links(strict, outbox):
    app, state = build_identity_app()
    await seed_user(state, email="pending@example.com", status=AccountStatus.PENDING_VERIFICATION, verified=False)
    right = {"email": "pending@example.com", "password": PASSWORD}
    async with client_for(app) as c:
        assert (await c.post("/api/v1/auth/resend-verification", json={"email": "pending@example.com"})).status_code == 204
        answers = [_seen(await c.post(LOGIN, json=right)) for _ in range(api_auth._RESEND_THROTTLE_MAX + 1)]
    assert answers == [answers[0]] * len(answers) and answers[0][0] == 401
    assert _mails(outbox) == [("email_verification", "pending@example.com")] * api_auth._RESEND_THROTTLE_MAX


async def test_mvp_217_a_new_link_that_cannot_be_sent_does_not_change_the_refused_login(strict, outbox):
    app, state = build_identity_app()
    await seed_user(state, email="pending@example.com", status=AccountStatus.PENDING_VERIFICATION, verified=False)

    async def _broken(_user_id):
        raise RuntimeError("no mail for pending@example.com")

    state.user_service.resend_verification_email = _broken
    with capture_logs() as logs:
        async with client_for(app) as c:
            answers = [_seen(await c.post(LOGIN, json={"email": "pending@example.com", "password": password}))
                       for password in (PASSWORD, "Wrong-Horse-1")]
    assert answers[0] == answers[1] and answers[0][0] == 401
    [line] = [entry for entry in logs if entry["event"] == "login_verification_email_failed"]
    assert line["error_type"] == "RuntimeError" and "pending@example.com" not in repr(logs)


# --------------------------------------------------------------------------------- the emails follow the response


async def _response_then_rest(app, body: dict, release: asyncio.Event, path: str = REGISTER) -> list[dict]:
    """POST ``body``, and check that the whole response is out while the mail still waits for ``release``."""
    sent: list[dict] = []
    complete = asyncio.Event()
    payload = json.dumps(body).encode()
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "path": path,
             "raw_path": path.encode(), "root_path": "", "scheme": "https", "query_string": b"",
             "headers": [(b"host", b"auth.example"), (b"content-type", b"application/json"),
                         (b"content-length", str(len(payload)).encode())],
             "client": ("127.0.0.1", 1), "server": ("auth.example", 443), "state": {}}

    async def receive() -> dict:
        return {"type": "http.request", "body": payload, "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            complete.set()

    request = asyncio.create_task(app(scope, receive, send))
    try:
        await asyncio.wait_for(complete.wait(), timeout=5)
        assert not request.done(), "the mail was not sent after the response"
    finally:
        release.set()
        await request
    return sent


@pytest.mark.parametrize("known", [False, True], ids=["new", "existing"])
async def test_mvp_217_the_response_does_not_wait_for_an_email(known):
    """A mail that only one of the two cases waits for tells them apart by the clock (R-2)."""
    app, state = build_identity_app()
    if known:
        await seed_user(state, email="alice@example.com")
    release, held = asyncio.Event(), []

    async def _held(name: str) -> bool:
        await release.wait()
        held.append(name)
        return True

    async def verification(**_kwargs):
        return await _held("verification")

    async def exists(_user):
        return await _held("exists")

    state.user_service._send_verification_email = verification
    state.user_service.send_account_exists_email = exists
    sent = await _response_then_rest(app, _body("alice@example.com"), release)
    assert sent[0]["status"] == 202 and json.loads(sent[1]["body"]) == ACCEPTED
    assert held == (["exists"] if known else ["verification"])


async def test_mvp_217_a_refused_login_does_not_wait_for_the_new_link(strict):
    """Only the right password of an unverified account sends one, so waiting for it would tell by the clock."""
    app, state = build_identity_app()
    await seed_user(state, email="alice@example.com", status=AccountStatus.PENDING_VERIFICATION, verified=False)
    release, held = asyncio.Event(), []

    async def resend(user_id):
        await release.wait()
        held.append(user_id)
        return "synthetic-token", None

    state.user_service.resend_verification_email = resend
    sent = await _response_then_rest(app, {"email": "alice@example.com", "password": PASSWORD}, release, LOGIN)
    assert sent[0]["status"] == 401 and json.loads(sent[1]["body"])["error"]["code"] == "INVALID_CREDENTIALS"
    assert len(held) == 1


async def test_mvp_217_a_new_account_gets_one_working_verification_link(outbox):
    app, state = build_identity_app()
    async with client_for(app) as c:
        assert (await c.post(REGISTER, json=_body("alice@example.com"))).status_code == 202
        assert _mails(outbox) == [("email_verification", "alice@example.com")]
        link = json.loads(outbox.sent[0].content)["variables"]["verification_link"]
        token = parse_qs(urlsplit(link).query)["token"][0]
        assert (await c.post("/api/v1/auth/verify-email", json={"token": token})).status_code == 204
    assert (await state.user_repository.get_by_email("alice@example.com")).email_verified is True


@pytest.mark.parametrize("step", ["_issue_verification_email", "send_verification_email"])
async def test_mvp_217_a_failed_verification_mail_does_not_change_the_answer(outbox, step):
    app, state = build_identity_app()

    async def _broken(*_args, **_kwargs):
        raise RuntimeError("smtp for alice@example.com refused")

    setattr(state.user_service, step, _broken)
    with capture_logs() as logs:
        async with client_for(app) as c:
            r = await c.post(REGISTER, json=_body("alice@example.com"))
    assert (r.status_code, r.json()) == (202, ACCEPTED)
    assert await state.user_repository.get_by_email("alice@example.com") is not None
    assert "RuntimeError" in [entry.get("error_type") for entry in logs]
    assert "alice@example.com" not in repr(logs)


@pytest.mark.parametrize("send", [True, False])
async def test_mvp_217_create_user_leaves_the_mail_to_its_caller_only_when_told_to(outbox, send):
    """Google sign-in and the tests of the service keep the default."""
    _app, state = build_identity_app()
    chosen = {} if send else {"send_verification_email": False}
    result = await state.user_service.create_user(email="o@example.com", password_hash="h", display_name="O", **chosen)
    assert result.success is True
    assert _mails(outbox) == ([("email_verification", "o@example.com")] if send else [])


# ------------------------------------------------------------------------------------- the notice to the owner


async def test_mvp_217_the_notice_goes_to_the_owner_and_carries_no_name(outbox):
    app, state = build_identity_app()
    await seed_user(state, email="alice@example.com")
    async with client_for(app) as c:
        r = await c.post(REGISTER, json=_body("ALICE@example.com", display_name="Someone Else"))
    assert (r.status_code, r.json()) == (202, ACCEPTED)
    [request] = outbox.sent
    assert request.url.path == "/api/v1/notifications/email" and request.headers["Authorization"] == "Bearer svc-token"
    body = json.loads(request.content)
    assert (body["to_email"], body["template_type"]) == ("alice@example.com", "account_exists")
    assert body["variables"] == {"display_name": "there", "login_link": "https://app.example.test/login"}


@pytest.mark.parametrize("answer", [503, httpx.ReadTimeout("slow alice@example.com"), RuntimeError("alice@example.com")],
                         ids=["refused", "timeout", "error"])
async def test_mvp_217_a_notice_that_cannot_be_sent_is_reported_and_not_raised(outbox, answer):
    _app, state = build_identity_app()
    user = await seed_user(state, email="alice@example.com")
    outbox.answer = answer
    with capture_logs() as logs:
        assert await state.user_service.send_account_exists_email(user) is False
    assert logs and "alice@example.com" not in repr(logs) and "Test User" not in repr(logs)


@pytest.mark.parametrize("missing", [False, True], ids=["raises", "absent"])
async def test_mvp_217_a_failing_notice_never_changes_the_answer(outbox, missing):
    app, state = build_identity_app()
    await seed_user(state, email="alice@example.com")

    async def _broken(_user):
        raise RuntimeError("no mail for alice@example.com")

    state.user_service.send_account_exists_email = None if missing else _broken
    with capture_logs() as logs:
        async with client_for(app) as c:
            r = await c.post(REGISTER, json=_body("alice@example.com"))
    assert (r.status_code, r.json()) == (202, ACCEPTED)
    [line] = [entry for entry in logs if entry["event"] == "account_exists_notice_failed"]
    assert line == {"event": "account_exists_notice_failed", "log_level": "warning",
                    "error_type": "TypeError" if missing else "RuntimeError"}
    assert "alice@example.com" not in repr(logs)


async def test_mvp_217_registering_a_known_address_again_and_again_is_no_mail_bomb(outbox):
    app, state = build_identity_app()
    await seed_user(state, email="alice@example.com")
    async with client_for(app) as c:
        answers = [await c.post(REGISTER, json=_body(email)) for email in ["alice@example.com", "Alice@Example.com"] * 4]
        assert {(r.status_code, r.text) for r in answers} == {(202, answers[0].text)}
        assert _mails(outbox) == [("account_exists", "alice@example.com")] * api_auth._RESEND_THROTTLE_MAX
        await seed_user(state, email="bob@example.com")
        await c.post(REGISTER, json=_body("bob@example.com"))
    assert _mails(outbox)[-1] == ("account_exists", "bob@example.com")


async def test_mvp_217_notices_leave_the_owner_their_verification_links(outbox):
    """Who registers three times in a hurry and then asks for a new link must get one: the notice carries none."""
    app, state = build_identity_app()
    await seed_user(state, email="alice@example.com", status=AccountStatus.PENDING_VERIFICATION, verified=False)
    async with client_for(app) as c:
        for _ in range(api_auth._RESEND_THROTTLE_MAX + 1):
            await c.post(REGISTER, json=_body("alice@example.com"))
        await c.post("/api/v1/auth/resend-verification", json={"email": "alice@example.com"})
    assert [kind for kind, _ in _mails(outbox)] == ["account_exists"] * 3 + ["email_verification"]


async def test_mvp_217_a_notice_that_was_not_accepted_is_reported_as_failed(outbox):
    app, state = build_identity_app()
    await seed_user(state, email="alice@example.com")
    outbox.answer = 503
    with capture_logs() as logs:
        async with client_for(app) as c:
            assert (await c.post(REGISTER, json=_body("alice@example.com"))).status_code == 202
    [line] = [entry for entry in logs if entry["event"] == "account_exists_notice_failed"]
    assert line == {"event": "account_exists_notice_failed", "log_level": "warning", "error_type": "NotAccepted"}


async def test_mvp_217_a_pending_account_is_told_as_well(outbox):
    """Whoever lost the first mail and registers again hears that the account exists."""
    app, state = build_identity_app()
    await seed_user(state, email="pending@example.com", status=AccountStatus.PENDING_VERIFICATION, verified=False)
    async with client_for(app) as c:
        assert (await c.post(REGISTER, json=_body("pending@example.com"))).status_code == 202
    assert _mails(outbox) == [("account_exists", "pending@example.com")]


# ---------------------------------------------------------------------------------------- addresses and locales


@pytest.mark.parametrize("email,stored", [("o'brien@example.com", "o'brien@example.com"),
                                          ("first&last@example.com", "first&last@example.com"),
                                          ("Mixed.Case@Example.COM", "mixed.case@example.com"),
                                          ("x@b\u00fccher.example", "x@xn--bcher-kva.example")])
async def test_mvp_221_addresses_the_request_model_accepts_can_register(email, stored):
    app, state = build_identity_app()
    async with client_for(app) as c:
        r = await c.post(REGISTER, json=_body(email))
    assert r.status_code == 202
    assert await state.user_repository.get_by_email(stored) is not None


@pytest.mark.parametrize("email", ["x@B\u00dcCHER.example", "x@xn--bcher-kva.example", "o'brien@Example.com"])
async def test_mvp_221_who_registered_can_log_in_and_ask_for_a_new_link_with_the_same_spelling(outbox, email):
    app, _state = build_identity_app()
    async with client_for(app) as c:
        assert (await c.post(REGISTER, json=_body(email))).status_code == 202
        assert (await login(c, email=email))["access_token"]
        assert (await c.post("/api/v1/auth/resend-verification", json={"email": email})).status_code == 204
    mails = _mails(outbox)
    assert len(mails) == 2 and mails[0] == mails[1]


async def test_mvp_221_an_account_at_a_reserved_domain_can_still_log_in():
    """Provisioned test clinicians have one; the request rule refuses it for registration only."""
    app, state = build_identity_app()
    await seed_user(state, email="clin-1@test.invalid")
    async with client_for(app) as c:
        assert (await login(c, email="Clin-1@test.invalid"))["access_token"]
        assert (await c.post(REGISTER, json=_body("clin-1@test.invalid"))).status_code == 422


@pytest.mark.parametrize("locale,stored", [("en", "en"), ("en_US", "en-US"), ("en-us", "en-US"), ("pt-BR", "pt-BR"),
                                           ("FIL_ph", "fil-PH")])
async def test_mvp_221_locales_are_normalized_not_rejected(locale, stored):
    app, state = build_identity_app()
    async with client_for(app) as c:
        r = await c.post(REGISTER, json=_body("loc@example.com", locale=locale))
    assert r.status_code == 202
    assert (await state.user_repository.get_by_email("loc@example.com")).locale == stored


@pytest.mark.parametrize("email", ["not-an-email", "jos\u00e9@example.com"])
async def test_mvp_221_invalid_input_is_a_422_without_internal_detail(email):
    app, _state = build_identity_app()
    async with client_for(app) as c:
        r = await c.post(REGISTER, json=_body(email))
    assert r.status_code == 422 and r.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "validation error for User" not in r.text and "Failed to create user" not in r.text


# Every character RFC 5322 allows without quotes, and the shapes of domain that email_validator lets through.
_ADDRESSES = [f"a{c}b@example.com" for c in "!#$%&'*+/=?^_`{|}~-."] + [
    "a@example.c", "a@example.1a", "a@1.example", "a@a-b.example", "x@\u043f\u0440\u0438\u043c\u0435\u0440.\u0440\u0444",
    "a@EXAMPLE\u3002com", "A" * 64 + "@example.com", "a@" + ".".join(["b" * 60] * 4) + ".example",
    "a@example", "a b@example.com", "a,b@example.com", "<a@example.com>", '"a b"@example.com', "a@[192.0.2.1]",
    "a@example.com\n", "a@example.com ", " a@example.com", "a..b@example.com", ".a@example.com", "a@-b.example",
    "a@b_c.example", "a@@example.com", "", "\ud800@example.com",
]


@pytest.mark.parametrize("address", _ADDRESSES, ids=ascii)
def test_mvp_221_the_entity_keeps_every_address_the_request_rule_accepts(address):
    try:
        normal = entities.normalize_email(address)
    except ValueError:
        return
    assert normal == normal.lower() and normal.isascii()
    assert User(email=normal, password_hash="h", display_name="N").email == normal
    assert entities.normalize_email(normal) == normal


def test_mvp_221_the_request_rule_accepts_the_usual_addresses():
    """Without this the test above would also pass for a rule that refuses everything."""
    refused = []
    for address in _ADDRESSES[:20]:
        try:
            entities.normalize_email(address)
        except ValueError:
            refused.append(address)
    assert refused == []


@pytest.mark.parametrize("address", ["a b@example.com", "a,b@example.com", "<a@example.com>", "a@example.com\n",
                                     "a@example.com,b@example.com", "a@b;c.example", "jos\u00e9@example.com", 'a"@b.example'],
                         ids=ascii)
def test_mvp_221_the_entity_refuses_what_could_name_another_recipient(address):
    with pytest.raises(ValidationError, match="Invalid email format"):
        User(email=address, password_hash="h", display_name="N")


@pytest.mark.parametrize("tag", [
    "en", "EN", "en-US", "en_us", "fil", "fil-ph", "e", "engl", "en-", "en-U", "en-USA", "en-419", "en--US", "en US",
    "", " en", "en ", "en\n", "en-US\n", "\u0131t", "\u212aa", "en-\u017fa", "zh-Hant", "und", "\ud800",
], ids=ascii)
def test_mvp_221_the_locale_rule_agrees_with_the_crisis_resources(tag):
    """A stored locale chooses the crisis lines a person sees."""
    try:
        ours = entities.normalize_locale(tag)
    except ValueError as e:
        assert "Invalid locale format" in str(e)
        ours = None
    assert ours == canonical_locale(tag)


async def test_mvp_221_a_profile_update_stores_the_normalized_locale():
    """The column is what other readers see, so the raw spelling must not reach it."""
    _app, state = build_identity_app()
    user = await seed_user(state)
    written: list[dict] = []
    update_profile = state.user_repository.update_profile

    async def _spy(user_id, **columns):
        written.append(columns)
        return await update_profile(user_id, **columns)

    state.user_repository.update_profile = _spy
    result = await state.user_service.update_user(user.user_id, locale="pt_br", bio="b")
    assert result.success is True and written == [{"locale": "pt-BR", "bio": "b"}]


# --------------------------------------------------------------------------------------------- the E2E harness


class _HarnessStack:
    """The auth site of an E2E stack, answered by the identity app in this process."""

    config = SimpleNamespace(profile="dev")

    def __init__(self, client: TestClient) -> None:
        self._client = client

    def _edge_sync(self, method: str, path: str, *, site: str, json: dict) -> httpx.Response:
        assert site == "auth"
        return self._client.request(method, path, json=json)

    async def edge(self, method: str, path: str, **kwargs) -> httpx.Response:
        return await asyncio.to_thread(self._edge_sync, method, path, **kwargs)


async def test_mvp_217_the_harness_finds_the_user_id_without_a_user_id_in_the_answer(outbox, monkeypatch):
    app, state = build_identity_app()
    monkeypatch.setattr(e2e, "EMAIL_DOMAIN", "example.com")
    user = await e2e.make_user(_HarnessStack(TestClient(app)), verified=False, consents=False)
    stored = await state.user_repository.get_by_email(user.email)
    assert user.id == stored.user_id
