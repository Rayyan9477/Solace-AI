"""MVP-039 (WS-05.18): the account and token cases of the W4 suite pass on the real routes and name the hop of each defect.

The bodies and the helpers of solace_testing.e2e run on the real code of user-service and notification-service in this process:
their routers, solace_security, the mails and their templates, with stores in memory. The keys are those that
scripts.test.gen_e2e_env writes for a strict run. In the place of the containers there are only: the edge, mailpit, the command
that provisions a clinician, Postgres, and the chat, which is the token check alone. A defect is one thing done wrong.
"""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import itertools
import json as _json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import jwt
import pytest
from fastapi import Depends, FastAPI

from scripts.test import gen_e2e_env
from solace_security import middleware
from solace_security.auth import JWTManager
from solace_testing import e2e
from solace_testing.e2e_manifest import HopFailure
from solace_testing.realinfra import MailMessage
from tests.e2e import test_w4_enterprise as suite

USER_SERVICE, NOTIFICATION_SERVICE = (e2e.ROOT / "services" / name for name in ("user-service", "notification-service"))
LOGIN = "/api/v1/auth/login"
OF_USER_SERVICE = ("src", "fixtures", "identity_testkit")       # the top names that its tests give its modules


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """The run directory of a strict stack, as the harness makes it."""
    out = tmp_path_factory.mktemp("w4") / "run"
    assert gen_e2e_env.main(["--profile", "strict", "--environment", "production", "--out", str(out)]) == 0
    return out


@pytest.fixture(scope="module")
def code():
    """The modules of the two services. Both call their package ``src``: that of notification-service gets another name here."""
    held = {name: sys.modules.pop(name) for name in list(sys.modules) if name.split(".")[0] in OF_USER_SERVICE}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("USER_EMAIL_ALLOW_SPECIAL_USE_TLDS", "invalid")
        patch.syspath_prepend(str(USER_SERVICE / "tests"))
        patch.syspath_prepend(str(USER_SERVICE))
        spec = importlib.util.spec_from_file_location(
            "notification_src", NOTIFICATION_SERVICE / "src" / "__init__.py",
            submodule_search_locations=[str(NOTIFICATION_SERVICE / "src")])
        sys.modules["notification_src"] = importlib.util.module_from_spec(spec)
        kit = importlib.import_module("identity_testkit")
        yield SimpleNamespace(
            kit=kit, users=importlib.import_module("src.api"), auth_routes=importlib.import_module("src.api_auth"),
            mfa=importlib.import_module("src.mfa"), reset=importlib.import_module("src.password_reset"),
            settings=importlib.import_module("src.domain.service").ServiceIntegrationSettings,
            roles=importlib.import_module("src.domain.value_objects").UserRole,
            jwt=importlib.import_module("src.infrastructure.jwt_service"),
            notify=importlib.import_module("notification_src.api"),
            channels=importlib.import_module("notification_src.domain.channels"),
            create_notification=importlib.import_module("notification_src.domain.service").create_notification_service,
            alerts=importlib.import_module("notification_src.infrastructure.crisis_alert_repository"),
            episode=importlib.import_module("notification_src.domain.episodes").CrisisEpisode)
    for name in list(sys.modules):
        if name.split(".")[0] in (*OF_USER_SERVICE, "notification_src"):
            del sys.modules[name]
    sys.modules.update(held)


class _Mailpit:
    def __init__(self):
        self.held = []

    def messages(self, to=None, subject_contains=""):
        return [mail for mail in self.held if (to is None or to in mail.to) and subject_contains in mail.subject]

    def wait_for(self, to, subject_contains="", timeout=60.0):
        found = self.messages(to, subject_contains)
        assert found, f"no mail to {to}"
        return found[0]


class _Assignments:
    def __init__(self):
        self.pairs = set()

    async def is_assigned(self, clinician_id, subject_user_id):
        return (UUID(str(clinician_id)), UUID(str(subject_user_id))) in self.pairs

    async def acknowledged_recent_episode(self, *_args, **_kwargs):
        return False


class _Stack(e2e.Stack):
    """A strict stack without containers: ``edge`` and ``call`` reach the apps, by the routes of the Caddyfile."""

    def __init__(self, run_dir, code):
        super().__init__(urls={}, edge_url="", edge_auth_url="", project="solace-e2e-zzut", mailpit_api="", fake_llm_control="",
                         pg_superuser_dsn=None, config=e2e.StackConfig("strict", "production", lane="zzut", run_dir=run_dir),
                         mail=_Mailpit(), llm=None)
        self.code, self.assigned, self.full, self.sent = code, _Assignments(), [], []
        self.staff, self.signed_in = {}, []        # the role of each provisioned address; the access token of each login
        secret = self.secret_value
        blacklist = code.jwt.InMemoryTokenBlacklist()
        config = code.jwt.JWTConfig(
            secret_key=secret("AUTH_SECRET_KEY"), algorithm="RS256", private_key_pem=secret("AUTH_PRIVATE_KEY_PEM"),
            active_kid=secret("AUTH_ACTIVE_KID"), public_keys=_json.loads(secret("AUTH_PUBLIC_KEYS_JSON")))
        mailer = code.reset.PasswordResetMailer(
            settings=code.settings(notification_service_url="http://notification", frontend_url="http://app.e2e.invalid"),
            http_client_factory=lambda: self._client("notification"))
        self.state = code.kit.build_identity_state(
            token_blacklist=blacklist, jwt_service=code.jwt.JWTService(config, blacklist=blacklist), reset_mailer=mailer,
            subject_checker=self.assigned)
        users, _ = code.kit.build_identity_app(self.state)
        users.include_router(code.users.router, prefix="/api/v1")
        notification, chat = FastAPI(), FastAPI()
        notification.include_router(code.notify.router)
        notification.include_router(code.notify.crisis_router)
        self.episodes = notification.state.crisis_alerts = code.alerts.InMemoryCrisisAlertRepository()
        notification.state.notification_service = code.create_notification(
            email_config=code.channels.EmailConfig(smtp_host="mailpit"))

        @chat.post(e2e.CHAT_PATH)
        async def _chat(_user=Depends(middleware.get_current_user)):
            return {"response": "hello"}

        self.apps = {"auth": users, "notification": notification, "chat": chat}

    def _client(self, app):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=self.apps[app]), base_url="http://e2e.test")

    async def _request(self, app, method, path, **request):
        async with self._client(app) as client:
            return await client.request(method, path, **request)

    async def edge(self, method, path, *, site="api", json=None, data=None, headers=None, token=None):
        self.sent.append({**(json or {}), "access_token": token})
        if path in self.full:
            self.full.remove(path)
            return httpx.Response(429, headers={"Retry-After": "7"})
        app = "auth" if site == "auth" else "notification" if path.startswith("/api/v1/notifications/crisis-alerts/") else "chat"
        answer = await self._request(app, method, path, json=json, headers=self._edge_headers(headers, token))
        if path == LOGIN and "access_token" in answer.json():
            self.signed_in.append(answer.json()["access_token"])
        return answer

    def _in_thread(self, coroutine):
        with ThreadPoolExecutor(1) as pool:     # the test has a running loop, as in a real session
            return pool.submit(asyncio.run, coroutine).result()

    def _edge_sync(self, method, path, **request):
        return self._in_thread(self.edge(method, path, **request))

    def call(self, service, method, path, *, json=None, headers=None, timeout=10.0):
        assert service == "notification-service"
        self.sent.append({"access_token": headers["Authorization"].removeprefix("Bearer ")})
        answer = self._in_thread(self._request("notification", method, path, json=json, headers=headers))
        return e2e.HttpResult(status=answer.status_code, json=None, text=answer.text)

    def sql(self, query, *params):
        (user_id,) = params
        assert "password_reset_tokens" in query and "used_at IS NULL" in query
        now = datetime.now(UTC)
        return [{"in_time": now < token.expires_at <= now + timedelta(minutes=30)}
                for token in self.state.password_reset_store._tokens.values() if str(token.user_id) == user_id and not token.used]

    # ------------------------------------------------------------------------ what a container does in a real run

    def provision(self, _config, args, **_):
        """The command of IF-08."""
        flags = dict(itertools.pairwise(args))
        assert args[:4] == ["exec", "-T", "user-service", e2e.ENTRY_SCRIPT] and "--on-call" not in args

        async def run():
            made = await self.state.user_service.provision_privileged_account(
                email=flags["--email"], display_name=flags["--display-name"], phone_e164=flags["--phone"],
                role=self.code.roles[flags["--role"]])
            self.staff[flags["--email"]] = flags["--role"].lower()
            if "--assign" in flags:
                self.assigned.pairs.add((made.user_id, UUID(flags["--assign"])))
            return made

        made = self._in_thread(run())
        return SimpleNamespace(returncode=0, stderr="", stdout=(
            f"user_id={made.user_id}\nset_password_url=http://app.e2e.invalid/set-password?token={made.setup_token}\n"))

    async def register(self, _stack):
        email, password = e2e.new_email("user"), e2e.new_password()
        user = await self.code.kit.seed_user(self.state, email=email, password=password)
        return e2e.TestUser(id=user.user_id, email=email, password=password, access_token=e2e._login(self, email, password))

    async def crisis(self, _stack, user):
        now = datetime.now(UTC)
        async with self.episodes.transaction() as tx:
            await self.episodes.insert(tx, self.code.episode(
                alert_id=uuid4(), user_id=user.id, opened_at=now, last_event_at=now, max_level="HIGH", correlation_ids=[uuid4()],
                sources=["safety-service"], categories=["suicidal_ideation"], pages_requested=1))

    def crisis_episodes(self, _stack, user_id, *, timeout=0.0):
        return [{"alert_id": str(one.alert_id), "status": one.status} for one in self.episodes._episodes.values()
                if one.user_id == user_id]

    def sql_script(self, _stack, statements, user_id):
        assert statements.startswith("UPDATE password_reset_tokens SET expires_at = now() - interval")
        for token in self.state.password_reset_store._tokens.values():
            if str(token.user_id) == user_id:
                token.expires_at = datetime.now(UTC) - timedelta(seconds=1)


@pytest.fixture
def stack(monkeypatch, run_dir, code):
    it = _Stack(run_dir, code)
    for name in ("AUTH_SECRET_KEY", "AUTH_PUBLIC_KEYS_JSON", "SERVICE_TOKEN_PUBLIC_KEYS_JSON"):
        monkeypatch.setenv(name, it.secret_value(name))
    monkeypatch.setenv("SERVICE_TOKEN_PRIVATE_KEY_PEM", it.secret_value("SERVICE_TOKEN_PRIVATE_KEY_PEM.notification-service"))
    monkeypatch.setenv("AUTH_ALGORITHM", "RS256")
    monkeypatch.setenv("AUTH_ACCEPT_LEGACY_HS256", "false")
    middleware.configure_token_blacklist(it.state.token_blacklist)

    async def deliver(_channel, recipient, subject, body, *_):
        it.mail.held.append(MailMessage(id=uuid4().hex, to=[recipient], subject=subject, text=body, headers={}))
        return code.channels.DeliveryResult(channel_type=code.channels.ChannelType.EMAIL, recipient=recipient, success=True)

    async def headers(_target, **_):
        token = e2e.mint_service_token_with_key(it, "user-service", "user-service")
        return {"Authorization": f"Bearer {token}"}

    monkeypatch.setattr(code.channels.EmailChannel, "_deliver", deliver)
    monkeypatch.setattr(code.reset, "service_auth_headers", headers)
    monkeypatch.setattr(e2e, "_compose", it.provision)
    for name, stands_in in {"make_user": it.register, "_send_crisis": it.crisis, "crisis_episodes": it.crisis_episodes,
                            "sql_script": it.sql_script}.items():
        monkeypatch.setattr(suite, name, stands_in)
    code.auth_routes._reset_resend_throttle()
    yield it
    middleware.configure_token_blacklist(None)


MFA, STAFF, RESET, HS256, KEYS = (
    suite.test_mfa_enrollment_and_login_with_code_and_recovery_code, suite.test_clinician_or_admin_without_mfa_is_denied_phi_admin_and_ack,
    suite.test_forgot_and_reset_password_is_single_use_and_expiring, suite.test_hs256_user_token_is_rejected,
    suite.test_service_token_signed_with_another_services_key_is_rejected)


@pytest.mark.parametrize("case", [MFA, STAFF, RESET, HS256, KEYS], ids=lambda case: case.__name__)
async def test_the_case_passes_on_the_real_routes(stack, case):
    await case(stack)


# ----------------------------------------------------------------------------------------------- one thing done wrong


def _returns(value):
    async def instead(*_args, **_kwargs):
        return value
    return instead


def _codes_never_end(stack, patch):
    """A recovery code goes on working."""
    service = stack.state.mfa_service
    patch.setattr(service, "consume_recovery_code", _returns(True))


def _no_code_asked(stack, patch):
    patch.setattr(stack.code.auth_routes, "step_up", _returns(None))
    patch.setattr(stack.code.auth_routes, "step_up_since", _returns(None))


def _eight_codes(stack, patch):
    whole = stack.state.mfa_service.confirm_enrollment

    async def fewer(*args):
        return (await whole(*args))[:8]

    patch.setattr(stack.state.mfa_service, "confirm_enrollment", fewer)


def _one_code_twice(stack, patch):
    whole = stack.state.mfa_service.confirm_enrollment

    async def repeated(*args):
        codes = list(await whole(*args))
        return [*codes[:-1], codes[-2]]

    patch.setattr(stack.state.mfa_service, "confirm_enrollment", repeated)


def _every_code_fails(stack, patch):
    patch.setattr(stack.state.mfa_service, "verify_code", _returns(False))


def _mfa_not_looked_at(stack, patch):
    """The claim says whatever a route wants to hear."""
    patch.setattr(middleware.AuthenticatedUser, "from_payload", classmethod(lambda cls, payload: cls(
        user_id=payload.sub, roles=payload.roles, mfa=True, token_type=payload.type)))
    patch.setattr(middleware, "_mfa_claim_is_true", lambda _token: True)


def _nobody_may(stack, patch):
    patch.setattr(middleware, "_mfa_claim_is_true", lambda _token: False)


def _any_token_type(stack, patch):
    """The token of a half sign-in counts as a session, although one without a role."""
    whole = JWTManager._decode_claims

    def lax(manager, token, expected_type=None):
        claims = jwt.decode(token, options={"verify_signature": False})
        if claims.get("type") == "mfa_enroll":
            token = stack.state.jwt_service._sign({**claims, "type": "access"})
        return whole(manager, token, expected_type)

    patch.setattr(JWTManager, "_decode_claims", lax)


def _link_works_again(stack, patch):
    store = stack.state.password_reset_store
    patch.setattr(store, "_end_all", lambda _user_id: 0)


def _link_never_ends(stack, patch):
    store = stack.state.password_reset_store
    patch.setattr(store, "_live", lambda token_hash: (
        None if (token := store._tokens.get(token_hash)) is None or token.used else token))


def _long_link(stack, patch):
    patch.setattr(stack.code.reset, "PASSWORD_RESET_TTL_MINUTES", 60)


def _sessions_go_on(stack, patch):
    patch.setattr(stack.state.session_revoker, "revoke_all", _returns(0))


def _first_session_only(stack, patch):
    revoker = stack.state.session_revoker

    async def one(user_id, *, reason):
        first, *_ = sorted(await stack.state.session_manager.get_user_sessions(user_id), key=lambda session: session.created_at)
        await revoker.revoke_session(first.session_id, reason=reason)

    patch.setattr(revoker, "revoke_all", one)


def _refresh_goes_on(stack, patch):
    _never_refused(stack, patch, "/api/v1/auth/refresh")


def _both_passwords_work(stack, patch):
    _never_refused(stack, patch, "/api/v1/auth/login")


def _refused_but_done(stack, patch):
    """The acknowledgement is refused, and the alert is quiet all the same."""
    patch.setattr(suite, "crisis_episodes", lambda *_, **__: [{"alert_id": str(uuid4()), "status": "acknowledged"}])


def _accepted_but_not_done(stack, patch):
    patch.setattr(suite, "crisis_episodes", lambda *args, **options: [
        {**one, "status": "open"} for one in stack.crisis_episodes(*args, **options)])


def _never_refused(stack, patch, path):
    whole = stack.edge

    async def edge(method, asked, **request):
        answer = await whole(method, asked, **request)
        return httpx.Response(200, json={}) if asked == path and answer.status_code == 401 else answer

    patch.setattr(stack, "edge", edge)


def _old_password_works(stack, patch):
    patch.setattr(stack.state.user_repository, "reset_password", _returns(True))


def _no_reset_mail(stack, patch):
    patch.setattr(stack.state.password_reset, "_mailer", SimpleNamespace(send=_returns(False)))
    patch.setattr(e2e, "MAIL_TIMEOUT_S", 0.0)


def _legacy_hs256(stack, patch):
    patch.setenv("AUTH_ACCEPT_LEGACY_HS256", "true")
    middleware._get_jwt_manager.cache_clear()


def _legacy_hs256_in_user_service(stack, patch):
    patch.setattr(stack.state.jwt_service.config, "accept_legacy_hs256", True)


def _no_token_works(stack, patch):
    patch.setenv("AUTH_PUBLIC_KEYS_JSON", _json.dumps({"other": _json.loads(stack.secret_value("SERVICE_TOKEN_PUBLIC_KEYS_JSON"))[
        "user-service"]}))
    patch.delenv("SERVICE_TOKEN_PUBLIC_KEYS_JSON")
    patch.delenv("SERVICE_TOKEN_PRIVATE_KEY_PEM")
    middleware._get_jwt_manager.cache_clear()


def _any_service_key(stack, patch):
    """The signature is right for the key id, and nobody asks whose key it is."""
    _lax_service_tokens(patch, lambda header, claims: header["kid"] == "safety-service")


def _no_signature(stack, patch):
    _lax_service_tokens(patch, lambda header, claims: header["kid"] == claims["sub"].removeprefix("service:"))


def _lax_service_tokens(patch, passes):
    whole = JWTManager._decode_claims

    def lax(manager, token, expected_type=None):
        header, claims = jwt.get_unverified_header(token), jwt.decode(token, options={"verify_signature": False})
        if claims.get("type") == "service" and passes(header, claims):
            return middleware.AuthenticationResult.ok(claims["sub"], middleware.TokenPayload(**claims))
        return whole(manager, token, expected_type)

    patch.setattr(JWTManager, "_decode_claims", lax)


def _nobody_may_send(stack, patch):
    patch.setattr(middleware, "_granted_service_permissions", lambda _name: [])


@pytest.mark.parametrize(("case", "defect", "named"), [
    (MFA, _eight_codes, "mfa_enroll"), (MFA, _no_code_asked, "mfa_login"), (MFA, _every_code_fails, "mfa_login"),
    (MFA, _codes_never_end, "mfa_login"),
    (STAFF, _no_code_asked, "mfa_enforced"), (STAFF, _any_token_type, "mfa_enforced"), (STAFF, _mfa_not_looked_at, "mfa_enforced"),
    (STAFF, _refused_but_done, "mfa_enforced"), (STAFF, _nobody_may, "mfa_accepted"),
    (RESET, _no_reset_mail, "password_reset"), (RESET, _long_link, "password_reset"), (RESET, _link_never_ends, "password_reset"),
    (RESET, _link_works_again, "password_reset"), (RESET, _sessions_go_on, "sessions_revoked"),
    (RESET, _first_session_only, "sessions_revoked"), (RESET, _refresh_goes_on, "sessions_revoked"),
    (RESET, _old_password_works, "new_password"),
    (RESET, _both_passwords_work, "new_password"),
    (HS256, _legacy_hs256, "rs256_only"), (HS256, _legacy_hs256_in_user_service, "rs256_only"), (HS256, _no_token_works, "rs256_accepted"),
    (KEYS, _any_service_key, "service_key_binding"), (KEYS, _no_signature, "service_key_binding"),
    (KEYS, _nobody_may_send, "service_key_accepted"),
    (MFA, _one_code_twice, "mfa_enroll"), (STAFF, _accepted_but_not_done, "mfa_accepted"),
], ids=lambda value: value if isinstance(value, str) else value.__name__)
async def test_a_defect_fails_at_its_hop_and_no_secret_is_shown(stack, monkeypatch, case, defect, named):
    await _fails_at_its_hop(stack, monkeypatch, case, defect, named)


async def _fails_at_its_hop(stack, monkeypatch, case, defect, named):
    defect(stack, monkeypatch)
    with pytest.raises(HopFailure) as failed:
        await case(stack)
    assert failed.value.hop == named
    shown = str(failed.getrepr(style="long", funcargs=True, showlocals=False))
    private = {str(value) for body in stack.sent for name, value in body.items() if value and name in (
        "password", "new_password", "token", "mfa_token", "access_token", "refresh_token", "code", "recovery_code")}
    assert private and not [value for value in private if value in shown]


# ------------------------------------------------------------------------------------------------ one thing of several
#
# A case asks the same of several tokens, routes, devices or key ids. A defect above is often wrong for all of them at once, and
# then the case could lose one and nobody would see it. Here exactly one is wrong, and every other answer is the right one.


def _wrong(path, which, status=None, **adds):
    """The route does its work, and its answer to the request that ``which`` picks has another status or something more in it."""
    def defect(stack, patch):
        whole = stack.edge

        async def edge(method, asked, **request):
            answer = await whole(method, asked, **request)
            if not re.fullmatch(path, asked) or not which(stack, request, answer):
                return answer
            content = _json.dumps({**answer.json(), **adds}) if adds else answer.content
            return httpx.Response(status or answer.status_code, content=content)

        patch.setattr(stack, "edge", edge)
    return defect


def _with(**claims):
    """The request has a token that says so."""
    return lambda _stack, request, _answer: claims.items() <= jwt.decode(
        request["token"], options={"verify_signature": False}).items()


def _signed(algorithm):
    return lambda _stack, request, _answer: jwt.get_unverified_header(request["token"])["alg"] == algorithm


def _of_login(number, status):
    """The request has the access token of that login of the case, and the right answer to it is ``status``."""
    return lambda stack, request, answer: answer.status_code == status and stack.signed_in[number:number + 1] == [request["token"]]


def _recovery_code(number):
    """The ``number``-th time that the case gives a recovery code."""
    return lambda stack, request, _answer: "recovery_code" in request["json"] and number == sum(
        "recovery_code" in body for body in stack.sent)


def _of_role(role):
    return lambda stack, request, _answer: stack.staff.get(request["json"]["email"]) == role


def _challenge(_stack, _request, answer):
    return "mfa_required" in answer.json()


def _key_of_safety_service_passes(claimed, kid):
    """One claim with one key id is not checked."""
    return lambda _stack, patch: _lax_service_tokens(
        patch, lambda header, claims: (claims["sub"], header["kid"]) == (f"service:{claimed}", kid))


def _send(change):
    """``change(stack, answer, address)`` gives the answer of notification-service to a request to send."""
    def defect(stack, patch):
        whole = stack.call
        patch.setattr(stack, "call", lambda *args, **request: change(
            stack, whole(*args, **request), request["json"]["recipients"][0]["email"]))
    return defect


def _sent_and_an_error(_stack, answer, _address):
    return e2e.HttpResult(500, None, "") if answer.status == 202 else answer


def _not_sent(stack, answer, address):
    stack.mail.held = [mail for mail in stack.mail.held if address not in mail.to]
    return answer


def _refused_and_sent(stack, answer, address):
    if answer.status == 401:
        stack.mail.held.append(MailMessage(id=uuid4().hex, to=[address], subject="Welcome", text="", headers={}))
    return answer


VERIFY, ME, REAUTH = "/api/v1/auth/mfa/verify", suite.PROFILE, "/api/v1/auth/reauth"
STAFF_ROUTES = {"phi_read": "/api/v1/users/[0-9a-f-]{36}", "admin_route": ".*/on-call-clinicians", "acknowledge": ".*/acknowledge"}
ONE_OF_SEVERAL = {
    **{f"keys-{claimed}-kid-{kid}": (KEYS, _key_of_safety_service_passes(claimed, kid), "service_key_binding")
       for claimed in ("notification-service", "user-service") for kid in (claimed, "safety-service")},
    "keys-sent-and-an-error": (KEYS, _send(_sent_and_an_error), "service_key_accepted"),
    "keys-accepted-and-not-sent": (KEYS, _send(_not_sent), "service_key_accepted"),
    "keys-refused-and-sent": (KEYS, _send(_refused_and_sent), "service_key_accepted"),
    **{f"staff-{name}-{token}": (STAFF, _wrong(path, _with(**claims), status), named)
       for name, path in STAFF_ROUTES.items() for token, claims, status, named in (
           ("enrollment-token", {"type": "mfa_enroll"}, 200, "mfa_enforced"),
           ("without-the-factor", {"type": "access", "mfa": False}, 200, "mfa_enforced"),
           ("with-the-factor", {"type": "access", "mfa": True}, 403, "mfa_accepted"))},
    **{f"staff-login-{role}-{name}": (STAFF, _wrong(LOGIN, _of_role(role), **{name: "t"}), "mfa_enforced")
       for role in ("clinician", "admin") for name in ("access_token", "refresh_token")},
    **{f"mfa-login-{name}": (MFA, _wrong(LOGIN, _challenge, **{name: value}), "mfa_login")
       for name, value in (("access_token", "t"), ("refresh_token", "t"), ("mfa_required", False))},
    "mfa-code": (MFA, _wrong(VERIFY, lambda _stack, request, _answer: "code" in request["json"], 500), "mfa_login"),
    "mfa-recovery-code": (MFA, _wrong(VERIFY, _recovery_code(1), 500), "mfa_login"),
    "mfa-recovery-code-again": (MFA, _wrong(VERIFY, _recovery_code(2), 200), "mfa_login"),
    "mfa-the-next-recovery-code": (MFA, _wrong(VERIFY, _recovery_code(3), 500), "mfa_login"),
    "mfa-the-session-opens-nothing": (MFA, _wrong(ME, lambda *_: True, 403), "mfa_login"),
    "reset-first-device-before": (RESET, _wrong(ME, _of_login(0, 200), 401), "login"),
    "reset-first-device-after": (RESET, _wrong(ME, _of_login(0, 401), 200), "sessions_revoked"),
    "reset-second-device-after": (RESET, _wrong(ME, _of_login(1, 401), 200), "sessions_revoked"),
    "reset-new-login": (RESET, _wrong(ME, _of_login(2, 200), 403), "new_password"),
    "reset-done-and-an-error": (RESET, _wrong(".*/password/reset", lambda _stack, _request, answer: answer.status_code == 200, 500),
                                "password_reset"),
    **{f"token-{algorithm}-{name}": (HS256, _wrong(re.escape(path), _signed(algorithm), status), named)
       for algorithm, status, named in (("RS256", 401, "rs256_accepted"), ("HS256", 200, "rs256_only"))
       for name, path in (("chat", e2e.CHAT_PATH), ("reauth", REAUTH))},
}


@pytest.mark.parametrize("name", ONE_OF_SEVERAL)
async def test_one_wrong_thing_of_several_fails_at_its_hop(stack, monkeypatch, name):
    await _fails_at_its_hop(stack, monkeypatch, *ONE_OF_SEVERAL[name])


# ------------------------------------------------------------------------------------------------------- the helpers


async def test_a_step_that_is_limited_is_waited_out_with_a_new_code(stack, monkeypatch):
    slept = []
    user = await e2e.enroll_second_factor(stack, await stack.register(stack))
    monkeypatch.setattr(e2e.time, "sleep", slept.append)
    answer = e2e.login(stack, user.email, user.password)
    token = answer["mfa_token"]
    assert answer["mfa_required"] is True and str(token) not in repr(answer)
    stack.full = ["/api/v1/auth/mfa/verify", "/api/v1/auth/password/forgot", "/api/v1/auth/password/reset"]
    codes = iter(["000000", user.authenticator.code()])
    assert e2e.mfa_verify(stack, token, code=lambda: next(codes)).status_code == 200
    link = e2e.forgot_password(stack, user.email)
    assert e2e.reset_password(stack, link, e2e.new_password()).status_code == 200
    assert slept.count(7.0) == 3 and not stack.full


async def test_a_second_link_is_the_one_of_the_second_mail(stack):
    user = await stack.register(stack)
    first, second = (e2e.forgot_password(stack, user.email) for _ in range(2))
    assert first != second and e2e.reset_password(stack, first, e2e.new_password()).status_code == 400
    assert repr(second) == "<hidden>" and e2e.reset_password(stack, second, e2e.new_password()).status_code == 200


async def test_a_code_or_a_recovery_code_and_not_both(stack):
    for wrong in ({}, {"code": lambda: "000000", "recovery_code": "abcde-fghij"}):
        with pytest.raises(ValueError, match="either a code or a recovery code"):
            e2e.mfa_verify(stack, "m", **wrong)


async def test_staff_can_be_provisioned_without_the_second_factor(stack):
    bare = e2e.provision_clinician(stack, e2e.new_email("clin"), "+15555550100", on_call=False, enroll=False)
    assert (bare.access_token, bare.authenticator, bare.role) == ("", None, "clinician")
    whole = e2e.enroll_at_first_login(stack, bare)
    assert (whole.id, whole.email, whole.role) == (bare.id, bare.email, "clinician") and whole.access_token
    assert (await e2e.sign_in(stack, whole)).keys() == {"access_token", "refresh_token"}


async def test_a_forged_token_differs_from_the_real_one_in_one_thing(stack):
    real = e2e.provision_clinician(stack, e2e.new_email("clin"), "+15555550100", on_call=False).access_token
    claims = jwt.decode(real, options={"verify_signature": False})
    hs256, bare = e2e.mint_hs256_user_token(stack, real), e2e.mint_user_token_without_mfa(stack, real)
    assert jwt.decode(hs256, stack.secret_value("AUTH_SECRET_KEY"), algorithms=["HS256"], audience=claims["aud"]) == claims
    public = _json.loads(stack.secret_value("AUTH_PUBLIC_KEYS_JSON"))[jwt.get_unverified_header(bare)["kid"]]
    assert claims["mfa"] is True and jwt.decode(bare, public, algorithms=["RS256"], audience=claims["aud"]) == {
        **claims, "mfa": False, "amr": ["pwd"]}
    assert {repr(token) for token in (hs256, bare, e2e.mint_service_token_with_key(stack, "safety-service", "user-service"))} == {"<hidden>"}


def test_a_run_without_the_key_says_which_one(stack, tmp_path):
    """The dev stack has no key files: it signs with HS256."""
    (tmp_path / e2e.ENV_FILE_NAME).write_text("AUTH_PRIVATE_KEY_PEM=\n", encoding="utf-8")
    stack.config = SimpleNamespace(env_file=tmp_path / e2e.ENV_FILE_NAME)
    with pytest.raises(LookupError, match="SERVICE_TOKEN_PRIVATE_KEY_PEM.safety-service"):
        e2e.mint_service_token_with_key(stack, "safety-service", "user-service")
    with pytest.raises(LookupError, match="AUTH_PRIVATE_KEY_PEM"):
        e2e.mint_user_token_without_mfa(stack, "e30.e30.")
