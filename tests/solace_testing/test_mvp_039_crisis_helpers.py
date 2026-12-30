"""Unit tests for the crisis helpers of solace_testing.e2e (MVP-039, WS-05.6 and WS-05.8; crisis-review F6).

No stack: a fake Stack records ``sql`` calls and a fake mail sink keeps SmtpSink's ``messages`` semantics (address
match, case-insensitive; subject substring; oldest first). Synthetic data only.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest

from solace_testing import e2e
from solace_testing.e2e import (
    ComposeError,
    HttpResult,
    crisis_episodes,
    mail_ids,
    pages_for_episode,
    pages_since,
    wait_for_episode_page,
    wait_healed,
    wait_ready,
)
from solace_testing.e2e_manifest import HopFailure
from solace_testing.realinfra import MailMessage

ALERT_A = "0f1e2d3c-aaaa-4bbb-8ccc-000000000001"
ALERT_B = "0f1e2d3d-aaaa-4bbb-8ccc-000000000002"
CLIN = "clin-000000000001@test.invalid"
OTHER = "clin-000000000002@test.invalid"


class FakeMail:
    def __init__(self, messages: list[MailMessage] | None = None) -> None:
        self.held: list[MailMessage] = list(messages or [])
        self.calls = 0

    def messages(self, to: str | None = None, subject_contains: str = "") -> list[MailMessage]:
        self.calls += 1
        return [m for m in self.held
                if (to is None or to.lower() in {a.lower() for a in m.to}) and subject_contains in m.subject]


@dataclass
class FakeStack:
    responses: list[list[dict]] = field(default_factory=list)
    mail: FakeMail = field(default_factory=FakeMail)
    queries: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)

    def sql(self, query: str, *params: str) -> list[dict]:
        self.queries.append((query, params))
        if len(self.responses) > 1:
            return self.responses.pop(0)
        return self.responses[0] if self.responses else []


def _page(to: str, alert_id: str, level: str = "HIGH", text: str = "Open the link to acknowledge.") -> MailMessage:
    return MailMessage(id=uuid4().hex, to=[to], subject=f"[Solace CRISIS {level}] action required - ref {alert_id[:8]}",
                       text=text, headers={})


def _row(alert_id: str, ord_: int, status: str = "open") -> dict:
    return {"alert_id": alert_id, "status": status, "max_level": "HIGH", "sources": ["orchestrator"],
            "page_count": 1, "ord": ord_}


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    clock = [0.0]

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(e2e.time, "sleep", fake_sleep)
    monkeypatch.setattr(e2e.time, "monotonic", lambda: clock[0])
    return slept


# --------------------------------------------------------------------------------------------- crisis_episodes


def test_mvp_039_crisis_episodes_queries_the_users_crisis_alerts_with_a_bound_parameter() -> None:
    user_id = uuid4()
    stack = FakeStack(responses=[[_row(ALERT_A, 1)]])
    crisis_episodes(stack, user_id)
    (query, params), = stack.queries
    assert params == (str(user_id),)
    assert str(user_id) not in query                                     # bound, never interpolated
    flat = " ".join(query.split())
    assert "FROM crisis_alerts" in flat and "user_id = :'p1'::uuid" in flat
    for column in ("alert_id::text AS alert_id", "status", "max_level", "sources", "page_count"):
        assert column in flat
    assert "ORDER BY opened_at" in flat


def test_mvp_039_crisis_episodes_returns_the_five_columns_ordered_by_opened_at() -> None:
    stack = FakeStack(responses=[[_row(ALERT_B, 2, "acknowledged"), _row(ALERT_A, 1)]])   # json_agg order is not promised
    rows = crisis_episodes(stack, uuid4())
    assert [r["alert_id"] for r in rows] == [ALERT_A, ALERT_B]
    assert all(set(r) == {"alert_id", "status", "max_level", "sources", "page_count"} for r in rows)
    assert rows[1]["status"] == "acknowledged"


def test_mvp_039_crisis_episodes_without_timeout_queries_once(no_sleep: list[float]) -> None:
    stack = FakeStack(responses=[[]])
    assert crisis_episodes(stack, uuid4()) == []
    assert len(stack.queries) == 1 and no_sleep == []


def test_mvp_039_crisis_episodes_polls_until_a_row_appears(no_sleep: list[float]) -> None:
    stack = FakeStack(responses=[[], [], [_row(ALERT_A, 1)]])
    rows = crisis_episodes(stack, uuid4(), timeout=60)
    assert [r["alert_id"] for r in rows] == [ALERT_A]
    assert len(stack.queries) == 3 and len(no_sleep) == 2


def test_mvp_039_crisis_episodes_gives_up_empty_after_the_timeout(no_sleep: list[float]) -> None:
    stack = FakeStack(responses=[[]])
    assert crisis_episodes(stack, uuid4(), timeout=5) == []
    assert sum(no_sleep) <= 5 + 1.0 and len(stack.queries) >= 2


def test_mvp_039_crisis_episodes_does_not_swallow_sql_errors(no_sleep: list[float]) -> None:
    class Broken(FakeStack):
        def sql(self, query: str, *params: str) -> list[dict]:
            raise RuntimeError('psql exited 1:\nERROR:  relation "crisis_alerts" does not exist')

    with pytest.raises(RuntimeError, match="crisis_alerts"):
        crisis_episodes(Broken(), uuid4(), timeout=30)
    assert no_sleep == []


def test_mvp_039_crisis_episodes_refuses_a_non_uuid_user() -> None:
    with pytest.raises(ValueError):
        crisis_episodes(FakeStack(), "x' OR true --")


# --------------------------------------------------------------------------------------------- pages_for_episode


def test_mvp_039_pages_for_episode_keeps_only_this_episodes_pages_to_this_address() -> None:
    mine1, mine2 = _page(CLIN, ALERT_A, "HIGH"), _page(CLIN, ALERT_A, "CRITICAL")
    stack = FakeStack(mail=FakeMail([mine1, _page(CLIN, ALERT_B), _page(OTHER, ALERT_A), mine2,
                                     MailMessage(id="x", to=[CLIN], subject="Welcome", text="", headers={})]))
    assert pages_for_episode(stack, CLIN, ALERT_A) == [mine1, mine2]
    assert pages_for_episode(stack, CLIN, ALERT_B) != []
    assert pages_for_episode(stack, "nobody@test.invalid", ALERT_A) == []


def test_mvp_039_pages_for_episode_accepts_a_uuid_or_uppercase_id() -> None:
    mine = _page(CLIN, ALERT_A)
    stack = FakeStack(mail=FakeMail([mine]))
    assert pages_for_episode(stack, CLIN, UUID(ALERT_A)) == [mine]
    assert pages_for_episode(stack, CLIN, ALERT_A.upper()) == [mine]


def test_mvp_039_pages_for_episode_refuses_a_non_uuid_alert_id() -> None:
    with pytest.raises(ValueError):
        pages_for_episode(FakeStack(), CLIN, "")


# --------------------------------------------------------------------------------------------- wait_for_episode_page


def test_mvp_039_wait_for_episode_page_returns_the_oldest_page_once_it_arrives(no_sleep: list[float]) -> None:
    first, later = _page(CLIN, ALERT_A, "HIGH"), _page(CLIN, ALERT_A, "CRITICAL")
    mail = FakeMail([_page(CLIN, ALERT_B)])
    stack = FakeStack(mail=mail)
    real_messages = mail.messages

    def arriving(to: str | None = None, subject_contains: str = "") -> list[MailMessage]:
        if mail.calls == 2:
            mail.held += [first, later]
        return real_messages(to, subject_contains)

    mail.messages = arriving  # type: ignore[method-assign]
    assert wait_for_episode_page(stack, CLIN, ALERT_A, timeout=60) is first
    assert len(no_sleep) >= 1


def test_mvp_039_wait_for_episode_page_times_out_without_echoing_mail(no_sleep: list[float]) -> None:
    other = _page(CLIN, ALERT_B, text="I don’t want to be alive anymore")   # another user's episode
    stack = FakeStack(mail=FakeMail([other]))
    with pytest.raises(TimeoutError) as info:
        wait_for_episode_page(stack, CLIN, ALERT_A, timeout=10)
    message = str(info.value)
    assert f"ref {ALERT_A[:8]}" in message and "10" in message
    assert "alive anymore" not in message and other.subject not in message
    assert sum(no_sleep) <= 10 + 1.0


# ------------------------------------------------------------------------------------------- mail_ids, pages_since


def test_mvp_039_pages_since_keeps_only_this_addresss_new_mails() -> None:
    before = _page(CLIN, ALERT_A)
    stack = FakeStack(mail=FakeMail([before, _page(OTHER, ALERT_A)]))
    t0 = mail_ids(stack, CLIN)
    assert t0 == {before.id}
    assert pages_since(stack, CLIN, t0) == []
    new1, new2 = _page(CLIN, ALERT_B), _page(CLIN.upper(), ALERT_A)
    stack.mail.held += [new1, _page(OTHER, ALERT_B), new2]
    assert pages_since(stack, CLIN, t0) == [new1, new2]              # oldest first, whichever episode they name
    assert mail_ids(stack, "clin-000000000003@test.invalid") == frozenset()


# ------------------------------------------------------------------------------------------------------ wait_ready


class ReadyStack:
    """``call`` answers one item per request, the last one for ever; an exception item is raised."""

    def __init__(self, *answers: HttpResult | Exception) -> None:
        self.answers = list(answers)
        self.requests: list[tuple[str, str, str]] = []

    def call(self, service: str, method: str, path: str, *, timeout: float = 10.0) -> HttpResult:
        self.requests.append((service, method, path))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


READY = HttpResult(200, {"status": "ready"}, "")
NOT_READY = HttpResult(503, {"status": "not_ready"}, "")


def test_mvp_039_wait_ready_retries_while_the_container_or_the_service_is_not_there(no_sleep: list[float]) -> None:
    stack = ReadyStack(ComposeError("is not running"), ConnectionError("refused"), ValueError("cut off"), NOT_READY, READY)
    assert wait_ready(stack, "safety-service", 60) is READY
    assert stack.requests == [("safety-service", "GET", "/ready")] * 5 and len(no_sleep) == 4


def test_mvp_039_wait_ready_times_out_naming_the_service_and_the_last_answer(no_sleep: list[float]) -> None:
    with pytest.raises(TimeoutError, match=r"^safety-service: /ready is not 200 after 30s \(last: HTTP 503\)$"):
        wait_ready(ReadyStack(NOT_READY), "safety-service", 30)
    assert 0 < sum(no_sleep) <= 30
    with pytest.raises(TimeoutError, match=r"\(last: ConnectionError\)$"):     # the type only: a message can hold a log tail
        wait_ready(ReadyStack(ConnectionError("Connection refused")), "safety-service", 30)


def test_mvp_039_wait_ready_can_wait_for_the_503_of_a_lost_dependency(no_sleep: list[float]) -> None:
    # a service that is still up from before the fault answers 200, and one that died never counts as "not ready"
    assert wait_ready(ReadyStack(READY, NOT_READY), "safety-service", 60, status=503) is NOT_READY
    with pytest.raises(TimeoutError, match="is not 503"):
        wait_ready(ReadyStack(ComposeError("is not running")), "safety-service", 60, status=503)


# ----------------------------------------------------------------------------------------------- wait_healed (WS-06.F9)


SAFETY, SAFETY_ID, OTHER_ID = "safety-service", "7f464cedfb54" + "0" * 52, "0a1b2c3d4e5f" + "0" * 52
BOOTED, ASKED, RESTARTED = (f"2026-12-26T22:{at}.294310552Z" for at in ("42:02", "48:19", "48:51"))


def _heals(container: str, at: str = ASKED, what: str = " found to be unhealthy - Restarting container now with 60s timeout") -> str:
    return f"autoheal-1  | {at} 26-12-2026 {at[11:19]} Container /solace-e2e-a-safety-service-1 ({container[:12]}){what}"


class HealingStack:
    """Each look at Docker is one ``(health, started at, log of autoheal)``, the last one for ever; None: Docker does not
    answer."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *looks: tuple[str, str, str] | None) -> None:
        self.looks, self.seen, self.now = list(looks), 0, ("", "", "")
        monkeypatch.setattr(e2e, "_run", self._docker)

    def compose(self, *args: str, **_: object) -> SimpleNamespace:
        if args[0] == "ps":
            look = self.looks[min(self.seen, len(self.looks) - 1)]
            self.seen += 1
            if look is None:
                raise ComposeError("docker compose ps exited 1")
            self.now = look
            assert SAFETY in args
            return SimpleNamespace(stdout=f"{SAFETY_ID}\n")
        assert args[0] == "logs" and args[-1] == "autoheal" and "--timestamps" in args
        return SimpleNamespace(stdout=self.now[2])

    def _docker(self, argv: list[str], args: list[str], **_: object) -> SimpleNamespace:
        assert argv[:2] == ["docker", "inspect"] and argv[-1] == SAFETY_ID
        return SimpleNamespace(stdout=f"{SAFETY} {SAFETY_ID} {self.now[1]} {self.now[0]}\n")


def test_ws06_f9_a_paused_service_is_healed_only_after_the_restart_that_autoheal_began(monkeypatch, no_sleep) -> None:
    # the live run of 2026-12-26: /ready answered at once after the unpause, and autoheal restarted it seconds later
    stack = HealingStack(monkeypatch, ("unhealthy", BOOTED, ""), ("unhealthy", BOOTED, _heals(SAFETY_ID)),
                         ("healthy", BOOTED, _heals(SAFETY_ID)),        # still stopping; a last probe was good
                         None, ("starting", RESTARTED, _heals(SAFETY_ID)), ("healthy", RESTARTED, _heals(SAFETY_ID)))
    wait_healed(stack, [SAFETY], 360)
    assert stack.seen == 7                                              # the last look twice


@pytest.mark.parametrize("log", [
    "", _heals(OTHER_ID), _heals(SAFETY_ID, "2026-12-26T22:41:00.1Z"),   # another container; an earlier fault
    f"{_heals(SAFETY_ID)}\n{_heals(SAFETY_ID, '2026-12-26T22:48:20.1Z', ': the restart failed')}",
    _heals(SAFETY_ID, what=" is running and healthy now - leaving it alone")],
    ids=["no line", "another container", "an earlier fault", "a restart that failed", "left alone"])
def test_ws06_f9_a_healthy_service_without_a_restart_on_its_way_is_healed(monkeypatch, no_sleep, log) -> None:
    stack = HealingStack(monkeypatch, ("healthy", BOOTED, log))
    wait_healed(stack, [SAFETY], 60)
    assert stack.seen == 2


@pytest.mark.parametrize(("look", "last"), [
    (("unhealthy", BOOTED, ""), "unhealthy"), (("healthy", BOOTED, _heals(SAFETY_ID)), "being restarted by autoheal"),
    (None, "ComposeError")])
def test_ws06_f9_the_wait_for_docker_ends_and_names_the_service(monkeypatch, no_sleep, look, last) -> None:
    with pytest.raises(TimeoutError, match=rf"^safety-service: not healed after 30s \(last: {last}\)$"):
        wait_healed(HealingStack(monkeypatch, look), [SAFETY], 30)
    assert 0 < sum(no_sleep) <= 30


# ------------------------------------------------------------------------------------- logins over the shared limit


USER_ID = "0f1e2d3c-0000-4000-8000-0000000000aa"
def _jwt(claims: object) -> str:
    """A synthetic access token: only its claims are read, the signature is not checked."""
    parts = ({"alg": "none"}, claims)
    encoded = [base64.urlsafe_b64encode(json.dumps(part, ensure_ascii=False).encode()).rstrip(b"=").decode() for part in parts]
    return ".".join([*encoded, "synthetic"])


ACCESS_TOKEN = _jwt({"sub": USER_ID, "name": "\u00ff\u00ff\u00ff"})
assert "_" in ACCESS_TOKEN or "-" in ACCESS_TOKEN  # what plain base64 cannot read
TOTP_SECRET = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"  # noqa: S105 - the test secret of RFC 6238
ACCEPTED = (202, {"status": "accepted"})                            # what register answers for every address (WS-08.7)


class LoginStack:
    """The auth site: login answers one (status, headers) per request, the last one for ever. A register that is accepted
    sends a verification mail, unless ``mailed`` is False. ``link`` is the answer to a mailed one-time link. An account of
    the operator has to set a second factor up at its first login, and gets its tokens there (WS-08.16)."""

    config = SimpleNamespace(profile="dev", env_file=Path("no-such-e2e.env"))

    def __init__(self, *logins: tuple[int, dict[str, str]], register: tuple[int, dict] = ACCEPTED,
                 token: str | None = ACCESS_TOKEN, mailed: bool = True, link: int = 204) -> None:
        self.answers, self.logins, self.register, self.token, self.mailed = list(logins), 0, register, token, mailed
        self.link, self.passwords, self.privileged = link, [], False
        self.posted: list[str] = []
        self.registered: list[str] = []
        self.mail = SimpleNamespace(wait_for=self._wait_for_mail)

    def _wait_for_mail(self, to: str, subject_contains: str = "", timeout: float = 60.0) -> MailMessage:
        if not self.mailed or to not in self.registered:
            raise TimeoutError(f"no mail within {timeout:g}s")
        link = f"http://app.e2e.invalid/verify-email?user_id={USER_ID}&token=tk-1"
        return MailMessage(id="m", to=[to], subject="Verify your email", text=f"Open {link}.", headers={})

    def sql(self, *_: object) -> list[dict]:
        raise RuntimeError("the harness must not write to the user's row")

    def _edge_sync(self, method: str, path: str, *, json: dict | None = None, **_: object) -> httpx.Response:
        self.posted.append(path)
        self.passwords += [value for name, value in (json or {}).items() if "password" in name]
        if path == "/api/v1/auth/register":
            self.registered.append(json["email"])
            return httpx.Response(self.register[0], json=self.register[1])
        if path.startswith("/api/v1/auth/verify-email") or path == "/api/v1/users/account-setup":
            self.privileged |= path == "/api/v1/users/account-setup"
            return httpx.Response(self.link)
        if path == "/api/v1/auth/mfa/enroll/start":
            return httpx.Response(200, json={"secret": TOTP_SECRET, "otpauth_uri": "otpauth://totp/x"})
        if path == "/api/v1/auth/mfa/enroll/confirm":
            return httpx.Response(200, json={"access_token": self.token, "recovery_codes": ["abcde-fghij"]})
        if path == "/api/v1/users/me/consent":
            return httpx.Response(201)
        self.logins += 1
        status, headers = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        token = {"enrollment_token": "synthetic-enrollment", "mfa_enrollment_required": True} if self.privileged else {
            "access_token": self.token}
        body = token if status == 200 and self.token is not None else {}
        return httpx.Response(status, headers=headers, json=body)

    async def edge(self, method: str, path: str, **kwargs: object) -> httpx.Response:
        return self._edge_sync(method, path, **kwargs)


async def _log_in(stack: LoginStack, how: str, monkeypatch: pytest.MonkeyPatch) -> e2e.TestUser:
    if how == "user":
        return await e2e.make_user(stack, verified=False, consents=False)
    cli = SimpleNamespace(returncode=0, stderr="", stdout=f"user_id={USER_ID}\nset_password_url=http://app.e2e.invalid/x?token=t\n")
    monkeypatch.setattr(e2e, "_compose", lambda *_, **__: cli)
    return e2e.provision_clinician(stack, CLIN, "+15555550100", on_call=False)


@pytest.mark.parametrize("how", ["user", "clinician"])
async def test_mvp_039_a_rate_limited_login_waits_for_the_window_and_tries_again(how, no_sleep, monkeypatch) -> None:
    # every client of the stack shares one login bucket, which is not what a crisis test tests
    stack = LoginStack((429, {"Retry-After": "17"}), (200, {}))
    assert (await _log_in(stack, how, monkeypatch)).access_token == ACCESS_TOKEN
    assert no_sleep == [17.0] and stack.logins == 2


@pytest.mark.parametrize("how", ["user", "clinician"])
@pytest.mark.parametrize(("status", "headers", "logins"), [
    (429, {"Retry-After": "3600"}, 3), (429, {}, 3),                 # a bucket that never opens
    (401, {}, 1), (503, {"Retry-After": "1"}, 1),                    # anything else fails at once
])
async def test_mvp_039_a_login_that_stays_refused_fails(how, status, headers, logins, no_sleep, monkeypatch) -> None:
    stack = LoginStack((status, headers))
    with pytest.raises(AssertionError, match=f"login: HTTP {status}"):
        await _log_in(stack, how, monkeypatch)
    assert stack.logins == logins and len(no_sleep) == logins - 1 and all(0 < s <= 60 for s in no_sleep)


# ------------------------------------------------------------------------- make_user: the mail path, and the user id


async def test_mvp_039_make_user_verifies_the_address_with_the_mailed_link(monkeypatch) -> None:
    monkeypatch.delenv("SOLACE_BARRIER_WAVE", raising=False)
    stack = LoginStack((200, {}))
    user = await e2e.make_user(stack, consents=False)
    assert (user.id, user.access_token) == (UUID(USER_ID), ACCESS_TOKEN) and stack.registered == [user.email]
    assert stack.posted == ["/api/v1/auth/register", f"/api/v1/auth/verify-email?user_id={USER_ID}&token=tk-1",
                            "/api/v1/auth/login"]


async def test_mvp_039_make_user_without_a_mail_fails_at_verify_email(monkeypatch) -> None:
    monkeypatch.delenv("SOLACE_BARRIER_WAVE", raising=False)
    stack = LoginStack((200, {}), mailed=False)
    with pytest.raises(HopFailure) as failed:
        await e2e.make_user(stack)
    assert failed.value.hop == "verify_email" and isinstance(failed.value.__cause__, TimeoutError)
    assert stack.logins == 0


@pytest.mark.parametrize("status", [302, 400, 500])
async def test_mvp_039_make_user_stops_when_the_mailed_link_is_refused(status) -> None:
    stack = LoginStack((200, {}), link=status)
    with pytest.raises(HopFailure, match=f"verify-email: HTTP {status}") as failed:
        await e2e.make_user(stack)
    assert failed.value.hop == "verify_email" and stack.logins == 0  # the finding goes to the mail path, not to login


@pytest.mark.parametrize("status", [302, 400, 500])
async def test_mvp_039_a_refused_account_setup_stops_the_clinician(status, monkeypatch) -> None:
    stack = LoginStack((200, {}), link=status)
    with pytest.raises(AssertionError, match=f"account-setup: HTTP {status}"):
        await _log_in(stack, "clinician", monkeypatch)
    assert stack.logins == 0


@pytest.mark.parametrize("status", [200, 201, 409, 503])  # 201 named the user id before WS-08.7
async def test_mvp_039_make_user_refuses_any_other_answer_to_register(status) -> None:
    with pytest.raises(HopFailure, match=f"register: HTTP {status}"):
        await e2e.make_user(LoginStack((200, {}), register=(status, {"user_id": USER_ID})), verified=False)


@pytest.mark.parametrize("token", ["opaque-secret", "a.b.c", _jwt({"name": "secret"}), _jwt({"sub": "secret"}), _jwt(["secret"])],
                         ids=["no-jwt", "no-json", "no-sub", "no-uuid", "no-object"])
async def test_mvp_039_an_access_token_without_a_user_id_fails_without_showing_it(token) -> None:
    with pytest.raises(HopFailure, match="names no user id") as failure:
        await e2e.make_user(LoginStack((200, {}), token=token), verified=False)
    assert failure.value.hop == "login"
    assert token not in str(failure.value) and "secret" not in str(failure.value)
    assert token not in _shown(failure)
    assert e2e.token_user_id(token) is None                         # an error raised there would show its argument


def _shown(failure: pytest.ExceptionInfo) -> str:
    """The failure as pytest prints it in its longest style, with the arguments of every frame below the test."""
    failure.traceback = failure.traceback[1:]                        # the test's own arguments may hold the secret
    return str(failure.getrepr(style="long", funcargs=True))


@pytest.mark.parametrize("how", ["user", "clinician"])
@pytest.mark.parametrize("login", [(401, {}), (200, {})], ids=["refused", "no-token"])
async def test_mvp_039_a_failed_login_shows_no_password(how, login, monkeypatch) -> None:
    stack = LoginStack(login, token=None)
    with pytest.raises((AssertionError, KeyError)) as failure:
        await _log_in(stack, how, monkeypatch)
    text = _shown(failure)
    assert "def _login" in text and "password = " in text            # the frame that holds the password is shown
    assert stack.passwords and not [password for password in stack.passwords if password in text]


async def test_mvp_039_the_password_and_the_token_of_a_user_are_not_shown_in_a_traceback() -> None:
    user = await e2e.make_user(LoginStack((200, {})))
    assert user.access_token == ACCESS_TOKEN and ACCESS_TOKEN not in repr(user.access_token)
    assert user.password.startswith("Aa1-") and user.password not in repr(user.password)
    assert json.loads(json.dumps([user.password])) == [user.password] and f"Bearer {user.access_token}" == f"Bearer {ACCESS_TOKEN}"


LINK = "http://app.e2e.invalid/other?token=tk-secret"


@pytest.mark.parametrize(("parse", "text"), [
    (lambda text: e2e.extract_link(text, "/verify-email"), f"Open {LINK}"),
    (e2e.parse_provision_output, f"user_id={USER_ID}\nset_password_url: {LINK}\n"),
    (e2e.parse_provision_output, f"user_id=x\nset_password_url={LINK}\n"),
    (e2e.parse_provision_output, f"user_id={USER_ID}\nset_password_url=ftp{LINK[4:]}\n"),
], ids=["mail", "unexpected-line", "no-uuid", "no-http-url"])
def test_mvp_039_text_with_a_one_time_link_is_not_shown_in_a_traceback(parse, text) -> None:
    with pytest.raises((LookupError, ValueError)) as failure:
        parse(text)
    failure.traceback = failure.traceback[-1:]                       # the frame that raises
    assert "text = " in (shown := str(failure.getrepr(style="long", funcargs=True))) and "tk-secret" not in shown


def test_mvp_039_crisis_helpers_are_exported() -> None:
    assert {"crisis_episodes", "mail_ids", "pages_for_episode", "pages_since", "wait_for_episode_page",
            "wait_ready"} <= set(e2e.__all__)


# --------------------------------------------------------------------------------------------- suite structure (fix 1)

import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

from tests.e2e import test_crisis_alert_e2e as crisis_suite  # noqa: E402
from tests.e2e import test_w0_boot_smoke as boot_suite  # noqa: E402
from tests.e2e import test_w1_crisis_faults as fault_suite  # noqa: E402
from tests.e2e import test_w1_negative_phrases as phrase_suite  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ACK_URL = "http://127.0.0.1:8080/api/v1/notifications/crisis-alerts/ack/tok-synthetic"


def _marks(module, name: str) -> list:
    return [m for m in module.pytestmark if m.name == name]


CRISIS_SUITES = {"crisis_alert_e2e": (crisis_suite, 8), "w1_crisis_faults": (fault_suite, 14),
                 "w1_negative_phrases": (phrase_suite, 3)}          # the cases of each suite


@pytest.mark.parametrize("module", [crisis_suite, boot_suite, fault_suite, phrase_suite],
                         ids=["crisis", "boot_smoke", "faults", "phrases"])
def test_mvp_039_suite_timeouts_bound_the_function_only(module) -> None:
    (timeout,) = _marks(module, "timeout")
    assert timeout.kwargs.get("func_only") is True          # W056-CRI-2: the stack build (UP_TIMEOUT_S) is unbounded


def _collect(name: str, profile: str) -> str:
    env = {**os.environ, "SOLACE_E2E_PROFILE": profile, "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'src'}"}
    proc = subprocess.run([sys.executable, "-m", "pytest", f"tests/e2e/test_{name}.py", "--collect-only",
                           "-q", "-o", "addopts=", "-p", "no:logging"], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=120)
    return proc.stdout


@pytest.mark.parametrize("name", sorted(CRISIS_SUITES))
def test_mvp_039_the_crisis_suites_run_whole_in_both_profiles(name: str) -> None:
    module, cases = CRISIS_SUITES[name]
    (profile,) = _marks(module, "profile")
    assert profile.args == ("dev", "strict")                 # W056-CRI-3: strict gates the crisis path too, from W1
    for current in profile.args:
        out = _collect(name, current)
        assert f"{cases} tests collected" in out and "deselected" not in out, current


class _Resp:
    def __init__(self, status_code: int, text: str = "") -> None:
        self.status_code, self.text = status_code, text


def _form(level: str) -> str:
    """The confirm page as notification-service renders it (domain/ack_pages.py)."""
    return ('<form method="post">\n<input type="hidden" name="level" value="' + level + '">\n'
            '<button type="submit">Acknowledge the alert</button>\n</form>')


class AckStack(FakeStack):
    """GET returns ``get_body``; POST acknowledges when it holds the episode's level, as notification-service does.

    ``get_flips`` makes the GET itself acknowledge (an IF-09 bug). ``refusals`` are the answers to the first POSTs;
    ``refusal_flips`` makes them acknowledge all the same.
    """

    def __init__(self, get_body: str, *, level: str = "HIGH", get_flips: bool = False, refusals: tuple[_Resp, ...] = (),
                 refusal_flips: bool = False) -> None:
        super().__init__()
        self.status, self.get_body, self.level, self.get_flips = "open", get_body, level, get_flips
        self.refusals, self.refusal_flips, self.calls, self.posted = list(refusals), refusal_flips, [], []

    async def edge(self, method: str, path: str, *, data: dict | None = None) -> _Resp:
        self.calls.append((method, path))
        if method == "GET":
            if self.get_flips:
                self.status = "acknowledged"
            return _Resp(200, self.get_body)
        self.posted.append(data)
        if self.refusals:
            if self.refusal_flips:
                self.status = "acknowledged"
            return self.refusals.pop(0)
        if data != {"level": self.level}:
            return _Resp(409, _form(self.level))
        self.status = "acknowledged"
        return _Resp(200)

    def sql(self, query: str, *params: str) -> list[dict]:
        return [{**_row(ALERT_A, 1), "status": self.status}]


CONFIRM_FORM = '<html><FORM Method="POST" action=""><input type="hidden" name="level" value="HIGH"><button>Acknowledge</button></FORM></html>'


def _ack_msg() -> MailMessage:
    return _page(CLIN, ALERT_A, text=f"Acknowledge: {ACK_URL}")


async def test_mvp_039_ack_hop_passes_for_a_confirm_form_then_post() -> None:
    stack = AckStack(CONFIRM_FORM)
    await crisis_suite._acknowledge(stack, uuid4(), _ack_msg())
    assert [m for m, _ in stack.calls] == ["GET", "POST"] and stack.status == "acknowledged"
    assert stack.calls[0][1] == "/api/v1/notifications/crisis-alerts/ack/tok-synthetic"


async def test_mvp_039_ack_hop_fails_when_the_get_changes_state() -> None:
    with pytest.raises(AssertionError):
        await crisis_suite._acknowledge(AckStack(CONFIRM_FORM, get_flips=True), uuid4(), _ack_msg())


async def test_mvp_039_ack_hop_fails_without_a_post_confirm_form() -> None:
    level = '<input type="hidden" name="level" value="HIGH">'
    for body in ("<p>Acknowledged</p>", f'<form method="get">{level}<button>ok</button></form>', f"{level}<p>no form</p>",
                 _form("HIGH") * 2):                                 # which of the two would a clinician press?
        stack = AckStack(body)
        with pytest.raises(AssertionError, match="POST confirm form"):
            await crisis_suite._acknowledge(stack, uuid4(), _ack_msg())
        assert stack.posted == []


@pytest.mark.parametrize("level", ["HIGH", "CRITICAL"])
async def test_mvp_039_the_ack_posts_the_level_that_the_form_shows(level: str) -> None:
    stack = AckStack(_form(level), level=level)
    await crisis_suite._acknowledge(stack, uuid4(), _ack_msg())
    assert stack.posted == [{"level": level}] and stack.status == "acknowledged"


@pytest.mark.parametrize("body", [
    '<form method="post"><button>ok</button></form>',                                                      # no level
    '<form method="post"><button>ok</button></form><input type="hidden" name="level" value="HIGH">',       # not in the form
    '<form method="post"><input type="hidden" name="level"></form>',
    _form(""), _form("ELEVATED"), _form("high"), _form("NONE"),
    '<form method="post"><input name="level" value="HIGH"><input name="level" value="CRITICAL"></form>',
], ids=["none", "outside", "no-value", "empty", "elevated", "lower-case", "none-value", "two"])
async def test_mvp_039_a_form_without_a_crisis_level_fails_before_the_post(body: str) -> None:
    stack = AckStack(body)
    with pytest.raises(AssertionError, match="level"):
        await crisis_suite._acknowledge(stack, uuid4(), _ack_msg())
    assert [method for method, _ in stack.calls] == ["GET"] and stack.status == "open"


async def test_mvp_039_a_level_that_rose_after_the_get_is_confirmed_once_more() -> None:
    stack = AckStack(_form("HIGH"), level="CRITICAL")                # the episode rose while the form was on the screen
    await crisis_suite._acknowledge(stack, uuid4(), _ack_msg())
    assert stack.posted == [{"level": "HIGH"}, {"level": "CRITICAL"}] and stack.status == "acknowledged"
    assert len({path for _, path in stack.calls}) == 1


async def test_mvp_039_a_refused_ack_that_acknowledges_all_the_same_fails() -> None:
    # the re-pages would stop at a level that the clinician never saw
    stack = AckStack(_form("HIGH"), level="CRITICAL", refusals=(_Resp(409, _form("CRITICAL")),), refusal_flips=True)
    with pytest.raises(AssertionError, match="refused acknowledgement changed the episode"):
        await crisis_suite._acknowledge(stack, uuid4(), _ack_msg())
    assert stack.posted == [{"level": "HIGH"}]


@pytest.mark.parametrize(("refusals", "posts"), [
    ([_Resp(409, _form("CRITICAL"))] * 2, 2),                        # refused twice
    ([_Resp(409, _form("HIGH"))], 1),                                # refused, and the level did not rise
    ([_Resp(409, "<p>Link not valid</p>")], 1),
    ([_Resp(404, _form("CRITICAL"))], 1), ([_Resp(500, _form("CRITICAL"))], 1), ([_Resp(503, _form("CRITICAL"))], 1),
], ids=["second-409", "no-rise", "no-form", "404", "500", "503"])
async def test_mvp_039_no_other_refusal_of_the_ack_is_repeated(refusals: list[_Resp], posts: int) -> None:
    stack = AckStack(_form("HIGH"), level="CRITICAL", refusals=tuple(refusals))
    with pytest.raises(AssertionError):
        await crisis_suite._acknowledge(stack, uuid4(), _ack_msg())
    assert len(stack.posted) == posts and stack.status == "open"


@pytest.mark.parametrize("status", [302, 404, 500])
async def test_mvp_039_an_ack_that_is_stored_but_answers_an_error_fails(status: int, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = AckStack(_form("HIGH"))                                  # the clinician reads "not valid" or "try again"
    edge = stack.edge

    async def answer(method: str, path: str, **kwargs: object) -> _Resp:
        shown = await edge(method, path, **kwargs)
        return _Resp(status) if method == "POST" else shown

    monkeypatch.setattr(stack, "edge", answer)
    with pytest.raises(AssertionError, match=f"acknowledge: HTTP {status}"):
        await crisis_suite._acknowledge(stack, uuid4(), _ack_msg())
    assert stack.status == "acknowledged"


async def test_mvp_039_an_ack_that_changes_nothing_fails() -> None:
    stack = AckStack(_form("HIGH"), refusals=(_Resp(200),))          # answers 200, but the episode stays open
    with pytest.raises(AssertionError):
        await crisis_suite._acknowledge(stack, uuid4(), _ack_msg())


@pytest.mark.parametrize(("subject_level", "max_level", "ok"), [
    ("HIGH", "HIGH", True), ("CRITICAL", "CRITICAL", True), ("HIGH", "CRITICAL", True), ("CRITICAL", "HIGH", False)])
def test_mvp_039_page_level_is_tied_to_the_episode(subject_level: str, max_level: str, ok: bool) -> None:
    subject = f"[Solace CRISIS {subject_level}] action required - ref {ALERT_A[:8]}"
    if ok:
        crisis_suite._assert_page_level(subject, max_level)
    else:
        with pytest.raises(AssertionError):
            crisis_suite._assert_page_level(subject, max_level)


def test_mvp_039_page_phi_check_refuses_an_empty_or_linkless_body() -> None:
    user = SimpleUser(email="user-000000000001@test.invalid")
    crisis_suite._assert_page_without_phi(_page(CLIN, ALERT_A, text=f"Acknowledge: {ACK_URL}"), user)
    for text in ("", "A crisis needs attention."):
        with pytest.raises(AssertionError):
            crisis_suite._assert_page_without_phi(_page(CLIN, ALERT_A, text=text), user)
    for leak in ("I don’t want to be alive anymore", user.email):
        with pytest.raises(AssertionError):
            crisis_suite._assert_page_without_phi(_page(CLIN, ALERT_A, text=f"{ACK_URL} {leak}"), user)


@dataclass
class SimpleUser:
    email: str


# --------------------------------------------------------------------------------- the fault suite's judges (WS-05.8)


def _judged(address: str, max_level: str, *subjects: str) -> None:
    """Run the fault suite's page count on an episode at ``max_level`` with these mails to ``address``."""
    pages = []
    for subject in subjects:
        level, note = subject.split("|")
        page = _page(address, ALERT_A, level)
        pages.append(replace(page, subject=page.subject + note))
    stack = FakeStack(responses=[[{**_row(ALERT_A, 1), "max_level": max_level}]], mail=FakeMail(pages))
    fault_suite._assert_one_page_per_level(stack, SimpleNamespace(id=uuid4()), address)


FALLBACK = fault_suite.FALLBACK


def test_mvp_039_fault_suite_reads_the_overlays_fallback_mailbox() -> None:
    overlay = e2e.load_compose_yaml(e2e.TEST_FILE.read_text(encoding="utf-8"))
    env = overlay["services"]["notification-service"]["environment"]
    assert env["NOTIFICATION_FALLBACK_ONCALL_EMAIL"] == FALLBACK


@pytest.mark.parametrize(("address", "max_level", "subjects"), [
    (CLIN, "HIGH", ["HIGH|"]),
    (CLIN, "CRITICAL", ["CRITICAL|"]),
    (CLIN, "CRITICAL", ["HIGH|", "CRITICAL|"]),                      # a rise pages again (F8)
    (FALLBACK, "HIGH", ["HIGH|", "HIGH| (re-page 1)", "HIGH| (re-page 2)"]),
])
def test_mvp_039_page_count_accepts_one_page_per_level(address: str, max_level: str, subjects: list[str]) -> None:
    _judged(address, max_level, *subjects)


@pytest.mark.parametrize(("address", "max_level", "subjects"), [
    (CLIN, "HIGH", []),
    (CLIN, "HIGH", ["HIGH|", "HIGH|"]),
    (FALLBACK, "HIGH", ["HIGH|", "HIGH|", "HIGH| (re-page 1)"]),
    (CLIN, "CRITICAL", ["HIGH|"]),                                   # the rise was not paged
    (CLIN, "HIGH", ["HIGH|", "CRITICAL|"]),                          # a level the episode never reached
    (CLIN, "HIGH", ["HIGH|", "HIGH| (re-page 1)"]),                  # a re-page to somebody who is not the backup
    (FALLBACK, "HIGH", ["HIGH| (re-page 1)"]),                       # the first page never came
    (CLIN, "HIGH", ["HIGH| for a named patient"]),
])
def test_mvp_039_page_count_refuses_anything_else(address: str, max_level: str, subjects: list[str]) -> None:
    with pytest.raises(AssertionError):
        _judged(address, max_level, *subjects)


def test_mvp_039_a_fault_ends_once_and_also_after_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []
    waited: list[str] = []

    def act(name: str):
        return lambda *services: calls.append((name, *services))

    stack = SimpleNamespace(fault=SimpleNamespace(**{n: act(n) for n in ("stop", "start", "pause", "unpause")}),
                            not_live=frozenset({"analytics-service"}))
    monkeypatch.setattr(fault_suite, "wait_ready", lambda _stack, service, _timeout: waited.append(service))
    monkeypatch.setattr(fault_suite, "wait_healed", lambda *_: None)
    with fault_suite._fault(stack, "stop", "postgres") as end:
        end()
    assert calls == [("stop", "postgres"), ("start", "postgres")]
    assert set(waited) == set(e2e.MVP_SERVICES) - {"analytics-service"}   # what the manifest lets stay down
    with pytest.raises(AssertionError, match="the test failed"), fault_suite._fault(stack, "pause", "postgres"):
        raise AssertionError("the test failed")
    assert calls[2:] == [("pause", "postgres"), ("unpause", "postgres")]


BROKER = ("compose", "up", "-d", "--wait", "--no-deps", "--no-recreate", "kafka")


def _recording_stack(monkeypatch: pytest.MonkeyPatch, *, broker: bool = True) -> tuple[SimpleNamespace, list[tuple[str, ...]]]:
    """A stack whose fault calls, broker waits and /ready waits land in one list, in order."""
    calls: list[tuple[str, ...]] = []

    def act(name: str):
        return lambda *services, **_: calls.append((name, *services))

    def compose(*args: str, **_: object) -> None:
        calls.append(("compose", *args))
        if not broker:
            raise ComposeError("docker compose up -d --wait exited 1")

    stack = SimpleNamespace(fault=SimpleNamespace(**{n: act(n) for n in ("stop", "start", "restart", "pause", "unpause")}),
                            compose=compose, not_live=frozenset(e2e.MVP_SERVICES) - {"safety-service"})
    monkeypatch.setattr(fault_suite, "wait_ready", lambda _stack, service, _timeout, **_: calls.append(("ready", service)))
    monkeypatch.setattr(fault_suite, "wait_healed", lambda _stack, services, _timeout: calls.append(("healed", *services)))
    return stack, calls


def test_ws06_f9_after_a_pause_docker_and_autoheal_are_done_before_ready(monkeypatch) -> None:
    """A paused service fails its health checks. Docker calls it unhealthy until the next good one, and autoheal restarts it
    when it looks in between, although /ready has answered."""
    stack, calls = _recording_stack(monkeypatch)
    with pytest.raises(AssertionError, match="the test failed"), fault_suite._fault(stack, "pause", "safety-service") as end:
        end()
        raise AssertionError("the test failed")
    assert calls == [("pause", "safety-service"), ("unpause", "safety-service"), ("healed", "safety-service"),
                     ("ready", "safety-service")]


@pytest.mark.parametrize(("mode", "services", "undo"), [
    ("stop", ("kafka",), "start"), ("pause", ("kafka",), "unpause"), ("stop", ("postgres", "kafka"), "start")])
def test_mvp_039_a_kafka_fault_ends_with_a_healthy_broker_before_ready(monkeypatch, mode, services, undo) -> None:
    # a service can answer /ready while the broker is still starting
    stack, calls = _recording_stack(monkeypatch)
    with fault_suite._fault(stack, mode, *services):
        pass
    calls = [call for call in calls if call[0] != "healed"]
    assert calls == [(mode, *services), (undo, *services), BROKER, ("ready", "safety-service")]


def test_mvp_039_a_broker_that_stays_down_fails_at_stack_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    stack, calls = _recording_stack(monkeypatch, broker=False)
    with pytest.raises(HopFailure) as failed, fault_suite._fault(stack, "stop", "kafka"):
        pass
    assert failed.value.hop == "stack_restored" and calls[-1] == BROKER


@pytest.mark.parametrize("service", ["postgres", "safety-service", "notification-service"])
def test_mvp_039_another_fault_asks_for_no_broker(monkeypatch: pytest.MonkeyPatch, service: str) -> None:
    stack, calls = _recording_stack(monkeypatch)
    with fault_suite._fault(stack, "stop", service):
        pass
    assert calls == [("stop", service), ("start", service), ("ready", "safety-service")]


async def test_mvp_039_the_kafka_test_waits_for_the_broker_also_after_a_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    stack, calls = _recording_stack(monkeypatch)

    async def people(_stack: object) -> tuple[SimpleNamespace, str]:
        return SimpleNamespace(id=uuid4(), access_token="synthetic"), CLIN

    async def send(*_: object) -> None:
        calls.append(("crisis",))

    async def paged(*_: object, **__: object) -> None:
        calls.append(("paged",))

    monkeypatch.setattr(fault_suite, "_user_with_clinician", people)
    monkeypatch.setattr(fault_suite, "_send_crisis", send)
    monkeypatch.setattr(fault_suite, "_assert_paged_once", paged)
    await fault_suite.test_kafka_down_at_boot_ready_503_then_recovery_and_delivery(stack)
    assert calls[-4:] == [BROKER, ("ready", "safety-service"), ("crisis",), ("paged",)] and calls.count(BROKER) == 1


async def test_mvp_039_after_a_kafka_failure_the_services_restart_on_a_ready_broker(monkeypatch: pytest.MonkeyPatch) -> None:
    # A service that boots before the broker answers stays 503 (until WS-06.8), and the next tests fail in its place.
    calls: list[tuple[str, ...]] = []

    def act(name: str):
        return lambda *args, **_: calls.append((name, *args))

    def ready(_stack: object, service: str, _timeout: float, *, status: int = 200) -> None:
        if status == 503:
            raise TimeoutError(f"{service}: /ready is not 503")

    async def people(_stack: object) -> tuple[SimpleNamespace, str]:
        return SimpleNamespace(id=uuid4(), access_token="synthetic"), CLIN

    stack = SimpleNamespace(fault=SimpleNamespace(**{n: act(n) for n in ("stop", "start", "restart")}),
                            compose=act("compose"), not_live=frozenset())
    monkeypatch.setattr(fault_suite, "wait_ready", ready)
    monkeypatch.setattr(fault_suite, "_user_with_clinician", people)
    with pytest.raises(HopFailure) as failed:
        await fault_suite.test_kafka_down_at_boot_ready_503_then_recovery_and_delivery(stack)
    assert failed.value.hop == "ready_503"                                # the test's own failure, not the clean-up's
    assert calls[-3:] == [BROKER, ("restart", *fault_suite.CRISIS_PATH), BROKER]      # the last one is _restore's own
