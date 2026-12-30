"""WS-13.F10: who is paged, who may close an alert, and what the page says.

Nobody is paged about themselves or closes the alert about themselves, a resolution closes only what was seen, and an
update from before the current acknowledgement covers nothing after it. The rules of both stores are in
``notification_repo_contract``.
"""
from __future__ import annotations

import ast
import asyncio
import re
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import notification_repo_contract as contract
from notification_fakes import FakeNotifier, FakeRoster, FixedClock, care_team, clinician, crisis_signal, make_pager
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedService, AuthenticatedUser, get_current_service, get_current_user
from src import api
from src.domain import crisis_paging
from src.domain import service as service_module
from src.domain.channels import ChannelRegistry, EmailChannel, EmailConfig
from src.domain.monitoring import RiskDigest
from src.domain.recipients import RosterClient
from src.domain.service import NotificationService
from src.domain.templates import TemplateRegistry
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository
from src.infrastructure.delivery_repository import InMemoryDeliveryRepository

ALERTS = "/api/v1/notifications/crisis-alerts"
FALLBACK = "fallback-oncall@test.invalid"
REPO = Path(__file__).resolve().parents[3]
RUNBOOK = REPO / "docs/runbooks/crisis-escalation.md"
SELF = clinician("clin-self@test.invalid", phone="+15550100001")
OTHER = clinician("clin-other@test.invalid", phone="+15550100002")
BACKUP = clinician("clin-backup@test.invalid", backup=True, phone="+15550100003")
SELF_AS_BACKUP = replace(SELF, is_backup=True)


def _setup(*on_call, team=(), **notifier):
    clock, sender = FixedClock(), FakeNotifier(**notifier)
    roster = FakeRoster(on_call=on_call, care_teams={SELF.user_id: care_team(SELF.user_id, *team)})
    pager, episodes, deliveries = make_pager(roster=roster, notifier=sender, clock=clock)
    return SimpleNamespace(pager=pager, episodes=episodes, deliveries=deliveries, roster=roster, notifier=sender, clock=clock)


def _addresses(env) -> list[str]:
    return sorted(env.notifier.attempts)


# ---------------------------------------------------------------- nobody is paged about themselves


@pytest.mark.parametrize("on_call,team,paged", [
    ([SELF, OTHER, BACKUP], [], [OTHER.email]),
    ([SELF, BACKUP], [], [BACKUP.email, FALLBACK]),
    ([OTHER, BACKUP], [SELF], [OTHER.email]),
    ([OTHER, BACKUP], [SELF, BACKUP], [BACKUP.email]),
    ([SELF_AS_BACKUP], [], [FALLBACK]),
    ([SELF], [SELF], [FALLBACK]),
], ids=["one of two primaries", "only primary", "only care team", "one of the care team", "only backup", "nobody else"])
async def test_a_page_leaves_the_patient_out_and_the_next_tier_gets_it_at_once(on_call, team, paged) -> None:
    env = _setup(*on_call, team=team)
    await env.pager.handle_detection(crisis_signal(SELF.user_id))
    assert _addresses(env) == sorted(paged)


async def test_no_retry_repage_or_sms_reaches_the_patient() -> None:
    env = _setup(SELF, SELF_AS_BACKUP, team=[SELF], reject={FALLBACK}, sms_enabled=True)
    await env.pager.handle_detection(crisis_signal(SELF.user_id))
    for _ in range(200):
        env.clock.advance(30)
        await env.pager.retry_pending_pages()
        await env.pager.repage_due()
    await env.pager.end_texts()
    assert set(env.notifier.attempts) == {FALLBACK}
    # another person's crisis still goes to them
    env.notifier.attempts.clear()
    await env.pager.handle_detection(crisis_signal(uuid4(), "HIGH"))
    assert _addresses(env) == [SELF.email]


async def test_a_repage_goes_to_the_other_backups_and_the_mailbox() -> None:
    env = _setup(OTHER, BACKUP, SELF_AS_BACKUP)
    await env.pager.handle_detection(crisis_signal(SELF.user_id))
    env.notifier.attempts.clear()
    env.clock.advance(900)
    assert await env.pager.repage_due() == 1
    assert _addresses(env) == sorted([BACKUP.email, FALLBACK])


@pytest.mark.parametrize("level", ["HIGH", "CRITICAL"], ids=["update", "rise"])
async def test_a_name_that_an_earlier_version_recorded_gets_no_update_and_no_page_of_a_rise(level) -> None:
    env = _setup(OTHER)
    alert_id = (await env.pager.handle_detection(crisis_signal(SELF.user_id, "HIGH"))).alert_id
    await env.episodes.acknowledge(alert_id, clinician_id=OTHER.user_id, now=env.clock())
    env.episodes._episodes[alert_id].acknowledged_by = SELF.user_id
    env.roster.on_call_clinicians.append(SELF)
    env.notifier.attempts.clear()
    env.clock.advance(60)
    await env.pager.handle_detection(crisis_signal(SELF.user_id, level))
    assert _addresses(env) == [OTHER.email]


def _digest(env) -> RiskDigest:
    return RiskDigest(episodes=env.episodes, deliveries=env.deliveries, roster=env.roster, notifier=env.notifier,
                      settings=env.pager.settings, clock=env.clock, monotonic=env.clock.monotonic)


@pytest.mark.parametrize("on_call,mailed", [([SELF, OTHER], OTHER.email), ([SELF], FALLBACK)], ids=["two", "only one"])
async def test_a_monitoring_summary_does_not_go_to_the_person_it_is_about(on_call, mailed) -> None:
    env = _setup(*on_call)
    digest = _digest(env)
    await digest.record(user_id=SELF.user_id, level="ELEVATED", categories=[], correlation_id=uuid4())
    env.clock.advance(900)
    assert await digest.send_due() == 1 and _addresses(env) == [mailed]
    env.notifier.attempts.clear()
    await digest.record(user_id=uuid4(), level="ELEVATED", categories=[], correlation_id=uuid4())
    env.clock.advance(900)
    assert await digest.send_due() == 1 and SELF.email in env.notifier.attempts


# ---------------------------------------------------------------- the routes


@pytest.fixture
def h(monkeypatch):
    clock, repo, calls = FixedClock(), InMemoryCrisisAlertRepository(), []
    app = FastAPI()
    app.include_router(api.crisis_router)
    app.state.crisis_alerts, app.state.clock = repo, clock
    caller = {"user_id": str(OTHER.user_id), "roles": ["clinician"], "mfa": True}
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        token_type=TokenType.ACCESS, permissions=[], **caller)

    async def record(event_type, **kw):
        calls.append((event_type, kw))

    for module in (api, audit_runtime):
        monkeypatch.setattr(module, "audit", record)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def post(ep, step, **request):
        return await client.post(f"{ALERTS}/{ep.alert_id}/{step}", **request)

    return SimpleNamespace(app=app, repo=repo, clock=clock, calls=calls, caller=caller, client=client, post=post)


def _denied(ep, step: str, status_code: int, actor: UUID) -> tuple:
    route = f"{ALERTS}/{{alert_id}}/{step}"
    return AuditEventType.PHI_WRITE, {
        "actor_id": str(actor), "actor_type": "user", "action": f"POST {route}", "outcome": AuditOutcome.DENIED,
        "resource_type": "crisis_alert", "resource_id": str(ep.alert_id), "subject_user_id": str(ep.user_id),
        "details": {"method": "POST", "route": route, "status_code": status_code}}


@pytest.mark.parametrize("step", ["acknowledge", "resolve"])
@pytest.mark.parametrize("roles", [["clinician"], ["admin"], ["admin", "clinician"]], ids="+".join)
@pytest.mark.parametrize("by_link_first", [False, True], ids=["open", "after a link"])
async def test_nobody_closes_the_alert_about_themselves(h, step, roles, by_link_first) -> None:
    ep = await contract.open_episode(h.repo, h.clock, user=SELF.user_id)
    if by_link_first:
        await contract.acknowledged(h.repo, h.clock, ep)
    before = await h.repo.get(ep.alert_id)
    h.caller.update(user_id=str(SELF.user_id), roles=roles)
    for body in ({}, {"json": {"level": "CRITICAL"}}, {"json": {"level": "HIGH"}}):
        h.calls.clear()
        refused = await h.post(ep, step, **body)
        assert (refused.status_code, refused.json()["detail"]["code"]) == (403, "OWN_ALERT")
        assert "another clinician" in refused.json()["detail"]["message"]
        assert h.calls == [_denied(ep, step, 403, SELF.user_id)]
    assert await h.repo.get(ep.alert_id) == before


async def test_the_list_does_not_show_the_alert_about_the_caller(h) -> None:
    await contract.open_episode(h.repo, h.clock, user=SELF.user_id)
    theirs = await contract.open_episode(h.repo, h.clock)
    h.caller["user_id"] = str(SELF.user_id)
    listed = (await h.client.get(f"{ALERTS}?status=open")).json()["alerts"]
    assert [a["alert_id"] for a in listed] == [str(theirs.alert_id)]
    assert [kw["resource_id"] for _, kw in h.calls if kw.get("action") == "list"] == [str(theirs.alert_id)]
    h.caller["user_id"] = str(OTHER.user_id)
    assert len((await h.client.get(f"{ALERTS}?status=open")).json()["alerts"]) == 2


async def test_a_resolution_at_another_level_is_refused_as_an_acknowledgement_is(h) -> None:
    ep = await contract.open_episode(h.repo, h.clock, level="HIGH")
    assert (await h.post(ep, "acknowledge", json={"level": "HIGH"})).status_code == 200
    h.clock.advance(60)
    await contract.raise_level(h.repo, h.clock, ep)
    before = await h.repo.get(ep.alert_id)
    h.calls.clear()
    refused = await h.post(ep, "resolve", json={"level": "HIGH"})
    detail = refused.json()["detail"]
    assert (refused.status_code, detail["code"], detail["level"]) == (409, "ALERT_LEVEL_CHANGED", "CRITICAL")
    assert "acknowledge" in detail["message"]
    assert h.calls == [_denied(ep, "resolve", 409, OTHER.user_id)] and await h.repo.get(ep.alert_id) == before


@pytest.mark.parametrize("body", [{}, {"json": {"level": "CRITICAL"}}], ids=["older client", "with the level"])
async def test_a_rise_nobody_acknowledged_is_not_resolved_and_the_answer_says_what_to_do(h, body) -> None:
    ep = await contract.open_episode(h.repo, h.clock, level="HIGH")
    await h.post(ep, "acknowledge", json={"level": "HIGH"})
    h.clock.advance(60)
    await contract.raise_level(h.repo, h.clock, ep)
    h.calls.clear()
    refused = await h.post(ep, "resolve", **body)
    detail = refused.json()["detail"]
    assert (refused.status_code, detail["code"], detail["level"], detail["crisis_at"]) == (
        409, "ALERT_NEWER_CRISIS", "CRITICAL", None)
    assert "acknowledge the alert at this level" in detail["message"] and "then resolve it" in detail["message"]
    assert h.calls == [_denied(ep, "resolve", 409, OTHER.user_id)]
    assert await h.repo.count_open() == 1  # it still pages and still counts
    h.clock.advance(60)
    assert (await h.post(ep, "acknowledge", json={"level": detail["level"]})).status_code == 200
    assert (await h.post(ep, "resolve", json={"level": detail["level"]})).json()["status"] == "resolved"


async def test_a_newer_crisis_at_the_same_level_is_resolved_with_the_time_from_the_refusal(h) -> None:
    ep = await contract.open_episode(h.repo, h.clock, level="HIGH")
    await h.post(ep, "acknowledge", json={"level": "HIGH"})
    h.clock.advance(60.123456)
    await contract.newer_crisis(h.repo, h.clock, ep)
    first = (await h.post(ep, "resolve", json={"level": "HIGH"})).json()["detail"]
    assert first["code"] == "ALERT_NEWER_CRISIS" and "with this crisis_at" in first["message"]
    h.clock.advance(60)
    await contract.newer_crisis(h.repo, h.clock, ep)
    again = await h.post(ep, "resolve", json={"level": "HIGH", "crisis_at": first["crisis_at"]})  # one more came since
    assert (again.status_code, again.json()["detail"]["code"]) == (409, "ALERT_NEWER_CRISIS")
    now = again.json()["detail"]["crisis_at"]
    assert now != first["crisis_at"]
    done = await h.post(ep, "resolve", json={"level": "HIGH", "crisis_at": now})
    assert (done.status_code, set(done.json())) == (200, {"alert_id", "status", "resolved_at"})
    assert "x-advice" not in done.headers


async def test_an_older_client_still_resolves_what_was_acknowledged(h) -> None:
    ep = await contract.open_episode(h.repo, h.clock)
    await h.post(ep, "acknowledge")
    done = await h.post(ep, "resolve")
    assert (done.status_code, done.json()["status"]) == (200, "resolved") and "level" in done.headers["x-advice"]


@pytest.mark.parametrize("body", [
    {"level": "SEVERE"}, {"level": None}, {"Level": "HIGH"}, {"crisis_at": "yesterday"}, {"crisis_at": None},
    {"crisis_at": "2026-10-19T08:00:00"}], ids=["level", "null", "field", "time", "null time", "no time zone"])
async def test_an_unreadable_resolution_is_a_422(h, body) -> None:
    ep = await contract.open_episode(h.repo, h.clock)
    assert (await h.post(ep, "resolve", json=body)).status_code == 422
    assert (await h.repo.get(ep.alert_id)).status == "open"


def test_the_api_document_names_the_refusals_of_a_resolution(h) -> None:
    schema = h.app.openapi()
    operation = schema["paths"][ALERTS + "/{alert_id}/resolve"]["post"]
    for said in ("ALERT_LEVEL_CHANGED", "ALERT_NEWER_CRISIS", "OWN_ALERT", "should send"):
        assert said in operation["description"], said
    assert not operation["requestBody"].get("required", False)


# ---------------------------------------------------------------- an update of the time before


async def test_who_acknowledged_a_rise_is_told_of_a_new_crisis_although_the_one_before_got_an_update() -> None:
    a, b = OTHER, clinician("clin-b@test.invalid")
    env, user = _setup(a, b), uuid4()
    alert_id = (await env.pager.handle_detection(crisis_signal(user, "HIGH"))).alert_id
    await env.episodes.acknowledge(alert_id, clinician_id=a.user_id, now=env.clock())
    env.clock.advance(300)
    await env.pager.handle_detection(crisis_signal(user, "HIGH"))
    assert env.notifier.to(a.email)[-1].subject.startswith("[Solace CRISIS UPDATE")
    env.clock.advance(60)
    await env.pager.handle_detection(crisis_signal(user, "CRITICAL"))
    env.clock.advance(120)
    await env.episodes.acknowledge(alert_id, clinician_id=b.user_id, now=env.clock())
    env.clock.advance(240)
    env.notifier.attempts.clear()
    await env.pager.handle_detection(crisis_signal(user, "CRITICAL"))
    assert env.notifier.attempts == [b.email]
    env.clock.advance(60)
    await env.pager.handle_detection(crisis_signal(user, "CRITICAL"))
    assert env.notifier.attempts == [b.email]  # one per window, as before


async def test_the_remembered_update_of_a_recipient_ends_with_a_new_acknowledgement(monkeypatch) -> None:
    """The mail went out and its mark failed, so only this process knows of it."""
    env, user = _setup(OTHER), uuid4()
    alert_id = (await env.pager.handle_detection(crisis_signal(user, "HIGH"))).alert_id
    await env.episodes.acknowledge(alert_id, clinician_id=OTHER.user_id, now=env.clock())
    async def down(*_args, **_kwargs):
        raise ConnectionError("synthetic")
    env.clock.advance(60)
    with monkeypatch.context() as broken:
        broken.setattr(env.episodes, "mark_update_sent", down)
        with pytest.raises(ConnectionError):
            await env.pager.handle_detection(crisis_signal(user, "HIGH"))
    env.clock.advance(60)
    await env.pager.handle_detection(crisis_signal(user, "CRITICAL"))
    env.clock.advance(60)
    await env.episodes.acknowledge(alert_id, clinician_id=OTHER.user_id, now=env.clock())
    env.notifier.attempts.clear()
    env.clock.advance(60)
    await env.pager.handle_detection(crisis_signal(user, "CRITICAL"))
    assert env.notifier.attempts == [OTHER.email]


async def test_who_signs_in_after_a_link_gets_the_update_that_went_out_before() -> None:
    late = clinician("clin-late@test.invalid", backup=True)
    env, user = _setup(OTHER, late), uuid4()
    await env.pager.handle_detection(crisis_signal(user))
    [episode] = await env.episodes.list_episodes(statuses=["open"])
    token = re.search(r"/ack/([\w-]+)", env.notifier.sent[0].body).group(1)
    await env.episodes.acknowledge_with_token(token, now=env.clock())
    env.clock.advance(60)
    await env.pager.handle_detection(crisis_signal(user))
    env.clock.advance(60)
    await env.episodes.acknowledge(episode.alert_id, clinician_id=late.user_id, now=env.clock())
    env.notifier.attempts.clear()
    assert await env.pager.retry_pending_pages() == 1 and env.notifier.attempts == [late.email]
    assert await env.pager.retry_pending_pages() == 0


def _while_the_update_is_sent(env, change) -> None:
    """Run ``change`` once, while the relay has the next update in hand."""
    send, pending = env.notifier.deliver_one, [change]
    async def slow(channel, target, rendered, **kw):
        if pending and rendered.subject.startswith("[Solace CRISIS UPDATE") and target not in env.notifier.reject:
            env.clock.advance(3)
            await pending.pop()()
            env.clock.advance(3)
        return await send(channel, target, rendered, **kw)
    env.notifier.deliver_one = slow


@pytest.mark.parametrize("in_an_outage", [False, True], ids=["first try", "slow retry"])
@pytest.mark.parametrize("told", [False, True], ids=["not a recipient", "a recipient"])
async def test_who_signs_in_while_the_update_is_sent_is_told_of_it_once(in_an_outage, told) -> None:
    """The update went to the clinicians of the first page, because the link did not say who used it."""
    late = clinician("clin-late@test.invalid", backup=True)
    env, user = _setup(OTHER, late), uuid4()
    alert_id = (await env.pager.handle_detection(crisis_signal(user))).alert_id
    token = re.search(r"/ack/([\w-]+)", env.notifier.sent[0].body).group(1)
    await env.episodes.acknowledge_with_token(token, now=env.clock())
    env.clock.advance(60)
    who = OTHER if told else late
    _while_the_update_is_sent(env, lambda: env.episodes.acknowledge(alert_id, clinician_id=who.user_id, now=env.clock()))
    env.notifier.attempts.clear()
    if in_an_outage:
        env.notifier.reject = {OTHER.email, late.email, FALLBACK}
    await env.pager.handle_detection(crisis_signal(user))
    if in_an_outage:
        for _ in range(40):  # after ten minutes there is a try every three minutes only
            env.clock.advance(15)
            await env.pager.retry_pending_pages()
        env.notifier.reject = {late.email, FALLBACK}
        env.notifier.attempts.clear()
        env.clock.advance(180)
        await env.pager.retry_pending_pages()
        env.notifier.reject = set()
    assert OTHER.email in env.notifier.attempts and (await env.episodes.get(alert_id)).acknowledged_by == who.user_id
    env.notifier.attempts.clear()
    for _ in range(4):
        env.clock.advance(15)
        await env.pager.retry_pending_pages()
    assert env.notifier.attempts == ([] if told else [late.email])
    assert await env.episodes.owed_updates(window_seconds=900) == []


@pytest.mark.parametrize("same", [False, True], ids=["another clinician", "the same clinician"])
async def test_an_update_of_the_time_before_a_rise_covers_nothing_when_it_ends_after_the_new_acknowledgement(same) -> None:
    a, b = OTHER, clinician("clin-b@test.invalid")
    env, user, new = _setup(a, b), uuid4(), a if same else b
    alert_id = (await env.pager.handle_detection(crisis_signal(user, "HIGH"))).alert_id
    await env.episodes.acknowledge(alert_id, clinician_id=a.user_id, now=env.clock())
    env.clock.advance(60)
    async def rise_and_take_over():
        await env.pager.handle_detection(crisis_signal(user, "CRITICAL"))
        env.clock.advance(3)
        done = await env.episodes.acknowledge(alert_id, clinician_id=new.user_id, now=env.clock(), shown_level="CRITICAL")
        assert done.outcome.value == "acknowledged"
    _while_the_update_is_sent(env, rise_and_take_over)
    await env.pager.handle_detection(crisis_signal(user, "HIGH"))
    env.notifier.attempts.clear()
    env.clock.advance(60)
    await env.pager.handle_detection(crisis_signal(user, "CRITICAL"))
    assert env.notifier.attempts == [new.email]
    env.clock.advance(60)
    await env.pager.handle_detection(crisis_signal(user, "CRITICAL"))
    assert env.notifier.attempts == [new.email]  # one per window, as before


# ---------------------------------------------------------------- a closed account


async def test_a_page_about_a_closed_account_does_not_speak_of_consent() -> None:
    env = _setup(OTHER, BACKUP)
    user = uuid4()
    gone = httpx.MockTransport(lambda _request: httpx.Response(404, json={"detail": {"code": "USER_NOT_FOUND"}}))
    async def headers():
        return {}
    closed = await RosterClient("http://user-service:8001", headers=headers, transport=gone).care_team(user)
    await env.pager.handle_detection(crisis_signal(user))
    env.roster.care_teams[user] = closed
    env.clock.advance(900)
    await env.pager.repage_due()
    [line] = [text for text in env.notifier.to(BACKUP.email)[0].body.splitlines() if text.startswith("Patient:")]
    assert "account was closed" in line and "earlier page with this ref" in line and "consent" not in line
    [first] = [text for text in env.notifier.to(OTHER.email)[0].body.splitlines() if text.startswith("Patient:")]
    assert "no crisis-contact consent" in first


# ---------------------------------------------------------------- old links


async def test_the_repager_deletes_links_seven_days_after_they_ended_once_an_hour(monkeypatch) -> None:
    env = _setup(OTHER)
    asked = []
    original = env.episodes.purge_ack_tokens
    async def counted(**kw):
        asked.append(kw)
        return await original(**kw)
    monkeypatch.setattr(env.episodes, "purge_ack_tokens", counted)
    await env.pager.handle_detection(crisis_signal(uuid4()))
    [first] = env.episodes._tokens
    day = 86_400
    env.clock.advance(8 * day - 1)
    await env.pager.repage_due()
    assert asked == [{"ended_before": env.clock() - timedelta(days=7), "limit": crisis_paging.ACK_LINK_PURGE_BATCH}]
    env.clock.advance(30)
    await env.pager.repage_due()
    assert len(asked) == 1 and first in env.episodes._tokens
    env.clock.advance(3600)
    await env.pager.repage_due()
    assert len(asked) == 2 and first not in env.episodes._tokens and env.episodes._tokens  # the later ones stay


async def test_a_full_step_goes_on_with_the_next_sweep_and_a_failure_stops_nothing(monkeypatch) -> None:
    env, answers = _setup(OTHER), [crisis_paging.ACK_LINK_PURGE_BATCH, ConnectionError("synthetic"), 0]
    asked = []
    async def purge(**_kw):
        asked.append(1)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(env.episodes, "purge_ack_tokens", purge)
    assert [await env.pager.repage_due(stopping=lambda: True), len(asked)] == [0, 0]
    for expected in (1, 2, 2):  # the failed one is tried again after its pause
        await env.pager.repage_due()
        assert len(asked) == expected
    env.clock.advance(3600)
    await env.pager.repage_due()
    assert len(asked) == 3


# ---------------------------------------------------------------- the mail of another service


def _caller_timeout() -> float:
    """How long user-service waits: the default of its ``request_timeout``, read without importing the service."""
    tree = ast.parse((REPO / "services/user-service/src/domain/service.py").read_text(encoding="utf-8"))
    [field] = [node.value for node in ast.walk(tree)
               if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "request_timeout"]
    return next(ast.literal_eval(k.value) for k in field.keywords if k.arg == "default")


def test_a_send_ends_before_its_caller_gives_up() -> None:
    """The deadline holds for the first record and every attempt; the last record comes after it."""
    assert service_module.SEND_DEADLINE_SECONDS + service_module.RECORD_TIMEOUT_SECONDS <= _caller_timeout() - 1
    assert service_module.SEND_DEADLINE_SECONDS > 1 + 2 + 3  # a relay that refuses at once still gets every attempt


MAIL = {"to_email": "user-x@example.com", "template_type": "email_verification",
        "variables": {"display_name": "X", "verification_link": "https://app.test/v?token=t", "expiry_hours": 24}}


def _mail_app(monkeypatch, deliver, pause: float, deliveries=None):
    registry = ChannelRegistry()
    registry.register_channel(EmailChannel(EmailConfig(retry_delay_seconds=pause)))
    monkeypatch.setattr(EmailChannel, "_deliver", deliver)
    app = FastAPI()
    app.include_router(api.router)
    app.state.notification_service = NotificationService(TemplateRegistry(), registry, deliveries=deliveries)
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="user-service", permissions=["service:write:notification"])
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.parametrize("hangs,pause,attempts", [(True, 0.1, 1), (False, 0.1, 3), (False, 20.0, 1)],
                         ids=["a relay that hangs", "a relay that refuses", "a pause that is longer"])
async def test_the_caller_gets_the_502_and_no_later_attempt_sends_the_mail(monkeypatch, hangs, pause, attempts) -> None:
    monkeypatch.setattr(service_module, "SEND_DEADLINE_SECONDS", 0.35)
    begun, ended = [], []
    async def deliver(self, *_args):
        begun.append(1)
        try:
            if hangs:
                await asyncio.sleep(30)
            raise OSError("synthetic")
        finally:
            ended.append(1)
    client = _mail_app(monkeypatch, deliver, pause)
    async with asyncio.timeout(10):
        answer = await client.post("/api/v1/notifications/email", json=MAIL)
    assert (answer.status_code, answer.json()["error"]["code"]) == (502, "DELIVERY_FAILED")
    tries = len(begun)
    assert tries == attempts and len(ended) == tries  # with a pause of 0.1, 0.2 and 0.3 s the fourth is too late
    await asyncio.sleep(0.5)
    assert len(begun) == tries


@pytest.mark.parametrize("claim_seconds", [0.2, 30], ids=["a slow first record", "a first record that hangs"])
async def test_the_time_of_the_first_record_counts_against_the_deadline(monkeypatch, claim_seconds) -> None:
    """With both records at their limit, a full deadline after the first one would end after the caller gave up."""
    monkeypatch.setattr(service_module, "SEND_DEADLINE_SECONDS", 0.5)
    monkeypatch.setattr(service_module, "RECORD_TIMEOUT_SECONDS", 0.2 if claim_seconds > 1 else 5)
    left, original = [], EmailChannel.send
    async def send(self, **kw):
        left.append(kw["total_timeout_seconds"])
        return await original(self, **kw)
    async def hangs(self, *_args):
        await asyncio.sleep(30)
    class SlowClaim(InMemoryDeliveryRepository):
        async def claim(self, **kw):
            await asyncio.sleep(claim_seconds)
            return await super().claim(**kw)
    monkeypatch.setattr(EmailChannel, "send", send)
    client = _mail_app(monkeypatch, hangs, 0.1, SlowClaim())
    async with asyncio.timeout(10):
        answer = await client.post("/api/v1/notifications/email", json=MAIL)
    assert answer.status_code == 502
    assert len(left) == 1 and left[0] <= 0.31  # 0.5 without the 0.2 of the record; a loaded machine leaves less


# ---------------------------------------------------------------- the runbook


def _flat(heading: str) -> str:
    text = RUNBOOK.read_text(encoding="utf-8").split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    return " ".join(text.replace("**", "").split())


@pytest.mark.parametrize("said", [
    "need a second factor", "`MFA_REQUIRED`", "`user_id`", "`OWN_ALERT`", "`ALERT_NEWER_CRISIS`", "`crisis_at`",
    "The account of the patient is closed"])
def test_the_runbook_says_how_an_alert_is_closed(said) -> None:
    assert said in _flat("Acknowledging a crisis alert")


def test_the_runbook_says_what_the_service_cannot_keep_from_the_patient() -> None:
    section = _flat("Episode lifecycle")
    assert "Nobody is paged about themselves" in section
    for limit in ("fallback mailbox", "second account", "must not be on call alone"):
        assert limit in section, limit


def _mailbox_steps() -> list[str]:
    after = _flat("Re-paging and the fallback mailbox").split("A person must read the fallback mailbox at all hours.", 1)[1]
    return re.split(r" (?=[1-9]\. )", after.split("An accepted mail is not a read mail", 1)[0])[1:]


def test_who_reads_the_fallback_mailbox_does_not_hand_the_alert_to_the_patient() -> None:
    """The page came there at once because the only primary on call is the patient; the link does not know who asks."""
    before, phone, acknowledge, last = _mailbox_steps()
    for needle in ("can be the patient", "names", "phone the backup or the clinical lead"):
        assert needle in before, needle
    assert "Phone the primary on call" in phone and "step 1" in phone
    for needle in ("by its id", "their own login", "`OWN_ALERT`", "cannot sign in", "a second clinician"):
        assert needle in acknowledge, needle
    assert acknowledge.index("by its id") < acknowledge.index("link in the mailbox")
    assert "for them" not in acknowledge and "(re-page 3)" in last


@pytest.mark.parametrize("heading,start", [
    ("Episode lifecycle", "The primary on call is not paged when"),
    ("Acknowledging a crisis alert", "The mails to the fallback mailbox have a link too"),
    ("Acknowledging a crisis alert", "An admin's acknowledgement ends the re-pages"),
    ("When delivery fails (DLQ and re-drive)", "The mail fails.")])
def test_every_place_that_hands_an_alert_over_points_to_the_patient_check(heading, start) -> None:
    text = RUNBOOK.read_text(encoding="utf-8").split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    [line] = [found for found in text.splitlines() if found.replace("**", "").lstrip("- ").startswith(start)]
    assert "(#who-reads-the-fallback-mailbox)" in line and "patient" in line
    assert "\n### Who reads the fallback mailbox\n" in RUNBOOK.read_text(encoding="utf-8")


def test_the_runbook_says_when_links_are_deleted() -> None:
    assert f"{crisis_paging.ACK_LINK_KEPT.days} days after" in _flat("Acknowledging a crisis alert")


def test_the_clinical_record_has_the_new_line_and_asks_about_it() -> None:
    record = " ".join((REPO / "docs/CLINICAL-VALIDATION.md").read_text(encoding="utf-8").split())
    assert crisis_paging.ACCOUNT_CLOSED in record
    assert "28. (D-06" in record
